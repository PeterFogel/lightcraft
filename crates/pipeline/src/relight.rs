//! Relight: a virtual light shading the scene's relief, read from a depth map.
//!
//! The depth map (0 nearest … 1 farthest, relative) is taken as a relief, `z = RELIEF · d` in
//! units of the photo's long edge: monocular depth has no metric scale, and a light that models
//! a form needs only its shape. The relief is smoothed twice, by a blur that does not cross depth
//! jumps (so a subject's edge stays its own): widely for the form, a little for detail, and the
//! two slopes mixed. Slopes are soft-clipped, so a silhouette turns away from the camera without
//! becoming a hard rim.
//!
//! The light is a soft point light floating `height` in front of the surface where it is placed:
//! low, it rakes across the forms (a side or rim light); high, it is a broad frontal fill. Each
//! point gets wrap-around diffuse light (soft terminator, no cast shadows: shadows from a
//! monocular depth map are what make relighting look computer-made), falling off smoothly with
//! distance over about `size`, and none on the farthest depths (the sky).
//!
//! All of it is computed on the depth map's coarse grid, so only low frequencies of light are
//! added; the result is brought to the photo's pixels by Depth Range's colour-guided edge snap
//! ([`crate::masks::depth_plane`]).

use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, PoisonError};

use lightcraft_develop::SegMask;
use lightcraft_geom::Point;
use lightcraft_raster::{Plane, Rgb32f};

use crate::geometry::Frame;
use crate::masks::{SegGrid, depth_plane};

/// How deep the scene's relief is, from nearest to farthest, in units of the photo's long edge.
const RELIEF: f32 = 0.35;
/// The two smoothings of the relief (Gaussian sigma in grid cells): the form's and the detail's,
/// and the form's share of the slope.
const FORM_SIGMA: f32 = 8.0;
const DETAIL_SIGMA: f32 = 2.5;
const FORM_SHARE: f32 = 0.7;
/// How different two depths may be and still be smoothed together (Gaussian sigma of the depth
/// difference): a jump of a few times this is a separate surface.
const SAME_SURFACE: f32 = 0.05;
/// The steepest slope of the depth map (per long edge) a surface keeps; steeper ones are
/// soft-clipped towards it (`RELIEF ·` it is the steepest tilt's tangent, about 46°).
const SLOPE_CLIP: f32 = 3.0;
/// Wrap lighting: how far past the terminator the light still reaches (0 hard … 1 half-lit back).
const WRAP: f32 = 0.5;
/// How far around where a light is placed (long edges, at most its reach) the nearest surface is
/// looked for: the light floats in front of it.
const NEAREST_REACH: f32 = 0.08;
/// The depths over which the light fades out towards the farthest (the sky gets none).
const SKY: (f32, f32) = (0.85, 1.0);

/// The relief of a depth map on its grid: the smoothed depth and its slopes (per long edge).
struct Relief {
    d: Vec<f32>,
    gx: Vec<f32>,
    gy: Vec<f32>,
}

fn key(depths: &[f32], side: usize, aspect: (f32, f32)) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    side.hash(&mut h);
    aspect.0.to_bits().hash(&mut h);
    aspect.1.to_bits().hash(&mut h);
    for v in depths {
        v.to_bits().hash(&mut h);
    }
    h.finish()
}

/// One pass of the depth-aware blur along x (`along_x`) or y.
fn blur_pass(src: &[f32], side: usize, sigma: f32, along_x: bool) -> Vec<f32> {
    let k = (3.0 * sigma).ceil() as isize;
    let weights: Vec<f32> = (-k..=k).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let range = 2.0 * SAME_SURFACE * SAME_SURFACE;
    let mut out = vec![0f32; src.len()];
    for y in 0..side {
        for x in 0..side {
            let c = src[y * side + x];
            let (mut sum, mut wsum) = (0f32, 0f32);
            for (j, w) in weights.iter().enumerate() {
                let o = j as isize - k;
                let (sx, sy) = if along_x { (x as isize + o, y as isize) } else { (x as isize, y as isize + o) };
                if sx < 0 || sy < 0 || sx >= side as isize || sy >= side as isize {
                    continue;
                }
                let v = src[sy as usize * side + sx as usize];
                let wt = w * (-(v - c) * (v - c) / range).exp();
                sum += wt * v;
                wsum += wt;
            }
            out[y * side + x] = if wsum > 0.0 { sum / wsum } else { c };
        }
    }
    out
}

fn smoothed(depths: &[f32], side: usize, sigma: f32) -> Vec<f32> {
    blur_pass(&blur_pass(depths, side, sigma, true), side, sigma, false)
}

/// Slopes of `d` per long edge, cells `cw × ch` long-edge units in size.
fn slopes(d: &[f32], side: usize, cw: f32, ch: f32) -> (Vec<f32>, Vec<f32>) {
    let at = |x: usize, y: usize| d[y.min(side - 1) * side + x.min(side - 1)];
    let mut gx = vec![0f32; d.len()];
    let mut gy = vec![0f32; d.len()];
    for y in 0..side {
        for x in 0..side {
            let (x0, x1) = (x.saturating_sub(1), (x + 1).min(side - 1));
            let (y0, y1) = (y.saturating_sub(1), (y + 1).min(side - 1));
            gx[y * side + x] = (at(x1, y) - at(x0, y)) / (cw * (x1 - x0).max(1) as f32);
            gy[y * side + x] = (at(x, y1) - at(x, y0)) / (ch * (y1 - y0).max(1) as f32);
        }
    }
    (gx, gy)
}

fn relief(depths: &[f32], side: usize, cw: f32, ch: f32) -> Relief {
    let form = smoothed(depths, side, FORM_SIGMA);
    let detail = smoothed(depths, side, DETAIL_SIGMA);
    let (fx, fy) = slopes(&form, side, cw, ch);
    let (dx, dy) = slopes(&detail, side, cw, ch);
    let mut gx = vec![0f32; depths.len()];
    let mut gy = vec![0f32; depths.len()];
    for i in 0..depths.len() {
        let (x, y) = (FORM_SHARE * fx[i] + (1.0 - FORM_SHARE) * dx[i], FORM_SHARE * fy[i] + (1.0 - FORM_SHARE) * dy[i]);
        let m = (x * x + y * y).sqrt();
        let k = if m > 1e-6 { SLOPE_CLIP * (m / SLOPE_CLIP).tanh() / m } else { 1.0 };
        gx[i] = x * k;
        gy[i] = y * k;
    }
    Relief { d: detail, gx, gy }
}

/// The relief of `depths`, computed once per depth map (moving or changing a light reuses it).
fn cached_relief(depths: &[f32], side: usize, cw: f32, ch: f32) -> Arc<Relief> {
    static LAST: Mutex<Option<(u64, Arc<Relief>)>> = Mutex::new(None);
    let k = key(depths, side, (cw, ch));
    let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((lk, r)) = last.as_ref()
        && *lk == k
    {
        return r.clone();
    }
    let r = Arc::new(relief(depths, side, cw, ch));
    *last = Some((k, r.clone()));
    r
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How much light each cell of the depth map's grid gets (0..1) from a light at `at`
/// (normalized on the photo as shot), `height` in front of the surface there and reaching about
/// `size` (long-edge units); `aspect` is the photo's width and height over its long edge.
pub(crate) fn light_cells(grid: &SegGrid, aspect: (f64, f64), at: Point, height: f64, size: f64) -> Vec<f32> {
    let (side, depths) = grid.depths();
    let r = grid.rect();
    if side == 0 || depths.len() < side * side {
        return vec![0.0; depths.len()];
    }
    let (ax, ay) = (aspect.0 as f32, aspect.1 as f32);
    let (cw, ch) = ((r[2] - r[0]) as f32 * ax / side as f32, (r[3] - r[1]) as f32 * ay / side as f32);
    let rel = cached_relief(&depths, side, cw, ch);
    let size = (size as f32).max(0.02);
    let height = (height as f32).max(0.005);
    // the light: `height` in front of the nearest surface within its reach of where it is placed,
    // so a light placed beside a subject lights it from that side rather than from behind it
    let (lx, ly) = (at.x as f32 * ax, at.y as f32 * ay);
    let reach = size.min(NEAREST_REACH);
    let mut nearest = f32::INFINITY;
    for y in 0..side {
        let py = (r[1] as f32 + (y as f32 + 0.5) / side as f32 * (r[3] - r[1]) as f32) * ay;
        if (py - ly).abs() > reach {
            continue;
        }
        for x in 0..side {
            let px = (r[0] as f32 + (x as f32 + 0.5) / side as f32 * (r[2] - r[0]) as f32) * ax;
            if (px - lx).powi(2) + (py - ly).powi(2) <= reach * reach {
                nearest = nearest.min(rel.d[y * side + x]);
            }
        }
    }
    if !nearest.is_finite() {
        nearest = 0.0;
    }
    let lz = RELIEF * nearest - height;
    // shade where the light is placed: 1 (its falloff at its own height divided out)
    let norm = (1.0 + (height / size).powi(2)).powi(2);
    let mut out = vec![0f32; side * side];
    for y in 0..side {
        let py = (r[1] as f32 + (y as f32 + 0.5) / side as f32 * (r[3] - r[1]) as f32) * ay;
        for x in 0..side {
            let i = y * side + x;
            let px = (r[0] as f32 + (x as f32 + 0.5) / side as f32 * (r[2] - r[0]) as f32) * ax;
            let pz = RELIEF * rel.d[i];
            // the surface's normal, towards the camera (−z)
            let (nx, ny, nz) = (RELIEF * rel.gx[i], RELIEF * rel.gy[i], -1.0f32);
            let nl = (nx * nx + ny * ny + nz * nz).sqrt();
            let (vx, vy, vz) = (lx - px, ly - py, lz - pz);
            let dist = (vx * vx + vy * vy + vz * vz).sqrt().max(1e-6);
            let cos = (nx * vx + ny * vy + nz * vz) / (nl * dist);
            let diffuse = ((cos + WRAP) / (1.0 + WRAP)).clamp(0.0, 1.0);
            let falloff = 1.0 / (1.0 + (dist / size).powi(2)).powi(2);
            let sky = 1.0 - smoothstep(SKY.0, SKY.1, depths[i]);
            out[i] = (diffuse * falloff * norm * sky).clamp(0.0, 1.0);
        }
    }
    out
}

/// Where a light is and how it lights: its point, height and reach ([`light_cells`]).
pub(crate) struct Light {
    pub(crate) at: Point,
    pub(crate) height: f64,
    pub(crate) size: f64,
}

/// A Light mask component's alpha on a `w × h` output of `frame` (`img` its linear pixels, for
/// the edge snap).
pub(crate) fn light_plane(depth: &SegMask, frame: &Frame, w: usize, h: usize, img: &Rgb32f, light: &Light) -> Plane {
    let Light { at, height, size } = *light;
    let Some(grid) = SegGrid::new(depth) else { return Plane::new(w, h) };
    let long = frame.ow.max(frame.oh).max(1e-9);
    let cells = light_cells(&grid, (frame.ow / long, frame.oh / long), at, height, size);
    let lit = grid.with_depths(&cells);
    depth_plane(&lit, frame, w, h, img, |v| v)
}
