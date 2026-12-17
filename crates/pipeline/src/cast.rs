//! Color Cast ([`ColorCast`]): calm or strengthen warm and cool colours without moving white balance, shift the
//! cast of the shadows, midtones and highlights on their own, and keep skin out of both, pulling it back from
//! yellow.
//!
//! The stage works on the finished colour, after the LUT profile, so it acts on what the photo looks like (a
//! film look's own yellow included). It runs in OkLab: warm and cool are chroma scales over two hue ranges,
//! the tonal shifts move `a` (green–magenta) and `b` (blue–yellow) with weights over OkLab lightness, and skin
//! protection works on a skin weight of the colour before the profile (where skin looks most like skin).
//!
//! The CPU loop ([`crate::finish`]) and the GPU kernel (`lightcraft-gpu`, `finish.wgsl`) both read [`CastOps`],
//! and `cast_apply` there follows [`CastOps::apply`] line by line.

use lightcraft_color::perceptual::{oklab_from_2020, oklab_to_2020};
use lightcraft_develop::{CastShift, ColorCast, DevelopSettings};
use lightcraft_geom::Point;
use lightcraft_raster::Rgba8;

use crate::geometry::Frame;

/// OkLab shift (`a` for tint, `b` for temperature) of a tonal range at ±100.
pub const SHIFT_AT_100: f32 = 0.06;
/// Chroma scale of warm or cool colours at −100 (`1 − CALM`) and at +100 (`1 + BOOST`).
pub const CALM: f32 = 0.7;
pub const BOOST: f32 = 0.5;
/// Hue ranges (OkLCh degrees): the centre and the half width of a raised cosine. Warm spans red, orange and yellow
/// (and the yellow of a tungsten cast); cool spans green, cyan and blue.
pub const WARM_HUE: (f32, f32) = (70.0, 65.0);
pub const COOL_HUE: (f32, f32) = (230.0, 75.0);
/// Skin hues (OkLCh degrees): full weight from `SKIN_HUE.1` to `SKIN_HUE.2`, fading out over `SKIN_HUE.0` below
/// and `SKIN_HUE.3` above. Skin of every complexion sits near 45–55° in daylight; a yellow cast or film look moves
/// it towards 70–80°.
pub const SKIN_HUE: [f32; 4] = [20.0, 35.0, 80.0, 105.0];
/// The yellowest hue skin keeps untouched: protection pulls hues past it back.
pub const SKIN_NATURAL: f32 = 60.0;
/// Of the yellow that remains past [`SKIN_NATURAL`] (after undoing the profile's part), the share protection takes
/// back at 100.
pub const SKIN_PULL: f32 = 0.4;

/// Faces skin protection keeps to; a group photo past this many protects the first ones (`develop.castFaces` stores
/// the largest faces, no more than this).
pub const MAX_PEOPLE: usize = 32;
/// How far past a face's own ellipse protection fades out, in ellipse sizes.
pub const PEOPLE_FADE: f32 = 1.8;

/// Where skin protection reaches: an ellipse over each face, set a little low so it takes in the neck, as
/// `(centre x, centre y, radius x, radius y)` in fractions of the upright, uncropped photo, or of a frame's
/// transformed image after [`People::on_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct People {
    pub n: usize,
    pub ellipses: [[f32; 4]; MAX_PEOPLE],
}

impl People {
    /// From face rects `[x0, y0, x1, y1]` (fractions of the upright, uncropped photo as the camera saw it), on a
    /// photo the user turned or flipped by `orientation`. Past [`MAX_PEOPLE`] the largest faces are kept.
    pub fn new(faces: &[[f32; 4]], orientation: lightcraft_geom::Orientation) -> People {
        let mut ok: Vec<&[f32; 4]> = faces.iter().filter(|f| f.iter().all(|v| v.is_finite()) && f[2] > f[0] && f[3] > f[1]).collect();
        ok.sort_by(|a, b| ((b[2] - b[0]) * (b[3] - b[1])).total_cmp(&((a[2] - a[0]) * (a[3] - a[1]))));
        let mut ellipses = [[0.0; 4]; MAX_PEOPLE];
        let mut n = 0;
        for f in ok.into_iter().take(MAX_PEOPLE) {
            let (w, h) = (f[2] - f[0], f[3] - f[1]);
            // set a little low, towards the neck, in the camera's frame; then turned with the photo
            let (cx, cy, rx, ry) = ((f[0] + f[2]) * 0.5, f[1] + 0.6 * h, 0.75 * w, 0.85 * h);
            let r = lightcraft_geom::Rect { x0: f64::from(cx - rx), y0: f64::from(cy - ry), x1: f64::from(cx + rx), y1: f64::from(cy + ry) };
            let o = orientation.map_norm_rect(r);
            ellipses[n] = [((o.x0 + o.x1) * 0.5) as f32, ((o.y0 + o.y1) * 0.5) as f32, ((o.x1 - o.x0) * 0.5) as f32, ((o.y1 - o.y0) * 0.5) as f32];
            n += 1;
        }
        People { n, ellipses }
    }

    /// These faces where `frame` shows them (normalized coordinates of its transformed image, as
    /// [`Frame::out_to_norm`] gives): moved by the lens corrections, Upright and Transform (Rotate Left/Right is in
    /// [`People::new`]). Each ellipse becomes the upright one around where its four ends went.
    pub fn on_frame(mut self, frame: &Frame) -> People {
        let f = frame.for_mask(true);
        for e in &mut self.ellipses[..self.n] {
            let [x, y, rx, ry] = e.map(f64::from);
            let ends = [(x - rx, y), (x + rx, y), (x, y - ry), (x, y + ry)].map(|(x, y)| f.mask_to_norm(Point::new(x, y)));
            let span = |v: [f64; 4]| (v.into_iter().fold(f64::INFINITY, f64::min), v.into_iter().fold(f64::NEG_INFINITY, f64::max));
            let ((x0, x1), (y0, y1)) = (span(ends.map(|p| p.x)), span(ends.map(|p| p.y)));
            let on = [(x0 + x1) * 0.5, (y0 + y1) * 0.5, ((x1 - x0) * 0.5).max(1e-4), ((y1 - y0) * 0.5).max(1e-4)].map(|v| v as f32);
            if on.iter().all(|v| v.is_finite()) {
                *e = on;
            }
        }
        self
    }

    /// How much of skin protection reaches the point `(x, y)` (in the ellipses' coordinates), 0..1.
    #[inline]
    pub fn weight(&self, x: f32, y: f32) -> f32 {
        self.ellipses[..self.n].iter().fold(0.0f32, |w, e| {
            let d = ((x - e[0]) / e[2]).hypot((y - e[1]) / e[3]);
            w.max(1.0 - smooth(1.0, PEOPLE_FADE, d))
        })
    }
}

/// The parameters of the stage, resolved once per render; `None` from [`CastOps::new`] when it changes nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CastOps {
    /// Chroma scale − 1 at the centre of the warm and of the cool hue range.
    pub warm: f32,
    pub cool: f32,
    /// OkLab `(a, b)` shift of the shadows, midtones and highlights.
    pub shift: [[f32; 2]; 3],
    /// Balance of the ranges, −1..1 ([`zones_at`]).
    pub balance: f32,
    /// Skin protection, 0..1.
    pub skin: f32,
    /// The faces it keeps to; `None`: every skin-coloured area.
    pub people: Option<People>,
}

fn scale(v: f64) -> f32 {
    let v = if v.is_finite() { (v / 100.0).clamp(-1.0, 1.0) as f32 } else { 0.0 };
    if v < 0.0 { v * CALM } else { v * BOOST }
}

fn shift(s: &CastShift) -> [f32; 2] {
    let k = |v: f64| if v.is_finite() { (v / 100.0).clamp(-1.0, 1.0) as f32 * SHIFT_AT_100 } else { 0.0 };
    [k(s.tint), k(s.temp)]
}

/// Balance as the stage takes it, −1..1.
pub(crate) fn balance(c: &ColorCast) -> f32 {
    if c.balance.is_finite() { (c.balance / 100.0).clamp(-1.0, 1.0) as f32 } else { 0.0 }
}

#[inline]
fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Signed difference of two angles in degrees, in −180..180.
#[inline]
fn wrap_deg(a: f32) -> f32 {
    (a + 180.0).rem_euclid(360.0) - 180.0
}

/// Weight of hue `h` (degrees) in a raised-cosine range `(centre, half width)`.
#[inline]
fn hue_weight(h: f32, (centre, half): (f32, f32)) -> f32 {
    let d = wrap_deg(h - centre).abs();
    if d >= half { 0.0 } else { 0.5 + 0.5 * (std::f32::consts::PI * d / half).cos() }
}

/// Shadows, midtones and highlights weights of OkLab lightness `l` (they sum to 1).
#[inline]
pub fn zones(l: f32) -> [f32; 3] {
    zones_at(l, 0.0)
}

/// How far Balance at ±100 moves the ranges' borders, in OkLab lightness.
pub const BALANCE_SHIFT: f32 = 0.15;

/// [`zones`] with the borders moved by `balance` (−1..1): above 0 more counts as highlights, below 0 as shadows.
#[inline]
pub fn zones_at(l: f32, balance: f32) -> [f32; 3] {
    let o = balance * BALANCE_SHIFT;
    let s = 1.0 - smooth(0.2 - o, 0.55 - o, l);
    let h = smooth(0.5 - o, 0.85 - o, l);
    [s, (1.0 - s - h).max(0.0), h]
}

/// How much an OkLab colour looks like skin, 0..1 (hue, chroma and lightness windows).
#[inline]
pub fn skin_weight(lab: [f32; 3]) -> f32 {
    let c = lab[1].hypot(lab[2]);
    let h = lab[2].atan2(lab[1]).to_degrees().rem_euclid(360.0);
    let [h0, h1, h2, h3] = SKIN_HUE;
    let wh = smooth(h0, h1, h) * (1.0 - smooth(h2, h3, h));
    let wc = smooth(0.02, 0.04, c) * (1.0 - smooth(0.16, 0.21, c));
    let wl = smooth(0.25, 0.4, lab[0]) * (1.0 - smooth(0.93, 0.99, lab[0]));
    wh * wc * wl
}

impl CastOps {
    pub fn new(s: &DevelopSettings) -> Option<CastOps> {
        let c: &ColorCast = &s.cast;
        if c.is_default() || !s.section_enabled("cast") || crate::colorops::is_bw_settings(s) {
            return None;
        }
        let ops = CastOps {
            warm: scale(c.warm),
            cool: scale(c.cool),
            shift: [shift(&c.shadows), shift(&c.midtones), shift(&c.highlights)],
            balance: balance(c),
            skin: if c.skin.is_finite() { (c.skin / 100.0).clamp(0.0, 1.0) as f32 } else { 0.0 },
            people: s.cast_people.as_deref().map(|f| People::new(f, s.orientation)),
        };
        // faces were looked for and there are none: nothing to protect
        let ops = if ops.people.is_some_and(|p| p.n == 0) { CastOps { skin: 0.0, people: None, ..ops } } else { ops };
        let idle = ops.warm == 0.0 && ops.cool == 0.0 && ops.shift.iter().all(|s| s[0] == 0.0 && s[1] == 0.0) && ops.skin == 0.0;
        (!idle).then_some(ops)
    }

    /// The stage with its faces where `frame` shows them ([`People::on_frame`]).
    pub fn on_frame(self, frame: &Frame) -> CastOps {
        CastOps { people: self.people.map(|p| p.on_frame(frame)), ..self }
    }

    /// How much of skin protection reaches the point `(x, y)` (in the faces' coordinates).
    #[inline]
    pub fn reach(&self, x: f32, y: f32) -> f32 {
        match &self.people {
            Some(p) if self.skin > 0.0 => p.weight(x, y),
            _ => 1.0,
        }
    }

    /// The stage where `reach` ([`Self::reach`]) of skin protection reaches (the faces are in `reach` already).
    #[inline]
    pub fn at(&self, reach: f32) -> CastOps {
        CastOps { skin: self.skin * reach.clamp(0.0, 1.0), people: None, ..*self }
    }

    /// The stage on OkLab `lab`, with `pre` the OkLab colour before the profile (`lab` itself without one).
    #[inline]
    pub fn apply(&self, lab: [f32; 3], pre: [f32; 3]) -> [f32; 3] {
        let [l, a, b] = lab;
        let h = b.atan2(a).to_degrees().rem_euclid(360.0);
        // warm and cool colours: their chroma
        let f = 1.0 + self.warm * hue_weight(h, WARM_HUE) + self.cool * hue_weight(h, COOL_HUE);
        let (mut a2, mut b2) = (a * f, b * f);
        // the tonal ranges' cast, fading out towards black so black stays black
        let z = zones_at(l, self.balance);
        let k0 = smooth(0.0, 0.12, l);
        for (w, s) in z.iter().zip(&self.shift) {
            a2 += s[0] * w * k0;
            b2 += s[1] * w * k0;
        }
        if self.skin > 0.0 {
            let sk = self.skin * skin_weight(pre);
            if sk > 0.0 {
                // skin keeps out of this stage's own shifts
                a2 += (a - a2) * sk;
                b2 += (b - b2) * sk;
                // and comes back from yellow: what the profile added past natural skin, then part of the rest
                let hp = pre[2].atan2(pre[1]).to_degrees().rem_euclid(360.0);
                let hn = b2.atan2(a2).to_degrees().rem_euclid(360.0);
                if hn > SKIN_NATURAL && hn < 180.0 {
                    let floor = SKIN_NATURAL.max(hp.min(hn));
                    let h1 = hn - sk * (hn - floor);
                    let h2 = h1 - sk * SKIN_PULL * (h1 - SKIN_NATURAL).max(0.0);
                    let (sn, cs) = (h2 - hn).to_radians().sin_cos();
                    (a2, b2) = (a2 * cs - b2 * sn, a2 * sn + b2 * cs);
                }
            }
        }
        [l, a2, b2]
    }

    /// The stage on a linear colour in output primaries (`to_2020`: output → Rec.2020, `from_2020` back), with `pre`
    /// the colour before the profile in the same space.
    #[inline]
    pub fn apply_linear(&self, c: [f32; 3], pre: [f32; 3], to_2020: &[[f32; 3]; 3], from_2020: &[[f32; 3]; 3]) -> [f32; 3] {
        let lab = oklab_from_2020(mul3(to_2020, c));
        let lab_pre = if pre == c { lab } else { oklab_from_2020(mul3(to_2020, pre)) };
        mul3(from_2020, oklab_to_2020(self.apply(lab, lab_pre)))
    }
}

#[inline]
fn mul3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// The inverse of a 3×3 matrix (`None` when it is singular).
pub fn invert3(m: &[[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let m = m.map(|r| r.map(f64::from));
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let c = |r0: usize, c0: usize, r1: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    let inv = [
        [c(1, 1, 2, 2), -c(0, 1, 2, 2), c(0, 1, 1, 2)],
        [-c(1, 0, 2, 2), c(0, 0, 2, 2), -c(0, 0, 1, 2)],
        [c(1, 0, 2, 1), -c(0, 0, 2, 1), c(0, 0, 1, 1)],
    ];
    Some(inv.map(|r| r.map(|v| (v / det) as f32)))
}

/// What [`measure_cast`] finds in one tonal range.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RangeCast {
    /// The OkLab `(a, b)` of the range's near-neutral colours.
    pub ab: [f32; 2],
    /// How much of the range they cover, 0..1 (little coverage says little about the cast).
    pub cover: f32,
    /// How much of the photo they cover, 0..1.
    pub share: f32,
}

/// The cast Auto removes: the near-neutral colours of each tonal range of a render in sRGB, the ranges split at
/// `balance` (−1..1) as the stage splits them ([`zones_at`]). Bright, saturated colours say nothing about the light,
/// so the measure weights colours by how close to grey they are.
pub fn measure_cast(img: &Rgba8, balance: f32) -> [RangeCast; 3] {
    use lightcraft_color::transfer::srgb_to_linear;
    let m = lightcraft_color::SRGB.to_space(&lightcraft_color::REC2020);
    let lut: Vec<f32> = (0..256).map(|v| srgb_to_linear(v as f32 / 255.0)).collect();
    let mut acc = [[0.0f64; 3]; 3];
    let mut all = [0.0f64; 3];
    for p in &img.data {
        let lin = m.apply_f32([lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize]]);
        let lab = oklab_from_2020(lin);
        if !(0.08..=0.97).contains(&lab[0]) {
            continue;
        }
        let c = lab[1].hypot(lab[2]);
        let grey = (1.0 - c / 0.09).max(0.0).powi(2);
        let z = zones_at(lab[0], balance);
        for k in 0..3 {
            let w = (z[k] * grey) as f64;
            acc[k][0] += w * lab[1] as f64;
            acc[k][1] += w * lab[2] as f64;
            acc[k][2] += w;
            all[k] += z[k] as f64;
        }
    }
    std::array::from_fn(|k| {
        let w = acc[k][2];
        if w < 1e-6 {
            return RangeCast::default();
        }
        RangeCast {
            ab: [(acc[k][0] / w) as f32, (acc[k][1] / w) as f32],
            cover: (w / all[k].max(1e-6)) as f32,
            share: (w / img.data.len() as f64) as f32,
        }
    })
}

/// The OkLab hue (degrees) of warm light on grey. Daylight, shade and lamps all lie close to the line through this
/// hue and its opposite.
pub const LIGHT_HUE: f32 = 65.0;
/// Of a measured cast off that line (the green of grass, the pink of skin, rarely a fluorescent tube), and of one
/// on its blue side (as often sky as shade), the share Auto takes for the light's.
pub const OFF_LIGHT: f32 = 0.2;
pub const BLUE_LIGHT: f32 = 0.5;

/// The Temp/Tint values (−100..100) of each tonal range that take back `strength` (0..1) of the cast
/// [`measure_cast`] found. Only the part that looks like light counts: near-grey grass, skin or sky is a colour of
/// the scene. A range whose cast runs against the photo's as a whole (blue shade beside sun) is left alone; ranges
/// the photo barely has near-neutral colours in keep a weaker shift, and a range with none gets 0.
pub fn auto_shifts(measured: &[RangeCast; 3], strength: f32) -> [CastShift; 3] {
    let (sn, cs) = LIGHT_HUE.to_radians().sin_cos();
    // along the light's line (+ warm, − blue) and across it
    let parts = measured.map(|RangeCast { ab: [a, b], cover, .. }| (a * cs + b * sn, b * cs - a * sn, cover));
    // the photo's own direction: each range counts by how much of the photo it is, so a small patch of blue
    // shadow does not outvote a warm room
    let whole: f32 = parts.iter().zip(measured).map(|((along, ..), m)| along * m.share).sum();
    let total: f32 = parts.iter().zip(measured).map(|((along, ..), m)| along.abs() * m.share).sum();
    // how clearly the photo as a whole leans one way (0: undecided, 1: every range agrees)
    let lean = if total > 1e-6 { smooth(0.0, 0.5, whole.abs() / total) } else { 0.0 };
    parts.map(|(along, across, cover)| {
        let along = if along * whole < 0.0 { along * (1.0 - lean) } else { along };
        let along = if along < 0.0 { along * BLUE_LIGHT } else { along };
        let across = across * OFF_LIGHT;
        let (a, b) = (along * cs - across * sn, along * sn + across * cs);
        // trust a range fully once a fifth of it is near grey
        let trust = smooth(0.0, 0.2, cover) * strength;
        let v = |x: f32| ((-x * trust / SHIFT_AT_100 * 100.0).clamp(-100.0, 100.0) as f64).round();
        CastShift { temp: v(b), tint: v(a) }
    })
}

/// Long edge of the render [`auto_cast`] measures.
const AUTO_EDGE: usize = 384;

/// Color Cast Auto: `s` with the Temp and Tint of each tonal range set to take back `strength` (0..1) of the cast
/// of `src` as it renders without them (warm/cool and skin protection stay). `None` for a black and white photo.
pub fn auto_cast(src: &lightcraft_raster::Rgb32f, info: &crate::SourceInfo, s: &DevelopSettings, strength: f32) -> Option<DevelopSettings> {
    if crate::colorops::is_bw_settings(s) {
        return None;
    }
    let mut d = s.clone();
    d.set_section_enabled("cast", true);
    [d.cast.shadows, d.cast.midtones, d.cast.highlights] = Default::default();
    let img = crate::render(src, info, &d, &crate::RenderRequest::fit(AUTO_EDGE, AUTO_EDGE)).image;
    [d.cast.shadows, d.cast.midtones, d.cast.highlights] = auto_shifts(&measure_cast(&img, balance(&d.cast)), strength);
    Some(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lightcraft_color::perceptual::{lab_to_lch, lch_to_lab};

    fn ops(f: impl FnOnce(&mut ColorCast)) -> CastOps {
        let mut s = DevelopSettings::default();
        f(&mut s.cast);
        CastOps::new(&s).expect("active")
    }

    fn lch(l: f32, c: f32, h: f32) -> [f32; 3] {
        lch_to_lab([l, c, h.to_radians()])
    }

    fn chroma(lab: [f32; 3]) -> f32 {
        lab[1].hypot(lab[2])
    }

    fn hue(lab: [f32; 3]) -> f32 {
        lab_to_lch(lab)[2].to_degrees().rem_euclid(360.0)
    }

    #[test]
    fn neutral_settings_and_bw_have_no_stage() {
        assert!(CastOps::new(&DevelopSettings::default()).is_none());
        let mut s = DevelopSettings::default();
        s.cast.warm = -40.0;
        s.treatment = lightcraft_develop::Treatment::Bw;
        assert!(CastOps::new(&s).is_none(), "black and white has no colour to calm");
        s.treatment = lightcraft_develop::Treatment::Color;
        s.set_section_enabled("cast", false);
        assert!(CastOps::new(&s).is_none(), "the section's eye switches it off");
    }

    #[test]
    fn calming_warm_colours_quiets_yellow_and_leaves_blue() {
        let o = ops(|c| c.warm = -60.0);
        let yellow = lch(0.8, 0.12, 85.0);
        let blue = lch(0.5, 0.12, 250.0);
        assert!(chroma(o.apply(yellow, yellow)) < chroma(yellow) * 0.75, "yellow calms");
        assert!((chroma(o.apply(blue, blue)) - chroma(blue)).abs() < 1e-4, "blue keeps its chroma");
        // hue and lightness stay: only the strength of the colour changes
        let out = o.apply(yellow, yellow);
        assert!((hue(out) - 85.0).abs() < 0.5 && (out[0] - yellow[0]).abs() < 1e-6);
    }

    #[test]
    fn shadow_shift_moves_shadows_more_than_highlights_and_keeps_black() {
        let o = ops(|c| c.shadows.temp = -50.0);
        let dark = lch(0.3, 0.0, 0.0);
        let light = lch(0.9, 0.0, 0.0);
        let black = [0.0, 0.0, 0.0];
        let db = |x: [f32; 3]| o.apply(x, x)[2] - x[2];
        assert!(db(dark) < -0.02, "shadows cool down: {}", db(dark));
        assert!(db(light).abs() < db(dark).abs() * 0.1, "highlights barely move");
        assert_eq!(o.apply(black, black), black, "black stays black");
    }

    #[test]
    fn skin_protection_keeps_skin_out_of_the_shifts() {
        let skin = lch(0.75, 0.08, 50.0);
        let warm = ops(|c| c.highlights.temp = 60.0);
        let kept = ops(|c| {
            c.highlights.temp = 60.0;
            c.skin = 100.0;
        });
        let moved = |o: CastOps| (o.apply(skin, skin)[2] - skin[2]).abs();
        assert!(moved(kept) < moved(warm) * 0.2, "skin stays: {} vs {}", moved(kept), moved(warm));
        // a grey wall at the same lightness takes the full shift
        let grey = lch(0.75, 0.0, 0.0);
        assert!((kept.apply(grey, grey)[2] - grey[2]) > 0.02);
    }

    #[test]
    fn skin_protection_undoes_a_profiles_yellowing_of_skin() {
        let o = ops(|c| c.skin = 100.0);
        let before = lch(0.75, 0.08, 52.0);
        let after_profile = lch(0.75, 0.085, 74.0);
        let out = o.apply(after_profile, before);
        assert!(hue(out) < 66.0, "skin comes back from yellow: {}", hue(out));
        assert!(hue(out) >= 52.0 - 0.5, "but not past where it was");
        // skin that is natural already stays as it is
        let natural = lch(0.75, 0.08, 50.0);
        let same = o.apply(natural, natural);
        assert!((hue(same) - 50.0).abs() < 0.5);
        // and colours that are not skin are left alone
        let leaf = lch(0.6, 0.15, 135.0);
        assert!((hue(o.apply(leaf, leaf)) - 135.0).abs() < 0.1);
    }

    #[test]
    fn auto_takes_back_a_measured_cast() {
        // a uniformly yellow-tinted grey ramp: every range has the same cast
        let mut img = Rgba8::new(64, 4);
        for (i, p) in img.data.iter_mut().enumerate() {
            let v = 30 + (i % 64) as u8 * 3;
            *p = [v.saturating_add(12), v.saturating_add(6), v.saturating_sub(14), 255];
        }
        let m = measure_cast(&img, 0.0);
        let shifts = auto_shifts(&m, 1.0);
        for s in &shifts {
            assert!(s.temp < -10.0, "a yellow cast asks for a bluer temperature: {s:?}");
        }
        let mut st = DevelopSettings::default();
        [st.cast.shadows, st.cast.midtones, st.cast.highlights] = shifts;
        let o = CastOps::new(&st).expect("active");
        for p in img.data.iter().step_by(7) {
            let lin = lightcraft_color::SRGB
                .to_space(&lightcraft_color::REC2020)
                .apply_f32([p[0], p[1], p[2]].map(|v| lightcraft_color::transfer::srgb_to_linear(v as f32 / 255.0)));
            let lab = oklab_from_2020(lin);
            if lab[0] < 0.15 {
                continue;
            }
            assert!(chroma(o.apply(lab, lab)) < chroma(lab) * 0.5, "the cast mostly goes: {lab:?}");
        }
    }

    /// Balance above 0 hands more of the photo to the highlights: a light grey takes more of a highlights shift.
    #[test]
    fn balance_moves_the_border_of_the_ranges() {
        let grey = lch(0.7, 0.0, 0.0);
        let shift = |balance: f64| {
            let o = ops(|c| {
                c.highlights.temp = 60.0;
                c.balance = balance;
            });
            o.apply(grey, grey)[2] - grey[2]
        };
        assert!(shift(80.0) > shift(0.0) * 1.3, "{} vs {}", shift(80.0), shift(0.0));
        assert!(shift(-80.0) < shift(0.0) * 0.7, "{} vs {}", shift(-80.0), shift(0.0));
    }

    /// With faces known, skin protection keeps to them: a skin-coloured wall away from the face takes the shift,
    /// the face does not; with faces looked for and none found nothing is protected.
    #[test]
    fn skin_protection_keeps_to_the_faces() {
        let mut st = DevelopSettings::default();
        st.cast.highlights.temp = 60.0;
        st.cast.skin = 100.0;
        st.cast_people = Some(vec![[0.4, 0.2, 0.5, 0.35]]);
        let o = CastOps::new(&st).expect("active");
        let skin = lch(0.75, 0.08, 50.0);
        let moved = |reach: f32| (o.at(reach).apply(skin, skin)[2] - skin[2]).abs();
        let (face, wall) = (o.reach(0.45, 0.3), o.reach(0.9, 0.8));
        assert!(face > 0.9 && wall < 0.1, "the face is reached, the far wall not: {face} {wall}");
        assert!(moved(face) < moved(wall) * 0.2, "the face stays, the wall shifts: {} vs {}", moved(face), moved(wall));
        st.cast_people = Some(Vec::new());
        let none = CastOps::new(&st).expect("active");
        assert!((none.at(none.reach(0.45, 0.3)).apply(skin, skin)[2] - skin[2]).abs() > moved(face) * 3.0, "no faces, no protection");
    }

    fn range(lab: [f32; 3], cover: f32, share: f32) -> RangeCast {
        RangeCast { ab: [lab[1], lab[2]], cover, share }
    }

    /// A warm room with a few near-grey bluish shadows is still a warm room: the lamps' cast goes.
    #[test]
    fn a_small_blue_patch_does_not_outvote_the_photo() {
        let (warm, blue) = (lch(0.6, 0.03, 65.0), lch(0.3, 0.02, 245.0));
        let s = auto_shifts(&[range(blue, 0.9, 0.02), range(warm, 0.3, 0.15), range(warm, 0.2, 0.06)], 1.0);
        assert!(s[1].temp < -30.0 && s[2].temp < -30.0, "the lamps' cast goes: {s:?}");
        assert!(s[0].temp.abs() < 1.0, "the blue patch stays: {s:?}");
    }

    /// Auto measures each range where Balance puts it, as the stage then shifts it.
    #[test]
    fn auto_measures_the_ranges_balance_sets() {
        let mut img = Rgba8::new(64, 1);
        for (i, p) in img.data.iter_mut().enumerate() {
            // neutral midtones, warm lights
            *p = if i < 32 { [125, 125, 125, 255] } else { [225, 215, 195, 255] };
        }
        let highlights = |balance: f32| measure_cast(&img, balance)[2].ab[1];
        assert!(highlights(1.0) < highlights(0.0) * 0.9, "the neutral midtones count as highlights now: {} vs {}", highlights(1.0), highlights(0.0));
    }

    /// Faces stay under their ellipses when the photo is turned, flipped or transformed: what a face's middle maps
    /// to is reached, and where the face was is not.
    #[test]
    fn protection_follows_the_face_through_rotation_and_transform() {
        use lightcraft_geom::Orientation;
        let face = [0.1f32, 0.1, 0.2, 0.25];
        let middle = Point::new(0.15, 0.175);
        let case = |name: &str, edit: &dyn Fn(&mut DevelopSettings)| {
            let mut s = DevelopSettings::default();
            s.cast.skin = 100.0;
            s.cast_people = Some(vec![face]);
            edit(&mut s);
            let frame = Frame::new(600, 400, &s, true);
            let ops = CastOps::new(&s).expect("active").on_frame(&frame);
            let (x, y) = s.orientation.map(middle.x, middle.y, 1.0, 1.0);
            let on = frame.for_mask(true).mask_to_norm(Point::new(x, y));
            assert!(ops.reach(on.x as f32, on.y as f32) > 0.9, "{name}: the face at {on:?} is protected");
            let moved = (on.x - middle.x).hypot(on.y - middle.y);
            assert!(moved > 0.2, "{name}: the edit moves the face ({moved})");
            assert!(ops.reach(middle.x as f32, middle.y as f32) < 0.1, "{name}: where it was is not");
        };
        case("rotate right", &|s| s.orientation = Orientation::Rotate90);
        case("rotate left", &|s| s.orientation = Orientation::Rotate270);
        case("half turn", &|s| s.orientation = Orientation::Rotate180);
        case("transform scale", &|s| s.geometry.scale = 50.0);
    }

    #[test]
    fn auto_leaves_the_colours_of_the_scene() {
        let shifts = |h: f32, c: f32| {
            let x = lch(0.6, c, h);
            auto_shifts(&[range(x, 0.5, 0.2); 3], 1.0)
        };
        let size = |s: &CastShift| s.temp.hypot(s.tint);
        // a lamp's cast goes; the same amount of grass green or skin pink mostly stays
        let lamp = size(&shifts(65.0, 0.03)[1]);
        assert!(lamp > 45.0, "{lamp}");
        for h in [150.0, 160.0, 345.0] {
            assert!(size(&shifts(h, 0.03)[1]) < lamp * 0.3, "hue {h}: {:?}", shifts(h, 0.03)[1]);
        }
        // blue highlights (sky) over a warm photo are not warmed, and don't hold the rest back
        let (warm, blue) = (lch(0.6, 0.03, 65.0), lch(0.6, 0.03, 245.0));
        let s = auto_shifts(&[range(warm, 0.5, 0.2), range(warm, 0.5, 0.2), range(blue, 0.3, 0.1)], 1.0);
        assert!(size(&s[0]) > 45.0 && size(&s[2]) < 1.0, "{s:?}");
    }

    /// A face found on the photo as the camera saw it stays protected after the photo is turned.
    #[test]
    fn faces_turn_with_the_photo() {
        use lightcraft_geom::Orientation as O;
        let face = [[0.1, 0.1, 0.2, 0.25]];
        let at = |o: O, x: f32, y: f32| People::new(&face, o).weight(x, y);
        assert!(at(O::Normal, 0.15, 0.2) > 0.9);
        // turned right: the top-left corner goes to the top-right
        assert!(at(O::Rotate90, 0.8, 0.15) > 0.9 && at(O::Rotate90, 0.15, 0.2) < 0.1);
        assert!(at(O::Rotate180, 0.85, 0.8) > 0.9 && at(O::Rotate180, 0.15, 0.2) < 0.1);
    }

    /// Past the limit the largest faces are the ones protected.
    #[test]
    fn many_faces_keep_the_largest() {
        let mut faces: Vec<[f32; 4]> = (0..MAX_PEOPLE).map(|i| [i as f32 * 0.1, 0.0, i as f32 * 0.1 + 0.02, 0.02]).collect();
        faces.push([0.4, 0.6, 0.6, 0.9]);
        let p = People::new(&faces, lightcraft_geom::Orientation::Normal);
        assert!(p.weight(0.5, 0.78) > 0.9, "the big face is kept");
    }

    /// A strong cast in one range is not thrown away because a weak opposite one tips the photo's balance.
    #[test]
    fn auto_does_not_flip_on_a_near_tie() {
        let lamp = lch(0.6, 0.03, 65.0);
        let sky = lch(0.6, 0.008, 245.0);
        let alone = auto_shifts(&[range(lamp, 0.1, 0.1), RangeCast::default(), RangeCast::default()], 1.0);
        let s = auto_shifts(&[range(lamp, 0.1, 0.1), RangeCast::default(), range(sky, 0.5, 0.5)], 1.0);
        assert!(s[0].temp < alone[0].temp * 0.6, "the lamp-lit shadows still cool: {s:?} vs {alone:?}");
    }

    #[test]
    fn invert3_round_trips() {
        let m = [[0.6, 0.3, 0.1], [0.07, 0.9, 0.03], [0.02, 0.1, 0.88]];
        let i = invert3(&m).expect("regular");
        let v = [0.2, 0.5, 0.7];
        let back = mul3(&i, mul3(&m, v));
        assert!(back.iter().zip(v).all(|(a, b)| (a - b).abs() < 1e-5));
        assert!(invert3(&[[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 1.0]]).is_none());
    }
}
