//! Depth maps for Depth Range masks: the photo as the AI models see it (developed, uncropped, without
//! masks, lens corrections or Upright), through Depth Anything V2 Small (`lightcraft_segment::depth`),
//! normalized to 0 (the photo's nearest) … 1 (its farthest) and stored with the mask as a grid
//! ([`SegMask::from_depth`]), so renders never need the model.
//!
//! The model (99 MB, Apache-2.0) is downloaded only when asked (`depth.model.download`), into
//! `<models>/depth-anything-v2-small` beside the SAM 3 folder (or `$LIGHTCRAFT_DEPTH_DIR`), and
//! checked against its pinned size and SHA-256 before it is used.

use std::path::PathBuf;

use lightcraft_catalog::PhotoId;
use lightcraft_develop::{MaskShape, SegMask};

use crate::{EngineError, Session};

/// The model's folder name.
pub const MODEL_ID: &str = "depth-anything-v2-small";
/// Side of a stored depth grid (over the whole photo stretched to a square).
pub const SIDE: usize = 384;
/// Long edge of the render the model looks at (it uses about 518 px of short side).
const LOOK_EDGE: usize = 1036;

/// What to tell someone who has not downloaded the model yet.
pub const NOT_INSTALLED: &str =
    "Depth Range needs the depth model (Depth Anything V2 Small, 99 MB, Apache-2.0): download it with Photo ▸ Color & Retouch ▸ Download Depth Model";

/// Where the model is kept: `$LIGHTCRAFT_DEPTH_DIR`, else beside the SAM 3 model folder.
pub fn model_dir(s: &Session) -> Option<PathBuf> {
    std::env::var_os("LIGHTCRAFT_DEPTH_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| s.segmenter.dir.as_ref().and_then(|d| d.parent()).map(|p| p.join(MODEL_ID)))
}

/// Whether this build can compute depth at all (it needs the AI runtime of the `sam` feature).
pub const AVAILABLE: bool = cfg!(feature = "sam");

/// Whether the model is downloaded.
pub fn installed(s: &Session) -> bool {
    #[cfg(feature = "sam")]
    return model_dir(s).is_some_and(|d| lightcraft_segment::depth::is_model_dir(&d));
    #[cfg(not(feature = "sam"))]
    {
        let _ = s;
        false
    }
}

#[cfg(feature = "sam")]
mod model {
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, OnceLock, PoisonError};

    use lightcraft_segment::depth::{Depth, DepthModel};

    /// The model loaded last, from where, and whether it is the CPU fallback.
    static LOADED: Mutex<Option<(PathBuf, bool, Arc<DepthModel>)>> = Mutex::new(None);

    fn load(dir: &Path, cpu: bool) -> Result<Arc<DepthModel>, String> {
        let mut loaded = LOADED.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((p, c, m)) = loaded.as_ref()
            && p == dir
            && (*c || !cpu)
        {
            return Ok(m.clone());
        }
        let m =
            Arc::new(if cpu { DepthModel::load_on(dir, lightcraft_segment::Device::Cpu) } else { DepthModel::load(dir) }.map_err(|e| e.to_string())?);
        *loaded = Some((dir.to_path_buf(), cpu || m.device().is_cpu(), m.clone()));
        Ok(m)
    }

    /// Depth of `rgb` with the model in `dir`; on the GPU first, then (once that fails) on the CPU.
    pub fn infer(dir: &Path, rgb: &[u8], w: usize, h: usize) -> Result<Depth, String> {
        let m = load(dir, false)?;
        match m.infer(rgb, w, h) {
            Ok(d) => Ok(d),
            Err(e) if !m.device().is_cpu() => {
                log::warn!("depth on the GPU failed ({e}); using the CPU");
                load(dir, true)?.infer(rgb, w, h).map_err(|e| e.to_string())
            }
            Err(e) => Err(e.to_string()),
        }
    }

    /// The one download of the model.
    pub fn downloader() -> &'static crate::segment::download::Downloader {
        static D: OnceLock<crate::segment::download::Downloader> = OnceLock::new();
        D.get_or_init(Default::default)
    }
}

/// Start downloading the model (on a background thread, shown in the activity stack). False when it
/// is already there or already downloading.
pub fn start_download(s: &Session) -> Result<bool, String> {
    let dir = model_dir(s).ok_or("no folder is set for AI models")?;
    if installed(s) {
        return Ok(false);
    }
    #[cfg(feature = "sam")]
    {
        let mirrors = lightcraft_segment::depth::mirrors(std::env::var(lightcraft_segment::depth::MIRRORS_ENV).ok().as_deref());
        model::downloader().start(lightcraft_segment::depth::FILES, mirrors, dir, Default::default(), &s.activity, "Depth model")
    }
    #[cfg(not(feature = "sam"))]
    {
        let _ = dir;
        Err("depth maps are not available in this build".into())
    }
}

/// The model download's state (`running`, `done`, `total`, `error`, `finished`).
pub fn download_status() -> serde_json::Value {
    #[cfg(feature = "sam")]
    return serde_json::to_value(model::downloader().status()).unwrap_or_default();
    #[cfg(not(feature = "sam"))]
    serde_json::Value::Null
}

/// A depth map the photo's settings already hold (another Depth Range computed it).
fn stored(s: &Session, id: PhotoId) -> Option<SegMask> {
    let d = s.develop_of(id)?;
    let lens = d.lens_blur.depth.clone().filter(|g| !g.data.is_empty());
    lens.or_else(|| {
        d.masks.iter().flat_map(|m| &m.components).find_map(|c| match &c.shape {
            MaskShape::DepthRange { depth: Some(g), .. } | MaskShape::Light { depth: Some(g), .. } if !g.data.is_empty() => Some(g.clone()),
            _ => None,
        })
    })
}

/// Photo `id`'s depth map: one its masks already hold, else computed with the model.
pub fn depth_map(s: &mut Session, id: PhotoId) -> Result<SegMask, EngineError> {
    if let Some(g) = stored(s, id) {
        return Ok(g);
    }
    if !AVAILABLE {
        return Err(EngineError::Other("depth maps are not available in this build".into()));
    }
    let dir = model_dir(s).ok_or_else(|| EngineError::Other("no folder is set for AI models".into()))?;
    if !installed(s) {
        return Err(EngineError::Other(NOT_INSTALLED.into()));
    }
    let (_, mut d) = s.segment_key(id).ok_or_else(|| EngineError::Other("no such photo".into()))?;
    // the photo as shot, not as already blurred: a blurred background reads as farther or flat
    d.lens_blur.enabled = false;
    let job = s.preview_job(id, LOOK_EDGE, LOOK_EDGE, false, &d).ok_or_else(|| EngineError::Other("no such photo".into()))?;
    let img = job.run().rendered.map_err(EngineError::Other)?.image;
    let (w, h) = (img.width, img.height);
    let rgb: Vec<u8> = img.data.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
    #[cfg(feature = "sam")]
    {
        let depth = model::infer(&dir, &rgb, w, h).map_err(EngineError::Other)?;
        Ok(SegMask::from_depth(SIDE, &to_grid(&depth.values, depth.width, depth.height, SIDE)))
    }
    #[cfg(not(feature = "sam"))]
    {
        let _ = (dir, rgb, w, h);
        Err(EngineError::Other("depth maps are not available in this build".into()))
    }
}

/// Relative inverse depths (larger = nearer) → a `side × side` grid of 0 (nearest) … 1 (farthest),
/// spread between the 2nd and 98th percentiles so a stray pixel does not flatten the rest.
pub fn to_grid(values: &[f32], w: usize, h: usize, side: usize) -> Vec<f32> {
    if w == 0 || h == 0 || values.len() < w * h {
        return vec![0.5; side * side];
    }
    let mut sorted: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_by(f32::total_cmp);
    let pick = |q: f32| sorted.get(((sorted.len().saturating_sub(1)) as f32 * q) as usize).copied().unwrap_or(0.0);
    let (lo, hi) = (pick(0.02), pick(0.98));
    let span = (hi - lo).max(1e-6);
    let at = |x: usize, y: usize| values[y.min(h - 1) * w + x.min(w - 1)];
    let mut out = Vec::with_capacity(side * side);
    for gy in 0..side {
        let fy = ((gy as f32 + 0.5) / side as f32 * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let (y0, ty) = (fy.floor() as usize, fy.fract());
        for gx in 0..side {
            let fx = ((gx as f32 + 0.5) / side as f32 * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
            let (x0, tx) = (fx.floor() as usize, fx.fract());
            let top = at(x0, y0) * (1.0 - tx) + at(x0 + 1, y0) * tx;
            let bot = at(x0, y0 + 1) * (1.0 - tx) + at(x0 + 1, y0 + 1) * tx;
            let v = top * (1.0 - ty) + bot * ty;
            out.push((1.0 - (v - lo) / span).clamp(0.0, 1.0));
        }
    }
    out
}

/// Where a depth map divides into near and far (Otsu's threshold of its depths, a little past it so
/// the near side's edge stays out): the default start of a Depth Range of the background.
pub fn split(map: &SegMask) -> f64 {
    const BINS: usize = 64;
    let Some(logits) = map.logits() else {
        return 0.5;
    };
    let mut hist = [0f64; BINS];
    for l in &logits {
        let d = SegMask::depth_of(*l);
        hist[((d * BINS as f32) as usize).min(BINS - 1)] += 1.0;
    }
    let total: f64 = hist.iter().sum();
    let sum: f64 = hist.iter().enumerate().map(|(i, n)| i as f64 * n).sum();
    let (mut w0, mut s0, mut best, mut at) = (0.0, 0.0, -1.0, BINS / 2);
    for (i, n) in hist.iter().enumerate() {
        w0 += n;
        s0 += i as f64 * n;
        let w1 = total - w0;
        if w0 == 0.0 || w1 == 0.0 {
            continue;
        }
        let between = w0 * w1 * (s0 / w0 - (sum - s0) / w1).powi(2);
        if between > best {
            (best, at) = (between, i);
        }
    }
    ((at + 1) as f64 / BINS as f64 + 0.03).clamp(0.05, 0.95)
}

/// The depth (0 nearest … 1 farthest) at `at` (normalized coordinates on the upright, uncropped
/// photo): the median of the 5 × 5 cells around it, so one stray cell does not decide.
pub fn depth_at(map: &SegMask, at: lightcraft_geom::Point) -> Option<f64> {
    let side = map.side as usize;
    let logits = map.logits()?;
    if side == 0 || logits.len() < side * side || !(at.x.is_finite() && at.y.is_finite()) {
        return None;
    }
    let cell = |v: f64| ((v.clamp(0.0, 1.0) * side as f64) as usize).min(side - 1);
    let (cx, cy) = (cell(at.x), cell(at.y));
    let mut near: Vec<f32> = (cy.saturating_sub(2)..=(cy + 2).min(side - 1))
        .flat_map(|y| (cx.saturating_sub(2)..=(cx + 2).min(side - 1)).map(move |x| (x, y)))
        .map(|(x, y)| SegMask::depth_of(logits[y * side + x]))
        .collect();
    near.sort_by(f32::total_cmp);
    near.get(near.len() / 2).map(|d| f64::from(*d))
}

/// The photo's near part (below [`split`]), where its subject usually is: its middle depth and how
/// deep it reaches (between its 10th and 90th percentiles), for the focus and Focal Range (0..1).
pub fn near_band(map: &SegMask) -> (f64, f64) {
    let Some(logits) = map.logits() else {
        return (0.0, 0.1);
    };
    let cut = split(map) as f32;
    let mut near: Vec<f32> = logits.iter().map(|l| SegMask::depth_of(*l)).filter(|d| *d < cut).collect();
    if near.is_empty() {
        return (0.0, 0.1);
    }
    near.sort_by(f32::total_cmp);
    let at = |q: f64| f64::from(near[((near.len() - 1) as f64 * q) as usize]);
    let (lo, hi) = (at(0.1), at(0.9));
    ((lo + hi) / 2.0, hi - lo)
}
