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

/// Fork: the matte model's folder name (who is in the photo: Subject & Background).
pub const MATTE_ID: &str = "modnet";
/// Fork: side of a stored matte grid (over the whole photo stretched to a square).
pub const MATTE_SIDE: usize = 512;

/// Fork: where the matte model is kept: `$LIGHTCRAFT_MATTE_DIR`, else beside the depth model.
pub fn matte_dir(s: &Session) -> Option<PathBuf> {
    std::env::var_os("LIGHTCRAFT_MATTE_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| s.segmenter.dir.as_ref().and_then(|d| d.parent()).map(|p| p.join(MATTE_ID)))
}

/// Fork: whether the matte model is downloaded.
pub fn matte_installed(s: &Session) -> bool {
    #[cfg(feature = "sam")]
    return matte_dir(s).is_some_and(|d| lightcraft_segment::matte::is_model_dir(&d));
    #[cfg(not(feature = "sam"))]
    {
        let _ = s;
        false
    }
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

    use lightcraft_segment::matte::{Matte, MatteModel};

    /// Fork: the matte model loaded last, as [`LOADED`].
    static MATTE: Mutex<Option<(PathBuf, bool, Arc<MatteModel>)>> = Mutex::new(None);

    fn load_matte(dir: &Path, cpu: bool) -> Result<Arc<MatteModel>, String> {
        let mut loaded = MATTE.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((p, c, m)) = loaded.as_ref()
            && p == dir
            && (*c || !cpu)
        {
            return Ok(m.clone());
        }
        let m =
            Arc::new(if cpu { MatteModel::load_on(dir, lightcraft_segment::Device::Cpu) } else { MatteModel::load(dir) }.map_err(|e| e.to_string())?);
        *loaded = Some((dir.to_path_buf(), cpu || m.device().is_cpu(), m.clone()));
        Ok(m)
    }

    /// Fork: the matte of `rgb` with the model in `dir`; on the GPU first, then on the CPU.
    /// (On the CPU: its depthwise convolutions run there anyway, and Metal refused one of its buffers.)
    pub fn matte(dir: &Path, rgb: &[u8], w: usize, h: usize) -> Result<Matte, String> {
        let m = load_matte(dir, true)?;
        match m.infer(rgb, w, h) {
            Ok(d) => Ok(d),
            Err(e) if !m.device().is_cpu() => {
                log::warn!("matte on the GPU failed ({e}); using the CPU");
                load_matte(dir, true)?.infer(rgb, w, h).map_err(|e| e.to_string())
            }
            Err(e) => Err(e.to_string()),
        }
    }

    /// Fork: the one download of the matte model.
    pub fn matte_downloader() -> &'static crate::segment::download::Downloader {
        static D: OnceLock<crate::segment::download::Downloader> = OnceLock::new();
        D.get_or_init(Default::default)
    }
}

/// Start downloading the model (on a background thread, shown in the activity stack). False when it
/// is already there or already downloading.
pub fn start_download(s: &Session) -> Result<bool, String> {
    let dir = model_dir(s).ok_or("no folder is set for AI models")?;
    if installed(s) && matte_installed(s) {
        return Ok(false);
    }
    #[cfg(feature = "sam")]
    {
        // fork: the matte model (26 MB) comes with it, for Subject & Background
        let mut started = false;
        if !matte_installed(s)
            && let Some(mdir) = matte_dir(s)
        {
            let mirrors = lightcraft_segment::matte::mirrors(std::env::var(lightcraft_segment::matte::MIRRORS_ENV).ok().as_deref());
            started |=
                model::matte_downloader().start(lightcraft_segment::matte::FILES, mirrors, mdir, Default::default(), &s.activity, "Subject model")?;
        }
        if installed(s) {
            return Ok(started);
        }
        let mirrors = lightcraft_segment::depth::mirrors(std::env::var(lightcraft_segment::depth::MIRRORS_ENV).ok().as_deref());
        Ok(model::downloader().start(lightcraft_segment::depth::FILES, mirrors, dir, Default::default(), &s.activity, "Depth model")? || started)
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
    {
        let mut st = model::downloader().status();
        let m = model::matte_downloader().status();
        // fork: one status for both files (the depth model is the large one)
        st.running |= m.running;
        if st.error.is_none() {
            st.error = m.error;
        }
        serde_json::to_value(st).unwrap_or_default()
    }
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

/// Fork: where photo `id`'s depth map is kept beside the library (`depth-maps/<photo>-<model>.json`), so
/// Subject & Background and Depth Range masks find it again without the model: `None` for a library that
/// is not on disk.
fn cache_path(s: &Session, id: PhotoId) -> Option<PathBuf> {
    s.library.as_ref().filter(|l| l.on_disk).map(|l| l.dir.join("depth-maps").join(format!("{}-{MODEL_ID}.json", id.0)))
}

/// Largest depth-map cache file read (a 384² grid is ~30–150 kB).
const MAX_CACHE_FILE: u64 = 4 << 20;

/// A cached depth map and the orientation of the photo it was computed on (maps live on the oriented photo).
#[derive(serde::Serialize, serde::Deserialize)]
struct Cached {
    orientation: lightcraft_geom::Orientation,
    map: SegMask,
    /// The depth (0 nearest … 1 farthest) that is sharpest in the photo, where the lens focused
    /// ([`sharpest_depth`]), when it stands out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    focus: Option<f64>,
    /// Who is in the photo ([`MATTE_SIDE`]² logits: high on people), when the matte model is installed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    matte: Option<SegMask>,
}

/// Fork: what the models worked out for one photo.
#[derive(Clone, Debug)]
pub struct Computed {
    pub map: SegMask,
    pub focus: Option<f64>,
    pub matte: Option<SegMask>,
}

/// The orientation photo `id` is shown in now.
fn orientation(s: &Session, id: PhotoId) -> lightcraft_geom::Orientation {
    s.develop_of(id).map(|d| d.orientation).unwrap_or_default()
}

/// Fork: photo `id`'s depth map from the library's cache (computed earlier, at import or by an edit), when it
/// was computed on the photo turned as it is now.
pub fn cached(s: &Session, id: PhotoId) -> Option<SegMask> {
    let path = cache_path(s, id)?;
    if std::fs::metadata(&path).ok()?.len() > MAX_CACHE_FILE {
        return None;
    }
    let c: Cached = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    let g = c.map;
    (c.orientation == orientation(s, id) && g.side as usize == SIDE && !g.data.is_empty() && g.logits().is_some()).then_some(g)
}

/// The library's cache entry for photo `id`, when it was made on the photo turned as it is now.
fn entry(s: &Session, id: PhotoId) -> Option<Cached> {
    let path = cache_path(s, id)?;
    if std::fs::metadata(&path).ok()?.len() > MAX_CACHE_FILE {
        return None;
    }
    let c: Cached = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    (c.orientation == orientation(s, id)).then_some(c)
}

/// Fork: the depth photo `id` is sharpest at, from the library's cache (worked out with its depth map).
pub fn cached_focus(s: &Session, id: PhotoId) -> Option<f64> {
    entry(s, id)?.focus.filter(|f| f.is_finite())
}

/// Fork: photo `id`'s matte (who is in it) from the library's cache.
pub fn cached_matte(s: &Session, id: PhotoId) -> Option<SegMask> {
    entry(s, id)?.matte.filter(|g| g.side as usize == MATTE_SIDE && g.logits().is_some())
}

/// Whether the library's cache has a file for photo `id` (cheap: not read).
pub fn has_cache_file(s: &Session, id: PhotoId) -> bool {
    cache_path(s, id).is_some_and(|p| p.is_file())
}

/// Whether photo `id` has a depth map in the library's cache.
pub fn is_cached(s: &Session, id: PhotoId) -> bool {
    cached(s, id).is_some()
}

/// Keep photo `id`'s depth map in the library's cache (best effort: a library that is not on disk, or a
/// write that fails, only means it is computed again next time).
pub fn remember(s: &Session, id: PhotoId, c: &Computed) {
    let Some(path) = cache_path(s, id) else { return };
    let old = entry(s, id);
    let focus = c.focus.or_else(|| old.as_ref().and_then(|o| o.focus).filter(|_| cached(s, id).as_ref() == Some(&c.map)));
    let matte = c.matte.clone().or_else(|| old.as_ref().and_then(|o| o.matte.clone()));
    if old.as_ref().is_some_and(|o| o.map == c.map && o.focus == focus && o.matte == matte) {
        return;
    }
    let entry = Cached { orientation: orientation(s, id), map: c.map.clone(), focus, matte };
    let write = || -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec(&entry).map_err(std::io::Error::other)?)?;
        std::fs::rename(&tmp, &path)
    };
    if let Err(e) = write() {
        log::warn!("depth map cache {}: {e}", path.display());
    }
}

/// Forget photo `id`'s cached depth map (its file changed).
pub fn forget(s: &Session, id: PhotoId) {
    if let Some(p) = cache_path(s, id) {
        let _ = std::fs::remove_file(p);
    }
}

/// Photo `id`'s depth map without running the model: the library's cache, else one its settings hold.
pub fn known(s: &Session, id: PhotoId) -> Option<SegMask> {
    cached(s, id).or_else(|| stored(s, id))
}

/// Photo `id`'s depth map: one its masks already hold, else the library's cache, else computed with the
/// model (and then cached).
pub fn depth_map(s: &mut Session, id: PhotoId) -> Result<SegMask, EngineError> {
    // the cache first: a mask pasted from another photo carries that photo's map
    if let Some(g) = cached(s, id) {
        return Ok(g);
    }
    if let Some(g) = stored(s, id) {
        remember(s, id, &Computed { map: g.clone(), focus: None, matte: None });
        return Ok(g);
    }
    let c = compute(s, id)?;
    remember(s, id, &c);
    Ok(c.map)
}

/// Photo `id`'s depth map computed with the model (2–3 s on a CPU).
pub fn compute(s: &mut Session, id: PhotoId) -> Result<Computed, EngineError> {
    let job = job(s, id)?;
    run(job).map_err(EngineError::Other)
}

/// Fork: what [`run`] needs: the models' folders and the render the models look at.
pub(crate) struct Job {
    dir: PathBuf,
    matte: Option<PathBuf>,
    render: crate::media::RenderJob,
}

/// The model's folder and the render of photo `id` the model looks at (made on the session's thread;
/// [`run`] then works anywhere).
pub(crate) fn job(s: &mut Session, id: PhotoId) -> Result<Job, EngineError> {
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
    let render = s.preview_job(id, LOOK_EDGE, LOOK_EDGE, false, &d).ok_or_else(|| EngineError::Other("no such photo".into()))?;
    let matte = matte_dir(s).filter(|_| matte_installed(s));
    Ok(Job { dir, matte, render })
}

/// Render `job` and work out its depth map, the depth the photo is sharpest at and (with the matte model)
/// who is in it.
pub(crate) fn run(job: Job) -> Result<Computed, String> {
    let Job { dir, matte: matte_dir, render } = job;
    let img = render.run().rendered?.image;
    let (w, h) = (img.width, img.height);
    let rgb: Vec<u8> = img.data.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
    #[cfg(feature = "sam")]
    {
        let depth = model::infer(&dir, &rgb, w, h)?;
        let grid = to_grid(&depth.values, depth.width, depth.height, SIDE);
        let focus = sharpest_depth(&rgb, w, h, &grid, SIDE);
        let matte = match matte_dir {
            Some(mdir) => match model::matte(&mdir, &rgb, w, h) {
                Ok(m) => {
                    let a = stretch(&m.values, m.width, m.height, MATTE_SIDE);
                    let logits: Vec<f32> = a.iter().map(|v| v.clamp(1e-4, 1.0 - 1e-4)).map(|v| (v / (1.0 - v)).ln()).collect();
                    Some(SegMask::from_logits(MATTE_SIDE, &logits))
                }
                Err(e) => {
                    log::warn!("matte: {e}");
                    None
                }
            },
            None => None,
        };
        Ok(Computed { map: SegMask::from_depth(SIDE, &grid), focus, matte })
    }
    #[cfg(not(feature = "sam"))]
    {
        let _ = (dir, matte_dir, rgb, w, h);
        Err("depth maps are not available in this build".into())
    }
}

/// Fork: where the lens focused, from the photo itself: the depth (0 nearest … 1 farthest, of `grid`, a
/// `side × side` depth grid over the photo) whose sharpest detail is the sharpest, in a `w × h` RGB render.
/// Each depth band's sharpness is the 90th percentile of its pixels' Laplacian (the detail of its
/// sharpest parts, not of its smooth ones), a little more in the middle of the frame. `None` when no
/// band stands out (a photo sharp from front to back, or one too small to judge).
pub fn sharpest_depth(rgb: &[u8], w: usize, h: usize, grid: &[f32], side: usize) -> Option<f64> {
    const BINS: usize = 32;
    if w < 16 || h < 16 || rgb.len() < w * h * 3 || side == 0 || grid.len() < side * side {
        return None;
    }
    let luma: Vec<f32> = rgb.chunks_exact(3).map(|p| 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])).collect();
    let mut bins: Vec<Vec<(f32, f32)>> = vec![Vec::new(); BINS];
    for y in (1..h - 1).step_by(2) {
        for x in (1..w - 1).step_by(2) {
            let i = y * w + x;
            let lap = (4.0 * luma[i] - luma[i - 1] - luma[i + 1] - luma[i - w] - luma[i + w]).abs();
            let (nx, ny) = (x as f32 / w as f32, y as f32 / h as f32);
            let g = grid[((ny * side as f32) as usize).min(side - 1) * side + ((nx * side as f32) as usize).min(side - 1)];
            let centre = 1.0 - 0.5 * ((nx - 0.5).powi(2) + (ny - 0.5).powi(2)) / 0.5;
            bins[((g * BINS as f32) as usize).min(BINS - 1)].push((lap * centre, g));
        }
    }
    let total: usize = bins.iter().map(Vec::len).sum();
    let mut scores: Vec<(f32, usize)> = Vec::new();
    for (b, v) in bins.iter_mut().enumerate() {
        if v.len() * 200 < total {
            continue;
        }
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        scores.push((v[v.len() * 9 / 10].0, b));
    }
    scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (best, at) = *scores.first()?;
    // it stands out: clearly sharper than the median band
    let median = scores[scores.len() / 2].0;
    if best.partial_cmp(&(1.5 * median.max(1e-3))) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    // the middle depth of the band's sharpest pixels
    let v = &bins[at];
    let mut sharp: Vec<f32> = v[v.len() * 9 / 10..].iter().map(|p| p.1).collect();
    sharp.sort_by(f32::total_cmp);
    sharp.get(sharp.len() / 2).map(|d| f64::from(*d))
}

/// Relative inverse depths (larger = nearer) → a `side × side` grid of 0 (nearest) … 1 (farthest),
/// spread between the 2nd and 98th percentiles so a stray pixel does not flatten the rest.
/// Fork: `values` (`w × h`) resampled bilinearly to a `side × side` grid (the photo stretched to a square).
pub fn stretch(values: &[f32], w: usize, h: usize, side: usize) -> Vec<f32> {
    if w == 0 || h == 0 || values.len() < w * h {
        return vec![0.0; side * side];
    }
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
            out.push(top * (1.0 - ty) + bot * ty);
        }
    }
    out
}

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
