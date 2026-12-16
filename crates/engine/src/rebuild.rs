//! Rebuild spots: an object brushed away is redrawn by an AI model (LaMa, `lightcraft_segment::lama`)
//! from the photo around it, and the drawing is stored with the spot as a guide ([`SpotGuide`]), so
//! renders never need the model. The guide sets the coarse picture; the photo's own fine detail is
//! filled in over it (`lightcraft_pipeline::spots`).
//!
//! The model sees the developed photo around the spot (uncropped, without masks or Lens Blur, with
//! the spots before this one), up to 512 px on its long edge.
//!
//! The model (204 MB, Apache-2.0) is downloaded only when asked (`rebuild.model.download`), into
//! `<models>/big-lama` beside the SAM 3 folder (or `$LIGHTCRAFT_LAMA_DIR`), and checked against its
//! pinned size and SHA-256 before it is used.

use std::path::PathBuf;

use lightcraft_catalog::PhotoId;
use lightcraft_develop::{DevelopSettings, SpotGuide};

use crate::{EngineError, Session};

/// The model's folder name.
pub const MODEL_ID: &str = "big-lama";
/// Long edge of the picture the model draws on (its training size).
const LOOK_EDGE: usize = 512;
/// Width of the ring kept around the hole, in the model's pixels.
#[cfg(feature = "sam")]
const RING: f32 = 4.0;
/// The picture the model sees reaches this many brush radii past the stroke (context to draw from:
/// a long thin stroke gets a long thin look, seen sharper than a square one around it would be).
const CONTEXT: f64 = 4.0;

/// What to tell someone who has not downloaded the model yet.
pub const NOT_INSTALLED: &str =
    "Rebuild needs the object removal model (LaMa, 204 MB, Apache-2.0): download it with Photo ▸ Color & Retouch ▸ Download Object Removal Model";

/// Where the model is kept: `$LIGHTCRAFT_LAMA_DIR`, else beside the SAM 3 model folder.
pub fn model_dir(s: &Session) -> Option<PathBuf> {
    std::env::var_os("LIGHTCRAFT_LAMA_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| s.segmenter.dir.as_ref().and_then(|d| d.parent()).map(|p| p.join(MODEL_ID)))
}

/// Whether this build can rebuild at all (it needs the AI runtime of the `sam` feature).
pub const AVAILABLE: bool = cfg!(feature = "sam");

/// Whether the model is downloaded.
pub fn installed(s: &Session) -> bool {
    #[cfg(feature = "sam")]
    return model_dir(s).is_some_and(|d| lightcraft_segment::lama::is_model_dir(&d));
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

    use lightcraft_segment::lama::LamaModel;

    /// The model loaded last, from where, and whether it is the CPU fallback.
    static LOADED: Mutex<Option<(PathBuf, bool, Arc<LamaModel>)>> = Mutex::new(None);

    fn load(dir: &Path, cpu: bool) -> Result<Arc<LamaModel>, String> {
        let mut loaded = LOADED.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((p, c, m)) = loaded.as_ref()
            && p == dir
            && (*c || !cpu)
        {
            return Ok(m.clone());
        }
        let m =
            Arc::new(if cpu { LamaModel::load_on(dir, lightcraft_segment::Device::Cpu) } else { LamaModel::load(dir) }.map_err(|e| e.to_string())?);
        *loaded = Some((dir.to_path_buf(), cpu || m.device().is_cpu(), m.clone()));
        Ok(m)
    }

    /// The model's filling of `hole` in `rgb`; on the GPU first, then (once that fails) on the CPU.
    pub fn infer(dir: &Path, rgb: &[f32], hole: &[f32], w: usize, h: usize) -> Result<Vec<f32>, String> {
        let m = load(dir, false)?;
        match m.infer(rgb, hole, w, h) {
            Ok(d) => Ok(d),
            Err(e) if !m.device().is_cpu() => {
                log::warn!("object removal on the GPU failed ({e}); using the CPU");
                load(dir, true)?.infer(rgb, hole, w, h).map_err(|e| e.to_string())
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
        let mirrors = lightcraft_segment::lama::mirrors(std::env::var(lightcraft_segment::lama::MIRRORS_ENV).ok().as_deref());
        model::downloader().start(lightcraft_segment::lama::FILES, mirrors, dir, Default::default(), &s.activity, "Object removal model")
    }
    #[cfg(not(feature = "sam"))]
    {
        let _ = dir;
        Err("object removal is not available in this build".into())
    }
}

/// The model download's state (`running`, `done`, `total`, `error`, `finished`).
pub fn download_status() -> serde_json::Value {
    #[cfg(feature = "sam")]
    return serde_json::to_value(model::downloader().status()).unwrap_or_default();
    #[cfg(not(feature = "sam"))]
    serde_json::Value::Null
}

/// The part of the photo the model looks at for spot `index` of `d` (normalized `[x0, y0, x1, y1]`):
/// the stroke's box grown by [`CONTEXT`] brush radii, kept inside the photo. `dims` are the
/// oriented photo's pixels.
pub fn look_rect(d: &DevelopSettings, index: usize, dims: (f64, f64)) -> Option<[f64; 4]> {
    let spot = d.spots.get(index)?;
    let (w, h) = dims;
    let r = spot.size * w.max(h);
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in &spot.points {
        x0 = x0.min(p.x * w - r);
        y0 = y0.min(p.y * h - r);
        x1 = x1.max(p.x * w + r);
        y1 = y1.max(p.y * h + r);
    }
    if x1 < x0 || y1 < y0 {
        return None;
    }
    let m = (r * CONTEXT).max(48.0);
    let rect = [((x0 - m) / w).max(0.0), ((y0 - m) / h).max(0.0), ((x1 + m) / w).min(1.0), ((y1 + m) / h).min(1.0)];
    (rect[2] > rect[0] && rect[3] > rect[1]).then_some(rect)
}

/// The guide of spot `index` of `d` (photo `id`'s settings, the spot already in them): the model's
/// drawing of what lies behind the stroke, as stops against a smooth fill from the hole's edge.
pub fn guide(s: &mut Session, id: PhotoId, d: &DevelopSettings, index: usize) -> Result<SpotGuide, EngineError> {
    if !AVAILABLE {
        return Err(EngineError::Other("object removal is not available in this build".into()));
    }
    let dir = model_dir(s).ok_or_else(|| EngineError::Other("no folder is set for AI models".into()))?;
    if !installed(s) {
        return Err(EngineError::Other(NOT_INSTALLED.into()));
    }
    let spot = d.spots.get(index).ok_or_else(|| EngineError::Other("no such spot".into()))?.clone();
    let dims = crate::cmd::develop::crop_dims(s, id);
    let rect = look_rect(d, index, dims).ok_or_else(|| EngineError::Other("the spot misses the photo".into()))?;
    // the photo as developed around the spot, before this spot and the ones after it
    let mut look = d.clone();
    look.spots.truncate(index);
    look.masks.clear();
    look.lens_blur.enabled = false;
    look.crop.geometry = lightcraft_geom::CropGeometry { rect: lightcraft_geom::Rect::new(rect[0], rect[1], rect[2], rect[3]), angle: 0.0 };
    look.crop.flip_h = false;
    look.crop.flip_v = false;
    look.geometry.constrain_crop = false;
    let p = s.catalog.photo(id).ok_or_else(|| EngineError::Other("no such photo".into()))?.clone();
    let mut job = s.preview_job(id, LOOK_EDGE, LOOK_EDGE, true, &look).ok_or_else(|| EngineError::Other("no such photo".into()))?;
    let frac = ((rect[2] - rect[0]) * dims.0).max((rect[3] - rect[1]) * dims.1) / dims.0.max(dims.1);
    job.level = crate::media::SourceLevel::for_size((LOOK_EDGE as f64 / frac.max(0.01)) as usize);
    job.source = s.media.source_ref(&p, job.level);
    let img = job.run().rendered.map_err(EngineError::Other)?.image;
    let (w, h) = (img.width, img.height);
    if w < 8 || h < 8 {
        return Err(EngineError::Other("the spot is too close to the photo's edge".into()));
    }
    // the stroke in the picture's pixels
    let (sx, sy) = (w as f64 / ((rect[2] - rect[0]) * dims.0), h as f64 / ((rect[3] - rect[1]) * dims.1));
    let pts: Vec<(f32, f32)> = spot.points.iter().map(|q| (((q.x - rect[0]) * dims.0 * sx) as f32, ((q.y - rect[1]) * dims.1 * sy) as f32)).collect();
    let r = (spot.size * dims.0.max(dims.1) * sx) as f32;
    let hole = lightcraft_pipeline::spots::rebuild_hole(&pts, r, 0, 0, w, h);
    let rgb: Vec<f32> = img.data.iter().flat_map(|p| [p[0], p[1], p[2]]).map(|v| f32::from(v) / 255.0).collect();
    #[cfg(feature = "sam")]
    {
        let mask: Vec<f32> = hole.iter().map(|h| if *h { 1.0 } else { 0.0 }).collect();
        let drawn = model::infer(&dir, &rgb, &mask, w, h).map_err(EngineError::Other)?;
        // kept: the hole and a ring around it, where a render compares the drawing with the photo
        let ring = lightcraft_pipeline::spots::rebuild_hole(&pts, r + RING, 0, 0, w, h);
        let colors: Vec<[f32; 3]> = drawn.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        Ok(SpotGuide::from_colors(w, h, &colors, &ring, rect))
    }
    #[cfg(not(feature = "sam"))]
    {
        let _ = (dir, rgb, hole);
        Err(EngineError::Other("object removal is not available in this build".into()))
    }
}

#[cfg(test)]
mod tests {
    use lightcraft_develop::{Spot, SpotMode};
    use lightcraft_geom::Point;

    use super::*;

    #[test]
    fn the_model_sees_the_stroke_with_room_around_it_inside_the_photo() {
        let mut d = DevelopSettings::default();
        let spot = |x, y| Spot { mode: SpotMode::Rebuild, points: vec![Point::new(x, y)], size: 0.02, ..Default::default() };
        d.spots = vec![spot(0.5, 0.5), spot(0.01, 0.99)];
        let dims = (6000.0, 4000.0);
        let Some(mid) = look_rect(&d, 0, dims) else { panic!("a spot in the middle has a look") };
        // the stroke (radius 120 px) sits inside, with more room around it than its own size
        assert!(mid[0] * dims.0 < 3000.0 - 240.0 && mid[2] * dims.0 > 3000.0 + 240.0);
        assert!(mid[1] * dims.1 < 2000.0 - 240.0 && mid[3] * dims.1 > 2000.0 + 240.0);
        let Some(corner) = look_rect(&d, 1, dims) else { panic!("a spot in the corner has a look") };
        assert!(corner.iter().all(|v| (0.0..=1.0).contains(v)), "{corner:?}");
        assert!(look_rect(&d, 2, dims).is_none());
    }
}
