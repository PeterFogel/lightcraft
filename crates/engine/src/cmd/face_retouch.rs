//! Retouch Faces: gentle skin smoothing and brighter eyes on every face of the active photo, as
//! two ordinary masks the Masking panel can change or delete.
//!
//! The face detector (YuNet) finds each face's box and its five landmarks. From them:
//!
//! - **Face Skin**: an ellipse over each face, narrowed to the skin's own colours (a colour range
//!   sampled on both cheeks and the bridge of the nose), with the eyes and the mouth cut out. Its
//!   effect lowers Texture and a little Clarity, so pores and fine lines soften and the face's
//!   shape stays.
//! - **Face Eyes**: a small ellipse along each eye, which gets a little more Exposure, Clarity and
//!   Saturation.
//!
//! Running it again replaces the two masks it made before. Nothing is reshaped: no slimming, no
//! enlarging.

use lightcraft_develop::{LocalAdjustments, Mask, MaskComponent, MaskOp, MaskShape};
use lightcraft_geom::Point;
use serde_json::{Value, json};

use super::{CommandSpec, bad, bool_or, cmd, f64_or, has_active};
use crate::{Result, Session};

/// The names of the masks this command makes (and replaces when it runs again).
pub(crate) const SKIN: &str = "Face Skin";
pub(crate) const EYES: &str = "Face Eyes";

/// Most colour samples a colour range holds.
const MAX_SAMPLES: usize = 5;

/// A face in pixels of the analysed render: box and landmarks (right eye, left eye, nose tip,
/// right and left mouth corner).
pub(crate) struct Face {
    pub(crate) x0: f64,
    pub(crate) y0: f64,
    pub(crate) w: f64,
    pub(crate) h: f64,
    pub(crate) lm: [(f64, f64); 5],
}

impl Face {
    fn eye_angle(&self) -> f64 {
        let ((rx, ry), (lx, ly)) = (self.lm[0], self.lm[1]);
        // (whichever eye is on the left of the picture: the line's direction, not its order)
        let (dx, dy) = if lx >= rx { (lx - rx, ly - ry) } else { (rx - lx, ry - ly) };
        dy.atan2(dx).to_degrees()
    }

    fn mouth(&self) -> (f64, f64) {
        let ((a, b), (c, d)) = (self.lm[3], self.lm[4]);
        ((a + c) / 2.0, (b + d) / 2.0)
    }

    /// Where the skin's colour is sampled: both cheeks (below each eye, halfway to the mouth, a
    /// little outward) and the bridge of the nose.
    pub(crate) fn skin_points(&self) -> [(f64, f64); 3] {
        let ((rx, ry), (lx, ly), (nx, ny)) = (self.lm[0], self.lm[1], self.lm[2]);
        let (_, my) = self.mouth();
        let cheek = |(ex, ey): (f64, f64)| (ex + 0.15 * (ex - nx), ey + 0.55 * (my - ey));
        [cheek((rx, ry)), cheek((lx, ly)), (0.5 * ((rx + lx) / 2.0 + nx), 0.5 * ((ry + ly) / 2.0 + ny))]
    }
}

/// The components of the skin and the eyes masks for `faces` in an `iw × ih` render, the skin
/// narrowed to the colours `samples` (OKLab; none: the ellipses alone).
pub(crate) fn face_masks(faces: &[Face], iw: f64, ih: f64, samples: Vec<[f64; 3]>) -> (Vec<MaskComponent>, Vec<MaskComponent>) {
    let long = iw.max(ih).max(1.0);
    let radial = |op: MaskOp, (cx, cy): (f64, f64), rx: f64, ry: f64, angle: f64, feather: f64| MaskComponent {
        name: None,
        op,
        invert: false,
        shape: MaskShape::Radial { center: Point::new(cx / iw, cy / ih), rx: rx / long, ry: ry / long, angle, feather, invert: false },
    };
    let mut skin = Vec::new();
    let mut eyes = Vec::new();
    for f in faces {
        skin.push(radial(MaskOp::Add, (f.x0 + f.w / 2.0, f.y0 + f.h * 0.55), f.w * 0.6, f.h * 0.62, f.eye_angle(), 35.0));
    }
    if !samples.is_empty() {
        skin.push(MaskComponent { name: None, op: MaskOp::Intersect, invert: false, shape: MaskShape::ColorRange { samples, refine: 50.0 } });
    }
    for f in faces {
        let angle = f.eye_angle();
        for eye in [f.lm[0], f.lm[1]] {
            skin.push(radial(MaskOp::Subtract, eye, f.w * 0.20, f.w * 0.13, angle, 40.0));
            eyes.push(radial(MaskOp::Add, eye, f.w * 0.15, f.w * 0.075, angle, 60.0));
        }
        skin.push(radial(MaskOp::Subtract, f.mouth(), f.w * 0.30, f.w * 0.15, angle, 40.0));
    }
    (skin, eyes)
}

fn retouch(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "face.retouch";
    let k = f64_or(p, "amount", 100.0).clamp(0.0, 200.0) / 100.0;
    let (do_skin, do_eyes) = (bool_or(p, "skin", true), bool_or(p, "eyes", true));
    let id = s.active().ok_or_else(|| bad(C, "no active photo"))?;
    let detector = super::face_detect::detector(s).map_err(|e| e.into_error(C))?;
    // the photo as the masks' coordinates see it (uncropped, before lens corrections, Upright and
    // Transform), so the masks land on the faces whatever those do
    let (_, look) = s.segment_key(id).ok_or_else(|| bad(C, "no photo"))?;
    let job = s.preview_job(id, 1600, 1600, false, &look).ok_or_else(|| bad(C, "no photo"))?;
    let img = job.run().rendered.map_err(|e| bad(C, e))?.image;
    let rgb: Vec<u8> = img.data.iter().flat_map(|px| [px[0], px[1], px[2]]).collect();
    let found = detector.detect(&rgb, img.width, img.height, &lightcraft_faces::yunet::Options::default()).map_err(|e| bad(C, e.to_string()))?;
    let (iw, ih) = (img.width as f64, img.height as f64);
    let faces: Vec<Face> = found
        .iter()
        .map(|f| Face {
            x0: f64::from(f.x0) * iw,
            y0: f64::from(f.y0) * ih,
            w: f64::from(f.x1 - f.x0) * iw,
            h: f64::from(f.y1 - f.y0) * ih,
            lm: f.landmarks.map(|(x, y)| (f64::from(x) * iw, f64::from(y) * ih)),
        })
        // (a face too small to retouch: a few dozen pixels in a crowd)
        .filter(|f| f.w >= 40.0)
        .collect();
    if faces.is_empty() {
        return Ok(json!({"faces": 0, "masks": []}));
    }
    // skin colours: both cheeks and the bridge of the nose, the faces in turn, at most five in all
    let src = s.source_now(id, crate::media::SourceLevel::Thumb).map_err(|e| bad(C, e))?;
    let info = s.source_info(id);
    let req = lightcraft_pipeline::RenderRequest::fit(384, 384);
    let samples: Vec<[f64; 3]> = faces
        .iter()
        .flat_map(Face::skin_points)
        .filter_map(|(x, y)| lightcraft_pipeline::color_range_sample(&src, &info, &look, &req, Point::new(x / iw, y / ih)))
        .take(MAX_SAMPLES)
        .collect();
    let (skin, eyes) = face_masks(&faces, iw, ih, samples);

    let mut dd = (*s.develop_of(id).unwrap_or_default()).clone();
    dd.masks.retain(|m| m.name != SKIN && m.name != EYES);
    let mut made = Vec::new();
    if do_skin {
        let id = dd.next_mask_id();
        dd.masks.push(Mask {
            id,
            name: SKIN.into(),
            components: skin,
            adjust: LocalAdjustments { texture: -30.0 * k, clarity: -10.0 * k, ..Default::default() },
            ..Default::default()
        });
        made.push(json!({"id": id, "name": SKIN}));
    }
    if do_eyes {
        let id = dd.next_mask_id();
        dd.masks.push(Mask {
            id,
            name: EYES.into(),
            components: eyes,
            adjust: LocalAdjustments { exposure: 0.15 * k, clarity: 10.0 * k, saturation: 10.0 * k, ..Default::default() },
            ..Default::default()
        });
        made.push(json!({"id": id, "name": EYES}));
    }
    s.set_develop(id, dd, "Retouch Faces")?;
    Ok(json!({"faces": faces.len(), "masks": made}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "face.retouch",
        "Retouch Faces",
        ["Photo", "Color & Retouch"],
        None,
        "{amount?: 0..200 (default 100), skin?: bool (true), eyes?: bool (true)} — on every face of the active photo: a \"Face Skin\" mask (an ellipse per face narrowed to the skin's colours, eyes and mouth left out) with lower Texture (−30) and Clarity (−10), and a \"Face Eyes\" mask (an ellipse along each eye) with a little more Exposure (+0.15), Clarity (+10) and Saturation (+10); amount scales them; running it again replaces both masks; nothing is reshaped; one undo step; needs the YuNet face detector (`faces.models.download {id: \"yunet-2023mar\"}`) → {faces, masks: [{id, name}]}",
        has_active,
        retouch
    )]
}
