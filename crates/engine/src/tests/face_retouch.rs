//! Retouch Faces (`face.retouch`): the skin mask covers the face's skin and leaves out the eyes,
//! the mouth and what is not skin; the eyes mask covers the eyes only.

use lightcraft_develop::{DevelopSettings, Mask, MaskComponent};
use lightcraft_pipeline::{RenderRequest, SourceInfo, geometry::Frame, masks::evaluate_one};
use lightcraft_raster::{Plane, Rgb32f};
use serde_json::json;

use crate::Session;
use crate::cmd::face_retouch::{Face, face_masks};

const W: usize = 200;
const H: usize = 200;

/// A grey picture with a skin-coloured oval face, dark eyes and a red mouth, and the face as a
/// detector would report it.
fn portrait() -> (Rgb32f, Face) {
    let mut img = Rgb32f::new(W, H);
    let (eyes, mouth) = ([(80.0, 85.0), (120.0, 85.0)], (100.0, 135.0));
    for (i, px) in img.data.iter_mut().enumerate() {
        let (x, y) = ((i % W) as f64 + 0.5, (i / W) as f64 + 0.5);
        let near = |(cx, cy): (f64, f64), rx: f64, ry: f64| ((x - cx) / rx).powi(2) + ((y - cy) / ry).powi(2) <= 1.0;
        *px = if eyes.iter().any(|e| near(*e, 9.0, 5.0)) {
            [0.02, 0.02, 0.02]
        } else if near(mouth, 16.0, 6.0) {
            [0.35, 0.04, 0.05]
        } else if near((100.0, 105.0), 45.0, 60.0) {
            [0.55, 0.33, 0.24]
        } else {
            [0.18, 0.18, 0.18]
        };
    }
    let face = Face { x0: 58.0, y0: 50.0, w: 84.0, h: 105.0, lm: [eyes[0], eyes[1], (100.0, 110.0), (88.0, 135.0), (112.0, 135.0)] };
    (img, face)
}

fn coverage(components: Vec<MaskComponent>, img: &Rgb32f, (x, y): (usize, usize)) -> f32 {
    let m = Mask { components, ..Default::default() };
    evaluate_one(&m, &Frame::new(W, H, &Default::default(), true), W, H, img, &Plane::new(W, H), 0.0, None).get(x, y)
}

#[test]
fn the_skin_mask_holds_the_skin_and_the_eyes_mask_the_eyes() {
    let (img, face) = portrait();
    let (d, info, req) = (DevelopSettings::default(), SourceInfo::default(), RenderRequest::fit(W, H));
    let samples: Vec<[f64; 3]> = face
        .skin_points()
        .iter()
        .filter_map(|&(x, y)| lightcraft_pipeline::color_range_sample(&img, &info, &d, &req, lightcraft_geom::Point::new(x / W as f64, y / H as f64)))
        .collect();
    assert!(!samples.is_empty(), "the cheeks are sampled");
    let (skin, eyes) = face_masks(std::slice::from_ref(&face), W as f64, H as f64, samples);
    let skin_at = |p| coverage(skin.clone(), &img, p);
    let eyes_at = |p| coverage(eyes.clone(), &img, p);
    let (cheek, eye, mouth, forehead_out, beside) = ((75, 112), (80, 85), (100, 135), (100, 20), (30, 100));
    assert!(skin_at(cheek) > 0.5, "cheek: {}", skin_at(cheek));
    for (what, p) in [("eye", eye), ("mouth", mouth), ("above the face", forehead_out), ("beside the face", beside)] {
        assert!(skin_at(p) < 0.2, "{what}: {}", skin_at(p));
    }
    assert!(eyes_at(eye) > 0.5, "eye: {}", eyes_at(eye));
    assert!(eyes_at(cheek) < 0.1, "cheek in the eyes mask: {}", eyes_at(cheek));
}

/// Without the face detector the command says what is missing, so the app can offer the download.
#[test]
fn retouching_without_the_detector_asks_for_it() {
    let mut s = Session::with_demo();
    s.face_models_dir = Some(std::env::temp_dir().join(format!("lc-face-retouch-{}", std::process::id())));
    let e = s.execute("face.retouch", &json!({})).unwrap_err();
    assert_eq!(e.kind(), crate::ErrorKind::ModelMissing(crate::AiModel::FaceDetector), "{e}");
}
