//! Depth Range masks (`mask.add` kind `depthRange`): the depth map is computed once and reused, and
//! without the depth model the mask is refused with what to do.

use lightcraft_develop::{MaskShape, SegMask};
use serde_json::json;

use crate::Session;

fn depth_grids(s: &Session) -> Vec<Option<SegMask>> {
    let id = s.active().unwrap();
    s.develop_of(id)
        .unwrap()
        .masks
        .iter()
        .flat_map(|m| m.components.iter())
        .filter_map(|c| match &c.shape {
            MaskShape::DepthRange { depth, .. } => Some(depth.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_depth_mask_without_the_model_is_refused_and_a_stored_depth_map_is_reused() {
    let mut s = Session::with_demo();
    s.segmenter.dir = Some(std::env::temp_dir().join(format!("lc-no-depth-{}", std::process::id())).join("sam3"));
    let e = s.execute("mask.add", &json!({"kind": "depthRange"})).unwrap_err().to_string();
    assert!(e.contains("depth"), "says what is missing: {e}");
    assert!(depth_grids(&s).is_empty(), "no empty mask is left behind");

    // a depth map passed in needs no model; a second Depth Range on the photo reuses it
    let map = SegMask::from_depth(8, &(0..64).map(|i| (i / 8) as f32 / 7.0).collect::<Vec<_>>());
    s.execute("mask.add", &json!({"kind": "depthRange", "depth": map})).unwrap();
    s.execute("mask.add", &json!({"kind": "depthRange", "lo": 0.0, "hi": 0.3})).unwrap();
    let grids = depth_grids(&s);
    assert_eq!(grids.len(), 2);
    assert_eq!(grids[0], grids[1], "the second mask took the stored map");
}

#[test]
fn a_depth_grid_puts_the_nearest_at_0_and_the_farthest_at_1() {
    // inverse depths: larger = nearer, growing down the image
    let (w, h) = (40, 30);
    let values: Vec<f32> = (0..w * h).map(|i| (i / w) as f32).collect();
    let g = crate::depth::to_grid(&values, w, h, 16);
    let row = |y: usize| g[y * 16..(y + 1) * 16].iter().sum::<f32>() / 16.0;
    assert!(row(0) > 0.9 && row(15) < 0.1, "top far {}, bottom near {}", row(0), row(15));
    assert!((1..16).all(|y| row(y) <= row(y - 1)), "farther up the image");
}

#[test]
fn lens_blur_by_depth_focuses_at_the_depth_clicked() {
    let mut s = Session::with_demo();
    s.segmenter.dir = Some(std::env::temp_dir().join(format!("lc-no-depth-lens-{}", std::process::id())).join("sam3"));
    let id = s.active().unwrap();
    let e = s.execute("lensBlur.useDepth", &json!({})).unwrap_err().to_string();
    assert!(e.contains("depth"), "says what is missing: {e}");
    assert!(s.develop_of(id).unwrap().lens_blur.depth.is_none() && !s.develop_of(id).unwrap().lens_blur.enabled, "nothing half-made");

    // near at the top, far at the bottom; a Depth Range's map is reused without the model
    let map = SegMask::from_depth(8, &(0..64).map(|i| (i / 8) as f32 / 7.0).collect::<Vec<_>>());
    s.execute("mask.add", &json!({"kind": "depthRange", "depth": map})).unwrap();
    let top = s.execute("lensBlur.useDepth", &json!({"point": [0.5, 0.05]})).unwrap();
    let bottom = s.execute("lensBlur.useDepth", &json!({"point": [0.5, 0.95]})).unwrap();
    let (near, far) = (top["focalDistance"].as_f64().unwrap(), bottom["focalDistance"].as_f64().unwrap());
    assert!(near < far, "the far part focuses farther: {near} vs {far}");
    let b = s.develop_of(id).unwrap().lens_blur.clone();
    assert!(b.enabled && b.amount > 0.0 && b.depth.is_some(), "the blur is on, from the map");
    assert!(s.execute("lensBlur.useDepth", &json!({"point": "middle"})).is_err(), "a point is [x, y]");
    s.execute("lensBlur.noDepth", &json!({})).unwrap();
    assert!(s.develop_of(id).unwrap().lens_blur.depth.is_none());
}

#[test]
fn relight_by_depth_lifts_the_near_part_and_darkens_the_far_part_gradually() {
    let mut s = Session::with_demo();
    s.segmenter.dir = Some(std::env::temp_dir().join(format!("lc-no-depth-relight-{}", std::process::id())).join("sam3"));
    let id = s.active().unwrap();
    let grey = std::sync::Arc::new(lightcraft_raster::Rgb32f::from_fn(32, 32, |_, _| [0.18, 0.18, 0.18]));
    for l in [crate::media::SourceLevel::Thumb, crate::media::SourceLevel::Preview, crate::media::SourceLevel::Full] {
        s.media.insert_with_info(id, l, grey.clone(), lightcraft_pipeline::SourceInfo::default());
    }
    assert!(s.execute("develop.relight", &json!({})).is_err(), "without a depth map or the model it is refused");

    // nearest at the top, farthest at the bottom
    let map = SegMask::from_depth(8, &(0..64).map(|i| (i / 8) as f32 / 7.0).collect::<Vec<_>>());
    s.execute("mask.add", &json!({"kind": "depthRange", "depth": map})).unwrap();
    let rows = |s: &mut Session| {
        let img = s.render_now(id, 32, 32).unwrap().image;
        let row = |y: usize| img.data[y * 32..(y + 1) * 32].iter().map(|p| f64::from(p[1])).sum::<f64>() / 32.0;
        (row(1), row(16), row(30))
    };
    let (top, mid, bottom) = rows(&mut s);
    s.execute("develop.relight", &json!({"near": 0.5, "far": -0.5, "depth": 0.5})).unwrap();
    let (top2, mid2, bottom2) = rows(&mut s);
    assert!(top2 > top + 3.0, "near lighter: {top} → {top2}");
    assert!(bottom2 < bottom - 3.0, "far darker: {bottom} → {bottom2}");
    assert!((mid2 - mid).abs() < (top2 - top).min(bottom - bottom2), "the middle changes less: {mid} → {mid2}");

    s.execute("develop.relight", &json!({"near": 0.3, "far": 0.0})).unwrap();
    let names: Vec<String> = s.develop_of(id).unwrap().masks.iter().map(|m| m.name.clone()).filter(|n| n.starts_with("Relight")).collect();
    assert_eq!(names, ["Relight Near"], "running it again replaces its masks; one with nothing to do is left out");
}
