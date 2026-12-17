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
    // a quarter turn turns the map with the photo (near on the top edge → near on the right edge)
    let depth_at = |s: &Session, x: f64, y: f64| {
        let g = s.develop_of(id).unwrap().lens_blur.depth.clone().unwrap();
        let side = g.side as usize;
        let (cx, cy) = (((x * side as f64) as usize).min(side - 1), ((y * side as f64) as usize).min(side - 1));
        SegMask::depth_of(g.logits().unwrap()[cy * side + cx])
    };
    assert!(depth_at(&s, 0.5, 0.05) < depth_at(&s, 0.5, 0.95), "near at the top before");
    s.execute("photo.rotateRight", &json!({})).unwrap();
    assert!(depth_at(&s, 0.95, 0.5) < depth_at(&s, 0.05, 0.5), "near on the right after a turn to the right");
    s.execute("lensBlur.noDepth", &json!({})).unwrap();
    assert!(s.develop_of(id).unwrap().lens_blur.depth.is_none());
}

#[test]
fn relight_lights_the_side_of_a_form_that_faces_it_and_follows_it() {
    let mut s = Session::with_demo();
    s.segmenter.dir = Some(std::env::temp_dir().join(format!("lc-no-depth-relight-{}", std::process::id())).join("sam3"));
    let id = s.active().unwrap();
    let grey = std::sync::Arc::new(lightcraft_raster::Rgb32f::from_fn(64, 64, |_, _| [0.18, 0.18, 0.18]));
    for l in [crate::media::SourceLevel::Thumb, crate::media::SourceLevel::Preview, crate::media::SourceLevel::Full] {
        s.media.insert_with_info(id, l, grey.clone(), lightcraft_pipeline::SourceInfo::default());
    }
    assert!(s.execute("develop.relight", &json!({"at": [0.5, 0.5]})).is_err(), "without a depth map or the model it is refused");

    // a dome in the middle (nearest at its top), a far wall around it, sky at the top edge
    let side = 48;
    let dome: Vec<f32> = (0..side * side)
        .map(|i| {
            let (x, y) = ((i % side) as f32 / side as f32 - 0.5, (i / side) as f32 / side as f32 - 0.5);
            if y < -0.4 {
                return 1.0;
            }
            let r2 = (x * x + y * y) / 0.09;
            if r2 < 1.0 { 0.6 - 0.6 * (1.0 - r2).sqrt() } else { 0.6 }
        })
        .collect();
    s.execute("mask.add", &json!({"kind": "depthRange", "depth": SegMask::from_depth(side, &dome)})).unwrap();
    let img = |s: &mut Session| s.render_now(id, 64, 64).unwrap().image;
    let at = |img: &lightcraft_raster::Image<[u8; 4]>, x: usize, y: usize| f64::from(img.data[y * 64 + x][1]);
    let before = img(&mut s);
    // a light low on the dome's left
    let r = s.execute("develop.relight", &json!({"at": [0.3, 0.5], "height": 0.1, "warmth": 0, "dim": -0.3})).unwrap();
    let lit = img(&mut s);
    let (left, right) = (at(&lit, 22, 32), at(&lit, 42, 32));
    assert!(left > at(&before, 22, 32) + 3.0, "the side facing the light gets lighter");
    assert!(left > right + 3.0, "the side facing the light is lighter than the side away from it: {left} vs {right}");
    assert!(at(&lit, 32, 1) < at(&before, 32, 1) + 1.0, "the sky gets no light");

    // moved to the right, the sides swap; the ambient follows
    let light = r["light"].as_u64().unwrap();
    s.execute("develop.relight", &json!({"light": light, "at": [0.7, 0.5]})).unwrap();
    let moved = img(&mut s);
    assert!(at(&moved, 42, 32) > at(&moved, 22, 32) + 3.0, "the light moved with it");
    let d = s.develop_of(id).unwrap();
    let ambient = d.masks.iter().find(|m| m.name == "Relight Ambient").unwrap();
    let MaskShape::Light { at: a, .. } = &ambient.components[0].shape else { panic!("the ambient holds the light") };
    assert!(a.x > 0.6, "the ambient's hole moved with the light");

    // hiding the light and showing it again keeps Dim the Rest
    s.execute("mask.visible", &json!({"id": light, "visible": false})).unwrap();
    s.execute("mask.visible", &json!({"id": light, "visible": true})).unwrap();
    let d = s.develop_of(id).unwrap();
    let ambient = d.masks.iter().find(|m| m.name == "Relight Ambient").expect("the ambient stays");
    assert!(!ambient.components.is_empty() && ambient.adjust.exposure < 0.0, "with its hole and its dimming");

    // deleting the light takes the ambient with it
    s.execute("mask.delete", &json!({"id": light})).unwrap();
    assert!(s.develop_of(id).unwrap().masks.iter().all(|m| m.name != "Relight Ambient"), "no ambient without lights");
}
