//! Match Colors (`develop.matchColors`): the selected photos take the reference photo's colours
//! through their own Color Grading wheels and colour mixer.

use lightcraft_catalog::PhotoId;
use lightcraft_raster::Rgb32f;
use serde_json::{Value, json};

use crate::Session;
use crate::media::SourceLevel;

/// A grey ramp (dark to light) whose dark half is tinted by `shadow_tint` (added to R, taken from
/// B), with a patch of `patch` colour in its middle.
fn picture(shadow_tint: f32, patch: [f32; 3]) -> Rgb32f {
    let (w, h) = (64, 48);
    let mut img = Rgb32f::new(w, h);
    for (i, px) in img.data.iter_mut().enumerate() {
        let (x, y) = (i % w, i / w);
        let v = 0.02 + 0.9 * (x as f32 / w as f32).powi(2);
        let t = if x < w / 2 { shadow_tint * v } else { 0.0 };
        *px = [v + t, v, (v - t).max(0.0)];
        if (24..40).contains(&x) && (16..32).contains(&y) {
            *px = patch;
        }
    }
    img
}

fn library(pictures: Vec<Rgb32f>) -> (Session, Vec<PhotoId>) {
    let mut s = Session::with_demo();
    let ids: Vec<PhotoId> = s.visible_cloned().into_iter().take(pictures.len()).collect();
    assert_eq!(ids.len(), pictures.len(), "the demo library has enough photos");
    for (id, img) in ids.iter().zip(pictures) {
        let img = std::sync::Arc::new(img);
        let info = lightcraft_pipeline::SourceInfo::default();
        s.media.insert_with_info(*id, SourceLevel::Thumb, img.clone(), info.clone());
        s.media.insert_with_info(*id, SourceLevel::Preview, img, info);
    }
    (s, ids)
}

fn run(s: &mut Session, reference: PhotoId, targets: &[PhotoId], extra: Value) -> Value {
    let all: Vec<u64> = std::iter::once(reference).chain(targets.iter().copied()).map(|i| i.0).collect();
    s.execute("library.select", &json!({"ids": all, "active": reference.0})).unwrap();
    let mut p = json!({});
    if let (Some(p), Some(e)) = (p.as_object_mut(), extra.as_object()) {
        p.extend(e.clone());
    }
    s.execute("develop.matchColors", &p).unwrap()
}

fn distance(r: &Value, id: PhotoId) -> (f64, f64) {
    let m = r["matched"].as_array().unwrap().iter().find(|m| m["id"] == id.0).expect("the photo was matched");
    (m["before"].as_f64().unwrap(), m["after"].as_f64().unwrap())
}

/// A neutral photo with a dull red takes a warm-shadowed reference's cast and its stronger red:
/// its colours end much nearer the reference's, the shadow wheel moves and red gets more saturated.
#[test]
fn a_photo_takes_the_reference_cast_and_saturation() {
    let (mut s, ids) = library(vec![picture(0.35, [0.6, 0.06, 0.05]), picture(0.0, [0.3, 0.15, 0.14])]);
    let r = run(&mut s, ids[0], &ids[1..], json!({}));
    assert_eq!(r["changed"], 1, "{r}");
    let (before, after) = distance(&r, ids[1]);
    assert!(after < before * 0.8, "colours come nearer the reference: {before} → {after}");
    let d = s.develop_of(ids[1]).unwrap();
    assert!(d.grading.shadows.sat > 0.0, "the shadows take a colour: {:?}", d.grading.shadows);
    assert!(d.mixer.red.sat > 0.0, "red gets more saturated: {:?}", d.mixer.red);
}

/// The reference keeps its settings, a colour only the target has is left alone, and the whole
/// match is one undo step; `amount` scales the moves.
#[test]
fn the_reference_and_unshared_colours_stay() {
    let pics = || vec![picture(0.35, [0.6, 0.06, 0.05]), picture(0.0, [0.05, 0.4, 0.06])];
    let (mut s, ids) = library(pics());
    let reference_before = s.develop_of(ids[0]).unwrap();
    run(&mut s, ids[0], &ids[1..], json!({}));
    assert_eq!(s.develop_of(ids[0]).unwrap(), reference_before, "the reference is not changed");
    let d = s.develop_of(ids[1]).unwrap();
    assert_eq!(d.mixer.green, Default::default(), "green, which the reference lacks, stays");
    let full = d.grading.shadows.sat;
    assert!(full > 0.0);
    s.execute("edit.undo", &json!({})).unwrap();
    assert_eq!(s.develop_of(ids[1]).unwrap().grading.shadows.sat, 0.0, "one undo takes it all back");

    let (mut s, ids) = library(pics());
    run(&mut s, ids[0], &ids[1..], json!({"amount": 50}));
    let half = s.develop_of(ids[1]).unwrap().grading.shadows.sat;
    assert!(half > 0.0 && half < full, "half the amount moves less: {half} vs {full}");
}
