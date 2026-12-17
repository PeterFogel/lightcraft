//! One-step looks built from masks: Tone Contrast, Enhance Sky and Atmosphere.

use lightcraft_develop::SegMask;
use lightcraft_raster::{Image, Rgb32f};
use serde_json::json;

use crate::Session;
use crate::media::SourceLevel;

fn with_source(img: Rgb32f) -> (Session, lightcraft_catalog::PhotoId) {
    let mut s = Session::with_demo();
    s.segmenter.dir = Some(std::env::temp_dir().join(format!("lc-no-model-looks-{}", std::process::id())).join("sam3"));
    let id = s.active().unwrap();
    let img = std::sync::Arc::new(img);
    for l in [SourceLevel::Thumb, SourceLevel::Preview, SourceLevel::Full] {
        s.media.insert_with_info(id, l, img.clone(), lightcraft_pipeline::SourceInfo::default());
    }
    (s, id)
}

/// The mean absolute difference of the green channel between neighbouring columns, over the
/// rows `ys` (how much the stripes stand out there).
fn stripes(img: &Image<[u8; 4]>, ys: std::ops::Range<usize>, xs: std::ops::Range<usize>) -> f64 {
    let w = img.width;
    let (mut sum, mut n) = (0.0, 0.0);
    for y in ys {
        for x in xs.clone().skip(1) {
            sum += (f64::from(img.data[y * w + x][1]) - f64::from(img.data[y * w + x - 1][1])).abs();
            n += 1.0;
        }
    }
    sum / n
}

fn mean(img: &Image<[u8; 4]>, ys: std::ops::Range<usize>, ch: usize) -> f64 {
    let w = img.width;
    let px: Vec<f64> = ys.flat_map(|y| (0..w).map(move |x| (y, x))).map(|(y, x)| f64::from(img.data[y * w + x][ch])).collect();
    px.iter().sum::<f64>() / px.len() as f64
}

#[test]
fn tone_contrast_lifts_contrast_in_its_band_only() {
    // shadow stripes on the left, highlight stripes on the right (4 px wide)
    let (mut s, id) = with_source(Rgb32f::from_fn(64, 32, |x, _| {
        let on = (x / 4) % 2 == 0;
        if x < 32 {
            if on { [0.03; 3] } else { [0.045; 3] }
        } else if on {
            [0.5; 3]
        } else {
            [0.6; 3]
        }
    }));
    let img = |s: &mut Session| s.render_now(id, 64, 32).unwrap().image;
    let before = img(&mut s);
    s.execute("develop.toneContrast", &json!({"shadows": 80})).unwrap();
    let after = img(&mut s);
    let (dark, dark2) = (stripes(&before, 8..24, 4..28), stripes(&after, 8..24, 4..28));
    let (bright, bright2) = (stripes(&before, 8..24, 36..60), stripes(&after, 8..24, 36..60));
    assert!(dark2 > dark * 1.15, "the shadows' stripes stand out more: {dark} → {dark2}");
    assert!((bright2 - bright).abs() < (dark2 - dark).abs() * 0.3, "the highlights barely move: {bright} → {bright2}");
    let curve = &s.develop_of(id).unwrap().curve.master;
    assert!(curve.first().is_some_and(|p| p.y.abs() < 1e-9) && curve.last().is_some_and(|p| (p.y - 1.0).abs() < 1e-9), "black and white stay");
    // negative flattens the band again
    s.execute("develop.toneContrast", &json!({"shadows": -80})).unwrap();
    let flat = stripes(&img(&mut s), 8..24, 4..28);
    assert!(flat < dark2, "a negative amount takes contrast out: {dark2} → {flat}");
}

#[test]
fn atmosphere_veils_the_distance_and_leaves_the_foreground() {
    // textured grey, far at the top and near at the bottom
    let (mut s, id) = with_source(Rgb32f::from_fn(64, 64, |x, y| if (x / 4 + y / 4) % 2 == 0 { [0.08, 0.1, 0.12] } else { [0.25, 0.28, 0.3] }));
    assert!(s.execute("develop.atmosphere", &json!({})).is_err(), "without a depth map or the model it is refused");
    let map = SegMask::from_depth(8, &(0..64).map(|i| 1.0 - (i / 8) as f32 / 7.0).collect::<Vec<_>>());
    s.execute("mask.add", &json!({"kind": "depthRange", "depth": map})).unwrap();
    let img = |s: &mut Session| s.render_now(id, 64, 64).unwrap().image;
    let before = img(&mut s);
    s.execute("develop.atmosphere", &json!({"amount": 80})).unwrap();
    let after = img(&mut s);
    let (far, far2) = (stripes(&before, 2..10, 0..64), stripes(&after, 2..10, 0..64));
    let (near, near2) = (stripes(&before, 54..62, 0..64), stripes(&after, 54..62, 0..64));
    assert!(far2 < far * 0.85, "the distance loses contrast: {far} → {far2}");
    assert!((near2 - near).abs() < (far - far2) * 0.3, "the foreground keeps it: {near} → {near2}");
    assert!(mean(&after, 2..10, 1) > mean(&before, 2..10, 1), "haze lightens the distance");
}

#[test]
fn enhance_sky_deepens_the_sky_and_not_the_ground() {
    // a pale blue sky over dark ground; the sky farthest in the depth map
    let (mut s, id) = with_source(Rgb32f::from_fn(64, 64, |_, y| if y < 28 { [0.35, 0.45, 0.65] } else { [0.06, 0.05, 0.04] }));
    let map = SegMask::from_depth(8, &(0..64).map(|i| if i / 8 < 4 { 1.0 } else { 0.3 }).collect::<Vec<_>>());
    s.execute("mask.add", &json!({"kind": "depthRange", "depth": map})).unwrap();
    let img = |s: &mut Session| s.render_now(id, 64, 64).unwrap().image;
    let before = img(&mut s);
    let r = s.execute("develop.skyEnhance", &json!({"amount": 80})).unwrap();
    assert_eq!(r["withDepth"], 1, "the sky is kept to the farthest depths");
    let after = img(&mut s);
    let blueness = |img: &Image<[u8; 4]>, ys: std::ops::Range<usize>| mean(img, ys.clone(), 2) - mean(img, ys, 0);
    assert!(blueness(&after, 2..20) > blueness(&before, 2..20) + 2.0, "the sky gets deeper");
    assert!((mean(&after, 40..60, 1) - mean(&before, 40..60, 1)).abs() < 2.0, "the ground is left alone");
    s.execute("develop.skyEnhance", &json!({"amount": 0})).unwrap();
    assert!(s.develop_of(id).unwrap().masks.iter().all(|m| m.name != "Enhance Sky"), "0 removes it");
}
