//! Color Contrast (`develop.colorContrast`): the chosen colour renders lighter and its opposite
//! darker, through the colour mixer's Luminance sliders.

use lightcraft_raster::Rgb32f;
use serde_json::json;

use crate::Session;
use crate::media::SourceLevel;

/// Left half orange, right half blue.
fn orange_and_blue() -> Rgb32f {
    let mut img = Rgb32f::new(32, 16);
    for (i, px) in img.data.iter_mut().enumerate() {
        *px = if i % 32 < 16 { [0.5, 0.22, 0.06] } else { [0.05, 0.12, 0.45] };
    }
    img
}

/// Mean luma of the left and right halves of the photo's render.
fn halves(s: &mut Session, id: lightcraft_catalog::PhotoId) -> (f64, f64) {
    let img = s.render_now(id, 32, 16).unwrap().image;
    let w = img.width;
    let luma = |px: &[u8; 4]| 0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
    let (mut l, mut r, mut nl, mut nr) = (0.0, 0.0, 0.0, 0.0);
    for (i, px) in img.data.iter().enumerate() {
        if i % w < w / 2 {
            l += luma(px);
            nl += 1.0;
        } else {
            r += luma(px);
            nr += 1.0;
        }
    }
    (l / nl, r / nr)
}

#[test]
fn orange_gets_lighter_and_blue_darker_and_undo_takes_it_back() {
    let mut s = Session::with_demo();
    let id = s.active().unwrap();
    let img = std::sync::Arc::new(orange_and_blue());
    for l in [SourceLevel::Thumb, SourceLevel::Preview, SourceLevel::Full] {
        s.media.insert_with_info(id, l, img.clone(), lightcraft_pipeline::SourceInfo::default());
    }
    let (orange, blue) = halves(&mut s, id);
    s.execute("develop.colorContrast", &json!({"hue": "orange", "amount": 50})).unwrap();
    let (orange2, blue2) = halves(&mut s, id);
    assert!(orange2 > orange + 2.0, "orange lighter: {orange} → {orange2}");
    assert!(blue2 < blue - 1.0, "blue darker: {blue} → {blue2}");
    s.execute("edit.undo", &json!({})).unwrap();
    assert_eq!(halves(&mut s, id), (orange, blue), "one undo takes it back");
    assert!(s.execute("develop.colorContrast", &json!({"hue": "teal"})).is_err(), "an unknown colour is refused");
}
