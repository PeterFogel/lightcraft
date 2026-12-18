//! Fork: zoomed in on a raw of a RAW+JPEG pair, pointing at its JPEG tag shows the camera JPEG as
//! sharp as the raw: a window render of the JPEG at the zoom's scale, not its whole-frame render
//! magnified (the JPEG looked soft next to the raw).

use std::time::Duration;

use lightcraft_catalog::{MediaKind, Op, Photo, PhotoId, Source};
use serde_json::json;

use crate::headless::Headless;
use crate::render::Slot;
use crate::{LightcraftApp, Services};

const T: Duration = Duration::from_secs(20);
const SETTLE: Duration = Duration::from_secs(120);
const W: usize = 3000;
const H: usize = 2000;

/// A folder with a 3000 × 2000 camera JPEG `IMG_0001.JPG`, and a library holding it with its raw
/// `IMG_0001.DNG` (catalog only: the tag and the JPEG's renders don't read the raw), stacked as a
/// pair, the raw active.
fn pair(dir: &std::path::Path) -> (LightcraftApp, PhotoId, PhotoId) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    // fine detail everywhere: a magnified render of it is visibly soft
    let data: Vec<[u8; 4]> = (0..W * H)
        .map(|i| {
            let (x, y) = (i % W, i / W);
            let v = if (x / 2 + y / 3) % 2 == 0 { 40 } else { 210 };
            [v, (v as usize * (x % 7 + 1) / 7) as u8, 128, 255]
        })
        .collect();
    let img = lightcraft_raster::Rgba8 { width: W, height: H, data };
    let jpeg = lightcraft_codecs::encode_jpeg(
        &lightcraft_codecs::EncodeImage::rgba8(&img),
        92,
        lightcraft_codecs::ChromaSubsampling::default(),
        &lightcraft_codecs::EncodeMeta::default(),
    )
    .unwrap();
    std::fs::write(dir.join("IMG_0001.JPG"), jpeg).unwrap();
    let mut session = lightcraft_engine::Session::new().with_fs();
    let mut add = |name: &str, format: &str, kind: MediaKind| {
        let id = session.catalog.alloc_photo_id();
        let path = dir.join(name).to_string_lossy().into_owned();
        let mut photo = Photo::new(id, Source::File { path }, name, format, W as u32, H as u32, "2026-12-01T10:00:00");
        photo.kind = kind;
        session.catalog.apply(Op::AddPhoto { photo: Box::new(photo) }).unwrap();
        id
    };
    let raw = add("IMG_0001.DNG", "DNG", MediaKind::Raw);
    let jpeg = add("IMG_0001.JPG", "JPEG", MediaKind::Image);
    let r = session.execute("stack.rawJpegPairs", &json!({"all": true})).unwrap();
    assert_eq!(r["stacks"], 1, "{r}");
    session.selection = lightcraft_engine::Selection::single(raw);
    (LightcraftApp::new(session, Services { png: None, ..Default::default() }), raw, jpeg)
}

#[test]
fn zoomed_in_the_camera_jpeg_gets_its_own_window_render() {
    let dir = std::env::temp_dir().join(format!("lc-ui-rawjpeg-zoom-{}", std::process::id()));
    let (app, raw, jpeg) = pair(&dir);
    let mut h = Headless::new(app, [1000.0, 700.0], 1.0);
    assert_eq!(h.request("ui.set", json!({"view": "detail"}), T)["ok"], true);
    assert_eq!(
        h.request("engine.execute", json!({"command": "view.navigate", "params": {"zoom": {"percent": 100}, "pan": [0.5, 0.5]}}), T)["ok"],
        true
    );
    h.settle(SETTLE);
    assert_eq!(h.app.session.active(), Some(raw));
    let r = h.request("ui.hoverWidget", json!({"id": "loupe:cameraJpeg"}), T);
    assert_eq!(r["ok"], true, "{r}");
    h.step_until(SETTLE, |h| {
        h.app.loupe_shown.map(|l| l.1) == Some("hover") && h.app.renderer.textures.get(&Slot::HoverRegion).is_some_and(|t| t.photo == jpeg)
    });
    assert_eq!(h.app.loupe_shown.map(|l| l.1), Some("hover"), "the JPEG is shown");
    let whole = h.app.renderer.textures.get(&Slot::Hover).expect("the JPEG's whole frame").size;
    let window = h.app.renderer.textures.get(&Slot::HoverRegion).filter(|t| t.photo == jpeg).expect("the JPEG's window render").size;
    // at 100 % the window holds the canvas' part of the frame at full scale: more pixels across
    // than the whole frame's render spends on that part
    let part_of_whole = whole[0] as f32 * 1000.0 / W as f32;
    assert!(window[0] as f32 > part_of_whole * 1.5, "window {window:?} vs whole frame {whole:?}");
    // the pointer leaves the tag: the JPEG's window goes, the raw's is still asked for
    let r = h.request("ui.move", json!({"x": 500.0, "y": 300.0}), T);
    assert_eq!(r["ok"], true, "{r}");
    h.step();
    h.step();
    assert!(!h.app.renderer.textures.contains_key(&Slot::HoverRegion), "the JPEG's window is released");
    assert!(h.app.region_view.is_some_and(|v| v.photo == raw), "the raw keeps its window");
    drop(h);
    let _ = std::fs::remove_dir_all(&dir);
}
