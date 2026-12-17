//! RAW+JPEG pairs: `library.import`'s `pairRawJpeg`, the `import.pairRawJpeg` preference and
//! `stack.rawJpegPairs` (tiny generated files: a synthetic DNG and a small JPEG).

use std::path::{Path, PathBuf};

use lightcraft_catalog::{MediaKind, PhotoId};
use serde_json::{Value, json};

use crate::Session;

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lc-rawjpeg-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_raw(path: &Path) {
    write_raw_n(path, 0);
}

/// A tiny DNG; `n` makes its bytes differ, so several aren't duplicates of each other.
fn write_raw_n(path: &Path, n: u8) {
    let mut bytes = crate::tests::xmp::synthetic_dng_with(None, lightcraft_meta::Metadata::default());
    bytes.push(n);
    std::fs::write(path, bytes).unwrap();
}

fn write_jpeg(path: &Path, seed: u8) {
    let (w, h) = (32usize, 24usize);
    let data: Vec<[u8; 4]> = (0..w * h).map(|i| [(i % w * 7) as u8, (i / w * 9) as u8, seed, 255]).collect();
    let img = lightcraft_raster::Rgba8 { width: w, height: h, data };
    let bytes = lightcraft_codecs::encode_jpeg(
        &lightcraft_codecs::EncodeImage::rgba8(&img),
        90,
        lightcraft_codecs::ChromaSubsampling::default(),
        &lightcraft_codecs::EncodeMeta::default(),
    )
    .unwrap();
    std::fs::write(path, bytes).unwrap();
}

/// `IMG_0001.DNG` + `img_0001.jpg` (a pair), `IMG_0002.JPG` (alone), and `sub/IMG_0001.JPG` (an
/// export in a subfolder: not the camera's).
fn shoot(tag: &str) -> PathBuf {
    let d = temp_dir(tag);
    write_raw(&d.join("IMG_0001.DNG"));
    write_jpeg(&d.join("img_0001.jpg"), 1);
    write_jpeg(&d.join("IMG_0002.JPG"), 2);
    std::fs::create_dir_all(d.join("sub")).unwrap();
    write_jpeg(&d.join("sub").join("IMG_0001.JPG"), 3);
    d
}

fn id_named(s: &Session, folder: &Path, name: &str) -> PhotoId {
    let want = folder.join(name).to_string_lossy().to_string();
    s.catalog.photos().find(|p| matches!(&p.source, lightcraft_catalog::Source::File { path } if *path == want)).map(|p| p.id).unwrap()
}

fn import(s: &mut Session, dir: &Path, extra: Value) -> Value {
    let mut p = json!({"paths": [dir.to_string_lossy()]});
    if let (Some(p), Some(e)) = (p.as_object_mut(), extra.as_object()) {
        p.extend(e.clone());
    }
    s.execute("library.import", &p).unwrap()
}

#[test]
fn import_with_pairing_stacks_each_pair_as_one_photo_in_one_undo_step() {
    let dir = shoot("import");
    let mut s = Session::new().with_fs();
    let r = import(&mut s, &dir, json!({"pairRawJpeg": true}));
    assert_eq!(r["imported"].as_array().unwrap().len(), 4);
    assert_eq!(r["paired"], 1);
    let raw = id_named(&s, &dir, "IMG_0001.DNG");
    let jpg = id_named(&s, &dir, "img_0001.jpg");
    assert_eq!(s.catalog.photo(raw).unwrap().kind, MediaKind::Raw);
    let st = s.catalog.stack_of(raw).unwrap();
    assert_eq!(st.photos, vec![raw, jpg], "raw on top");
    assert!(st.collapsed);
    assert_eq!(s.catalog.stacks().count(), 1, "the lone JPEG and the subfolder export stay single");
    assert_eq!(s.visible_cloned().len(), 3, "the pair shows as one photo");
    // one undo step takes the whole import back, the stack with it
    assert_eq!(s.undo.len(), 1);
    s.execute("edit.undo", &json!({})).unwrap();
    assert_eq!(s.catalog.len(), 0);
    assert_eq!(s.catalog.stacks().count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn import_without_pairing_keeps_both_files_as_photos() {
    let dir = shoot("off");
    let mut s = Session::new().with_fs();
    let r = import(&mut s, &dir, json!({"pairRawJpeg": false}));
    assert!(r.get("paired").is_none());
    assert_eq!(s.catalog.stacks().count(), 0, "turned off: both files stay photos");
    assert_eq!(s.visible_cloned().len(), 4);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_fork_pairs_by_default() {
    let dir = shoot("fork-default");
    let mut s = Session::new().with_fs();
    let r = import(&mut s, &dir, json!({}));
    assert!(r["paired"].as_u64().is_some_and(|n| n > 0), "{r}");
    assert!(s.visible_cloned().len() < 4, "a pair shows as one photo");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Fujifilm JPEG at `path`: `generation` 0 = written with the shot, 1 = made from the raw later.
fn write_fuji_jpeg(path: &Path, generation: u16) {
    write_jpeg(path, 4);
    let mut bytes = std::fs::read(path).unwrap();
    let app1 = lightcraft_meta::exif_app1_for_tests(generation);
    bytes.splice(2..2, app1);
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn a_jpeg_made_from_the_raw_later_stays_beside_it() {
    let dir = temp_dir("redeveloped");
    write_raw(&dir.join("DSCF0001.DNG"));
    write_fuji_jpeg(&dir.join("DSCF0001.JPG"), 1);
    write_raw_n(&dir.join("DSCF0002.DNG"), 2);
    write_fuji_jpeg(&dir.join("DSCF0002.JPG"), 0);
    let mut s = Session::new().with_fs();
    let r = import(&mut s, &dir, json!({"pairRawJpeg": true}));
    assert_eq!(r["paired"], 1, "only the JPEG taken with its raw pairs: {r}");
    assert!(s.catalog.stack_of(id_named(&s, &dir, "DSCF0001.DNG")).is_none(), "the converted JPEG is a photo of its own");
    assert!(s.catalog.stack_of(id_named(&s, &dir, "DSCF0002.DNG")).is_some());
    // nor does stacking older imports pair it
    let r = s.execute("stack.rawJpegPairs", &json!({"all": true})).unwrap();
    assert_eq!(r["stacks"], 0, "{r}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_named_recipe_labels_its_photos_and_the_search_finds_them() {
    let dir = temp_dir("named-recipe");
    write_fuji_jpeg(&dir.join("DSCF0001.JPG"), 0);
    let mut s = Session::new().with_fs();
    import(&mut s, &dir, json!({}));
    let id = id_named(&s, &dir, "DSCF0001.JPG");
    let find = |s: &Session, text: &str| {
        let f = lightcraft_catalog::Filter { text: text.into(), ..Default::default() };
        s.catalog.query(&f, &Default::default()).len()
    };
    assert_eq!(find(&s, "film:eterna"), 1, "import labels the film simulation");
    assert_eq!(find(&s, "recipe:moody"), 0);
    let r = s.execute("recipe.name", &json!({"name": "Moody", "id": id.0})).unwrap();
    assert_eq!(r["labelled"], 1, "{r}");
    assert_eq!(find(&s, "recipe:moody"), 1);
    assert_eq!(find(&s, "moody"), 1, "plain search finds the name too");
    assert_eq!(s.execute("photo.fujiRecipe", &json!({"id": id.0})).unwrap()["name"], "Moody");
    s.execute("recipe.name", &json!({"name": "Moody", "remove": true})).unwrap();
    assert_eq!(find(&s, "recipe:moody"), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_recipe_profile_goes_on_any_raw_and_stays_with_the_recipe_when_renamed() {
    use crate::cmd::recipe_profile;
    let dir = temp_dir("recipe-profile");
    for n in 1..=3u8 {
        write_raw_n(&dir.join(format!("DSCF000{n}.DNG")), n);
    }
    write_raw_n(&dir.join("DSCF0009.DNG"), 9);
    let mut s = Session::new().with_fs();
    s.open_library(dir.join("lib"), false).unwrap();
    import(&mut s, &dir, json!({}));
    let rows = json!([{"label": "Film simulation", "value": "Classic Chrome"}, {"label": "Clarity", "value": "+2"}]);
    s.execute("recipe.name", &json!({"name": "Portra", "rows": rows})).unwrap();
    // two of the photos were shot with it (as import labels them from the camera's notes)
    let shot: Vec<PhotoId> = ["DSCF0001.DNG", "DSCF0002.DNG"].iter().map(|n| id_named(&s, &dir, n)).collect();
    let label = |s: &mut Session, ids: &[PhotoId]| {
        let ops = ids
            .iter()
            .map(|id| {
                let mut meta = s.catalog.photo(*id).unwrap().meta.clone();
                meta.recipe = "Classic Chrome · Portra".into();
                lightcraft_catalog::Op::SetMeta { id: *id, meta: Box::new(meta) }
            })
            .collect();
        s.commit("label", lightcraft_catalog::Op::Batch { ops }).unwrap();
    };
    label(&mut s, &shot);
    let other = id_named(&s, &dir, "DSCF0009.DNG");
    // too few photos: refused, nothing made
    let e = s.execute("recipe.makeProfile", &json!({"name": "portra"})).unwrap_err().to_string();
    assert!(e.contains("at least"), "{e}");
    let third = id_named(&s, &dir, "DSCF0003.DNG");
    label(&mut s, &[third]);
    assert_eq!(recipe_profile::plan(&s, "portra").unwrap().files.len(), 3);
    // these raws hold no camera JPEG to learn from: said so, not a profile made of nothing
    assert!(s.execute("recipe.makeProfile", &json!({"name": "Portra"})).is_err());
    assert!(s.dcp_profiles.is_empty());
    // no profile yet: applying the recipe says so
    assert!(s.execute("develop.applyRecipe", &json!({"name": "Portra", "ids": [other.0]})).is_err());
    let dcp = |name: &str| lightcraft_raw::dcp::DcpProfile {
        name: name.into(),
        camera_model: "Test".into(),
        color: lightcraft_raw::ColorData {
            illuminant: [21, 0],
            color_matrix: [Some(lightcraft_raw::Mat3([[3.24, -1.54, -0.5], [-0.97, 1.88, 0.04], [0.06, -0.2, 1.06]])), None],
            ..Default::default()
        },
        neutral_tint: None,
    };
    let fitted = |name: &str| recipe_profile::Fitted { name: "Portra".into(), photos: 3, dcp: lightcraft_raw::dcp::write_dcp(&dcp(name)).unwrap() };
    let made = recipe_profile::install(&mut s, fitted("Recipe Portra")).unwrap();
    let profile = made["profile"].as_str().unwrap().to_string();
    let before = s.develop_of(other).unwrap();
    let r = s.execute("develop.applyRecipe", &json!({"name": "Portra", "ids": [other.0]})).unwrap();
    assert_eq!(r["changed"], 1);
    let after = s.develop_of(other).unwrap();
    assert_eq!(after.profile.id, profile, "a raw shot without the recipe takes its profile");
    assert!(after.effects.clarity > before.effects.clarity, "and the clarity a fit can't learn");
    assert_eq!(after.wb, before.wb, "white balance stays");
    // made again: the old profile stays while a photo uses it
    let again = recipe_profile::install(&mut s, fitted("Recipe Portra 2")).unwrap();
    assert_ne!(again["profile"], made["profile"]);
    assert!(s.dcp_profiles.iter().any(|d| d.id == profile));
    // renaming the recipe keeps its profile
    s.execute("recipe.name", &json!({"name": "Portra 400", "rows": rows})).unwrap();
    let names = s.execute("recipe.names", &json!({})).unwrap();
    assert_eq!(names[0]["name"], "Portra 400");
    assert_eq!(names[0]["profile"], again["profile"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deleting_a_pair_takes_its_jpeg_along_and_restoring_brings_both_back_stacked() {
    let dir = shoot("delete-pair");
    let mut s = Session::new().with_fs();
    import(&mut s, &dir, json!({"pairRawJpeg": true}));
    let raw = id_named(&s, &dir, "IMG_0001.DNG");
    let jpg = id_named(&s, &dir, "img_0001.jpg");
    s.execute("photo.delete", &json!({"ids": [raw.0]})).unwrap();
    assert!(s.catalog.photo(jpg).unwrap().deleted, "the camera JPEG doesn't stay behind on its own");
    assert!(!s.visible_cloned().contains(&jpg));
    s.execute("photo.restore", &json!({"ids": [raw.0]})).unwrap();
    assert!(!s.catalog.photo(raw).unwrap().deleted && !s.catalog.photo(jpg).unwrap().deleted);
    assert_eq!(s.catalog.stack_of(raw).map(|st| st.photos.clone()), Some(vec![raw, jpg]), "stacked again");
    s.execute("edit.undo", &json!({})).unwrap();
    assert!(s.catalog.photo(jpg).unwrap().deleted, "one undo step takes the whole restore back");
    // a JPEG kept apart from its raw is deleted on its own
    s.execute("photo.restore", &json!({"ids": [raw.0]})).unwrap();
    s.execute("library.select", &json!({"ids": [raw.0]})).unwrap();
    s.execute("stack.ungroup", &json!({"ids": [raw.0]})).unwrap();
    s.execute("photo.delete", &json!({"ids": [raw.0]})).unwrap();
    assert!(!s.catalog.photo(jpg).unwrap().deleted);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_unedited_raw_exports_from_its_camera_jpeg() {
    use crate::export::{ExportOptions, export_photo};
    let dir = shoot("export-camera-jpeg");
    let mut s = Session::new().with_fs();
    import(&mut s, &dir, json!({"pairRawJpeg": true}));
    let raw = id_named(&s, &dir, "IMG_0001.DNG");
    let px = |b: &[u8]| lightcraft_codecs::decode(b, Default::default()).unwrap().image.data;
    let distance = |a: &[[f32; 3]], b: &[[f32; 3]]| {
        a.iter().zip(b).flat_map(|(x, y)| (0..3).map(move |c| (x[c] - y[c]).abs())).sum::<f32>() / a.len().max(1) as f32
    };
    let camera = px(&std::fs::read(dir.join("img_0001.jpg")).unwrap());
    let opts = |on: bool| ExportOptions::from_json(&json!({"format": "jpeg", "quality": 100, "cameraJpeg": on}));
    let from_jpeg = export_photo(&mut s, raw, &opts(true), 1).unwrap();
    let from_raw = export_photo(&mut s, raw, &opts(false), 1).unwrap();
    assert!(from_jpeg.file_name.starts_with("IMG_0001"), "named after the raw: {}", from_jpeg.file_name);
    assert!(distance(&px(&from_jpeg.bytes), &camera) < distance(&px(&from_raw.bytes), &camera), "the camera JPEG went out");
    // an edited raw exports its edits
    s.execute("library.select", &json!({"ids": [raw.0]})).unwrap();
    s.execute("develop.set", &json!({"control": "light.exposure", "value": 1.0})).unwrap();
    let edited = export_photo(&mut s, raw, &opts(true), 1).unwrap();
    assert!(distance(&px(&edited.bytes), &camera) > distance(&px(&from_jpeg.bytes), &camera));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_library_preference_is_the_imports_default() {
    let dir = shoot("pref");
    let mut s = Session::new().with_fs();
    let prefs = s.execute("library.preferences", &json!({"import": {"pairRawJpeg": true}})).unwrap();
    assert_eq!(prefs["import"]["pairRawJpeg"], true);
    let r = import(&mut s, &dir, json!({}));
    assert_eq!(r["paired"], 1);
    // an explicit param wins over the preference
    let dir2 = shoot("pref-off");
    let r = import(&mut s, &dir2, json!({"pairRawJpeg": false}));
    assert!(r.get("paired").is_none());
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn a_jpeg_imported_after_its_raw_joins_it() {
    let dir = temp_dir("later");
    write_raw(&dir.join("DSC_0001.DNG"));
    let mut s = Session::new().with_fs();
    import(&mut s, &dir.join("DSC_0001.DNG"), json!({"pairRawJpeg": true}));
    write_jpeg(&dir.join("DSC_0001.JPG"), 4);
    let r = import(&mut s, &dir.join("DSC_0001.JPG"), json!({"pairRawJpeg": true}));
    assert_eq!(r["paired"], 1);
    let raw = id_named(&s, &dir, "DSC_0001.DNG");
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos.len(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stack_raw_jpeg_pairs_fixes_a_library_imported_before() {
    let dir = shoot("command");
    let mut s = Session::new().with_fs();
    import(&mut s, &dir, json!({"pairRawJpeg": false}));
    let raw = id_named(&s, &dir, "IMG_0001.DNG");
    let jpg = id_named(&s, &dir, "img_0001.jpg");
    let undo0 = s.undo.len();
    let pre = s.execute("stack.rawJpegPairs", &json!({"all": true, "preview": true})).unwrap();
    assert_eq!(pre, json!({"stacks": 1, "photos": 2}));
    assert_eq!(s.catalog.stacks().count(), 0, "preview changes nothing");
    let r = s.execute("stack.rawJpegPairs", &json!({"all": true})).unwrap();
    assert_eq!(r["stacks"], 1);
    assert_eq!(s.catalog.stack_of(jpg).unwrap().photos, vec![raw, jpg]);
    assert_eq!(s.undo.len(), undo0 + 1, "one undo step");
    // running it again finds nothing new
    assert_eq!(s.execute("stack.rawJpegPairs", &json!({"all": true})).unwrap()["stacks"], 0);
    assert_eq!(s.undo.len(), undo0 + 1);
    s.execute("edit.undo", &json!({})).unwrap();
    assert_eq!(s.catalog.stacks().count(), 0);
    // by id: only the named photos' pairs
    let lone = id_named(&s, &dir, "IMG_0002.JPG");
    assert_eq!(s.execute("stack.rawJpegPairs", &json!({"ids": [lone.0]})).unwrap()["stacks"], 0);
    assert_eq!(s.execute("stack.rawJpegPairs", &json!({"ids": [jpg.0]})).unwrap()["stacks"], 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_preview_only_raw_puts_its_jpeg_on_top() {
    let dir = shoot("preview-only");
    let mut s = Session::new().with_fs();
    import(&mut s, &dir, json!({"pairRawJpeg": false}));
    let raw = id_named(&s, &dir, "IMG_0001.DNG");
    let jpg = id_named(&s, &dir, "img_0001.jpg");
    // as a Nikon High Efficiency NEF this build cannot decode is recorded
    let mut p = lightcraft_catalog::Photo::clone(s.catalog.photo(raw).unwrap());
    p.set_preview_only(Some("High Efficiency NEF".into()));
    s.catalog.apply(lightcraft_catalog::Op::RemovePhoto { id: raw }).unwrap();
    s.catalog.apply(lightcraft_catalog::Op::AddPhoto { photo: Box::new(p) }).unwrap();
    s.execute("stack.rawJpegPairs", &json!({"all": true})).unwrap();
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos, vec![jpg, raw]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A raw container this build can't decode (a CRW: its magic, then a JPEG), so it imports as
/// preview only, as a Nikon High Efficiency NEF does.
fn write_undecodable_raw(path: &Path) {
    use lightcraft_codecs::{ChromaSubsampling, EncodeImage, EncodeMeta, Samples, encode_jpeg};
    let px: Vec<u8> = (0..40 * 30).flat_map(|i| [(i % 251) as u8, 128, 200]).collect();
    let jpeg = encode_jpeg(&EncodeImage::new(40, 30, 3, Samples::U8(&px)), 90, ChromaSubsampling::S444, &EncodeMeta::default()).unwrap();
    std::fs::write(path, [&b"II\x1a\0\0\0HEAPCCDR"[..], &[0x11u8; 64][..], &jpeg].concat()).unwrap();
}

#[test]
fn importing_an_undecodable_raw_puts_its_jpeg_on_top() {
    let dir = temp_dir("undecodable");
    write_undecodable_raw(&dir.join("CRW_0001.CRW"));
    write_jpeg(&dir.join("CRW_0001.JPG"), 5);
    let mut s = Session::new().with_fs();
    let r = import(&mut s, &dir, json!({"pairRawJpeg": true}));
    assert_eq!(r["paired"], 1, "{r}");
    let raw = id_named(&s, &dir, "CRW_0001.CRW");
    let jpg = id_named(&s, &dir, "CRW_0001.JPG");
    let p = s.catalog.photo(raw).unwrap();
    assert!(p.kind == MediaKind::Raw && p.preview_only.is_some(), "{p:?}");
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos, vec![jpg, raw], "the camera JPEG is the photo shown");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn batches_of_one_import_pair_across_batches_and_merge_into_one_undo_step() {
    let dir = temp_dir("batches");
    for i in 1..=3u8 {
        write_raw_n(&dir.join(format!("DSC_000{i}.DNG")), i);
        write_jpeg(&dir.join(format!("DSC_000{i}.JPG")), i);
    }
    let mut s = Session::new().with_fs();
    let undo0 = s.undo.len();
    let opts = crate::import::ImportOptions { pair_raw_jpeg: true, ..Default::default() };
    let mut job = crate::import::ImportJob::new(&mut s, opts).unwrap();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    // the app's import task: a batch at a time, each raw and its JPEG in different batches
    let p = |n: &str| dir.join(n).to_string_lossy().to_string();
    let batches =
        [vec![p("DSC_0001.DNG"), p("DSC_0002.DNG")], vec![p("DSC_0001.JPG"), p("DSC_0003.DNG")], vec![p("DSC_0002.JPG"), p("DSC_0003.JPG")]];
    let mut paired = 0;
    for b in batches {
        let prepared = job.prepare_files(b, &cancel);
        paired += crate::import::commit_prepared(&mut s, &job.opts, job.now(), prepared).unwrap().paired;
    }
    assert_eq!(paired, 3);
    assert_eq!(s.catalog.stacks().count(), 3);
    s.merge_undo(s.undo.len() - undo0, "Add 6 Photos");
    assert_eq!(s.undo.len(), undo0 + 1);
    s.execute("edit.undo", &json!({})).unwrap();
    assert_eq!((s.catalog.len(), s.catalog.stacks().count()), (0, 0));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn synchronize_folder_follows_the_preference() {
    let dir = temp_dir("sync");
    write_raw(&dir.join("DSC_0001.DNG"));
    let mut s = Session::new().with_fs();
    import(&mut s, &dir, json!({}));
    write_jpeg(&dir.join("DSC_0001.JPG"), 6);
    s.execute("library.preferences", &json!({"import": {"pairRawJpeg": true}})).unwrap();
    let r = s.execute("folder.synchronize", &json!({"path": dir.to_string_lossy()})).unwrap();
    assert_eq!((r["imported"].as_u64(), r["paired"].as_u64()), (Some(1), Some(1)), "{r}");
    let raw = id_named(&s, &dir, "DSC_0001.DNG");
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos.len(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn copy_import_pairs_when_names_are_kept_and_not_when_a_sequence_renames_them() {
    let base = temp_dir("copy");
    let src = base.join("card");
    std::fs::create_dir_all(&src).unwrap();
    write_raw(&src.join("DSC_0001.DNG"));
    write_jpeg(&src.join("DSC_0001.JPG"), 7);
    let mut s = Session::new().with_fs();
    s.open_library(base.join("library"), false).unwrap();
    let copy = |s: &mut Session, dest: &str, rename: Option<&str>| {
        let mut p = json!({"mode": "copy", "destination": base.join(dest).to_string_lossy(), "organize": "flat", "pairRawJpeg": true});
        if let Some(r) = rename {
            p["rename"] = json!(r);
        }
        import(s, &src, p)
    };
    // names kept (also with a template that keeps {name}): the copies pair
    assert_eq!(copy(&mut s, "kept", None)["paired"], 1);
    s.execute("edit.undo", &json!({})).unwrap();
    assert_eq!(copy(&mut s, "named", Some("trip_{name}"))["paired"], 1);
    s.execute("edit.undo", &json!({})).unwrap();
    // a numbering template gives the two files different names: they stay apart (documented)
    let r = copy(&mut s, "numbered", Some("trip_{seq:3}"));
    assert!(r.get("paired").is_none(), "{r}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn reload_puts_the_right_photo_on_top_of_a_pair() {
    let dir = temp_dir("recheck");
    write_raw(&dir.join("DSC_0001.DNG"));
    write_jpeg(&dir.join("DSC_0001.JPG"), 8);
    let mut s = Session::new().with_fs();
    import(&mut s, &dir, json!({"pairRawJpeg": false}));
    let raw = id_named(&s, &dir, "DSC_0001.DNG");
    let jpg = id_named(&s, &dir, "DSC_0001.JPG");
    // the library thought the raw was preview only when the pair was stacked
    let p = lightcraft_catalog::Photo::clone(s.catalog.photo(raw).unwrap());
    s.catalog
        .apply(lightcraft_catalog::Op::SetContent {
            id: raw,
            width: p.width,
            height: p.height,
            file_size: p.file_size,
            content_hash: p.content_hash.clone(),
            preview_only: Some("not decoded by an older build".into()),
            preview_checked: "0.0.1".into(),
        })
        .unwrap();
    s.execute("stack.rawJpegPairs", &json!({"all": true})).unwrap();
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos, vec![jpg, raw]);
    // the recheck after an update finds the raw decodes: the raw goes on top
    let r = s.execute("library.recheckPreviewOnly", &json!({"all": true})).unwrap();
    assert_eq!(r["cleared"], json!([raw.0]), "{r}");
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos, vec![raw, jpg]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A collapsed pair with the raw marked preview only, stacked with the JPEG on top.
fn pair_with_preview_only_raw(tag: &str) -> (Session, PathBuf, PhotoId, PhotoId) {
    let dir = temp_dir(tag);
    write_raw(&dir.join("DSC_0001.DNG"));
    write_jpeg(&dir.join("DSC_0001.JPG"), 9);
    let mut s = Session::new().with_fs();
    import(&mut s, &dir, json!({"pairRawJpeg": false}));
    let raw = id_named(&s, &dir, "DSC_0001.DNG");
    let jpg = id_named(&s, &dir, "DSC_0001.JPG");
    let p = lightcraft_catalog::Photo::clone(s.catalog.photo(raw).unwrap());
    s.catalog
        .apply(lightcraft_catalog::Op::SetContent {
            id: raw,
            width: p.width,
            height: p.height,
            file_size: p.file_size,
            content_hash: p.content_hash.clone(),
            preview_only: Some("not decoded by an older build".into()),
            preview_checked: "0.0.1".into(),
        })
        .unwrap();
    s.execute("stack.rawJpegPairs", &json!({"all": true})).unwrap();
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos, vec![jpg, raw]);
    (s, dir, raw, jpg)
}

#[test]
fn a_retop_moves_the_active_photo_to_the_new_top() {
    let (mut s, dir, raw, jpg) = pair_with_preview_only_raw("retop-active");
    s.selection = crate::Selection::single(jpg);
    s.execute("library.recheckPreviewOnly", &json!({"all": true})).unwrap();
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos, vec![raw, jpg]);
    // the JPEG is hidden in the collapsed stack now: the active photo is the one the grid shows
    assert_eq!(s.selection.active, Some(raw));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_reload_that_only_changes_the_file_keeps_the_top_the_user_chose() {
    let dir = temp_dir("keep-top");
    write_raw(&dir.join("DSC_0001.DNG"));
    write_jpeg(&dir.join("DSC_0001.JPG"), 10);
    let mut s = Session::new().with_fs();
    import(&mut s, &dir, json!({"pairRawJpeg": true}));
    let raw = id_named(&s, &dir, "DSC_0001.DNG");
    let jpg = id_named(&s, &dir, "DSC_0001.JPG");
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos, vec![raw, jpg]);
    s.selection = crate::Selection::single(jpg);
    s.execute("stack.setTop", &json!({"id": jpg.0})).unwrap();
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos, vec![jpg, raw]);
    // the raw is saved again (new bytes) but still decodes: the user's top stays
    write_raw_n(&dir.join("DSC_0001.DNG"), 9);
    let r = s.execute("photo.reload", &json!({"ids": [raw.0]})).unwrap();
    assert_eq!(r["reloaded"], json!([raw.0]), "{r}");
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos, vec![jpg, raw]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stacking_a_selected_pair_leaves_only_the_visible_photo_selected() {
    let dir = temp_dir("pair-selection");
    write_raw(&dir.join("DSC_0001.DNG"));
    write_jpeg(&dir.join("DSC_0001.JPG"), 11);
    write_jpeg(&dir.join("DSC_0002.JPG"), 12);
    let mut s = Session::new().with_fs();
    import(&mut s, &dir, json!({"pairRawJpeg": false}));
    let raw = id_named(&s, &dir, "DSC_0001.DNG");
    let jpg = id_named(&s, &dir, "DSC_0001.JPG");
    let other = id_named(&s, &dir, "DSC_0002.JPG");
    s.selection = crate::Selection { ids: vec![jpg, raw, other], active: Some(jpg) };
    assert_eq!(s.execute("stack.rawJpegPairs", &json!({})).unwrap()["stacks"], 1);
    // the JPEG is hidden under the raw now: an edit with Auto Sync must not reach it
    assert_eq!(s.selection.ids, vec![raw, other]);
    assert_eq!(s.selection.active, Some(raw));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_raw_synchronized_next_to_the_active_jpeg_takes_its_place_in_the_selection() {
    let dir = temp_dir("sync-selection");
    write_jpeg(&dir.join("DSC_0001.JPG"), 13);
    let mut s = Session::new().with_fs();
    import(&mut s, &dir, json!({}));
    let jpg = id_named(&s, &dir, "DSC_0001.JPG");
    s.selection = crate::Selection::single(jpg);
    write_raw(&dir.join("DSC_0001.DNG"));
    s.execute("library.preferences", &json!({"import": {"pairRawJpeg": true}})).unwrap();
    let r = s.execute("folder.synchronize", &json!({"path": dir.to_string_lossy()})).unwrap();
    assert_eq!(r["paired"], 1, "{r}");
    let raw = id_named(&s, &dir, "DSC_0001.DNG");
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos, vec![raw, jpg]);
    // the JPEG is hidden under the raw: edits go to the photo the grid shows
    assert_eq!((s.selection.ids.clone(), s.selection.active), (vec![raw], Some(raw)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_import_that_lists_the_jpeg_first_selects_the_raw_on_top() {
    let dir = temp_dir("jpeg-first");
    write_jpeg(&dir.join("DSC_0001.JPG"), 14);
    write_raw(&dir.join("DSC_0001.DNG"));
    let mut s = Session::new().with_fs();
    let paths = [dir.join("DSC_0001.JPG"), dir.join("DSC_0001.DNG")].map(|p| p.to_string_lossy().to_string());
    let r = s.execute("library.import", &json!({"paths": paths, "pairRawJpeg": true})).unwrap();
    assert_eq!(r["paired"], 1, "{r}");
    let raw = id_named(&s, &dir, "DSC_0001.DNG");
    let jpg = id_named(&s, &dir, "DSC_0001.JPG");
    assert_eq!(s.catalog.stack_of(raw).unwrap().photos, vec![raw, jpg]);
    assert_eq!((s.selection.ids.clone(), s.selection.active), (vec![raw], Some(raw)));
    let _ = std::fs::remove_dir_all(&dir);
}
