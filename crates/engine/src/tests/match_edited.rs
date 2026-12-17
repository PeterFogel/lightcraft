//! Match Edited Photos (`develop.matchEdited`): the photos not edited yet follow the most similar
//! edited one, with exposure and white balance fitted to each; and `preset.apply` with
//! `fitExposure`, which gives each photo its own Auto exposure under one look.

use lightcraft_catalog::{Op, PhotoId};
use lightcraft_develop::{DevelopSettings, WbMode, WbScale, WhiteBalance};
use serde_json::json;

use crate::Session;
use crate::media::SourceLevel;

/// A shot: capture time (minutes after 12:00), light gathered (`stops` around 1/125 s, f/4,
/// ISO 400), pixel brightness, camera white and its warmth in the pixels.
pub(super) struct Shot {
    pub(super) minute: u32,
    pub(super) stops: f64,
    pub(super) level: f32,
    pub(super) as_shot: (f64, f64),
}

pub(super) fn shoot(shots: &[Shot]) -> (Session, Vec<PhotoId>) {
    let mut s = Session::with_demo();
    let ids: Vec<PhotoId> = s.visible_cloned().into_iter().take(shots.len()).collect();
    assert_eq!(ids.len(), shots.len(), "the demo library has enough photos");
    for (id, shot) in ids.iter().zip(shots) {
        let mut img = lightcraft_raster::Rgb32f::new(48, 32);
        for (i, px) in img.data.iter_mut().enumerate() {
            let v = shot.level * (0.4 + 1.2 * ((i % 48) as f32 / 48.0));
            *px = [v, v, v];
        }
        let img = std::sync::Arc::new(img);
        let info = lightcraft_pipeline::SourceInfo { raw: true, as_shot_temp: shot.as_shot.0, as_shot_tint: shot.as_shot.1, ..Default::default() };
        s.media.insert_with_info(*id, SourceLevel::Thumb, img.clone(), info.clone());
        s.media.insert_with_info(*id, SourceLevel::Preview, img, info);
        let mut meta = s.catalog.photo(*id).unwrap().meta.clone();
        meta.aperture = Some(4.0);
        meta.iso = Some(400);
        let t = 2f64.powf(shot.stops) / 125.0;
        meta.exposure_time = Some(t);
        meta.shutter = lightcraft_meta::format_exposure_time(t).unwrap_or_default();
        let captured = Some(format!("2026-12-10T{:02}:{:02}:00", 12 + shot.minute / 60, shot.minute % 60));
        s.catalog.apply(Op::Batch { ops: vec![Op::SetMeta { id: *id, meta: Box::new(meta) }, Op::SetCaptured { id: *id, captured }] }).unwrap();
        // every photo starts unedited, from its own camera white
        let d = DevelopSettings {
            wb: WhiteBalance { mode: WbMode::AsShot, temp: shot.as_shot.0, tint: shot.as_shot.1, scale: WbScale::Kelvin },
            ..Default::default()
        };
        set(&mut s, *id, d, "Import");
    }
    (s, ids)
}

pub(super) fn set(s: &mut Session, id: PhotoId, d: DevelopSettings, label: &str) {
    let op = s.develop_op(id, d, label).unwrap();
    s.catalog.apply(op).unwrap();
}

/// Edit photo `id` by hand: `f` on its settings.
fn edit(s: &mut Session, id: PhotoId, f: impl FnOnce(&mut DevelopSettings)) {
    let mut d = (*s.develop_of(id).unwrap()).clone();
    f(&mut d);
    set(s, id, d, "Exposure");
}

pub(super) fn develop(s: &Session, id: PhotoId) -> DevelopSettings {
    (*s.develop_of(id).unwrap()).clone()
}

fn mired(k: f64) -> f64 {
    1e6 / k
}

pub(super) fn select(s: &mut Session, ids: &[PhotoId]) {
    let all: Vec<u64> = ids.iter().map(|i| i.0).collect();
    s.execute("library.select", &json!({"ids": all, "active": ids[0].0})).unwrap();
}

/// The followers get the edited photo's look; one shot a stop darker gets more exposure than the
/// edited photo, one a stop brighter less; crop doesn't travel.
#[test]
fn followers_take_the_look_with_their_own_exposure() {
    let (mut s, ids) = shoot(&[
        Shot { minute: 0, stops: 0.0, level: 0.18, as_shot: (5200.0, 2.0) },
        Shot { minute: 1, stops: -1.0, level: 0.09, as_shot: (5200.0, 2.0) },
        Shot { minute: 2, stops: 1.0, level: 0.36, as_shot: (5200.0, 2.0) },
    ]);
    let (teacher, darker, brighter) = (ids[0], ids[1], ids[2]);
    edit(&mut s, teacher, |d| {
        d.light.exposure = 0.3;
        d.color.saturation = 25.0;
        d.crop.geometry.angle = 4.0;
    });
    select(&mut s, &ids);
    let r = s.execute("develop.matchEdited", &json!({})).unwrap();
    assert_eq!(r["changed"], 2, "{r}");
    let t = develop(&s, teacher);
    for id in [darker, brighter] {
        let d = develop(&s, id);
        assert_eq!(d.color.saturation, t.color.saturation, "the look travels");
        assert!((d.crop.geometry.angle - t.crop.geometry.angle).abs() > 1.0, "the crop stays the photo's own");
    }
    assert!(develop(&s, darker).light.exposure > t.light.exposure + 0.5, "a darker shot is lifted more");
    assert!(develop(&s, brighter).light.exposure < t.light.exposure - 0.5, "a brighter shot is lifted less");
}

/// A photo edited warmer than its camera's white makes the others warmer than theirs, by about
/// as much (in mired), not the same Kelvin.
#[test]
fn white_balance_keeps_the_offset_from_the_camera() {
    let (mut s, ids) = shoot(&[
        Shot { minute: 0, stops: 0.0, level: 0.18, as_shot: (5000.0, 0.0) },
        Shot { minute: 1, stops: 0.0, level: 0.18, as_shot: (3200.0, 0.0) },
    ]);
    let (teacher, indoor) = (ids[0], ids[1]);
    edit(&mut s, teacher, |d| {
        d.wb = WhiteBalance { mode: WbMode::Custom, temp: 5600.0, tint: 6.0, scale: WbScale::Kelvin };
    });
    select(&mut s, &ids);
    s.execute("develop.matchEdited", &json!({})).unwrap();
    let (t, tint) = lightcraft_pipeline::local::effective_wb(&s.source_info(indoor), &develop(&s, indoor));
    let taught = mired(5000.0) - mired(5600.0);
    assert!(t > 3200.0 && t < 5600.0, "warmer than its camera, not the teacher's Kelvin: {t}");
    assert!(((mired(3200.0) - mired(t)) - taught).abs() < 3.0, "the same shift in mired: {t}");
    assert!(tint > 3.0, "the tint shift travels too: {tint}");
}

/// With two edited photos, each other photo follows the one taken closest to it.
#[test]
fn each_photo_follows_the_nearest_edited_one() {
    let (mut s, ids) = shoot(&[
        Shot { minute: 0, stops: 0.0, level: 0.18, as_shot: (5200.0, 0.0) },
        Shot { minute: 90, stops: 0.0, level: 0.18, as_shot: (5200.0, 0.0) },
        Shot { minute: 5, stops: 0.0, level: 0.18, as_shot: (5200.0, 0.0) },
        Shot { minute: 85, stops: 0.0, level: 0.18, as_shot: (5200.0, 0.0) },
    ]);
    edit(&mut s, ids[0], |d| d.color.saturation = -40.0);
    edit(&mut s, ids[1], |d| d.color.saturation = 40.0);
    select(&mut s, &ids);
    s.execute("develop.matchEdited", &json!({})).unwrap();
    assert!(develop(&s, ids[2]).color.saturation < 0.0, "the early shot follows the early edit");
    assert!(develop(&s, ids[3]).color.saturation > 0.0, "the late shot follows the late edit");
}

/// A matched photo doesn't teach; once edited by hand it does, and matching again follows it.
#[test]
fn a_matched_photo_teaches_once_edited_by_hand() {
    let (mut s, ids) = shoot(&[
        Shot { minute: 0, stops: 0.0, level: 0.18, as_shot: (5200.0, 0.0) },
        Shot { minute: 30, stops: 0.0, level: 0.18, as_shot: (5200.0, 0.0) },
        Shot { minute: 31, stops: 0.0, level: 0.18, as_shot: (5200.0, 0.0) },
    ]);
    edit(&mut s, ids[0], |d| d.color.vibrance = 20.0);
    select(&mut s, &ids);
    let r = s.execute("develop.matchEdited", &json!({})).unwrap();
    assert_eq!(r["from"], json!([ids[0].0]));
    // matching again: still only the hand-edited photo teaches
    let r = s.execute("develop.matchEdited", &json!({})).unwrap();
    assert_eq!(r["from"], json!([ids[0].0]), "a matched photo is not a teacher");
    // a hand correction on photo 1 makes it the teacher of its neighbour
    edit(&mut s, ids[1], |d| d.color.vibrance = -30.0);
    s.execute("develop.matchEdited", &json!({})).unwrap();
    assert!(develop(&s, ids[2]).color.vibrance < 0.0, "the corrected photo now teaches the shot next to it");
}

/// Nothing edited yet: the command says what to do instead of changing anything.
#[test]
fn nothing_edited_is_refused() {
    let (mut s, ids) = shoot(&[
        Shot { minute: 0, stops: 0.0, level: 0.18, as_shot: (5200.0, 0.0) },
        Shot { minute: 1, stops: 0.0, level: 0.18, as_shot: (5200.0, 0.0) },
    ]);
    select(&mut s, &ids);
    let before = develop(&s, ids[1]);
    assert!(s.execute("develop.matchEdited", &json!({})).is_err());
    assert_eq!(develop(&s, ids[1]), before);
}

/// A preset with `fitExposure` lifts a dark frame more than a bright one; without it both get the
/// same exposure.
#[test]
fn preset_fit_exposure_follows_each_photo() {
    let (mut s, ids) = shoot(&[
        Shot { minute: 0, stops: 0.0, level: 0.04, as_shot: (5200.0, 0.0) },
        Shot { minute: 1, stops: 0.0, level: 0.4, as_shot: (5200.0, 0.0) },
    ]);
    let preset = s.presets.iter().find(|p| p.settings.pointer("/color/saturation").is_some()).map(|p| p.id.clone()).unwrap();
    select(&mut s, &ids);
    s.execute("preset.apply", &json!({"id": preset})).unwrap();
    assert_eq!(develop(&s, ids[0]).light.exposure, develop(&s, ids[1]).light.exposure);
    s.execute("preset.apply", &json!({"id": preset, "fitExposure": true})).unwrap();
    assert!(develop(&s, ids[0]).light.exposure > develop(&s, ids[1]).light.exposure + 1.0);
}

/// The edited photo's Color Cast correction travels as a distance from what Remove Color Cast would do: a
/// follower under warmer light is pulled cooler than one under the same light, and a deliberate warmth the
/// edited photo kept stays on the neutral one.
#[test]
fn color_cast_is_fitted_to_each_photo() {
    let (mut s, ids) = shoot(&[
        Shot { minute: 0, stops: 0.0, level: 0.18, as_shot: (5200.0, 2.0) },
        Shot { minute: 1, stops: 0.0, level: 0.18, as_shot: (5200.0, 2.0) },
        Shot { minute: 2, stops: 0.0, level: 0.18, as_shot: (5200.0, 2.0) },
    ]);
    let (teacher, same, warmer) = (ids[0], ids[1], ids[2]);
    // the third shot is lamp-lit: warmer pixels under the same camera white
    let mut img = lightcraft_raster::Rgb32f::new(48, 32);
    for (i, px) in img.data.iter_mut().enumerate() {
        let v = 0.18 * (0.4 + 1.2 * ((i % 48) as f32 / 48.0));
        *px = [v * 1.25, v, v * 0.75];
    }
    let img = std::sync::Arc::new(img);
    let info = s.source_info(warmer);
    s.media.insert_with_info(warmer, SourceLevel::Thumb, img.clone(), info.clone());
    s.media.insert_with_info(warmer, SourceLevel::Preview, img, info);
    edit(&mut s, teacher, |d| {
        d.cast.midtones.temp = 20.0;
        d.cast.warm = -30.0;
    });
    select(&mut s, &ids);
    let r = s.execute("develop.matchEdited", &json!({})).unwrap();
    assert_eq!(r["changed"], 2, "{r}");
    assert!(r["matched"].as_array().unwrap().iter().all(|m| m["castFitted"] == true), "{r}");
    let (t, a, b) = (develop(&s, teacher), develop(&s, same), develop(&s, warmer));
    assert_eq!(a.cast.warm, t.cast.warm, "the look travels");
    assert!((a.cast.midtones.temp - t.cast.midtones.temp).abs() <= 2.0, "the same light keeps the same correction: {:?}", a.cast);
    assert!(b.cast.midtones.temp < a.cast.midtones.temp - 10.0, "warmer light is pulled cooler: {:?} vs {:?}", b.cast, a.cast);
}
