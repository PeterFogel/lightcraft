//! My Style (`style.learn`, `style.apply`): a style learned from the photos edited by hand,
//! proposed for new ones as each photo's own Auto Settings plus the predicted difference.

use lightcraft_catalog::PhotoId;
use lightcraft_develop::DevelopSettings;
use serde_json::json;

use super::match_edited::{Shot, develop, select, set, shoot};
use crate::Session;
use crate::media::SourceLevel;

/// Auto Settings' (exposure, contrast) for photo `id` with its own settings.
fn auto_of(s: &mut Session, id: PhotoId) -> (f64, f64) {
    let img = s.source_now(id, SourceLevel::Thumb).unwrap();
    let info = s.source_info(id);
    let a = lightcraft_pipeline::auto::auto_tone(&img, &info, &develop(s, id));
    (a.exposure, a.contrast)
}

fn shots(levels: &[f32]) -> Vec<Shot> {
    levels.iter().enumerate().map(|(i, l)| Shot { minute: 7 * i as u32, stops: 0.0, level: *l, as_shot: (5200.0, 4.0) }).collect()
}

/// The user brightens dark scenes past Auto and keeps bright ones darker than Auto, always adds
/// contrast and clarity: a new dark photo gets more exposure than its Auto, a new bright one less,
/// both the contrast and clarity; at amount 0 a photo gets Auto alone.
#[test]
fn a_new_photo_gets_its_auto_plus_the_difference_the_users_edits_predict() {
    let teach = [0.03, 0.035, 0.04, 0.05, 0.06, 0.07, 0.08, 0.25, 0.28, 0.3, 0.35, 0.4, 0.42, 0.45];
    let mut levels = teach.to_vec();
    levels.extend([0.045, 0.38]);
    let (mut s, ids) = shoot(&shots(&levels));
    let (teachers, new) = ids.split_at(teach.len());
    for (id, level) in teachers.iter().zip(teach) {
        let (exp, con) = auto_of(&mut s, *id);
        let mut d: DevelopSettings = develop(&s, *id);
        d.light.exposure = exp + if level < 0.1 { 0.6 } else { -0.4 };
        d.light.contrast = con + 30.0;
        d.effects.clarity = 20.0;
        set(&mut s, *id, d, "Exposure");
    }
    let all: Vec<u64> = ids.iter().map(|i| i.0).collect();
    let learned = s.execute("style.learn", &json!({"ids": all})).unwrap();
    assert_eq!(learned["samples"], json!(teach.len()), "{learned}");
    let contrast = learned["quality"].as_array().unwrap().iter().find(|q| q["slider"] == "light.contrast").unwrap().clone();
    assert!(contrast["error"].as_f64().unwrap() < contrast["errorAuto"].as_f64().unwrap(), "beats Auto alone on the user's own edits: {contrast}");

    let (dark, bright) = (new[0], new[1]);
    let (auto_dark, auto_bright) = (auto_of(&mut s, dark), auto_of(&mut s, bright));
    select(&mut s, new);
    let r = s.execute("style.apply", &json!({})).unwrap();
    assert_eq!(r["changed"], json!(2), "{r}");
    let (d, b) = (develop(&s, dark), develop(&s, bright));
    assert!(d.light.exposure > auto_dark.0 + 0.2, "a dark scene brighter than its Auto: {} vs {}", d.light.exposure, auto_dark.0);
    assert!(b.light.exposure < auto_bright.0 - 0.1, "a bright scene darker than its Auto: {} vs {}", b.light.exposure, auto_bright.0);
    for (x, auto) in [(&d, auto_dark), (&b, auto_bright)] {
        assert!(x.light.contrast > auto.1 + 15.0, "more contrast than Auto: {} vs {}", x.light.contrast, auto.1);
        assert!(x.effects.clarity > 10.0, "the user's clarity: {}", x.effects.clarity);
    }
    assert_eq!(s.undo_label(), Some(crate::cmd::my_style::LABEL), "one undo step");

    // a photo set by My Style doesn't teach it; amount 0 is Auto alone
    let again = s.execute("style.learn", &json!({"ids": all})).unwrap();
    assert_eq!(again["samples"], json!(teach.len()));
    s.execute("style.apply", &json!({"ids": [dark.0], "amount": 0})).unwrap();
    let auto_now = auto_of(&mut s, dark);
    assert!((develop(&s, dark).light.contrast - auto_now.1).abs() < 1.0, "amount 0: Auto's contrast");
}

#[test]
fn applying_before_learning_says_what_to_do() {
    let (mut s, ids) = shoot(&shots(&[0.1]));
    select(&mut s, &ids);
    let e = s.execute("style.apply", &json!({})).unwrap_err().to_string();
    assert!(e.contains("Learn My Style"), "{e}");
    let e = s.execute("style.learn", &json!({"ids": [ids[0].0]})).unwrap_err().to_string();
    assert!(e.contains("edit some photos"), "{e}");
}
