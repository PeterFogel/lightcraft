//! Match Edited Photos: edit a few photos of a shoot by hand, and the others follow them.
//!
//! Each photo that hasn't been edited takes its look from the most similar photo that has (closest
//! in capture time, brightness and the camera's white), as a sync would. Then exposure and white
//! balance are fitted to it, so a darker or warmer frame doesn't simply get a neighbour's numbers:
//!
//! - Exposure moves by the difference between the edited photo and this one, half by the light the
//!   camera gathered (shutter × ISO ÷ aperture², as Match Total Exposures) and half by the photo's
//!   own brightness (its log-average luminance, as Auto), and is averaged over up to three of the
//!   most similar edited photos, so one odd edit doesn't decide it alone.
//! - White balance keeps the edited photo's offset from what the camera chose: a photo edited 400 K
//!   warmer than the camera's white makes the others 400 K (in mired) warmer than theirs. As Shot,
//!   Auto and the light presets are applied by each photo to itself.
//!
//! The photos that teach are the edited ones whose latest edit is not this command's, so a photo
//! this command matched becomes a teacher once it is touched by hand, and matching again refits the
//! others to it. Crop, masks and spot removal never travel.

use std::collections::HashMap;

use lightcraft_catalog::{Op, PhotoId};
use lightcraft_develop::{CastShift, DevelopSettings, SettingsGroup, WbMode, WbScale, WhiteBalance, controls};
use lightcraft_pipeline::SourceInfo;
use serde_json::{Value, json};

use super::{CommandSpec, bad, cmd, f64_or, has_selection};
use crate::{Result, Session, media::SourceLevel, sync_same};

/// The history label of this command's edits: a photo whose latest step has it is a follower,
/// not a teacher.
pub(crate) const LABEL: &str = "Match Edited Photos";

/// Edited photos averaged for each photo's exposure.
const NEAREST: usize = 3;

/// What a photo is compared and fitted by.
#[derive(Clone, Copy, Debug, Default)]
struct Facts {
    /// Log-average luminance under the camera's white balance, in EV from middle grey.
    key: Option<f64>,
    /// log2 of the light the camera gathered (shutter × ISO ÷ aperture²).
    gathered: Option<f64>,
    /// Capture time, in seconds.
    secs: Option<i64>,
    /// The camera's white `(temp, tint)` and whether the photo is edited in Kelvin.
    as_shot: (f64, f64),
    kelvin: bool,
}

/// Seconds of an ISO 8601 capture time (`2026-12-10T19:13:06…`; a zone suffix is ignored: only
/// the distance between shots of one shoot matters).
fn capture_secs(iso: &str) -> Option<i64> {
    let t = chrono::NaiveDateTime::parse_from_str(iso.get(..19)?, "%Y-%m-%dT%H:%M:%S").ok()?;
    Some(t.and_utc().timestamp())
}

fn mired(kelvin: f64) -> f64 {
    1e6 / kelvin.max(1.0)
}

fn facts(s: &Session, id: PhotoId, src: Option<(&lightcraft_raster::Rgb32f, &SourceInfo)>) -> Facts {
    let Some(photo) = s.catalog.photo(id) else { return Facts::default() };
    let m = &photo.meta;
    let gathered = (|| {
        let t = m.shutter_seconds()?;
        let (n, iso) = (f64::from(m.aperture?), f64::from(m.iso?));
        (t > 0.0 && n > 0.0 && iso > 0.0).then(|| (t * iso / (n * n)).log2())
    })();
    let info = src.map(|(_, i)| i.clone()).unwrap_or_else(|| s.source_info(id));
    let key = src.and_then(|(img, info)| {
        let mut d = (*s.develop_of(id).unwrap_or_default()).clone();
        d.wb = WhiteBalance { mode: WbMode::AsShot, temp: info.as_shot_temp, tint: info.as_shot_tint, scale: d.wb.scale };
        lightcraft_pipeline::auto::scene_log_mean(img, info, &d)
    });
    Facts {
        key,
        gathered,
        secs: photo.captured.as_deref().and_then(capture_secs),
        as_shot: (info.as_shot_temp, info.as_shot_tint),
        kelvin: sync_same::kelvin(&info),
    }
}

/// How unlike two photos are: ten minutes apart, one stop brighter or 30 mired of camera white
/// each count one. A missing capture time counts as one.
fn distance(a: &Facts, b: &Facts) -> f64 {
    let time = match (a.secs, b.secs) {
        (Some(x), Some(y)) => (x - y).unsigned_abs() as f64 / 600.0,
        _ => 1.0,
    };
    let light = match (a.key, b.key) {
        (Some(x), Some(y)) => (x - y).abs(),
        _ => 0.0,
    };
    let white = if a.kelvin && b.kelvin { (mired(a.as_shot.0) - mired(b.as_shot.0)).abs() / 30.0 } else { 0.0 };
    time + light + white
}

/// The exposure difference from `teacher` to `photo`: `camera` (0..1) is the share the gathered
/// light decides, the rest the photos' own brightness; `None` when neither is known for both.
fn exposure_shift(teacher: &Facts, photo: &Facts, camera: f64) -> Option<f64> {
    let by_camera = teacher.gathered.zip(photo.gathered).map(|(a, b)| a - b);
    let by_image = teacher.key.zip(photo.key).map(|(a, b)| a - b);
    match (by_camera, by_image) {
        (Some(c), Some(i)) => Some(camera * c + (1.0 - camera) * i),
        (c, i) => c.or(i),
    }
}

/// `teacher`'s white balance (settings `t`, facts `tf`) carried to a photo with facts `pf` and
/// settings `d`: the same offset from the camera's white, or the same mode. `auto`: the photo's own
/// Auto white, when it could be worked out. `false` when it can't be carried (the photos are on
/// different scales): the photo keeps its own.
fn carry_wb(
    t: &DevelopSettings,
    t_info: &SourceInfo,
    tf: &Facts,
    pf: &Facts,
    p_info: &SourceInfo,
    auto: Option<(f64, f64)>,
    d: &mut DevelopSettings,
) -> bool {
    let (temp, tint, mode) = match t.wb.mode {
        WbMode::Custom => {
            let (tt, tti) = lightcraft_pipeline::local::effective_wb(t_info, t);
            if tf.kelvin && pf.kelvin {
                let m = mired(pf.as_shot.0) + (mired(tt) - mired(tf.as_shot.0));
                (1e6 / m.max(1.0), pf.as_shot.1 + (tti - tf.as_shot.1), WbMode::Custom)
            } else if !tf.kelvin && !pf.kelvin {
                // the relative scale is already an offset from the camera's white
                (t.wb.temp, t.wb.tint, WbMode::Custom)
            } else {
                return false;
            }
        }
        WbMode::Auto => match auto {
            Some((a, b)) => (a, b, WbMode::Auto),
            None => return false,
        },
        m => match sync_same::wb_of_mode(p_info, m) {
            Some((a, b)) => (a, b, m),
            None => return false,
        },
    };
    d.wb.mode = mode;
    d.wb.scale = if pf.kelvin { WbScale::Kelvin } else { WbScale::Legacy };
    controls::set(d, "wb.temp", temp);
    controls::set(d, "wb.tint", tint);
    true
}

/// The Temp/Tint Color Cast Auto would give each tonal range of this photo under these settings (its own tonal
/// shifts left out), or `None` when the pixels can't be read now or the photo is black and white.
fn cast_auto_of(s: &mut Session, id: PhotoId, d: &DevelopSettings) -> Option<[CastShift; 3]> {
    let src = s.source_now(id, SourceLevel::Thumb).ok()?;
    let info = s.source_info(id);
    let a = lightcraft_pipeline::cast::auto_cast(&src, &info, d, super::color::CAST_AUTO_STRENGTH as f32)?;
    Some([a.cast.shadows, a.cast.midtones, a.cast.highlights])
}

/// Color Cast's tonal shifts fitted to this photo: the edited photo's correction stays the same distance from
/// what Auto would do, so a photo under warmer lamps gets a stronger pull and one in daylight none, while a
/// deliberate tint the edited photo kept stays.
fn fit_cast(
    s: &mut Session,
    teacher: (PhotoId, &DevelopSettings),
    id: PhotoId,
    d: &mut DevelopSettings,
    cache: &mut HashMap<PhotoId, Option<[CastShift; 3]>>,
) -> bool {
    let (tid, t) = teacher;
    let shifts = |c: &lightcraft_develop::ColorCast| [c.shadows, c.midtones, c.highlights];
    if !t.section_enabled("cast") || shifts(&t.cast).iter().all(|x| *x == CastShift::default()) {
        return false;
    }
    let t_auto = match cache.get(&tid) {
        Some(a) => *a,
        None => {
            let a = cast_auto_of(s, tid, t);
            cache.insert(tid, a);
            a
        }
    };
    let (Some(t_auto), Some(p_auto)) = (t_auto, cast_auto_of(s, id, d)) else { return false };
    let own = shifts(&t.cast);
    let fit = |k: usize| {
        let v = |t: f64, ta: f64, pa: f64| (t + pa - ta).clamp(-100.0, 100.0).round();
        CastShift { temp: v(own[k].temp, t_auto[k].temp, p_auto[k].temp), tint: v(own[k].tint, t_auto[k].tint, p_auto[k].tint) }
    };
    d.cast.shadows = fit(0);
    d.cast.midtones = fit(1);
    d.cast.highlights = fit(2);
    true
}

fn ids_param(p: &Value, key: &str, c: &str) -> Result<Option<Vec<PhotoId>>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(a)) => a
            .iter()
            .map(|v| v.as_u64().map(PhotoId).ok_or_else(|| bad(c, format!("`{key}` must be photo ids"))))
            .collect::<Result<Vec<_>>>()
            .map(Some),
        Some(_) => Err(bad(c, format!("`{key}` must be photo ids"))),
    }
}

/// Whether photo `id` teaches: edited (a white balance alone counts, though the grid's "edited"
/// badge leaves it out), and not last by this command.
pub(crate) fn teaches(s: &Session, id: PhotoId) -> bool {
    s.catalog.photo(id).is_some_and(|p| {
        let start = p.import_defaults().wb;
        // As Shot reads the source's own white, whatever numbers either holds (as `Photo::is_edited`)
        let wb_edited = p.develop.wb != start && !(p.develop.wb.mode == WbMode::AsShot && start.mode == WbMode::AsShot);
        let edited = p.is_edited() || wb_edited;
        !p.deleted && edited && p.history.last().is_none_or(|h| h.label != LABEL)
    })
}

fn match_edited(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "develop.matchEdited";
    let camera = f64_or(p, "exposureFromCamera", 0.0).clamp(0.0, 1.0);
    let copy_wb = match p.get("whiteBalance").and_then(Value::as_str) {
        None | Some("followCamera") => false,
        Some("copy") => true,
        Some(other) => return Err(bad(C, format!("unknown whiteBalance `{other}` (followCamera or copy)"))),
    };
    let ids = s.targets(p)?;
    if let Some(id) = ids.iter().find(|id| s.catalog.photo(**id).is_none()) {
        return Err(bad(C, format!("no such photo: {}", id.0)));
    }
    let teachers: Vec<PhotoId> = match ids_param(p, "from", C)? {
        Some(t) => {
            if let Some(id) = t.iter().find(|id| s.catalog.photo(**id).is_none()) {
                return Err(bad(C, format!("no such photo: {}", id.0)));
            }
            t
        }
        None => ids.iter().copied().filter(|id| teaches(s, *id)).collect(),
    };
    if teachers.is_empty() {
        return Err(bad(C, "none of these photos is edited yet: edit one or a few by hand, then match the others to them"));
    }
    let followers: Vec<PhotoId> = ids.into_iter().filter(|id| !teachers.contains(id)).collect();
    if followers.is_empty() {
        return Err(bad(C, "every photo given is edited: select the ones to match too"));
    }

    // pixels, a core's worth at a time (a big shoot never holds more decoded thumbnails than that)
    let mut known: HashMap<PhotoId, (Facts, SourceInfo, Option<(f64, f64)>)> = HashMap::new();
    let mut unread: Vec<u64> = Vec::new();
    let everyone: Vec<PhotoId> = teachers.iter().chain(&followers).copied().collect();
    let batch = rayon::current_num_threads().clamp(1, 16);
    let want_auto = teachers.iter().any(|t| s.develop_of(*t).is_some_and(|d| d.wb.mode == WbMode::Auto));
    for chunk in everyone.chunks(batch) {
        for (id, r) in s.sources_now(chunk, SourceLevel::Thumb) {
            let (f, info, auto) = match r {
                Ok((img, info)) => {
                    let auto = (want_auto && followers.contains(&id)).then(|| lightcraft_pipeline::auto::auto_wb(&img, &info));
                    (facts(s, id, Some((&img, &info))), info, auto)
                }
                Err(_) => {
                    unread.push(id.0);
                    let info = s.source_info(id);
                    (facts(s, id, None), info, None)
                }
            };
            known.insert(id, (f, info, auto));
        }
    }

    let groups = SettingsGroup::default_copy();
    let (mut ops, mut matched, mut kept_wb) = (Vec::new(), Vec::new(), Vec::new());
    let mut cast_cache = HashMap::new();
    for id in &followers {
        let (Some((pf, p_info, auto)), Some(own)) = (known.get(id), s.develop_of(*id)) else { continue };
        let mut ranked: Vec<(f64, PhotoId)> = teachers.iter().filter_map(|t| known.get(t).map(|(tf, ..)| (distance(tf, pf), *t))).collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        let Some(&(_, nearest)) = ranked.first() else { continue };
        let (Some(t), Some((tf, t_info, _))) = (s.develop_of(nearest), known.get(&nearest)) else { continue };

        let mut d = lightcraft_develop::apply_partial(&own, &lightcraft_develop::extract_groups(&t, &groups), 1.0);
        if !copy_wb && !carry_wb(&t, t_info, tf, pf, p_info, *auto, &mut d) {
            d.wb = own.wb;
            kept_wb.push(id.0);
        }
        // exposure: the nearest few edited photos' exposures, each moved by its difference to this photo
        let (mut sum, mut weights) = (0.0, 0.0);
        for (dist, tid) in ranked.iter().take(NEAREST) {
            let (Some(td), Some((tff, ..))) = (s.develop_of(*tid), known.get(tid)) else { continue };
            let w = 1.0 / (dist + 0.25);
            sum += w * (td.light.exposure + exposure_shift(tff, pf, camera).unwrap_or(0.0).clamp(-3.0, 3.0));
            weights += w;
        }
        if weights > 0.0 {
            controls::set(&mut d, "light.exposure", (sum / weights).clamp(-5.0, 5.0));
        }
        let cast_fitted = fit_cast(s, (nearest, &t), *id, &mut d, &mut cast_cache);
        // skin protection kept to faces: this photo's own faces, where it has face regions (the faces themselves
        // never travel); without any it protects by colour
        if t.cast_people.is_some() && d.cast_people.is_none() {
            let faces: Vec<[f32; 4]> = s
                .catalog
                .photo(*id)
                .map(|p| {
                    p.meta
                        .regions
                        .iter()
                        .filter(|r| r.kind == lightcraft_meta::RegionKind::Face)
                        .map(|r| [r.rect.x0 as f32, r.rect.y0 as f32, r.rect.x1 as f32, r.rect.y1 as f32])
                        .collect()
                })
                .unwrap_or_default();
            if !faces.is_empty() {
                d.cast_people = Some(faces);
            }
        }
        matched.push(json!({"id": id.0, "from": nearest.0, "exposure": d.light.exposure, "castFitted": cast_fitted}));
        ops.extend(s.develop_op(*id, d, LABEL));
    }
    let n = ops.len();
    if n > 0 {
        s.commit(LABEL, Op::Batch { ops })?;
    }
    Ok(json!({
        "changed": n,
        "from": teachers.iter().map(|t| t.0).collect::<Vec<_>>(),
        "matched": matched,
        "unread": unread,
        "keptWhiteBalance": kept_wb,
    }))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "develop.matchEdited",
        "Match Edited Photos",
        ["Photo", "My Style"],
        None,
        "{ids?, from?: [photo ids] (default: the edited ones among the photos), exposureFromCamera?: 0..1 (default 0: the share of the exposure change decided by the light the camera gathered (shutter, aperture, ISO); the rest by each photo's brightness), whiteBalance?: followCamera (default: keep the edited photo's offset from the camera's white) | copy (the same numbers)} — the photos not edited yet (the selection, else the active photo) take the settings of the most similar edited one (capture time, brightness, camera white; not crop, masks or spot removal), with exposure, white balance and Color Cast's tonal shifts fitted to each photo; one undo step. A photo matched this way teaches once it is edited by hand → {changed, from: teacher ids, matched: [{id, from, exposure, castFitted: whether Color Cast's tonal shifts were fitted to the photo (the edited photo corrected a cast; each photo keeps the same distance from what Remove Color Cast would do)}], unread: ids whose pixels could not be read (matched by metadata only), keptWhiteBalance: ids that kept their own white balance (another scale than the teacher's)}",
        has_selection,
        match_edited
    )]
}
