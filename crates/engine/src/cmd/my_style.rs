//! My Style: a personal editing style learned from the photos the user edited by hand, proposed for
//! new photos.
//!
//! `style.learn` reads every hand-edited raw of the library (or the ones given): a few facts about
//! the picture as it came from the camera (brightness, dynamic range, colourfulness, the light the
//! camera gathered, ISO, the camera's white, the time of day), and how the user's sliders differ
//! from what Auto Settings would have set. The samples are kept in the library's preferences.
//!
//! `style.apply` fits, slider by slider, a small ridge regression from those facts to the user's
//! difference from Auto (the strength picked by leave-one-out), and sets each photo to its own Auto
//! plus the predicted difference. Sliders Auto doesn't set (texture, clarity, dehaze, vignette) are
//! predicted as values; the white balance as an offset from the camera's white (photos edited in
//! Kelvin); the profile by a vote of the most similar edited photos of the same camera.
//!
//! Everything runs locally from the library's own photos and edits. With few edited photos the
//! model falls back to the user's average difference from Auto; `style.status` reports how well
//! it predicts the user's own edits, so a weak model is never presented as a good one.

use lightcraft_catalog::{Op, PhotoId};
use lightcraft_develop::{DevelopSettings, WbMode, WbScale, controls};
use lightcraft_pipeline::SourceInfo;
use lightcraft_raster::Rgb32f;
use serde_json::{Value, json};

use super::{CommandSpec, always, bad, cmd, f64_or, has_selection};
use crate::{Result, Session, media::SourceLevel, sync_same};

pub(crate) const LABEL: &str = "Apply My Style";

/// Sliders Auto Settings sets: learned as the difference from Auto.
const FROM_AUTO: [&str; 8] =
    ["light.exposure", "light.contrast", "light.highlights", "light.shadows", "light.whites", "light.blacks", "color.vibrance", "color.saturation"];
/// Sliders Auto leaves alone: learned as values.
const AS_VALUES: [&str; 4] = ["effects.texture", "effects.clarity", "effects.dehaze", "vignette.amount"];
/// White balance, as the offset from the camera's white (photos edited in Kelvin).
const WB_MIRED: &str = "wb.mired";
const WB_TINT: &str = "wb.tintShift";
/// The facts a sample keeps, in this order.
const FEATURES: [&str; 10] =
    ["brightness", "shadowRange", "highlightRange", "colourfulness", "light", "iso", "cameraWhite", "cameraTint", "hourX", "hourY"];
/// Fewest samples a regression is fitted on (fewer: the average difference).
const MIN_FIT: usize = 12;
/// Fewest samples of the photo's own camera that are used alone.
const MIN_SAME_CAMERA: usize = 8;
/// Ridge strengths tried (on standardized facts).
const LAMBDAS: [f64; 6] = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0];
/// The most similar samples that vote for the profile.
const VOTERS: usize = 5;

/// One hand-edited photo, as `style.learn` read it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StyleSample {
    pub photo: u64,
    pub camera: String,
    /// [`FEATURES`], `None` where unknown.
    pub facts: Vec<Option<f64>>,
    /// Slider id → the user's difference from Auto ([`FROM_AUTO`]), value ([`AS_VALUES`]) or white offset.
    pub targets: std::collections::BTreeMap<String, f64>,
    pub profile: String,
}

/// The learned style: the samples it is fitted from.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct StyleProfile {
    pub samples: Vec<StyleSample>,
    /// When it was learned (RFC 3339).
    pub learned: String,
}

/// The photo as it came from the camera: [`FEATURES`].
fn facts(s: &Session, id: PhotoId, img: &Rgb32f, info: &SourceInfo, d: &DevelopSettings) -> Vec<Option<f64>> {
    let photo = s.catalog.photo(id);
    let m = photo.map(|p| &p.meta);
    let mut as_shot = d.clone();
    as_shot.wb = lightcraft_develop::WhiteBalance { mode: WbMode::AsShot, temp: info.as_shot_temp, tint: info.as_shot_tint, scale: d.wb.scale };
    let key = lightcraft_pipeline::auto::scene_log_mean(img, info, &as_shot);
    // luminance spread (stops from the log mean) and colourfulness, from at most ~40k pixels
    let step = (img.data.len() / 40_000).max(1);
    let mut logs: Vec<f64> = Vec::new();
    let (mut chroma, mut coloured) = (0.0, 0usize);
    for p in img.data.iter().step_by(step) {
        let y = 0.2627 * f64::from(p[0]) + 0.678 * f64::from(p[1]) + 0.0593 * f64::from(p[2]);
        if y.is_finite() && y > 1e-5 {
            logs.push(y.log2());
            if y > 0.01 {
                let (hi, lo) = (p[0].max(p[1]).max(p[2]), p[0].min(p[1]).min(p[2]));
                chroma += f64::from((hi - lo) / hi.max(1e-6));
                coloured += 1;
            }
        }
    }
    logs.sort_by(f64::total_cmp);
    let pct = |q: f64| (!logs.is_empty()).then(|| logs[((logs.len() - 1) as f64 * q).round() as usize]);
    let mean = (!logs.is_empty()).then(|| logs.iter().sum::<f64>() / logs.len() as f64);
    let gathered = m.and_then(|m| {
        let t = m.shutter_seconds()?;
        let (n, iso) = (f64::from(m.aperture?), f64::from(m.iso?));
        (t > 0.0 && n > 0.0 && iso > 0.0).then(|| (t * iso / (n * n)).log2())
    });
    let iso = m.and_then(|m| m.iso).filter(|i| *i > 0).map(|i| (f64::from(i) / 100.0).log2());
    let kelvin = sync_same::kelvin(info);
    let hour = photo.and_then(|p| p.captured.as_deref()).and_then(|c| {
        let t = chrono::NaiveDateTime::parse_from_str(c.get(..19)?, "%Y-%m-%dT%H:%M:%S").ok()?;
        use chrono::Timelike;
        Some(f64::from(t.hour()) + f64::from(t.minute()) / 60.0)
    });
    let turn = hour.map(|h| h / 24.0 * std::f64::consts::TAU);
    vec![
        key,
        pct(0.05).zip(mean).map(|(a, b)| a - b),
        pct(0.99).zip(mean).map(|(a, b)| a - b),
        (coloured > 0).then(|| chroma / coloured as f64),
        gathered,
        iso,
        kelvin.then(|| 1e6 / info.as_shot_temp.max(1.0)),
        kelvin.then_some(info.as_shot_tint),
        turn.map(f64::cos),
        turn.map(f64::sin),
    ]
}

/// `d` with Auto Settings' sliders at their defaults (what Auto starts from).
fn without_auto_sliders(d: &DevelopSettings) -> DevelopSettings {
    let mut d = d.clone();
    for id in FROM_AUTO {
        controls::set(&mut d, id, 0.0);
    }
    d
}

/// Auto Settings' value of each [`FROM_AUTO`] slider for `img` under settings `d`.
fn auto_values(img: &Rgb32f, info: &SourceInfo, d: &DevelopSettings) -> [f64; 8] {
    let a = lightcraft_pipeline::auto::auto_tone(img, info, &without_auto_sliders(d));
    [a.exposure, a.contrast, a.highlights, a.shadows, a.whites, a.blacks, a.vibrance, a.saturation]
}

/// Whether photo `id` teaches the style: edited by hand (not last by Match Edited or My Style), a raw.
fn teaches(s: &Session, id: PhotoId) -> bool {
    super::match_edited::teaches(s, id) && s.catalog.photo(id).is_some_and(|p| p.history.last().is_none_or(|h| h.label != LABEL))
}

fn learn(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "style.learn";
    let ids: Vec<PhotoId> = match p.get("ids") {
        None | Some(Value::Null) => s.catalog.photos().filter(|ph| !ph.deleted).map(|ph| ph.id).collect(),
        Some(_) => s.targets(p)?,
    };
    let teachers: Vec<PhotoId> = ids.into_iter().filter(|id| teaches(s, *id)).collect();
    let mut samples = Vec::new();
    let (mut unread, mut not_raw) = (Vec::new(), 0usize);
    let batch = rayon::current_num_threads().clamp(1, 16);
    for chunk in teachers.chunks(batch) {
        for (id, r) in s.sources_now(chunk, SourceLevel::Thumb) {
            let Ok((img, info)) = r else {
                unread.push(id.0);
                continue;
            };
            if !info.raw {
                not_raw += 1;
                continue;
            }
            let Some(d) = s.develop_of(id) else { continue };
            let auto = auto_values(&img, &info, &d);
            let mut targets = std::collections::BTreeMap::new();
            for (k, id_) in FROM_AUTO.iter().enumerate() {
                targets.insert((*id_).to_string(), controls::get(&d, id_).unwrap_or(0.0) - auto[k]);
            }
            for id_ in AS_VALUES {
                targets.insert(id_.to_string(), controls::get(&d, id_).unwrap_or(0.0));
            }
            if sync_same::kelvin(&info) && d.wb.mode != WbMode::AsShot {
                let (t, tint) = lightcraft_pipeline::local::effective_wb(&info, &d);
                targets.insert(WB_MIRED.into(), 1e6 / t.max(1.0) - 1e6 / info.as_shot_temp.max(1.0));
                targets.insert(WB_TINT.into(), tint - info.as_shot_tint);
            } else if sync_same::kelvin(&info) {
                targets.insert(WB_MIRED.into(), 0.0);
                targets.insert(WB_TINT.into(), 0.0);
            }
            let camera = s.catalog.photo(id).map(|p| p.meta.camera.clone()).unwrap_or_default();
            samples.push(StyleSample { photo: id.0, camera, facts: facts(s, id, &img, &info, &d), targets, profile: d.profile.id.clone() });
        }
    }
    if samples.is_empty() {
        return Err(bad(C, "no hand-edited raw photos to learn from: edit some photos first (Match Edited and My Style results don't count)"));
    }
    samples.sort_by_key(|x| x.photo);
    s.my_style = Some(StyleProfile { samples, learned: now_rfc3339() });
    s.save_prefs()?;
    let mut out = status(s)?;
    if let Some(o) = out.as_object_mut() {
        o.insert("unread".into(), json!(unread));
        o.insert("skippedNotRaw".into(), json!(not_raw));
    }
    Ok(out)
}

fn now_rfc3339() -> String {
    let secs = web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    i64::try_from(secs)
        .ok()
        .and_then(|t| chrono::DateTime::from_timestamp(t, 0))
        .map(|t| t.to_rfc3339_opts(chrono::SecondsFormat::Secs, true))
        .unwrap_or_default()
}

/// How a slider is predicted: the regression, the average difference, or no difference (Auto alone,
/// or 0 for sliders Auto doesn't set), whichever predicted the user's own edits best.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Model,
    Average,
    None,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Model => "model",
            Kind::Average => "average",
            Kind::None => "none",
        }
    }
}

/// A fitted slider: standardization of the facts, intercept and weights.
struct Fit {
    mean: Vec<f64>,
    scale: Vec<f64>,
    intercept: f64,
    weights: Vec<f64>,
    /// What predicts this slider best on the user's own edits.
    kind: Kind,
    /// Leave-one-out mean absolute error of this fit, of the average difference, and of no difference (Auto alone).
    loo: f64,
    loo_mean: f64,
    loo_zero: f64,
}

impl Fit {
    fn predict(&self, x: &[Option<f64>]) -> f64 {
        let z = standardize(x, &self.mean, &self.scale);
        self.intercept + z.iter().zip(&self.weights).map(|(a, b)| a * b).sum::<f64>()
    }
}

fn standardize(x: &[Option<f64>], mean: &[f64], scale: &[f64]) -> Vec<f64> {
    x.iter().zip(mean).zip(scale).map(|((v, m), s)| v.map_or(0.0, |v| (v - m) / s)).collect()
}

/// Solve `a · x = b` (small, symmetric positive definite) by Gaussian elimination with pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let piv = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[piv][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, piv);
        b.swap(c, piv);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// Ridge fit of `y` on the samples' facts, the strength picked by leave-one-out.
fn fit(xs: &[&[Option<f64>]], y: &[f64]) -> Option<Fit> {
    let n = y.len();
    if n == 0 {
        return None;
    }
    let p = FEATURES.len();
    let ybar = y.iter().sum::<f64>() / n as f64;
    // leave-one-out of the average and of zero
    let loo_mean = if n > 1 { y.iter().map(|v| ((v - ybar) * n as f64 / (n - 1) as f64).abs()).sum::<f64>() / n as f64 } else { y[0].abs() };
    let loo_zero = y.iter().map(|v| v.abs()).sum::<f64>() / n as f64;
    let (mut mean, mut scale) = (vec![0.0; p], vec![1.0; p]);
    for j in 0..p {
        let known: Vec<f64> = xs.iter().filter_map(|x| x.get(j).copied().flatten()).collect();
        if known.len() > 1 {
            let m = known.iter().sum::<f64>() / known.len() as f64;
            let sd = (known.iter().map(|v| (v - m).powi(2)).sum::<f64>() / known.len() as f64).sqrt();
            mean[j] = m;
            scale[j] = if sd > 1e-9 { sd } else { f64::INFINITY };
        } else {
            scale[j] = f64::INFINITY;
        }
    }
    let average = Fit {
        mean: mean.clone(),
        scale: scale.clone(),
        intercept: ybar,
        weights: vec![0.0; p],
        kind: Kind::Average,
        loo: loo_mean,
        loo_mean,
        loo_zero,
    };
    let none = |f: Fit| if loo_zero <= f.loo { Fit { intercept: 0.0, weights: vec![0.0; p], kind: Kind::None, loo: loo_zero, ..f } } else { f };
    if n < MIN_FIT {
        return Some(none(average));
    }
    let z: Vec<Vec<f64>> = xs.iter().map(|x| standardize(x, &mean, &scale)).collect();
    let mut best = average;
    for lambda in LAMBDAS {
        let mut a = vec![vec![0.0; p]; p];
        let mut b = vec![0.0; p];
        for (zi, yi) in z.iter().zip(y) {
            for r in 0..p {
                b[r] += zi[r] * (yi - ybar);
                for c in 0..p {
                    a[r][c] += zi[r] * zi[c];
                }
            }
        }
        for (r, row) in a.iter_mut().enumerate() {
            row[r] += lambda;
        }
        let Some(w) = solve(a.clone(), b) else { continue };
        // leverage of each sample: 1/n + zᵢᵀ (ZᵀZ + λI)⁻¹ zᵢ
        let mut loo = 0.0;
        for (zi, yi) in z.iter().zip(y) {
            let Some(q) = solve(a.clone(), zi.clone()) else { continue };
            let h = 1.0 / n as f64 + zi.iter().zip(&q).map(|(u, v)| u * v).sum::<f64>();
            let pred = ybar + zi.iter().zip(&w).map(|(u, v)| u * v).sum::<f64>();
            loo += ((yi - pred) / (1.0 - h).max(0.05)).abs();
        }
        loo /= n as f64;
        if loo < best.loo {
            best = Fit { mean: mean.clone(), scale: scale.clone(), intercept: ybar, weights: w, kind: Kind::Model, loo, loo_mean, loo_zero };
        }
    }
    Some(none(best))
}

/// The samples a photo of `camera` learns from: its own camera's when there are enough, else all.
fn samples_for<'a>(style: &'a StyleProfile, camera: &str) -> Vec<&'a StyleSample> {
    let own: Vec<&StyleSample> = style.samples.iter().filter(|x| x.camera == camera).collect();
    if own.len() >= MIN_SAME_CAMERA { own } else { style.samples.iter().collect() }
}

/// One fit per slider the samples know.
fn fits(samples: &[&StyleSample]) -> Vec<(String, Fit)> {
    let mut keys: Vec<&String> = samples.iter().flat_map(|x| x.targets.keys()).collect();
    keys.sort();
    keys.dedup();
    keys.into_iter()
        .filter_map(|k| {
            let rows: Vec<&StyleSample> = samples.iter().copied().filter(|x| x.targets.contains_key(k)).collect();
            let xs: Vec<&[Option<f64>]> = rows.iter().map(|x| x.facts.as_slice()).collect();
            let y: Vec<f64> = rows.iter().filter_map(|x| x.targets.get(k).copied()).collect();
            fit(&xs, &y).map(|f| (k.clone(), f))
        })
        .collect()
}

/// The profile most of the similar samples of the same camera used (`None`: no clear majority, or no samples of that camera).
fn voted_profile(samples: &[&StyleSample], camera: &str, x: &[Option<f64>], fit: Option<&Fit>) -> Option<String> {
    let own: Vec<&&StyleSample> = samples.iter().filter(|s| s.camera == camera).collect();
    let (mean, scale) = fit.map(|f| (f.mean.clone(), f.scale.clone()))?;
    let z = standardize(x, &mean, &scale);
    let mut near: Vec<(f64, &str)> = own
        .iter()
        .map(|s| {
            let zs = standardize(&s.facts, &mean, &scale);
            (z.iter().zip(&zs).map(|(a, b)| (a - b).powi(2)).sum::<f64>(), s.profile.as_str())
        })
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.truncate(VOTERS);
    let mut votes: std::collections::BTreeMap<&str, f64> = Default::default();
    for (dist, prof) in &near {
        *votes.entry(prof).or_default() += 1.0 / (1.0 + dist.sqrt());
    }
    let total: f64 = votes.values().sum();
    let (prof, w) = votes.into_iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
    (w > 0.5 * total && !prof.is_empty()).then(|| prof.to_string())
}

fn status(s: &Session) -> Result<Value> {
    let Some(style) = &s.my_style else {
        return Ok(json!({"learned": false, "samples": 0}));
    };
    let all: Vec<&StyleSample> = style.samples.iter().collect();
    let mut cameras: std::collections::BTreeMap<&str, usize> = Default::default();
    for x in &all {
        *cameras.entry(x.camera.as_str()).or_default() += 1;
    }
    let quality: Vec<Value> = fits(&all)
        .into_iter()
        .map(|(k, f)| {
            json!({
                "slider": k,
                "error": round2(f.loo),
                "errorAverage": round2(f.loo_mean),
                "errorAuto": round2(f.loo_zero),
                "predictedBy": f.kind.name(),
            })
        })
        .collect();
    Ok(json!({
        "learned": true,
        "samples": all.len(),
        "cameras": cameras,
        "learnedAt": style.learned,
        "minSamplesForFit": MIN_FIT,
        "quality": quality,
    }))
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn apply(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "style.apply";
    let amount = f64_or(p, "amount", 100.0).clamp(0.0, 150.0) / 100.0;
    let Some(style) = s.my_style.clone() else {
        return Err(bad(C, "no style learned yet: run Learn My Style first (it reads the photos you edited by hand)"));
    };
    let ids = s.targets(p)?;
    if let Some(id) = ids.iter().find(|id| s.catalog.photo(**id).is_none()) {
        return Err(bad(C, format!("no such photo: {}", id.0)));
    }
    let (mut ops, mut applied, mut unread, mut not_raw) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let batch = rayon::current_num_threads().clamp(1, 16);
    for chunk in ids.chunks(batch) {
        for (id, r) in s.sources_now(chunk, SourceLevel::Thumb) {
            let Ok((img, info)) = r else {
                unread.push(id.0);
                continue;
            };
            if !info.raw {
                not_raw.push(id.0);
                continue;
            }
            let Some(own) = s.develop_of(id) else { continue };
            let camera = s.catalog.photo(id).map(|p| p.meta.camera.clone()).unwrap_or_default();
            let samples = samples_for(&style, &camera);
            let fitted = fits(&samples);
            let get = |k: &str| fitted.iter().find(|(n, _)| n == k).map(|(_, f)| f);
            let x = facts(s, id, &img, &info, &own);
            let mut d = (*own).clone();
            // the profile and white balance first: Auto reads the picture through them
            let profile = voted_profile(&samples, &camera, &x, get(FROM_AUTO[0]));
            if let Some(pr) = &profile {
                d.profile.id.clone_from(pr);
            }
            if sync_same::kelvin(&info)
                && let (Some(fm), Some(ft)) = (get(WB_MIRED), get(WB_TINT))
            {
                let m = 1e6 / info.as_shot_temp.max(1.0) + amount * fm.predict(&x);
                d.wb.mode = WbMode::Custom;
                d.wb.scale = WbScale::Kelvin;
                controls::set(&mut d, "wb.temp", 1e6 / m.max(1.0));
                controls::set(&mut d, "wb.tint", info.as_shot_tint + amount * ft.predict(&x));
            }
            let auto = auto_values(&img, &info, &d);
            let mut set = serde_json::Map::new();
            for (k, slider) in FROM_AUTO.iter().enumerate() {
                let v = auto[k] + get(slider).map_or(0.0, |f| amount * f.predict(&x));
                controls::set(&mut d, slider, v);
                set.insert((*slider).to_string(), json!(round2(controls::get(&d, slider).unwrap_or(v))));
            }
            for slider in AS_VALUES {
                if let Some(f) = get(slider) {
                    let v = amount * f.predict(&x);
                    controls::set(&mut d, slider, v);
                    set.insert(slider.to_string(), json!(round2(controls::get(&d, slider).unwrap_or(v))));
                }
            }
            applied.push(json!({"id": id.0, "profile": profile, "settings": set, "samples": samples.len()}));
            ops.extend(s.develop_op(id, d, LABEL));
        }
    }
    let n = ops.len();
    if n > 0 {
        s.commit(LABEL, Op::Batch { ops })?;
    }
    Ok(json!({"changed": n, "applied": applied, "unread": unread, "skippedNotRaw": not_raw}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "style.learn",
            "Learn My Style",
            ["Photo", "My Style"],
            None,
            "{ids?: photos to learn from (default: the whole library)} — reads the raw photos among them that were edited by hand (not last changed by Match Edited Photos or Apply My Style): facts of each picture as it came from the camera (brightness, dynamic range, colourfulness, the light and ISO it was shot at, the camera's white, the time of day) and how its sliders differ from Auto Settings (exposure, contrast, highlights, shadows, whites, blacks, vibrance, saturation), the values of texture, clarity, dehaze and vignette, the white balance's offset from the camera's white and the profile; kept in the library's preferences, replacing the last ones; not an undo step → style.status's answer, plus {unread: ids whose pixels could not be read, skippedNotRaw}",
            always,
            learn
        ),
        cmd!(
            "style.apply",
            "Apply My Style",
            ["Photo", "My Style"],
            None,
            "{ids?, amount?: 0..150 (default 100: the learned difference from Auto in full; 0: Auto Settings alone)} — each raw photo (the selection, else the active photo) gets its own Auto Settings plus the difference from Auto the user's edits of similar photos predict (a ridge regression per slider on the facts style.learn reads, strength picked by leave-one-out; with fewer than 12 edited photos, their average difference; a slider whose edits Auto alone predicted best gets Auto's value), texture, clarity, dehaze and vignette as predicted, the white balance as the predicted offset from the camera's white (photos edited in Kelvin) and the profile most of the similar edited photos of the same camera used, when most agree; learns from the photo's own camera when it has 8 or more edited photos, else from all; one undo step → {changed, applied: [{id, profile, settings, samples}], unread, skippedNotRaw}",
            has_selection,
            apply
        ),
        cmd!(
            "style.status",
            "My Style Status",
            [],
            None,
            "{} → {learned, samples, cameras: {camera: count}, learnedAt, minSamplesForFit, quality: [{slider, error, errorAverage, errorAuto, predictedBy: model|average|none}]} — how well the learned style predicts the user's own edits, each left out in turn: the mean error of what style.apply uses, of the average difference and of no difference (Auto alone; 0 for texture, clarity, dehaze, vignette, the camera's white), same units as the slider (white balance in mired and tint); style.apply uses whichever of the regression, the average and no difference predicted best",
            always,
            |s, _| status(s)
        ),
    ]
}
