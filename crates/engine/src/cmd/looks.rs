//! One-step looks built from ordinary settings (the tone curve, masks), so every one stays
//! visible and editable afterwards:
//!
//! - Tone Contrast: more (or less) contrast in the shadows, the midtones and the highlights
//!   separately, written into the master tone curve (a small S-curve inside each band, black and
//!   white kept), so a band gains contrast without the others moving and it stays editable in
//!   the Tone Curve.
//! - Enhance Sky: the sky deeper and its clouds clearer. A Sky mask, kept to the farthest part of
//!   the photo's depth map when there is one (a pale wall high in the frame is not sky), with
//!   Dehaze, Saturation and Highlights.
//! - Atmosphere: haze that thickens with distance (or, negative, the distance cleared of haze),
//!   from the photo's depth map: a Depth Range mask whose strength grows towards the farthest
//!   depths, with Dehaze, Clarity and Saturation.
//!
//! Running Enhance Sky or Atmosphere again replaces its mask's values, and 0 removes it; Tone
//! Contrast adds to the curve the photo has (undo takes it back).

use lightcraft_color::spline::MonotoneCurve;
use lightcraft_develop::{DevelopSettings, LocalAdjustments, Mask, MaskComponent, MaskOp, MaskShape, ToneCurve};
use lightcraft_geom::Point;
use serde_json::{Value, json};

use super::{CommandSpec, bad, cmd, has_selection};
use crate::{Result, Session};

/// Tone Contrast's bands, darkest first: the centre and half-width of each on the tone curve's
/// 0..1 scale (the curve keeps black and white where they are).
const TONE_BANDS: [(&str, f64, f64); 3] = [("shadows", 0.25, 0.2), ("midtones", 0.5, 0.2), ("highlights", 0.78, 0.2)];
/// Tone Contrast's defaults when nothing is given (Photo menu).
const TONE_DEFAULT: [f64; 3] = [10.0, 25.0, 15.0];
/// The curve's slope in the middle of a band at amount 100 is 1 + this (at −100, 1 − this).
const TONE_GAIN: f64 = 0.6;
/// Points written into the master curve.
const CURVE_POINTS: usize = 17;
const SKY: &str = "Enhance Sky";
const ATMOSPHERE: &str = "Atmosphere";

/// Add, update or (when `adjust` is `None`) remove the mask called `name`.
fn put_mask(d: &mut DevelopSettings, name: &str, components: impl FnOnce() -> Vec<MaskComponent>, adjust: Option<LocalAdjustments>, refine: f64) {
    match (d.masks.iter().position(|m| m.name == name), adjust) {
        (Some(at), None) => {
            d.masks.remove(at);
        }
        (None, None) => {}
        (Some(at), Some(a)) => d.masks[at].adjust = a,
        (None, Some(a)) => {
            let id = d.next_mask_id();
            d.masks.push(Mask { id, name: name.into(), components: components(), adjust: a, refine, ..Default::default() });
        }
    }
}

fn one(shape: MaskShape) -> MaskComponent {
    MaskComponent { name: None, op: MaskOp::Add, invert: false, shape }
}

/// A finite number under `key`, clamped.
fn num(p: &Value, key: &str, lo: f64, hi: f64) -> Option<f64> {
    p.get(key).and_then(Value::as_f64).filter(|v| v.is_finite()).map(|v| v.clamp(lo, hi))
}

/// Run `edit` on each target photo's settings and commit them as one undo step.
fn each(
    s: &mut Session,
    p: &Value,
    c: &str,
    label: &str,
    mut edit: impl FnMut(&mut Session, lightcraft_catalog::PhotoId, &mut DevelopSettings) -> Result<()>,
) -> Result<usize> {
    let ids = s.targets(p)?;
    if ids.is_empty() {
        return Err(bad(c, "no photo selected"));
    }
    let mut ops = Vec::new();
    for id in ids {
        let Some(own) = s.develop_of(id) else { return Err(bad(c, format!("no such photo: {}", id.0))) };
        let mut d = (*own).clone();
        edit(s, id, &mut d)?;
        ops.extend(s.develop_op(id, d, label));
    }
    let n = ops.len();
    if n > 0 {
        s.commit(label, lightcraft_catalog::Op::Batch { ops })?;
    }
    Ok(n)
}

/// A band's own S-curve: steeper inside the band (centre `c`, half-width `h`) by `k`, flatter at
/// its shoulders, unchanged outside it. Monotonic for |k| < 1.25.
fn band(x: f64, c: f64, h: f64, k: f64) -> f64 {
    let t = (x - c) / h;
    if t.abs() >= 1.0 { x } else { x + k * (x - c) * (1.0 - t * t).powi(2) }
}

fn tone_contrast(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "develop.toneContrast";
    let given: Vec<Option<f64>> = TONE_BANDS.iter().map(|(k, _, _)| num(p, k, -100.0, 100.0)).collect();
    let none = given.iter().all(Option::is_none);
    let amounts: Vec<f64> = given.iter().zip(TONE_DEFAULT).map(|(g, d)| if none { d } else { g.unwrap_or(0.0) }).collect();
    let n = each(s, p, C, "Tone Contrast", |_, _, d| {
        let old = &d.curve.master;
        let before = (!ToneCurve::point_curve_is_identity(old)).then(|| MonotoneCurve::new(&old.iter().map(|q| (q.x, q.y)).collect::<Vec<_>>()));
        d.curve.master = (0..CURVE_POINTS)
            .map(|i| {
                let x = i as f64 / (CURVE_POINTS - 1) as f64;
                let y = TONE_BANDS
                    .iter()
                    .zip(&amounts)
                    .fold(before.as_ref().map_or(x, |b| b.eval(x)), |y, ((_, c, h), a)| band(y, *c, *h, TONE_GAIN * a / 100.0));
                Point::new(x, y.clamp(0.0, 1.0))
            })
            .collect();
        if ToneCurve::point_curve_is_identity(&d.curve.master) {
            d.curve.master.clear();
        }
        Ok(())
    })?;
    let set: serde_json::Map<String, Value> =
        TONE_BANDS.iter().zip(&amounts).filter(|(_, a)| **a != 0.0).map(|((k, _, _), a)| (k.to_string(), json!(a))).collect();
    Ok(json!({"changed": n, "added": set}))
}

/// Enhance Sky's mask adjustments for `amount` (0..100).
fn sky_adjust(amount: f64) -> LocalAdjustments {
    let k = amount / 100.0;
    LocalAdjustments { dehaze: 30.0 * k, saturation: 25.0 * k, highlights: -30.0 * k, exposure: -0.2 * k, clarity: 10.0 * k, ..Default::default() }
}

fn sky_enhance(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "develop.skyEnhance";
    let amount = num(p, "amount", 0.0, 100.0).unwrap_or(50.0);
    let mut with_depth = 0;
    let n = each(s, p, C, "Enhance Sky", |s, id, d| {
        let exists = d.masks.iter().any(|m| m.name == SKY);
        // the farthest depths, when the photo has (or can get) a depth map: without one the
        // sky is the heuristic's bright, smooth top of the frame alone
        let depth = if exists || amount == 0.0 { None } else { crate::depth::depth_map(s, id).ok() };
        with_depth += usize::from(depth.is_some() || d.masks.iter().any(|m| m.name == SKY && m.components.len() > 1));
        let shape = || {
            let mut c = vec![one(MaskShape::Sky)];
            if let Some(g) = depth {
                c.push(MaskComponent {
                    name: None,
                    op: MaskOp::Intersect,
                    invert: false,
                    shape: MaskShape::DepthRange { lo: 0.8, hi: 1.0, feather: 0.15, depth: Some(g) },
                });
            }
            c
        };
        put_mask(d, SKY, shape, (amount > 0.0).then(|| sky_adjust(amount)), 40.0);
        Ok(())
    })?;
    Ok(json!({"changed": n, "amount": amount, "withDepth": with_depth}))
}

/// Atmosphere's mask adjustments for `amount` (−100..100) and `warmth` (Temperature).
fn atmosphere_adjust(amount: f64, warmth: f64) -> LocalAdjustments {
    let k = amount / 100.0;
    if k >= 0.0 {
        // haze: veiled, softer, paler and a little lighter in the distance
        LocalAdjustments { dehaze: -60.0 * k, clarity: -20.0 * k, saturation: -20.0 * k, exposure: 0.15 * k, temp: warmth, ..Default::default() }
    } else {
        // the distance cleared of the haze it has
        LocalAdjustments { dehaze: -60.0 * k, clarity: -10.0 * k, saturation: -10.0 * k, temp: warmth, ..Default::default() }
    }
}

fn atmosphere(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "develop.atmosphere";
    let amount = num(p, "amount", -100.0, 100.0).unwrap_or(35.0);
    let warmth = num(p, "warmth", -100.0, 100.0);
    let n = each(s, p, C, "Atmosphere", |s, id, d| {
        let exists = d.masks.iter().any(|m| m.name == ATMOSPHERE);
        let warm = warmth.unwrap_or_else(|| d.masks.iter().find(|m| m.name == ATMOSPHERE).map_or(0.0, |m| m.adjust.temp));
        let depth = if exists || amount == 0.0 { None } else { Some(crate::depth::depth_map(s, id)?) };
        // the stored depth is 1 − the model's (relative) disparity, so distance grows like
        // 1 / (1 − depth): a ramp over the last quarter rises about as haze does with distance
        // (a third at 5× the nearest, two thirds at 10×), and the foreground stays clear
        let shape = || vec![one(MaskShape::DepthRange { lo: 1.0, hi: 1.0, feather: 0.25, depth })];
        put_mask(d, ATMOSPHERE, shape, (amount != 0.0).then(|| atmosphere_adjust(amount, warm)), 0.0);
        Ok(())
    })?;
    Ok(json!({"changed": n, "amount": amount}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "develop.toneContrast",
            "Tone Contrast",
            ["Photo", "Color & Retouch"],
            None,
            "{ids?, shadows?, midtones?, highlights?: −100..100 (none given: 10, 25, 15; a band not given: 0)} — contrast in one tonal band without moving the others: a small S-curve inside each band (shadows around 0.25, midtones 0.5, highlights 0.78 of the curve, ±0.2, so the deepest blacks stay; slope in its middle 1 + 0.6 × amount/100), composed onto the photo's master tone curve, black and white kept; negative flattens the band; editable in the Tone Curve; one undo step for the selected photos → {changed, added: {band: amount}}",
            has_selection,
            tone_contrast
        ),
        cmd!(
            "develop.skyEnhance",
            "Enhance Sky",
            ["Photo", "Color & Retouch"],
            None,
            "{ids?, amount?: 0..100 (default 50; 0 removes it)} — a deeper sky with clearer clouds: an \"Enhance Sky\" mask (Sky, kept to the farthest depths of the photo's depth map when the depth model is installed or the photo has a map) with Dehaze, Saturation, Highlights, Exposure and Clarity scaled by the amount, editable in Masking; one undo step → {changed, amount, withDepth: photos whose sky uses the depth map}",
            has_selection,
            sky_enhance
        ),
        cmd!(
            "develop.atmosphere",
            "Atmosphere",
            ["Photo", "Color & Retouch"],
            None,
            "{ids?, amount?: −100..100 (default 35; negative clears haze in the distance; 0 removes it), warmth?: Temperature of the haze −100..100} — haze that thickens with distance, from the photo's depth map: an \"Atmosphere\" mask whose strength rises over the farthest quarter of the depth map (about as haze thickens with distance), with Dehaze (−0.6 × amount), Clarity, Saturation and a little Exposure, editable in Masking; needs the depth model (`depth.model.download`) unless the photo already holds a depth map; one undo step → {changed, amount}",
            has_selection,
            atmosphere
        ),
    ]
}
