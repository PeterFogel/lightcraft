//! Color Contrast: one colour gets lighter and its opposite darker, so the picture gains depth
//! between them without more saturation (warm skin against a cool background, an orange roof
//! against a blue sky).
//!
//! It is written into the colour mixer's Luminance sliders, so it stays visible and editable: the
//! chosen hue's band moves by `amount`, the bands around it by less, the opposite bands the other
//! way (the cosine of each band's distance from the hue), and it adds to what the sliders hold.

use lightcraft_develop::Hsl;
use serde_json::{Value, json};

use super::{CommandSpec, bad, cmd, f64_or, has_selection};
use crate::{Result, Session};

/// The history label of this command's edits.
pub(crate) const LABEL: &str = "Color Contrast";

/// The hue each colour-mixer band stands for (degrees on the colour wheel), in the mixer's order.
const BAND_HUES: [f64; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 270.0, 300.0];
const BAND_NAMES: [&str; 8] = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"];

/// The hue asked for: degrees, or a band's name.
fn hue_param(p: &Value, c: &str) -> Result<f64> {
    match p.get("hue") {
        None | Some(Value::Null) => Ok(30.0),
        Some(Value::String(name)) => BAND_NAMES
            .iter()
            .position(|n| n.eq_ignore_ascii_case(name))
            .map(|i| BAND_HUES[i])
            .ok_or_else(|| bad(c, format!("unknown colour `{name}` ({})", BAND_NAMES.join(", ")))),
        Some(v) => v.as_f64().filter(|h| h.is_finite()).map(|h| h.rem_euclid(360.0)).ok_or_else(|| bad(c, "`hue` must be degrees or a colour name")),
    }
}

/// How much each band's luminance moves for `amount` at `hue`.
fn shifts(hue: f64, amount: f64) -> [f64; 8] {
    BAND_HUES.map(|b| amount * (b - hue).to_radians().cos())
}

fn color_contrast(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "develop.colorContrast";
    let hue = hue_param(p, C)?;
    let amount = f64_or(p, "amount", 30.0).clamp(-100.0, 100.0);
    let ids = s.targets(p)?;
    let by = shifts(hue, amount);
    let mut ops = Vec::new();
    for id in &ids {
        let Some(own) = s.develop_of(*id) else { return Err(bad(C, format!("no such photo: {}", id.0))) };
        let mut d = (*own).clone();
        let m = &mut d.mixer;
        let bands: [&mut Hsl; 8] = [&mut m.red, &mut m.orange, &mut m.yellow, &mut m.green, &mut m.aqua, &mut m.blue, &mut m.purple, &mut m.magenta];
        for (band, shift) in bands.into_iter().zip(by) {
            band.lum = (band.lum + shift).clamp(-100.0, 100.0);
        }
        ops.extend(s.develop_op(*id, d, LABEL));
    }
    let n = ops.len();
    if n > 0 {
        s.commit(LABEL, lightcraft_catalog::Op::Batch { ops })?;
    }
    Ok(
        json!({"changed": n, "hue": hue, "luminance": BAND_NAMES.iter().zip(by).map(|(n, v)| (n.to_string(), json!((v * 10.0).round() / 10.0 + 0.0))).collect::<serde_json::Map<_, _>>()}),
    )
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "develop.colorContrast",
        "Color Contrast",
        ["Photo", "Color & Retouch"],
        None,
        "{ids?, hue?: degrees (0 red, 30 orange, 60 yellow, 120 green, 180 aqua, 240 blue, 270 purple, 300 magenta) or one of those names (default orange), amount?: −100..100 (default 30)} — the colour at `hue` gets lighter and its opposite darker (negative amount: the other way round), written into the colour mixer's Luminance sliders (added to what they hold: the band at the hue by `amount`, the others by the cosine of their distance from it), so it stays editable; one undo step for the selected photos → {changed, hue, luminance: {band: shift}}",
        has_selection,
        color_contrast
    )]
}
