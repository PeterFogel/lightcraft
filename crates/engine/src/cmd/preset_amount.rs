//! Fork: a preset's amount stays adjustable. `preset.apply` remembers on the photo which preset it
//! was, at what amount, and the photo's values before it of the controls it changed
//! ([`lightcraft_develop::AppliedPreset`]). `preset.amount` later moves those controls by what the
//! new amount changes, measured on the settings from before the preset, so edits made since (on the
//! same sliders or others) stay. Only numeric controls move with the amount: a profile, a curve or a
//! mask the preset set stays as it was applied.

use lightcraft_catalog::{Op, PhotoId};
use lightcraft_develop::{AppliedPreset, DevelopSettings, Preset, controls};
use serde_json::{Value, json};

use super::{CommandSpec, bad, cmd, has_active};
use crate::{Result, Session};

/// What `preset.apply` remembers: `amount` (1.0 = 100 %) of `preset`, applied to `before` and giving `after`.
pub(crate) fn record(preset: &Preset, amount: f64, before: &DevelopSettings, after: &DevelopSettings) -> AppliedPreset {
    let before = controls::CONTROLS
        .iter()
        .filter_map(|c| {
            let (b, a) = (controls::get(before, c.id)?, controls::get(after, c.id)?);
            ((a - b).abs() > 1e-9).then(|| (c.id.to_string(), b))
        })
        .collect();
    AppliedPreset { id: preset.id.clone(), name: preset.name.clone(), amount, before }
}

/// Photo `id`'s settings with its preset at `amount` (1.0 = 100 %): `None` when it has none, or
/// the preset is gone, or the amount is the one it has.
pub fn with_amount(s: &Session, id: PhotoId, amount: f64) -> Option<DevelopSettings> {
    let current = s.develop_of(id)?;
    let applied = current.preset.0.clone()?;
    let preset = s.presets.iter().find(|p| p.id == applied.id)?;
    if (applied.amount - amount).abs() < 1e-9 {
        return None;
    }
    // the settings the preset was applied to, as far as they matter to it
    let mut base = (*current).clone();
    base.preset = lightcraft_develop::PresetMark(None);
    for (k, v) in &applied.before {
        controls::set(&mut base, k, *v);
    }
    let then = s.preset_applied_on(id, preset, &base, applied.amount)?;
    let now = s.preset_applied_on(id, preset, &base, amount)?;
    let mut next = (*current).clone();
    for c in controls::CONTROLS {
        let (Some(a), Some(b), Some(v)) = (controls::get(&then, c.id), controls::get(&now, c.id), controls::get(&next, c.id)) else { continue };
        if (b - a).abs() > 1e-9 {
            controls::set(&mut next, c.id, (v + b - a).clamp(c.min, c.max));
        }
    }
    next.preset = lightcraft_develop::PresetMark(Some(AppliedPreset { amount, ..applied }));
    Some(next)
}

fn set_amount(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "preset.amount";
    let amount = p.get("amount").and_then(Value::as_f64).ok_or_else(|| bad(C, "`amount` (0..200) is required"))?.clamp(0.0, 200.0) / 100.0;
    let ids = s.targets(&json!({"ids": p.get("ids")}))?;
    // one photo (the slider in the Presets panel): as any slider, so a drag is one undo step
    if let [id] = ids[..]
        && s.active() == Some(id)
    {
        let Some(next) = with_amount(s, id, amount) else { return Ok(json!({"changed": 0})) };
        let label = format!("Preset Amount: {}", next.preset.as_ref().map(|a| a.name.as_str()).unwrap_or_default());
        s.set_develop(id, next, &label)?;
        return Ok(json!({"changed": 1}));
    }
    let mut ops: Vec<Op> = Vec::new();
    for id in ids {
        if let Some(next) = with_amount(s, id, amount) {
            ops.extend(s.develop_op(id, next, "Preset Amount"));
        }
    }
    let n = ops.len();
    if n > 0 {
        s.commit("Preset Amount", Op::Batch { ops })?;
    }
    Ok(json!({"changed": n}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "preset.amount",
        "Preset Amount",
        [],
        None,
        "{amount: 0..200 (percent), ids?} (default: the selection) — change the amount of the preset each photo was given last (develop.get → preset: {id, name, amount}), also after other edits and a restart: the controls the preset changed move by what the new amount changes, so later edits stay; a profile, curve or mask it set stays as applied. Photos with no preset, or whose preset was removed, are left alone → {changed}",
        has_active,
        set_amount
    )]
}
