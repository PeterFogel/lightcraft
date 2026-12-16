//! Relight by Depth: light the near part of the photo and the far part separately, from the photo's
//! depth map, as two ordinary masks the Masking panel can change or delete.
//!
//! - **Relight Near**: strongest at the photo's nearest depth, fading out linearly by the depth
//!   where the photo divides into near and far ([`crate::depth::split`], or `depth`).
//! - **Relight Far**: nothing up to that depth, then growing linearly to the photo's farthest.
//!
//! Each gets its own Exposure and Temperature, so a subject can be lifted a little and a busy
//! background calmed, or a warm foreground set against a cooler distance. Between the two the
//! light changes gradually with depth, and the masks' edges follow the photo's (Depth Range
//! masks snap the map's soft edges to the picture's).
//!
//! Running it again replaces the two masks it made before.

use lightcraft_develop::{LocalAdjustments, Mask, MaskComponent, MaskOp, MaskShape, SegMask};
use serde_json::{Value, json};

use super::{CommandSpec, bad, cmd, f64_or, has_selection};
use crate::{Result, Session};

/// The names of the masks this command makes (and replaces when it runs again).
pub(crate) const NEAR: &str = "Relight Near";
pub(crate) const FAR: &str = "Relight Far";
/// The history label of this command's edits.
const LABEL: &str = "Relight by Depth";

/// The two masks' shapes for a photo whose depth map is `map`, dividing at depth `at`.
fn shapes(map: &SegMask, at: f64) -> (MaskShape, MaskShape) {
    let at = at.clamp(0.02, 0.98);
    // (Depth Range falls off linearly over `feather` past each end: a range that is a single
    // point at one end of the depths, with the division as its feather, is a ramp to it)
    let near = MaskShape::DepthRange { lo: 0.0, hi: 0.0, feather: at, depth: Some(map.clone()) };
    let far = MaskShape::DepthRange { lo: 1.0, hi: 1.0, feather: 1.0 - at, depth: Some(map.clone()) };
    (near, far)
}

fn component(shape: MaskShape) -> MaskComponent {
    MaskComponent { name: None, op: MaskOp::Add, invert: false, shape }
}

fn relight(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "develop.relight";
    let near_ev = f64_or(p, "near", 0.25).clamp(-2.0, 2.0);
    let far_ev = f64_or(p, "far", -0.25).clamp(-2.0, 2.0);
    let near_temp = f64_or(p, "nearTemp", 0.0).clamp(-100.0, 100.0);
    let far_temp = f64_or(p, "farTemp", 0.0).clamp(-100.0, 100.0);
    let at = p.get("depth").and_then(Value::as_f64).filter(|v| v.is_finite());
    let ids = s.targets(p)?;
    let mut ops = Vec::new();
    let mut photos = Vec::new();
    for id in &ids {
        let map = crate::depth::depth_map(s, *id)?;
        let split = at.unwrap_or_else(|| crate::depth::split(&map));
        let (near, far) = shapes(&map, split);
        let Some(own) = s.develop_of(*id) else { return Err(bad(C, format!("no such photo: {}", id.0))) };
        let mut d = (*own).clone();
        d.masks.retain(|m| m.name != NEAR && m.name != FAR);
        for (name, shape, exposure, temp) in [(NEAR, near, near_ev, near_temp), (FAR, far, far_ev, far_temp)] {
            if exposure == 0.0 && temp == 0.0 {
                continue;
            }
            let mid = d.next_mask_id();
            d.masks.push(Mask {
                id: mid,
                name: name.into(),
                components: vec![component(shape)],
                adjust: LocalAdjustments { exposure, temp, ..Default::default() },
                ..Default::default()
            });
        }
        photos.push(json!({"id": id.0, "depth": (split * 1000.0).round() / 1000.0}));
        ops.extend(s.develop_op(*id, d, LABEL));
    }
    let n = ops.len();
    if n > 0 {
        s.commit(LABEL, lightcraft_catalog::Op::Batch { ops })?;
    }
    Ok(json!({"changed": n, "photos": photos}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "develop.relight",
        "Relight by Depth",
        ["Photo", "Color & Retouch"],
        None,
        "{ids?, near?: EV −2..2 (default +0.25), far?: EV −2..2 (default −0.25), nearTemp?: −100..100 (0), farTemp?: −100..100 (0), depth?: 0 nearest … 1 farthest (default: where the photo divides into near and far)} — from each selected photo's depth map, a \"Relight Near\" mask (strongest at the nearest depth, fading out by `depth`) and a \"Relight Far\" mask (from `depth`, strongest at the farthest) with those Exposure and Temperature values, so the light changes gradually with depth; a mask with nothing to do is left out; running it again replaces both; one undo step; needs the depth model (`depth.model.download`) unless the photo already holds a depth map → {changed, photos: [{id, depth}]}",
        has_selection,
        relight
    )]
}
