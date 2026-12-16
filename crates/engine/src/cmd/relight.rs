//! Relight: place virtual lights on the photo and paint the scene with them.
//!
//! Each light is an ordinary mask ("Light 1", "Light 2", …) whose one component is a Light shape
//! (`lightcraft_pipeline::relight`): a soft point light over the scene's relief, read from the
//! photo's depth map, so the side of a form that faces the light gets more of it and the light
//! falls off with distance. The mask's Exposure is the light's brightness and its Temperature its
//! colour; "Only on Subject" intersects it with the photo's subject.
//!
//! "Dim the Rest" is one more mask, "Relight Ambient": everything the lights leave out, a little
//! darker, so the light reads through contrast rather than brightness alone. Its components
//! follow the lights: whenever the photo's settings change, it is rebuilt from the Light masks
//! ([`sync_ambient`]), so moving or deleting a light moves or removes its hole in the ambient.

use lightcraft_develop::{DevelopSettings, LocalAdjustments, Mask, MaskComponent, MaskOp, MaskShape};
use lightcraft_geom::Point;
use serde_json::{Value, json};

use super::{CommandSpec, bad, cmd, has_active};
use crate::{Result, Session};

/// The name of the mask that dims what the lights leave out.
pub(crate) const AMBIENT: &str = "Relight Ambient";
/// The history label of this command's edits.
const LABEL: &str = "Relight";
/// A new light's defaults: brightness (EV), warmth (Temperature), reach and height above the
/// surface (long edges), and how much the rest is dimmed (EV).
const BRIGHTNESS: f64 = 0.6;
const WARMTH: f64 = 12.0;
pub(crate) const SIZE: f64 = 0.35;
pub(crate) const HEIGHT: f64 = 0.25;
const DIM: f64 = -0.3;

fn is_light(m: &Mask) -> bool {
    m.name != AMBIENT && m.components.iter().any(|c| matches!(c.shape, MaskShape::Light { .. }))
}

/// Rebuild "Relight Ambient" from the photo's lights: what no visible light reaches (each light's
/// shape, inverted, intersected; a light kept to the subject leaves the subject out instead, so no
/// unlit, undimmed halo is left around it). Without lights it goes; while every light is hidden
/// it selects nothing but stays, with its dimming, for when they show again. A photo without it is
/// left alone.
pub(crate) fn sync_ambient(d: &mut DevelopSettings) {
    let Some(at) = d.masks.iter().position(|m| m.name == AMBIENT) else { return };
    if !d.masks.iter().any(is_light) {
        d.masks.remove(at);
        return;
    }
    let mut holes: Vec<MaskShape> = Vec::new();
    for m in d.masks.iter().filter(|m| is_light(m) && m.visible) {
        let on_subject = m.components.iter().any(|c| c.op == MaskOp::Intersect && matches!(c.shape, MaskShape::Subject));
        let shapes: Vec<MaskShape> = if on_subject {
            vec![MaskShape::Subject]
        } else {
            m.components.iter().filter(|c| matches!(c.shape, MaskShape::Light { .. })).map(|c| c.shape.clone()).collect()
        };
        for shape in shapes {
            if !holes.contains(&shape) {
                holes.push(shape);
            }
        }
    }
    let components: Vec<MaskComponent> = holes
        .into_iter()
        .enumerate()
        .map(|(i, shape)| MaskComponent { name: None, op: if i == 0 { MaskOp::Add } else { MaskOp::Intersect }, invert: true, shape })
        .collect();
    if d.masks[at].components != components {
        d.masks[at].components = components;
    }
}

/// `[x, y]` under `key`.
fn point(p: &Value, key: &str) -> Option<Point> {
    let a = p.get(key)?.as_array()?;
    let (x, y) = (a.first()?.as_f64()?, a.get(1)?.as_f64()?);
    (x.is_finite() && y.is_finite()).then(|| Point::new(x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)))
}

fn relight(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "develop.relight";
    let id = s.active().ok_or_else(|| bad(C, "no active photo"))?;
    let Some(own) = s.develop_of(id) else { return Err(bad(C, "no such photo")) };
    let mut d = (*own).clone();
    let num = |k: &str| p.get(k).and_then(Value::as_f64).filter(|v| v.is_finite());
    let light = match p.get("light").and_then(Value::as_u64) {
        // change a light: only what is given
        Some(mid) => {
            let mid = u32::try_from(mid).map_err(|_| bad(C, "no such light"))?;
            let m = d.masks.iter_mut().find(|m| m.id == mid && is_light(m)).ok_or_else(|| bad(C, format!("no light {mid} on this photo")))?;
            for c in &mut m.components {
                if let MaskShape::Light { at, height, size, .. } = &mut c.shape {
                    if let Some(q) = point(p, "at") {
                        *at = q;
                    }
                    if let Some(v) = num("height") {
                        *height = v.clamp(0.01, 2.0);
                    }
                    if let Some(v) = num("size") {
                        *size = v.clamp(0.02, 3.0);
                    }
                }
            }
            if let Some(v) = num("brightness") {
                m.adjust.exposure = v.clamp(-2.0, 2.0);
            }
            if let Some(v) = num("warmth") {
                m.adjust.temp = v.clamp(-100.0, 100.0);
            }
            mid
        }
        // only Dim the Rest
        None if point(p, "at").is_none() && num("dim").is_some() => 0,
        // a new light where asked
        None => {
            let at = point(p, "at").ok_or_else(|| bad(C, "`at` [x, y] (where to place the light) is needed"))?;
            let depth = crate::depth::depth_map(s, id)?;
            let mut components = vec![MaskComponent {
                name: None,
                op: MaskOp::Add,
                invert: false,
                shape: MaskShape::Light {
                    at,
                    height: num("height").unwrap_or(HEIGHT).clamp(0.01, 2.0),
                    size: num("size").unwrap_or(SIZE).clamp(0.02, 3.0),
                    depth: Some(depth),
                },
            }];
            if p.get("subject").and_then(Value::as_bool).unwrap_or(false) {
                s.segmenter.require_model()?;
                components.push(MaskComponent { name: None, op: MaskOp::Intersect, invert: false, shape: MaskShape::Subject });
            }
            let n = d.masks.iter().filter(|m| is_light(m)).count() + 1;
            let mid = d.next_mask_id();
            d.masks.push(Mask {
                id: mid,
                name: format!("Light {n}"),
                components,
                adjust: LocalAdjustments {
                    exposure: num("brightness").unwrap_or(BRIGHTNESS).clamp(-2.0, 2.0),
                    temp: num("warmth").unwrap_or(WARMTH).clamp(-100.0, 100.0),
                    ..Default::default()
                },
                ..Default::default()
            });
            mid
        }
    };
    // Dim the Rest: asked for, or the first light's default
    let has_ambient = d.masks.iter().any(|m| m.name == AMBIENT);
    let dim = num("dim").or((!has_ambient && p.get("light").is_none()).then_some(DIM));
    if let Some(dim) = dim.map(|v| v.clamp(-2.0, 0.0)) {
        if dim == 0.0 {
            d.masks.retain(|m| m.name != AMBIENT);
        } else if let Some(m) = d.masks.iter_mut().find(|m| m.name == AMBIENT) {
            m.adjust.exposure = dim;
        } else {
            let mid = d.next_mask_id();
            d.masks.push(Mask {
                id: mid,
                name: AMBIENT.into(),
                adjust: LocalAdjustments { exposure: dim, ..Default::default() },
                ..Default::default()
            });
        }
    }
    sync_ambient(&mut d);
    let ambient = d.masks.iter().find(|m| m.name == AMBIENT).map(|m| m.id);
    s.set_develop(id, d, LABEL)?;
    Ok(json!({"light": (light > 0).then_some(light), "ambient": ambient}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "develop.relight",
        "Relight",
        ["Photo", "Color & Retouch"],
        None,
        "{at?: [x, y] (normalized, where to place a new light), light?: mask id (change that light instead: only what is given; neither: only `dim`), brightness?: EV −2..2 (new: +0.6), warmth?: Temperature −100..100 (new: +12), size?: reach in long edges 0.02..3 (new: 0.35), height?: above the surface in long edges, low rakes across the forms, high lights them from the front (new: 0.25), dim?: EV −2..0 for everything the lights leave out (the first light: −0.3; 0 removes it), subject?: bool (new light only on the subject; needs SAM 3)} — a virtual light over the scene's relief read from the depth map: a \"Light N\" mask whose Light component shades the side of forms facing it, falling off with distance and leaving the sky; Exposure is its brightness, Temperature its colour; a \"Relight Ambient\" mask dims what the lights leave out and follows them as they move; one undo step; needs the depth model (`depth.model.download`) unless the photo already holds a depth map → {light: mask id, ambient: mask id?}",
        has_active,
        relight
    )]
}
