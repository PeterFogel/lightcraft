//! `develop.castFaces`: keep Color Cast's skin protection to the people in each photo.
//!
//! Skin protection on its own goes by colour, so warm wood, sand or a lamp-lit wall the colour of skin is spared
//! too, and keeps the yellow that Color Cast was asked to take out. With the faces known it reaches only the skin
//! around them ([`lightcraft_pipeline::cast::People`]). The faces are the photo's face regions (from Lightroom,
//! drawn, or found before); a photo without any is looked at by the YuNet face detector.

use std::sync::Arc;

use lightcraft_catalog::{Op, PhotoId};
use lightcraft_faces::yunet::{Detector, Options};
use lightcraft_meta::RegionKind;
use serde_json::{Value, json};

use super::face_detect::{NoDetector, detector, render_rgb};
use super::{CommandSpec, bad, cmd, has_selection};
use crate::{Result, Session};

const C: &str = "develop.castFaces";
const LABEL: &str = "Protect Skin on Faces";
/// Long edge of the picture the detector looks at (as `faces.detect`).
const LOOK_EDGE: usize = 1280;
/// Skin protection a photo gets when it had none: asking for it on the faces means wanting it.
pub(crate) const DEFAULT_SKIN: f64 = 60.0;

/// The photo's faces as `[x0, y0, x1, y1]` fractions of the upright, uncropped photo, and where they came from.
fn faces_of(
    s: &mut Session,
    id: PhotoId,
    det: &mut Option<std::result::Result<Arc<Detector>, NoDetector>>,
) -> std::result::Result<(Vec<[f32; 4]>, &'static str), String> {
    let regions: Vec<[f32; 4]> = s
        .catalog
        .photo(id)
        .map(|p| {
            p.meta
                .regions
                .iter()
                .filter(|r| r.kind == RegionKind::Face)
                .map(|r| [r.rect.x0 as f32, r.rect.y0 as f32, r.rect.x1 as f32, r.rect.y1 as f32])
                .collect()
        })
        .unwrap_or_default();
    if !regions.is_empty() {
        return Ok((regions, "regions"));
    }
    let d = match det.get_or_insert_with(|| detector(s)) {
        Ok(d) => d.clone(),
        Err(NoDetector::NotInstalled) => return Err("not-installed".into()),
        Err(NoDetector::Unusable(why)) => return Err(why.clone()),
    };
    let (rgb, w, h) = render_rgb(s, id, LOOK_EDGE)?;
    let found = d.detect(&rgb, w, h, &Options::default()).map_err(|e| e.to_string())?;
    Ok((found.iter().map(|f| [f.x0, f.y0, f.x1, f.y1]).collect(), "detector"))
}

fn cast_faces(s: &mut Session, p: &Value) -> Result<Value> {
    let everywhere = p.get("everywhere").and_then(Value::as_bool).unwrap_or(false);
    let ids = s.targets(p)?;
    if let Some(id) = ids.iter().find(|id| s.catalog.photo(**id).is_none()) {
        return Err(bad(C, format!("no such photo: {}", id.0)));
    }
    let mut det = None;
    let (mut ops, mut photos, mut missing) = (Vec::new(), Vec::new(), 0usize);
    for id in ids {
        let mut d = (*s.develop_of(id).unwrap_or_default()).clone();
        if everywhere {
            d.cast_people = None;
            photos.push(json!({"id": id.0}));
        } else {
            match faces_of(s, id, &mut det) {
                Ok((faces, from)) => {
                    let protected = faces.len().min(lightcraft_pipeline::cast::MAX_PEOPLE);
                    photos.push(json!({"id": id.0, "faces": faces.len(), "protected": protected, "from": from}));
                    // asking for it on the faces means wanting it, where there are faces to protect
                    if !faces.is_empty() {
                        if d.cast.skin <= 0.0 {
                            d.cast.skin = DEFAULT_SKIN;
                        }
                        d.set_section_enabled("cast", true);
                    }
                    d.cast_people = Some(faces);
                }
                Err(e) => {
                    if e == "not-installed" {
                        missing += 1;
                    } else {
                        photos.push(json!({"id": id.0, "error": e}));
                    }
                    continue;
                }
            }
        }
        if let Some(op) = s.develop_op(id, d, LABEL) {
            ops.push(op);
        }
    }
    if ops.is_empty() && missing > 0 {
        return Err(NoDetector::NotInstalled.into_error(C));
    }
    // nothing changed because every photo failed: say why rather than seem to do nothing
    if ops.is_empty()
        && let Some(e) = photos.iter().find_map(|p| p["error"].as_str())
    {
        return Err(bad(C, e.to_string()));
    }
    let changed = ops.len();
    if changed > 0 {
        s.commit(LABEL, Op::Batch { ops })?;
    }
    Ok(json!({"changed": changed, "photos": photos, "needDetector": missing}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "develop.castFaces",
        "Protect Skin on Faces",
        ["Photo"],
        None,
        "{ids?, everywhere?: bool (false)} — keep Color Cast's skin protection to the people in each photo (the selection, else the active photo): their face regions, or the faces the YuNet detector finds in a photo without any (`faces.models.download {id: \"yunet-2023mar\"}`); a photo with no faces then gets no protection. Turns protection on (60) where it was off. `everywhere: true` goes back to protecting every skin-coloured area. One undo step → {changed, photos: [{id, faces, protected: the faces protection keeps to (the largest, at most 8), from: regions|detector} | {id, error}], needDetector: photos left out because the detector isn't installed}",
        has_selection,
        cast_faces
    )]
}
