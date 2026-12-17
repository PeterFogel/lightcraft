//! `develop.castFaces`: keep Color Cast's skin protection to the people in each photo.
//!
//! Skin protection on its own goes by colour, so warm wood, sand or a lamp-lit wall the colour of skin is spared
//! too, and keeps the yellow that Color Cast was asked to take out. With the faces known it reaches only the skin
//! around them ([`lightcraft_pipeline::cast::People`]). The faces are the photo's face regions (from Lightroom,
//! drawn, or found before); a photo without any is looked at by the YuNet face detector.

use std::sync::Arc;

use lightcraft_catalog::{Op, PhotoId};
use lightcraft_develop::DevelopSettings;
use lightcraft_faces::yunet::{Detector, Options};
use lightcraft_meta::RegionKind;
use serde_json::{Value, json};

use super::face_detect::{NOT_INSTALLED, NoDetector, detector, look_job, rendered_rgb};
use super::{CommandSpec, bad, cmd, has_selection};
use crate::media::RenderJob;
use crate::{Result, Session};

const C: &str = "develop.castFaces";
/// Why a photo is left out when the detector isn't installed.
pub const NEEDS_DETECTOR: &str = NOT_INSTALLED;
const LABEL: &str = "Protect Skin on Faces";
/// Long edge of the picture the detector looks at (as `faces.detect`).
const LOOK_EDGE: usize = 1280;
/// Skin protection a photo gets when it had none: asking for it on the faces means wanting it.
pub(crate) const DEFAULT_SKIN: f64 = 60.0;

/// One photo whose faces are wanted: what finding them takes, read from the session so the finding itself can run
/// on another thread (the app's background task).
pub struct FaceSearch {
    pub id: PhotoId,
    /// The photo's settings as they were read.
    pub settings: Arc<DevelopSettings>,
    how: How,
}

enum How {
    /// The photo's face regions.
    Regions(Vec<[f32; 4]>),
    Detect(Arc<Detector>, Box<RenderJob>),
    NotInstalled,
    Failed(String),
}

/// Why a photo is left out.
pub enum NoFaces {
    /// It needs the face detector, which isn't installed.
    NotInstalled,
    Failed(String),
}

impl std::fmt::Display for NoFaces {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NoFaces::NotInstalled => f.write_str(NEEDS_DETECTOR),
            NoFaces::Failed(why) => f.write_str(why),
        }
    }
}

/// The searches for the photos `p` names (`ids`, else the selection).
pub fn face_searches(s: &mut Session, p: &Value) -> Result<Vec<FaceSearch>> {
    let ids = s.targets(p)?;
    let mut det = None;
    ids.into_iter()
        .map(|id| {
            let photo = s.catalog.photo(id).ok_or_else(|| bad(C, format!("no such photo: {}", id.0)))?;
            let regions: Vec<[f32; 4]> = (photo.meta.regions.iter())
                .filter(|r| r.kind == RegionKind::Face)
                .map(|r| [r.rect.x0 as f32, r.rect.y0 as f32, r.rect.x1 as f32, r.rect.y1 as f32])
                .collect();
            let how = if regions.is_empty() {
                match det.get_or_insert_with(|| detector(s)) {
                    Ok(d) => match look_job(s, id, LOOK_EDGE) {
                        Some(job) => How::Detect(d.clone(), Box::new(job)),
                        None => How::Failed("no such photo".into()),
                    },
                    Err(NoDetector::NotInstalled) => How::NotInstalled,
                    Err(NoDetector::Unusable(why)) => How::Failed(why.clone()),
                }
            } else {
                How::Regions(regions)
            };
            Ok(FaceSearch { id, settings: s.develop_of(id).unwrap_or_default(), how })
        })
        .collect()
}

impl FaceSearch {
    /// Whether finding them decodes the photo and runs the detector (seconds over a selection).
    pub fn is_slow(&self) -> bool {
        matches!(self.how, How::Detect(..))
    }

    /// The photo's faces as `[x0, y0, x1, y1]` fractions of the upright, uncropped photo, the largest first and no
    /// more than skin protection keeps to, and where they came from.
    pub fn find(self) -> std::result::Result<(Vec<[f32; 4]>, &'static str), NoFaces> {
        let (mut faces, from) = match self.how {
            How::Regions(r) => (r, "regions"),
            How::Detect(d, job) => {
                let (rgb, w, h) = rendered_rgb(*job).map_err(NoFaces::Failed)?;
                let found = d.detect(&rgb, w, h, &Options::default()).map_err(|e| NoFaces::Failed(e.to_string()))?;
                (found.iter().map(|f| [f.x0, f.y0, f.x1, f.y1]).collect(), "detector")
            }
            How::NotInstalled => return Err(NoFaces::NotInstalled),
            How::Failed(why) => return Err(NoFaces::Failed(why)),
        };
        let area = |f: &[f32; 4]| (f[2] - f[0]) * (f[3] - f[1]);
        faces.sort_by(|a, b| area(b).total_cmp(&area(a)));
        faces.truncate(lightcraft_pipeline::cast::MAX_PEOPLE);
        Ok((faces, from))
    }
}

/// `d` with skin protection kept to `faces`.
pub fn protect_faces(d: &DevelopSettings, faces: Vec<[f32; 4]>) -> DevelopSettings {
    let mut d = d.clone();
    // (a photo without people has nothing to protect: turning it on there would only mark the photo as edited)
    if !faces.is_empty() {
        if d.cast.skin <= 0.0 {
            d.cast.skin = DEFAULT_SKIN;
        }
        d.set_section_enabled("cast", true);
    }
    d.cast_people = Some(faces);
    d
}

fn cast_faces(s: &mut Session, p: &Value) -> Result<Value> {
    let (mut ops, mut photos, mut missing) = (Vec::new(), Vec::new(), 0usize);
    if p.get("everywhere").and_then(Value::as_bool).unwrap_or(false) {
        for id in s.targets(p)? {
            let mut d = (*s.develop_of(id).ok_or_else(|| bad(C, format!("no such photo: {}", id.0)))?).clone();
            d.cast_people = None;
            photos.push(json!({"id": id.0}));
            ops.extend(s.develop_op(id, d, LABEL));
        }
    } else {
        let (mut found, mut failed) = (false, None);
        for search in face_searches(s, p)? {
            let (id, settings) = (search.id, search.settings.clone());
            match search.find() {
                Ok((faces, from)) => {
                    found = true;
                    photos.push(json!({"id": id.0, "faces": faces.len(), "from": from}));
                    ops.extend(s.develop_op(id, protect_faces(&settings, faces), LABEL));
                }
                Err(NoFaces::NotInstalled) => missing += 1,
                Err(NoFaces::Failed(e)) => {
                    photos.push(json!({"id": id.0, "error": &e}));
                    failed.get_or_insert(e);
                }
            }
        }
        // nothing done is an error, not an empty success
        if !found && missing > 0 {
            return Err(NoDetector::NotInstalled.into_error(C));
        }
        if let (false, Some(e)) = (found, failed) {
            return Err(bad(C, e));
        }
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
        ["Photo", "Color Cast"],
        None,
        "{ids?, everywhere?: bool (false)} — keep Color Cast's skin protection to the people in each photo (the selection, else the active photo): their face regions, or the faces the YuNet detector finds in a photo without any (`faces.models.download {id: \"yunet-2023mar\"}`); a photo with no faces then gets no protection. Turns protection on (60) where it was off. `everywhere: true` goes back to protecting every skin-coloured area. One undo step → {changed, photos: [{id, faces: the faces protection keeps to (the largest, at most 32), from: regions|detector} | {id, error}], needDetector: photos left out because the detector isn't installed}",
        has_selection,
        cast_faces
    )]
}
