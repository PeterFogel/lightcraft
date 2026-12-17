//! Auto Settings, Color Cast Auto and Protect Skin on Faces decode a selection off the UI thread and commit it as one undo step.
use crate::LightcraftApp;
use lightcraft_catalog::{Op, PhotoId};
use lightcraft_develop::DevelopSettings;
use lightcraft_engine::cmd::cast_faces::{FaceSearch, face_searches, protect_faces};
use lightcraft_engine::media::{SourceLevel, SourceRef};
use lightcraft_pipeline::SourceInfo;
use serde_json::{Value, json};
use std::sync::{Arc, atomic::AtomicBool};

const LABEL: &str = "Auto Settings";

/// What is set on each photo.
#[derive(Clone, Copy)]
enum Job {
    Tone,
    /// Color Cast Auto, with its strength (0..1).
    Cast(f32),
    /// Color Cast's skin protection kept to the faces (`Work::Faces`).
    Faces,
}
impl Job {
    /// The command, its task's label and its undo step's.
    fn names(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Job::Tone => ("develop.auto", LABEL, "Auto"),
            Job::Cast(_) => ("develop.castAuto", "Remove Color Cast", "Color Cast Auto"),
            Job::Faces => ("develop.castFaces", "Protect Skin on Faces", "Protect Skin on Faces"),
        }
    }
}
struct Input {
    id: PhotoId,
    settings: Arc<DevelopSettings>,
    work: Work,
}
/// What a photo's new settings are made from.
enum Work {
    Pixels(SourceRef, Box<SourceInfo>),
    Faces(FaceSearch),
}
struct Prepared {
    job: Job,
    library: u64,
    commits: u64,
    inputs: Vec<Input>,
}
struct Completed {
    job: Job,
    library: u64,
    commits: u64,
    /// Each photo's settings as they were read, and with Auto.
    settings: Vec<(PhotoId, Arc<DevelopSettings>, DevelopSettings)>,
    /// Photos left out because they could not be read.
    skipped: usize,
    /// Why the first of them was.
    why: Option<String>,
}

fn prepare(app: &mut LightcraftApp, params: &Value, job: Job) -> Result<Prepared, String> {
    let ids = app.session.targets(params).map_err(|e| e.to_string())?;
    let mut inputs = Vec::with_capacity(ids.len());
    for id in ids {
        let photo = app.session.catalog.photo(id).ok_or_else(|| format!("{}: no such photo", job.names().1))?.clone();
        let settings = app.session.develop_of(id).ok_or_else(|| format!("{}: no develop settings", job.names().1))?;
        let info = app.session.source_info(id);
        let source = app.session.media.source_ref(&photo, SourceLevel::Thumb);
        inputs.push(Input { id, settings, work: Work::Pixels(source, Box::new(info)) });
    }
    Ok(Prepared { job, library: app.session.library_generation(), commits: app.session.commits(), inputs })
}
impl Prepared {
    fn run(self, progress: Option<&lightcraft_engine::activity::TaskHandle>) -> Result<Completed, String> {
        let total = self.inputs.len() as u64;
        let mut settings = Vec::with_capacity(self.inputs.len());
        let mut failed: Option<String> = None;
        let mut skipped = 0;
        for (i, input) in self.inputs.into_iter().enumerate() {
            if progress.is_some_and(|p| p.is_cancelled()) {
                return Err(format!("{} cancelled", self.job.names().1));
            }
            // a photo that can't be read (offline, no decoder) is left out, not the whole selection
            let loaded = match input.work {
                Work::Pixels(source, info) => source.load_source().map(|source| (source, *info)),
                Work::Faces(search) => {
                    match search.find() {
                        Ok((faces, _)) => {
                            let develop = protect_faces(&input.settings, faces);
                            settings.push((input.id, input.settings, develop));
                        }
                        Err(why) => {
                            failed.get_or_insert_with(|| why.to_string());
                            skipped += 1;
                        }
                    }
                    if let Some(p) = progress {
                        p.progress(i as u64 + 1, total);
                    }
                    continue;
                }
            };
            let (source, info) = match loaded {
                Ok(source) => source,
                Err(error) => {
                    failed.get_or_insert(error);
                    skipped += 1;
                    continue;
                }
            };
            let info = source.info_or(info);
            let develop = match self.job {
                Job::Tone => {
                    let auto = lightcraft_pipeline::auto::auto_tone(&source.image, &info, &input.settings);
                    let mut develop = (*input.settings).clone();
                    develop.light.exposure = auto.exposure;
                    develop.light.contrast = auto.contrast;
                    develop.light.highlights = auto.highlights;
                    develop.light.shadows = auto.shadows;
                    develop.light.whites = auto.whites;
                    develop.light.blacks = auto.blacks;
                    develop.color.vibrance = auto.vibrance;
                    develop.color.saturation = auto.saturation;
                    develop
                }
                Job::Cast(strength) => match lightcraft_pipeline::cast::auto_cast(&source.image, &info, &input.settings, strength) {
                    Some(develop) => develop,
                    None => {
                        failed.get_or_insert_with(|| "a black and white photo has no color cast to remove".into());
                        skipped += 1;
                        continue;
                    }
                },
                Job::Faces => continue, // its work is `Work::Faces`
            };
            settings.push((input.id, input.settings, develop));
            if let Some(p) = progress {
                p.progress(i as u64 + 1, total);
            }
        }
        if progress.is_some_and(|p| p.is_cancelled()) {
            return Err(format!("{} cancelled", self.job.names().1));
        }
        if let (true, Some(error)) = (settings.is_empty(), &failed) {
            return Err(error.clone());
        }
        Ok(Completed { job: self.job, library: self.library, commits: self.commits, settings, skipped, why: failed })
    }
}
/// Commits it, and says how many photos were left out and why.
fn apply(app: &mut LightcraftApp, completed: Completed) -> Result<(usize, Option<String>), String> {
    let (command, label, step) = completed.job.names();
    // An undo or a live edit changes a photo's settings without a commit: compare the settings too.
    let moved = completed.settings.iter().any(|(id, before, _)| app.session.develop_of(*id).is_none_or(|now| now != *before));
    if app.session.library_generation() != completed.library || app.session.commits() != completed.commits || moved {
        return Err(format!("{label} was not applied because the library changed; try again"));
    }
    let ops: Vec<Op> = completed.settings.into_iter().filter_map(|(id, _, d)| app.session.develop_op(id, d, step)).collect();
    if ops.is_empty() && matches!(completed.job, Job::Cast(_)) {
        return Err(format!("{}: nothing to change", crate::i18n::tr(label)));
    }
    if !ops.is_empty() {
        // through the command wrapper, so sidecars and the durable save follow as for any edit
        app.session
            .execute_fn(command, |s| {
                s.commit(step, Op::Batch { ops })?;
                Ok(Value::Null)
            })
            .map_err(|e| e.to_string())?;
    }
    Ok((completed.skipped, completed.why))
}
pub(crate) fn command(app: &mut LightcraftApp, params: &Value) -> Result<Value, String> {
    start(app, params, Job::Tone)
}
/// `develop.castAuto` on the selection.
pub(crate) fn cast_command(app: &mut LightcraftApp, params: &Value) -> Result<Value, String> {
    let strength = lightcraft_engine::cmd::cast_auto_strength(params).map_err(|e| e.to_string())?;
    start(app, params, Job::Cast(strength))
}
/// `develop.castFaces` where a photo has to be decoded and looked at; `None` leaves the rest (face regions, going back
/// to every skin colour, no detector) to the engine's command, which is instant.
pub(crate) fn faces_command(app: &mut LightcraftApp, params: &Value) -> Option<Result<Value, String>> {
    if params.get("everywhere").and_then(Value::as_bool).unwrap_or(false) {
        return None;
    }
    let searches = face_searches(&mut app.session, params).ok()?;
    if !searches.iter().any(FaceSearch::is_slow) {
        return None;
    }
    let inputs = searches.into_iter().map(|s| Input { id: s.id, settings: s.settings.clone(), work: Work::Faces(s) }).collect();
    let prepared = Prepared { job: Job::Faces, library: app.session.library_generation(), commits: app.session.commits(), inputs };
    Some(launch(app, prepared))
}
fn start(app: &mut LightcraftApp, params: &Value, job: Job) -> Result<Value, String> {
    let prepared = prepare(app, params, job)?;
    launch(app, prepared)
}
fn launch(app: &mut LightcraftApp, prepared: Prepared) -> Result<Value, String> {
    let label = prepared.job.names().1;
    if app.tasks.is_running(label) {
        return Err(format!("{label} is already running"));
    }
    let count = prepared.inputs.len();
    let cancel = Arc::new(AtomicBool::new(false));
    crate::tasks::spawn_tracked(
        app,
        label,
        "auto",
        cancel,
        move |progress| prepared.run(Some(&progress)),
        move |app, ctx, result| match result.and_then(|done| apply(app, done)) {
            Ok((0, _)) => app.toast(ctx, crate::i18n::tr(label).to_owned()),
            Ok((skipped, why)) => app.toast(ctx, skipped_text(label, skipped, why.as_deref())),
            Err(error) => app.toast(ctx, error),
        },
    )?;
    Ok(json!({"pending": true, "photos": count}))
}

/// "… : 3 photo(s) skipped (why the first was)".
pub(crate) fn skipped_text(label: &str, skipped: usize, why: Option<&str>) -> String {
    let why = why.map(|w| format!(" ({w})")).unwrap_or_default();
    format!("{}: {skipped} photo(s) skipped{why}", crate::i18n::tr(label))
}
/// What `develop.castFaces` left out, from its reply, to show; `None` when it did every photo (or runs on).
pub(crate) fn faces_left_out(reply: &Value) -> Option<String> {
    let missing = reply["needDetector"].as_u64().unwrap_or(0) as usize;
    let errors: Vec<&str> = reply["photos"].as_array().into_iter().flatten().filter_map(|p| p["error"].as_str()).collect();
    let skipped = missing + errors.len();
    let why = errors.first().copied().or((missing > 0).then_some(lightcraft_engine::cmd::cast_faces::NEEDS_DETECTOR));
    (skipped > 0).then(|| skipped_text(Job::Faces.names().1, skipped, why))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    fn app() -> LightcraftApp {
        LightcraftApp::new(lightcraft_engine::Session::with_demo(), crate::Services::default())
    }
    #[test]
    fn selection_auto_is_deferred_and_commits_once() {
        let mut app = app();
        let ids: Vec<_> = app.session.catalog.photos().take(3).map(|p| p.id).collect();
        app.session.execute("library.select", &json!({"ids": ids.iter().map(|i| i.0).collect::<Vec<_>>()})).unwrap();
        let before = app.session.commits();
        let reply = app.run("develop.auto", json!({})).unwrap();
        assert_eq!(reply["pending"], true);
        assert_eq!(reply["photos"], 3);
        assert_eq!(app.session.commits(), before, "decoding cannot mutate the UI session");
        assert!(app.tasks.is_running(LABEL));
        assert!(crate::tasks::wait_for(&mut app, &egui::Context::default(), LABEL, std::time::Duration::from_secs(60)));
        assert_eq!(app.session.commits(), before + 1);
        for id in ids {
            assert_eq!(app.session.develop_of(id).unwrap().color.vibrance, 30.0);
        }
    }
    #[test]
    fn selection_auto_does_not_overwrite_newer_edits_or_another_library() {
        let mut app = app();
        let done = prepare(&mut app, &json!({}), Job::Tone).unwrap().run(None).unwrap();
        app.session.execute("develop.set", &json!({"control":"light.exposure", "value": 1.25})).unwrap();
        let before = app.session.commits();
        assert!(apply(&mut app, done).is_err());
        assert_eq!(app.session.commits(), before);
        let done = prepare(&mut app, &json!({}), Job::Tone).unwrap().run(None).unwrap();
        app.session = lightcraft_engine::Session::with_demo();
        assert!(apply(&mut app, done).is_err());
    }
    #[test]
    fn color_cast_auto_sets_every_selected_photo_in_one_undo_step() {
        let mut app = app();
        let ids: Vec<_> = app.session.catalog.photos().take(3).map(|p| p.id).collect();
        app.session.execute("library.select", &json!({"ids": ids.iter().map(|i| i.0).collect::<Vec<_>>()})).unwrap();
        let before = app.session.commits();
        assert!(app.run("develop.castAuto", json!({"strength": 2})).is_err());
        assert_eq!(app.run("develop.castAuto", json!({})).unwrap()["photos"], 3);
        let label = Job::Cast(1.0).names().1;
        assert!(crate::tasks::wait_for(&mut app, &egui::Context::default(), label, std::time::Duration::from_secs(60)));
        assert_eq!(app.session.commits(), before + 1);
        // each from its own cast, as the engine's command sets it
        let cast = |app: &LightcraftApp| ids.iter().map(|id| app.session.develop_of(*id).unwrap().cast).collect::<Vec<_>>();
        let set = cast(&app);
        assert!(set.iter().any(|c| !c.is_default()), "{set:?}");
        app.session.execute("edit.undo", &json!({})).unwrap();
        assert!(cast(&app).iter().all(|c| c.is_default()));
        app.session.execute("develop.castAuto", &json!({})).unwrap();
        assert_eq!(cast(&app), set);
    }
}
