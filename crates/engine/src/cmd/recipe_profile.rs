//! Fork: a camera profile of one named camera recipe, made from the library's raws shot with it,
//! and applied with one click to any raw.
//!
//! A Fujifilm camera can't develop one raw with another recipe, so a recipe's look is learned the
//! way a raw's own look is (`camera_preview`): from the camera JPEG inside each raw shot with it.
//! The colour pairs and tone samples of up to [`MAX_PHOTOS`] of them are pooled
//! ([`crate::camera_profiles::Pool`]) into one matrix, hue/saturation table and tone curve, written
//! as a `.dcp` camera profile ("Recipe Portra") and imported like any other. A raw given it
//! (`develop.applyRecipe`) then opens looking like the camera's JPEG of that recipe would, whatever
//! it was shot with; the recipe's clarity and grain, which a fit to the JPEG can't learn, go on top.
//!
//! Making the profile reads every photo (a second or more each): the app does it on a worker
//! thread with a row in the activity stack ([`plan`], [`fit`], [`install`]); the command does it in
//! place.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use lightcraft_catalog::{MediaKind, Op, PhotoId, Source};
use lightcraft_develop::{DevelopSettings, controls};
use serde_json::{Value, json};

use super::fuji_recipe::{NamedRecipe, local_only};
use super::{CommandSpec, always, bad, cmd, has_selection};
use crate::{Result, Session};

/// Fewest photos a recipe profile is made from: fewer show too few colours.
pub const MIN_PHOTOS: usize = 3;
/// Most photos read (spread over the dates they were taken): more add little but time.
pub const MAX_PHOTOS: usize = 40;
/// The undo step of applying a recipe profile.
pub const UNDO: &str = "Apply Camera Recipe";
/// Profile name prefix: "Recipe Portra".
const PREFIX: &str = "Recipe ";

/// The photos a recipe profile is made from.
pub struct Plan {
    /// The recipe's name, as the library has it.
    pub name: String,
    /// The raw files, at most [`MAX_PHOTOS`].
    pub files: Vec<PathBuf>,
    /// The camera the photos were taken with (most of them, when there are several).
    pub camera: String,
}

/// A fitted recipe profile, ready to import.
pub struct Fitted {
    pub name: String,
    /// Photos whose colours went into it.
    pub photos: usize,
    /// The `.dcp` file's bytes.
    pub dcp: Vec<u8>,
}

fn named<'a>(s: &'a Session, name: &str) -> Option<&'a NamedRecipe> {
    s.import_defaults.fuji_recipes.iter().find(|n| n.name.eq_ignore_ascii_case(name.trim()))
}

/// Is a photo's recipe label ("Classic Chrome · Portra", or "Portra" without a film simulation) recipe `name`'s?
fn labelled_with(label: &str, name: &str) -> bool {
    label.eq_ignore_ascii_case(name) || label.rsplit_once(" · ").is_some_and(|(_, n)| n.eq_ignore_ascii_case(name))
}

/// The library's raws shot with recipe `name`, with their files and capture times.
fn raws_shot_with(s: &Session, name: &str) -> Vec<(PathBuf, String, String)> {
    s.catalog
        .photos()
        .filter(|p| p.kind == MediaKind::Raw && !p.deleted && !p.local && labelled_with(&p.meta.recipe, name))
        .filter_map(|p| match &p.source {
            Source::File { path } => Some((PathBuf::from(path), p.meta.camera.clone(), p.captured.clone().unwrap_or_default())),
            _ => None,
        })
        .filter(|(path, _, _)| path.is_file())
        .collect()
}

/// How many of the library's raws (with their files at hand) were shot with recipe `name`.
pub fn photo_count(s: &Session, name: &str) -> usize {
    raws_shot_with(s, name).len()
}

/// The photos to make recipe `name`'s profile from: refused when the library doesn't name it or has
/// fewer than [`MIN_PHOTOS`] of its raws at hand.
pub fn plan(s: &Session, name: &str) -> Result<Plan> {
    const C: &str = "recipe.makeProfile";
    let recipe = named(s, name).ok_or_else(|| bad(C, format!("the library has no recipe named `{}` (recipe.name)", name.trim())))?;
    let mut raws = raws_shot_with(s, &recipe.name);
    // one camera: a profile belongs to one sensor
    let mut cameras: Vec<(String, usize)> = Vec::new();
    for (_, camera, _) in &raws {
        match cameras.iter_mut().find(|(c, _)| c == camera) {
            Some((_, n)) => *n += 1,
            None => cameras.push((camera.clone(), 1)),
        }
    }
    let camera = cameras.iter().max_by_key(|(_, n)| *n).map(|(c, _)| c.clone()).unwrap_or_default();
    raws.retain(|(_, c, _)| *c == camera);
    if raws.len() < MIN_PHOTOS {
        return Err(bad(C, format!("{} raws shot with `{}` are at hand; a recipe profile needs at least {MIN_PHOTOS}", raws.len(), recipe.name)));
    }
    // spread over the dates (light, scenes) rather than the first ones
    raws.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
    let found = raws.len();
    let files = if found > MAX_PHOTOS {
        (0..MAX_PHOTOS).filter_map(|k| raws.get(k * found / MAX_PHOTOS).map(|r| r.0.clone())).collect()
    } else {
        raws.into_iter().map(|r| r.0).collect()
    };
    Ok(Plan { name: recipe.name.clone(), files, camera })
}

/// Read the plan's photos (on up to 6 threads) and fit the recipe's profile. `progress` gets the
/// photos read so far; `cancel` stops between photos.
pub fn fit(plan: &Plan, cancel: &AtomicBool, progress: &(dyn Fn(usize) + Sync)) -> std::result::Result<Fitted, String> {
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 6).min(plan.files.len().max(1));
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let pools: Vec<crate::camera_profiles::Pool> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut pool = crate::camera_profiles::Pool::default();
                    while !cancel.load(Ordering::Relaxed) {
                        let Some(path) = plan.files.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                        // a file that can't be read or gives nothing is left out; the others still count
                        if let Ok(bytes) = std::fs::read(path) {
                            let _ = pool.add(&bytes);
                        }
                        progress(done.fetch_add(1, Ordering::Relaxed) + 1);
                    }
                    pool
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    if cancel.load(Ordering::Relaxed) {
        return Err("stopped".into());
    }
    let mut pool = crate::camera_profiles::Pool::default();
    for p in pools {
        pool.merge(p);
    }
    let profile = pool
        .fit(MIN_PHOTOS)
        .into_iter()
        .filter_map(std::result::Result::ok)
        .max_by_key(|p| p.files)
        .ok_or_else(|| format!("fewer than {MIN_PHOTOS} of the photos have a colour camera JPEG to learn from"))?;
    // the profile's colour model, written for the camera's own colour facts (any of its raws gives them)
    let colour = plan
        .files
        .iter()
        .find_map(|f| {
            let raw = lightcraft_raw::decode(&std::fs::read(f).ok()?).ok()?;
            let mut tags = crate::camera_preview::pooled_profile_tags(&raw, &profile)?;
            // a profile's baseline exposure is added to the file's own
            tags.baseline_exposure -= raw.color.baseline_exposure;
            Some(tags)
        })
        .ok_or("the camera's colour facts could not be read")?;
    let dcp = lightcraft_raw::dcp::DcpProfile {
        name: format!("{PREFIX}{}", plan.name),
        camera_model: plan.camera.clone(),
        color: colour,
        neutral_tint: None,
    };
    let dcp = lightcraft_raw::dcp::write_dcp(&dcp).map_err(|e| e.to_string())?;
    Ok(Fitted { name: plan.name.clone(), photos: profile.files, dcp })
}

/// Import a fitted profile as recipe `fitted.name`'s, in place of the one it had → `{profile, name, photos}`.
pub fn install(s: &mut Session, fitted: Fitted) -> Result<Value> {
    const C: &str = "recipe.makeProfile";
    let Some(i) = s.import_defaults.fuji_recipes.iter().position(|n| n.name == fitted.name) else {
        return Err(bad(C, format!("the recipe `{}` was removed meanwhile", fitted.name)));
    };
    let dir = std::env::temp_dir().join(format!("lightcraft-recipe-{}-{}", std::process::id(), crate::presets::slug(&fitted.name)));
    std::fs::create_dir_all(&dir).map_err(|e| bad(C, format!("{}: {e}", dir.display())))?;
    let file = dir.join(format!("{PREFIX}{}.dcp", fitted.name));
    let written = std::fs::write(&file, &fitted.dcp).map_err(|e| bad(C, format!("{}: {e}", file.display())));
    let imported = written.and_then(|()| super::dcp_profiles::import_files(s, &[file.to_string_lossy().to_string()]));
    let _ = std::fs::remove_dir_all(&dir);
    let (imported, failed) = imported?;
    let id = imported
        .first()
        .and_then(|v| v.get("id")?.as_str().map(str::to_string))
        .ok_or_else(|| bad(C, format!("the profile could not be imported: {}", json!(failed))))?;
    let old = s.import_defaults.fuji_recipes.get(i).and_then(|n| n.profile.clone()).filter(|o| *o != id);
    if let Some(n) = s.import_defaults.fuji_recipes.get_mut(i) {
        n.profile = Some(id.clone());
    }
    // the profile made before goes, unless photos still use it (they keep it)
    if let Some(old) = old
        && !s.catalog.photos().any(|p| !p.deleted && s.develop_of(p.id).is_some_and(|d| d.profile.id == old))
        && s.dcp_profiles.iter().any(|d| d.id == old)
    {
        super::dcp_profiles::delete(s, &json!({"id": old}))?;
    }
    s.save_prefs()?;
    Ok(json!({"profile": id, "name": fitted.name, "photos": fitted.photos}))
}

/// Gives each raw among `ids` recipe `name`'s profile and its clarity and grain, one undo step → the photos changed.
pub fn apply_named(s: &mut Session, name: &str, ids: &[PhotoId]) -> Result<usize> {
    const C: &str = "develop.applyRecipe";
    let recipe = named(s, name).ok_or_else(|| bad(C, format!("the library has no recipe named `{}`", name.trim())))?.clone();
    let profile =
        recipe.profile.clone().ok_or_else(|| bad(C, format!("`{}` has no profile yet: make it first (recipe.makeProfile)", recipe.name)))?;
    if !s.media.camera_profiles.contains_key(&profile) {
        return Err(bad(C, format!("the profile of `{}` is missing or damaged: make it again", recipe.name)));
    }
    let mut ops: Vec<Op> = Vec::new();
    for id in ids {
        if s.catalog.photo(*id).is_none_or(|p| p.kind != MediaKind::Raw) {
            continue;
        }
        let Some(d) = s.develop_of(*id) else { continue };
        let mut d: DevelopSettings = (*d).clone();
        d.profile.id = profile.clone();
        for (k, v) in recipe.values.iter().filter(|(k, _)| local_only(k)) {
            controls::set(&mut d, k, *v);
        }
        ops.extend(s.develop_op(*id, d, UNDO));
    }
    let n = ops.len();
    if n > 0 {
        s.commit(UNDO, Op::Batch { ops })?;
        s.note_profile_used(&profile);
    }
    Ok(n)
}

fn name_param<'a>(p: &'a Value, c: &str) -> Result<&'a str> {
    p.get("name").and_then(Value::as_str).map(str::trim).filter(|n| !n.is_empty()).ok_or_else(|| bad(c, "`name` is required"))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "recipe.makeProfile",
            "Make Recipe Profile",
            [],
            None,
            "{name} — make a camera profile of named camera recipe `name` (recipe.name) from the library's raws shot with it: the camera JPEG inside each (up to 40, spread over their dates, one camera) teaches its colour and tone, as a raw's own look is fitted. It is imported as camera profile \"Recipe <name>\" (replacing the one made before, unless photos use it) and develop.applyRecipe gives it to any raw. Needs at least 3 raws; reads every one (a second or more each) → {profile: its id, name, photos: the photos it was fitted on}",
            always,
            |s, p| {
                let plan = plan(s, name_param(p, "recipe.makeProfile")?)?;
                let fitted = fit(&plan, &AtomicBool::new(false), &|_| {}).map_err(|e| bad("recipe.makeProfile", e))?;
                install(s, fitted)
            }
        ),
        cmd!(
            "develop.applyRecipe",
            "Apply Camera Recipe",
            [],
            None,
            "{name, ids?} (default: the selection) — give each raw named camera recipe `name`'s profile (recipe.makeProfile) and the recipe's clarity and grain, so it looks as if shot with that recipe; white balance and other edits stay; one undo step → {changed}",
            has_selection,
            |s, p| {
                let name = name_param(p, "develop.applyRecipe")?.to_string();
                let ids = s.targets(p)?;
                Ok(json!({"changed": apply_named(s, &name, &ids)?}))
            }
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::labelled_with;

    #[test]
    fn a_photo_is_found_by_its_recipe_name_not_by_a_longer_one() {
        assert!(labelled_with("Classic Chrome · Portra", "portra"));
        assert!(labelled_with("Portra", "Portra"));
        assert!(!labelled_with("Classic Chrome · Portra 400", "Portra"));
        assert!(!labelled_with("Classic Chrome", "Portra"));
    }
}
