//! Fork: the Fujifilm camera recipe a RAF (or the camera's JPEG) was shot with, read from its
//! MakerNote, and a raw's develop settings started from it.
//!
//! The camera writes its picture settings into every file: film simulation, dynamic range, white
//! balance and its shift, highlight and shadow tone, colour, Color Chrome and FX Blue, grain,
//! clarity, sharpness and noise reduction. `photo.fujiRecipe` lists them; `develop.applyFujiRecipe`
//! gives a raw the closest LightCraft settings, so it opens looking like the camera's JPEG of it:
//!
//! - the film simulation picks the imported camera profile named after it ("Fuji Classic Chrome";
//!   the shortest name that holds the simulation's name wins, so "Fuji Eterna" is Eterna and "Fuji
//!   Eterna Bleach Bypass" is Bleach Bypass), and the rest of the recipe goes on top of it; without
//!   one the raw keeps the look fitted to its camera JPEG, which already holds the recipe, and only
//!   clarity and grain are added ([`apply`]: every part of the recipe counts once);
//! - DR200 / DR400 record the raw one / two stops darker and lift it in the JPEG: exposure +1 / +2
//!   with highlights held back;
//! - highlight and shadow tone, colour, clarity, grain, Color Chrome and FX Blue map to the closest
//!   sliders, a fixed amount per camera step ([`STEP`]); these amounts are first estimates, to be
//!   fitted to RAW+JPEG pairs of the same scenes.
//!
//! White balance stays As Shot: the camera's recorded white already holds its shift. Sharpness and
//! noise reduction are listed only: the camera's JPEG processing is not the raw pipeline's.

use lightcraft_catalog::{MediaKind, Op, PhotoId, Source};
use lightcraft_develop::{DevelopSettings, controls};
use serde_json::{Value, json};

use super::{CommandSpec, bad, cmd, has_active, has_selection};
use crate::{Result, Session};

/// The undo step (and history label) of applying a recipe.
pub const UNDO: &str = "Camera Recipe";

/// Slider amounts per camera step: (highlight tone, shadow tone, colour, clarity).
const STEP: (f64, f64, f64, f64) = (10.0, 10.0, 6.0, 8.0);

/// A recipe as read from the file, with the settings it gives.
#[derive(Clone, Debug, Default)]
pub struct Recipe {
    /// `(label, value)` as the camera names them.
    pub rows: Vec<(String, String)>,
    /// The film simulation, by the name profiles are matched on ("Classic Chrome").
    pub film: Option<&'static str>,
    /// Develop controls and the values the recipe gives them.
    pub values: Vec<(&'static str, f64)>,
    /// The camera that took the photo (maker and model), which a camera profile must be made for.
    pub camera: String,
    /// A JPEG the camera made from the raw after the shot (not the one it wrote with the raw).
    pub redeveloped: bool,
}

/// The recipe in a photo's file (`None`: no file, not a Fujifilm file, or no recipe in it).
pub fn read(s: &Session, id: PhotoId) -> Option<Recipe> {
    let p = s.catalog.photo(id)?;
    let Source::File { path } = &p.source else { return None };
    if !lightcraft_meta::might_hold_fuji_recipe(&p.meta.camera, &p.format, &p.file_name) {
        return None;
    }
    let r = lightcraft_meta::read_recipe_file(std::path::Path::new(path)).ok().flatten()?;
    let mut recipe = from_rows(r.rows.into_iter().map(|row| (row.label, row.value)).collect());
    recipe.camera = p.meta.camera.clone();
    recipe.redeveloped = p.kind != MediaKind::Raw && lightcraft_meta::redeveloped_from_raw(std::path::Path::new(path));
    Some(recipe)
}

/// The settings a recipe's rows give.
pub fn from_rows(rows: Vec<(String, String)>) -> Recipe {
    let get = |label: &str| rows.iter().find(|(l, _)| l == label).map(|(_, v)| v.as_str());
    let mut values: Vec<(&'static str, f64)> = Vec::new();
    let film = get("Film simulation").and_then(film_name);
    // dynamic range: the raw is recorded darker and lifted in the JPEG
    let dr_stops = match get("Dynamic range") {
        Some("DR200") => 1.0,
        Some("DR400") => 2.0,
        _ => 0.0,
    };
    let (hs, ss, cs, ks) = STEP;
    let mut highlights = -20.0 * dr_stops;
    let mut shadows = 0.0;
    if let Some(v) = get("Highlight / Shadow") {
        let mut it = v.split('/').map(number);
        highlights += it.next().flatten().unwrap_or(0.0) * hs;
        shadows -= it.next().flatten().unwrap_or(0.0) * ss;
    }
    if let Some(v) = get("Highlight").and_then(number) {
        highlights += v * hs;
    }
    if let Some(v) = get("Shadow").and_then(number) {
        shadows -= v * ss;
    }
    if dr_stops > 0.0 {
        values.push(("light.exposure", dr_stops));
    }
    if highlights != 0.0 {
        values.push(("light.highlights", highlights.clamp(-100.0, 100.0)));
    }
    if shadows != 0.0 {
        values.push(("light.shadows", shadows.clamp(-100.0, 100.0)));
    }
    if let Some(v) = get("Color").and_then(number).filter(|v| *v != 0.0) {
        values.push(("color.saturation", v * cs));
    }
    if let Some(v) = get("Clarity").and_then(number).filter(|v| *v != 0.0) {
        values.push(("effects.clarity", v * ks));
    }
    if let Some(v) = get("Grain") {
        let strength = if v.starts_with("Strong") {
            50.0
        } else if v.starts_with("Weak") {
            25.0
        } else {
            0.0
        };
        if strength > 0.0 {
            values.push(("grain.amount", strength));
            values.push(("grain.size", if v.ends_with("Large") { 45.0 } else { 20.0 }));
        }
    }
    // Color Chrome deepens strongly coloured areas; FX Blue the blues
    let level = |v: Option<&str>| match v {
        Some("Strong") => 2.0,
        Some("Weak") => 1.0,
        _ => 0.0,
    };
    let chrome = level(get("Color Chrome"));
    if chrome > 0.0 {
        for c in ["mixer.red.lum", "mixer.yellow.lum", "mixer.green.lum", "mixer.magenta.lum"] {
            values.push((c, -5.0 * chrome));
        }
    }
    let blue = level(get("Color Chrome FX Blue"));
    if blue > 0.0 {
        values.push(("mixer.blue.lum", -6.0 * blue));
        values.push(("mixer.aqua.lum", -3.0 * blue));
    }
    Recipe { rows, film, values, camera: String::new(), redeveloped: false }
}

/// "+1", "−1.5" (the camera's minus sign), "0" → the number; anything else → `None`.
fn number(s: &str) -> Option<f64> {
    s.trim().replace('−', "-").trim_start_matches('+').parse().ok()
}

/// The film simulation's name as profiles carry it.
fn film_name(v: &str) -> Option<&'static str> {
    let v = v.to_lowercase();
    let table: [(&str, &'static str); 15] = [
        ("bleach bypass", "Bleach Bypass"),
        ("eterna", "Eterna"),
        ("classic negative", "Classic Neg"),
        ("classic chrome", "Classic Chrome"),
        ("nostalgic", "Nostalgic Neg"),
        ("reala", "Reala Ace"),
        ("pro neg. hi", "Pro Neg Hi"),
        ("pro neg. std", "Pro Neg Std"),
        ("astia", "Astia"),
        ("velvia", "Velvia"),
        ("provia", "Provia"),
        ("acros", "Acros"),
        ("sepia", "Sepia"),
        ("b&w", "Monochrome"),
        ("monochrome", "Monochrome"),
    ];
    table.iter().find(|(k, _)| v.contains(k)).map(|(_, name)| *name)
}

/// Letters and digits only, lower case: "Fuji Pro Neg. Std" → "fujipronegstd".
fn squash(s: &str) -> String {
    s.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect()
}

/// The imported camera profile (`.dcp`) for a film simulation: the shortest name that holds the
/// simulation's name ("Fuji Eterna" for Eterna, not "Fuji Eterna Bleach Bypass"). Only camera
/// profiles: they replace the raw's colour model, so the film simulation is rendered once. A LUT
/// profile goes on top of the look fitted to the camera JPEG, which already holds the simulation.
/// Only profiles made for `camera` (the photo's maker and model): an X-T4 profile carries the X-T4's
/// matrices, so an X-T30 photo does not take it.
pub fn profile_for(s: &Session, film: &str, camera: &str) -> Option<(String, String)> {
    let profiles = s.dcp_profiles.iter().filter(|p| same_camera(&p.camera_model, camera));
    best_named(profiles.map(|p| (p.id.clone(), p.name.clone())), film)
}

/// Whether a profile's camera model and a photo's camera name the same camera, with or without the
/// maker ("Fujifilm X-T30" and "X-T30", not "X-T30 II"). A photo that names no camera takes any.
fn same_camera(profile: &str, photo: &str) -> bool {
    let (a, b) = (squash(profile), squash(photo));
    b.is_empty() || a == b || (!a.is_empty() && (a.ends_with(&b) || b.ends_with(&a)))
}

/// Of `(id, name)` profiles, the one for `film` (see [`profile_for`]).
fn best_named(profiles: impl Iterator<Item = (String, String)>, film: &str) -> Option<(String, String)> {
    let want = squash(film);
    profiles
        .filter(|(_, name)| {
            let n = squash(name);
            // Eterna must not take Eterna Bleach Bypass
            n.contains(&want) && (want.contains("bleach") || !n.contains("bleach"))
        })
        .min_by_key(|(_, name)| name.len())
}

/// Controls a global fit to the camera JPEG can't learn (local contrast, grain): the only part of
/// a recipe applied over the fitted look, which already holds the rest.
fn local_only(control: &str) -> bool {
    control.starts_with("grain.") || control == "effects.clarity"
}

/// `settings` started from `recipe`: its profile (when there is one) and its slider values.
///
/// Applied once: with a camera profile for the film simulation the raw renders from that profile
/// (not from the look fitted to its JPEG), so the whole recipe goes on; without one the raw keeps
/// the fitted look, which already holds the film simulation, tone and colour, and only clarity and
/// grain are added. A photo on a camera profile for another simulation goes back to the fitted look.
fn apply(d: &mut DevelopSettings, recipe: &Recipe, profile: Option<&str>) {
    match profile {
        Some(id) => d.profile.id = id.to_string(),
        None if crate::cmd::dcp_profiles::is_dcp_id(&d.profile.id) => d.profile.id = "lc.color".into(),
        None => {}
    }
    let full = profile.is_some();
    for (k, v) in recipe.values.iter().filter(|(k, _)| full || local_only(k)) {
        controls::set(d, k, *v);
    }
}

/// Applies the recipe of each raw among `ids` as one undo step. Returns (photos changed, film
/// simulations that had no profile).
pub fn apply_to(s: &mut Session, ids: &[PhotoId]) -> Result<(usize, Vec<String>)> {
    let mut ops: Vec<Op> = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    for id in ids {
        if s.catalog.photo(*id).is_none_or(|p| p.kind != MediaKind::Raw) {
            continue;
        }
        let Some(recipe) = read(s, *id) else { continue };
        let profile = recipe.film.and_then(|f| profile_for(s, f, &recipe.camera));
        if let (Some(f), None) = (recipe.film, &profile)
            && !missing.iter().any(|m| m == f)
        {
            missing.push(f.to_string());
        }
        let Some(d) = s.develop_of(*id) else { continue };
        let mut d = (*d).clone();
        apply(&mut d, &recipe, profile.as_ref().map(|(id, _)| id.as_str()));
        ops.extend(s.develop_op(*id, d, UNDO));
    }
    let n = ops.len();
    if n > 0 {
        s.commit(UNDO, Op::Batch { ops })?;
    }
    Ok((n, missing))
}

fn recipe_json(s: &Session, r: &Recipe) -> Value {
    let profile = r.film.and_then(|f| profile_for(s, f, &r.camera)).map(|(id, name)| json!({"id": id, "name": name}));
    json!({
        "rows": r.rows.iter().map(|(l, v)| json!({"label": l, "value": v})).collect::<Vec<_>>(),
        "filmSimulation": r.film,
        "redeveloped": r.redeveloped,
        "profile": profile,
        "values": r.values.iter().map(|(k, v)| ((*k).to_string(), json!(v))).collect::<serde_json::Map<_, _>>(),
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            query "photo.fujiRecipe",
            "Camera Recipe",
            [],
            None,
            "{id?} (default: the active photo) → {rows: [{label, value}] as the camera names them (film simulation, dynamic range, white balance and shift, highlight/shadow, colour, Color Chrome, FX Blue, grain, sharpness, noise reduction, clarity), filmSimulation, redeveloped: a JPEG the camera made from the raw after the shot, profile: the imported profile named after it {id, name} | null, values: {control: value} develop.applyFujiRecipe sets} | null when the file holds no Fujifilm recipe",
            has_active,
            |s, p| {
                let id = match p.get("id").and_then(Value::as_u64) {
                    Some(id) => PhotoId(id),
                    None => s.active().ok_or_else(|| bad("photo.fujiRecipe", "no photo"))?,
                };
                Ok(read(s, id).map_or(Value::Null, |r| recipe_json(s, &r)))
            }
        ),
        cmd!(
            "develop.applyFujiRecipe",
            "Apply Camera Recipe",
            ["Photo", "Color & Retouch"],
            None,
            "{ids?} (default: the selection) — each raw's develop settings start from the Fujifilm recipe in its file: the imported profile named after its film simulation, exposure for DR200/DR400, highlight and shadow tone, colour, clarity, grain, Color Chrome and FX Blue; white balance stays As Shot; one undo step. Settings ▸ Import ▸ Start raws from the camera recipe does it on import → {changed, missingProfiles: [film simulations without an imported profile]}",
            has_selection,
            |s, p| {
                let ids = s.targets(p)?;
                let (changed, missing) = apply_to(s, &ids)?;
                Ok(json!({"changed": changed, "missingProfiles": missing}))
            }
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(r: &[(&str, &str)]) -> Vec<(String, String)> {
        r.iter().map(|(l, v)| ((*l).to_string(), (*v).to_string())).collect()
    }

    fn value(r: &Recipe, k: &str) -> Option<f64> {
        r.values.iter().find(|(c, _)| *c == k).map(|(_, v)| *v)
    }

    #[test]
    fn a_harder_tone_brightens_highlights_and_darkens_shadows() {
        let r = from_rows(rows(&[("Highlight / Shadow", "+1 / +2"), ("Color", "−2")]));
        assert!(value(&r, "light.highlights").is_some_and(|v| v > 0.0));
        assert!(value(&r, "light.shadows").is_some_and(|v| v < 0.0));
        assert!(value(&r, "color.saturation").is_some_and(|v| v < 0.0), "the camera's minus sign is read");
    }

    #[test]
    fn dr200_lifts_exposure_and_holds_highlights_back() {
        let plain = from_rows(rows(&[("Dynamic range", "DR100")]));
        let dr = from_rows(rows(&[("Dynamic range", "DR200")]));
        assert!(value(&plain, "light.exposure").is_none());
        assert!(value(&dr, "light.exposure").is_some_and(|v| v > 0.0));
        assert!(value(&dr, "light.highlights").is_some_and(|v| v < 0.0));
    }

    #[test]
    fn film_simulations_match_profiles_by_name() {
        assert_eq!(from_rows(rows(&[("Film simulation", "Classic Chrome")])).film, Some("Classic Chrome"));
        assert_eq!(from_rows(rows(&[("Film simulation", "Eterna")])).film, Some("Eterna"));
        assert_eq!(from_rows(rows(&[("Film simulation", "Bleach Bypass")])).film, Some("Bleach Bypass"));
        assert_eq!(from_rows(rows(&[("Film simulation", "Pro Neg. Std")])).film, Some("Pro Neg Std"));
        assert_eq!(from_rows(rows(&[("Film simulation", "Acros, Red filter")])).film, Some("Acros"));
    }

    #[test]
    fn a_profile_for_another_camera_model_is_not_taken() {
        assert!(same_camera("Fujifilm X-T30", "FUJIFILM X-T30"));
        assert!(same_camera("Fujifilm X-T30", "X-T30"));
        assert!(!same_camera("Fujifilm X-T30 II", "FUJIFILM X-T30"));
        assert!(!same_camera("Fujifilm X-T4", "FUJIFILM X-T30"));
    }

    #[test]
    fn eterna_does_not_take_the_bleach_bypass_profile() {
        let list = || {
            [("dcp:a", "Fuji Eterna Bleach Bypass"), ("dcp:b", "Fuji Eterna"), ("dcp:c", "Classic Neg (približný)"), ("dcp:d", "Fuji Classic Neg")]
                .into_iter()
                .map(|(i, n)| (i.to_string(), n.to_string()))
        };
        assert_eq!(best_named(list(), "Eterna").map(|p| p.1), Some("Fuji Eterna".into()));
        assert_eq!(best_named(list(), "Bleach Bypass").map(|p| p.1), Some("Fuji Eterna Bleach Bypass".into()));
        assert_eq!(best_named(list(), "Classic Neg").map(|p| p.1), Some("Fuji Classic Neg".into()));
        assert!(best_named(list(), "Velvia").is_none());
    }

    #[test]
    fn the_recipe_counts_once() {
        let r = from_rows(rows(&[
            ("Film simulation", "Classic Chrome"),
            ("Highlight / Shadow", "+1 / +1"),
            ("Grain", "Weak / Small"),
            ("Clarity", "+2"),
        ]));
        let get = |d: &DevelopSettings, k: &str| controls::get(d, k).unwrap_or(0.0);
        let plain = DevelopSettings::default();
        // on the look fitted to the camera JPEG: tone is already in it, only grain and clarity go on
        let mut fitted = plain.clone();
        apply(&mut fitted, &r, None);
        assert_eq!(get(&fitted, "light.highlights"), get(&plain, "light.highlights"));
        assert!(get(&fitted, "grain.amount") > get(&plain, "grain.amount"));
        assert!(get(&fitted, "effects.clarity") > get(&plain, "effects.clarity"));
        // on the film simulation's camera profile, which replaces that look: all of it
        let mut on_profile = plain.clone();
        apply(&mut on_profile, &r, Some("dcp:fuji-classic-chrome"));
        assert_eq!(on_profile.profile.id, "dcp:fuji-classic-chrome");
        assert!(get(&on_profile, "light.highlights") > get(&plain, "light.highlights"));
        // a photo on another simulation's camera profile goes back to the fitted look when this one has none
        let mut other = plain.clone();
        other.profile.id = "dcp:fuji-velvia".into();
        apply(&mut other, &r, None);
        assert_eq!(other.profile.id, "lc.color");
    }
}
