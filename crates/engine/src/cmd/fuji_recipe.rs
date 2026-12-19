//! Fork: the Fujifilm camera recipe a RAF (or the camera's JPEG) was shot with, read from its
//! MakerNote, and a raw's develop settings started from it.
//!
//! The camera writes its picture settings into every file: film simulation, dynamic range, white
//! balance and its shift, highlight and shadow tone, colour, Color Chrome and FX Blue, grain,
//! clarity, sharpness and noise reduction. `photo.fujiRecipe` lists them; `develop.applyFujiRecipe`
//! gives a raw the closest LightCraft settings, so it opens looking like the camera's JPEG of it:
//!
//! - the raw keeps the look fitted to its camera JPEG ([`apply`]), which already holds the film
//!   simulation, tone and colour, so each part of the recipe counts once; only clarity, which a fit
//!   to the JPEG can't learn, goes on top (the recipe's grain does not: on a raw it read as heavy
//!   noise next to the camera JPEG);
//! - the library can name recipes (`recipe.name`): each Fujifilm photo is labelled with its film
//!   simulation and that name (`Meta::recipe`), shown in Info and searched as `recipe:`;
//! - DR200 / DR400 record the raw one / two stops darker and lift it in the JPEG (exposure +1 / +2
//!   with highlights held back, which the fitted look already does);
//! - highlight and shadow tone, colour, clarity, grain, Color Chrome and FX Blue map to the closest
//!   sliders, a fixed amount per camera step ([`STEP`]): they tell recipes apart, and only clarity
//!   of them is applied.
//!
//! White balance stays As Shot: the camera's recorded white already holds its shift. Sharpness and
//! noise reduction are listed only: the camera's JPEG processing is not the raw pipeline's.

use lightcraft_catalog::{MediaKind, Op, PhotoId, Source};
use lightcraft_develop::{DevelopSettings, controls};
use serde_json::{Value, json};

use super::{CommandSpec, always, bad, cmd, has_active, has_selection};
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

/// Controls a global fit to the camera JPEG can't learn (local contrast): the only part of a recipe
/// applied over the fitted look, which already holds the rest. The recipe's grain is not applied:
/// the camera's grain is its own and, added as LightCraft grain, read as heavy noise next to the
/// camera JPEG (it still tells recipes apart).
pub(crate) fn local_only(control: &str) -> bool {
    control == "effects.clarity"
}

/// `settings` started from `recipe`, each part of it counted once: the raw keeps (or goes back to)
/// the look fitted to its camera JPEG, which already holds the film simulation, tone and colour,
/// and only clarity is added. Measured on X-T30 raws against their camera JPEGs (mean
/// ΔE2000, Classic Chrome, Color +2 / +3): the fitted look 1.84 / 1.46; a Classic Chrome camera
/// profile 2.34 / 1.86, and 2.46 / 2.01 with the recipe's sliders on top of it. A creative or
/// camera profile chosen before goes back to the default one, and white balance to As Shot.
fn apply(d: &mut DevelopSettings, recipe: &Recipe) {
    d.profile.id = DevelopSettings::default().profile.id;
    // the fitted look holds the camera's white (its recorded white balance and shift): any other
    // white balance goes on top of it and casts the photo
    d.wb.mode = lightcraft_develop::WbMode::AsShot;
    for (k, v) in recipe.values.iter().filter(|(k, _)| local_only(k)) {
        controls::set(d, k, *v);
    }
}

/// Applies the recipe of each raw among `ids` as one undo step. Returns the photos changed.
pub fn apply_to(s: &mut Session, ids: &[PhotoId]) -> Result<usize> {
    let mut ops: Vec<Op> = Vec::new();
    for id in ids {
        if s.catalog.photo(*id).is_none_or(|p| p.kind != MediaKind::Raw) {
            continue;
        }
        let Some(recipe) = read(s, *id) else { continue };
        let Some(d) = s.develop_of(*id) else { continue };
        let mut d = (*d).clone();
        apply(&mut d, &recipe);
        ops.extend(s.develop_op(*id, d, UNDO));
    }
    let n = ops.len();
    if n > 0 {
        s.commit(UNDO, Op::Batch { ops })?;
    }
    Ok(n)
}

/// A recipe the library has a name for (Settings is not needed: `recipe.name` from a photo or from
/// the camera's rows). Saved with the library's import preferences.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct NamedRecipe {
    pub name: String,
    /// The film simulation, as [`Recipe::film`] names it.
    pub film: String,
    /// The slider values the recipe gives ([`Recipe::values`]), which tell recipes apart.
    pub values: std::collections::BTreeMap<String, f64>,
    /// The camera profile made from the library's photos shot with it (`recipe.makeProfile`), its id.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
}

impl NamedRecipe {
    pub fn of(name: &str, r: &Recipe) -> NamedRecipe {
        NamedRecipe {
            name: name.trim().to_string(),
            film: r.film.unwrap_or_default().to_string(),
            values: r.values.iter().map(|(k, v)| ((*k).to_string(), *v)).collect(),
            profile: None,
        }
    }

    /// Same film simulation and the same values (a value one has and the other hasn't counts as 0).
    fn matches(&self, r: &Recipe) -> bool {
        let get = |k: &str| r.values.iter().find(|(c, _)| *c == k).map_or(0.0, |(_, v)| *v);
        r.film.is_some_and(|f| f == self.film)
            && self.values.iter().all(|(k, v)| (get(k) - v).abs() < 0.5)
            && r.values.iter().all(|(k, v)| (self.values.get(*k).copied().unwrap_or(0.0) - v).abs() < 0.5)
    }
}

/// The name the library gives `r` (the first named recipe it matches).
fn name_of<'a>(named: &'a [NamedRecipe], r: &Recipe) -> Option<&'a str> {
    named.iter().find(|n| n.matches(r)).map(|n| n.name.as_str())
}

fn named<'a>(s: &'a Session, r: &Recipe) -> Option<&'a str> {
    name_of(&s.import_defaults.fuji_recipes, r)
}

/// What a photo's recipe is searched and shown by: the film simulation and the recipe's name
/// ("Classic Chrome · Portra"), or the film simulation alone.
fn label(named: &[NamedRecipe], r: &Recipe) -> String {
    let film = r.film.unwrap_or_default();
    match name_of(named, r) {
        Some(n) if film.is_empty() => n.to_string(),
        Some(n) => format!("{film} · {n}"),
        None => film.to_string(),
    }
}

/// The undo step of naming photos' recipes.
pub const LABEL_UNDO: &str = "Name Camera Recipes";

/// Sets each photo's recipe label (`Meta::recipe`) among `ids` from its file, one undo step;
/// photos whose label stays are left alone. Returns the photos changed.
pub fn label_photos(s: &mut Session, ids: &[PhotoId]) -> Result<usize> {
    let mut ops: Vec<Op> = Vec::new();
    for id in ids {
        let Some(p) = s.catalog.photo(*id) else { continue };
        let text = read(s, *id).map(|r| label(&s.import_defaults.fuji_recipes, &r)).unwrap_or_default();
        if text != p.meta.recipe {
            let mut meta = p.meta.clone();
            meta.recipe = text;
            ops.push(Op::SetMeta { id: *id, meta: Box::new(meta) });
        }
    }
    let n = ops.len();
    if n > 0 {
        s.commit(LABEL_UNDO, Op::Batch { ops })?;
    }
    Ok(n)
}

/// The library's photos that may hold a Fujifilm recipe.
fn fuji_photos(s: &Session) -> Vec<PhotoId> {
    s.catalog
        .photos()
        .filter(|p| !p.local && !p.deleted && lightcraft_meta::might_hold_fuji_recipe(&p.meta.camera, &p.format, &p.file_name))
        .map(|p| p.id)
        .collect()
}

fn recipe_names(s: &Session) -> Value {
    json!(s.import_defaults.fuji_recipes)
}

/// `recipe.name`: add, rename or remove a named recipe, then label the library's photos again.
fn name_recipe(s: &mut Session, p: &Value) -> Result<Value> {
    const ID: &str = "recipe.name";
    let name = p.get("name").and_then(Value::as_str).map(str::trim).filter(|n| !n.is_empty()).ok_or_else(|| bad(ID, "`name` is required"))?;
    let mut list = s.import_defaults.fuji_recipes.clone();
    let same = |n: &NamedRecipe| n.name.eq_ignore_ascii_case(name);
    if p.get("remove").and_then(Value::as_bool) == Some(true) {
        list.retain(|n| !same(n));
    } else {
        let recipe = if let Some(r) = p.get("rows").and_then(Value::as_array) {
            from_rows(r.iter().filter_map(|row| Some((row.get("label")?.as_str()?.to_string(), row.get("value")?.as_str()?.to_string()))).collect())
        } else {
            let id = match p.get("id").and_then(Value::as_u64) {
                Some(id) => PhotoId(id),
                None => s.active().ok_or_else(|| bad(ID, "give `id` or `rows`"))?,
            };
            read(s, id).ok_or_else(|| bad(ID, "the photo holds no Fujifilm recipe"))?
        };
        if recipe.film.is_none() {
            return Err(bad(ID, "the recipe names no film simulation"));
        }
        let mut named = NamedRecipe::of(name, &recipe);
        // one name per recipe: naming a recipe again renames it, and its profile goes with it
        named.profile = list.iter().find(|n| n.matches(&recipe)).and_then(|n| n.profile.clone());
        list.retain(|n| !same(n) && !n.matches(&recipe));
        list.push(named);
    }
    s.import_defaults.fuji_recipes = list;
    s.save_prefs()?;
    let ids = fuji_photos(s);
    let labelled = label_photos(s, &ids)?;
    Ok(json!({"recipes": recipe_names(s), "labelled": labelled}))
}

/// The raw a JPEG made from a raw after the shot came from: the library's raw from the same camera
/// taken at the same moment (the camera keeps the raw's capture time in the JPEG), when there is
/// exactly one.
fn source_raw(s: &Session, id: PhotoId) -> Option<PhotoId> {
    let p = s.catalog.photo(id)?;
    let captured = p.captured.as_deref()?;
    let mut found = s
        .catalog
        .photos()
        .filter(|r| r.kind == MediaKind::Raw && !r.deleted && !r.local && r.meta.camera == p.meta.camera && r.captured.as_deref() == Some(captured));
    let one = found.next()?;
    found.next().is_none().then_some(one.id)
}

fn recipe_json(s: &Session, id: PhotoId, r: &Recipe) -> Value {
    json!({
        "sourceRaw": if r.redeveloped { source_raw(s, id).map(|p| p.0) } else { None },
        "name": named(s, r),
        "recipeProfile": named(s, r).and_then(|n| s.import_defaults.fuji_recipes.iter().find(|x| x.name == n)?.profile.clone()),
        "recipeRaws": named(s, r).map(|n| super::recipe_profile::photo_count(s, n)),
        "rows": r.rows.iter().map(|(l, v)| json!({"label": l, "value": v})).collect::<Vec<_>>(),
        "filmSimulation": r.film,
        "redeveloped": r.redeveloped,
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
            "{id?} (default: the active photo) → {rows: [{label, value}] as the camera names them (film simulation, dynamic range, white balance and shift, highlight/shadow, colour, Color Chrome, FX Blue, grain, sharpness, noise reduction, clarity), filmSimulation, name: the library's name for this recipe (recipe.name) | null, recipeProfile: the camera profile made of it (recipe.makeProfile) | null, recipeRaws: the library's raws shot with it, at hand (what recipe.makeProfile reads) | null, redeveloped: a JPEG the camera made from the raw after the shot, sourceRaw: that raw's photo id when the library has it | null, values: {control: value} the recipe gives the sliders} | null when the file holds no Fujifilm recipe",
            has_active,
            |s, p| {
                let id = match p.get("id").and_then(Value::as_u64) {
                    Some(id) => PhotoId(id),
                    None => s.active().ok_or_else(|| bad("photo.fujiRecipe", "no photo"))?,
                };
                Ok(read(s, id).map_or(Value::Null, |r| recipe_json(s, id, &r)))
            }
        ),
        cmd!(
            query "recipe.names",
            "Named Camera Recipes",
            [],
            None,
            "→ [{name, film, values}]: the camera recipes this library has names for (recipe.name); a photo shot with one shows its name in Info and is found by `recipe:<name>` in the search",
            always,
            |s, _p| Ok(recipe_names(s))
        ),
        cmd!(
            "recipe.name",
            "Name Camera Recipe",
            [],
            None,
            "{name, id?} (default: the active photo) | {name, rows: [{label, value}] as photo.fujiRecipe lists them} | {name, remove: true} — name the Fujifilm recipe a photo was shot with (film simulation and the settings that change its look; white balance shift is left out, the X-T30 keeps one for all custom settings), or remove a name; then every Fujifilm photo of the library is labelled again (searched as `recipe:`/`film:`). Saved with the library → {recipes, labelled}",
            always,
            name_recipe
        ),
        cmd!(
            "photo.labelRecipes",
            "Label Camera Recipes",
            [],
            None,
            "{ids?, all?} (default: the selection) — label each Fujifilm photo with its film simulation and the library's name for its recipe, read from the file (import does it for new photos); one undo step → {labelled}",
            always,
            |s, p| {
                let ids = if p.get("all").and_then(Value::as_bool) == Some(true) { fuji_photos(s) } else { s.targets(p)? };
                Ok(json!({"labelled": label_photos(s, &ids)?}))
            }
        ),
        cmd!(
            "develop.applyFujiRecipe",
            "Match Camera JPEG",
            ["Photo"],
            None,
            "{ids?} (default: the selection) — each Fujifilm raw goes back to the look fitted to its camera JPEG (the default profile; it already holds the film simulation, tone and colour of the camera recipe) and gets the recipe's clarity, which the fit can't learn (not its grain); white balance stays As Shot; one undo step. Settings ▸ Import ▸ Start raws from the camera recipe does it on import → {changed}",
            has_selection,
            |s, p| {
                let ids = s.targets(p)?;
                Ok(json!({"changed": apply_to(s, &ids)?}))
            }
        ),
        cmd!(
            "develop.rawSharpenMasking",
            "Apply Default Sharpening Masking",
            [],
            None,
            "{ids?, all?: bool (the library's photos, not Recently Deleted unless includeDeleted), includeDeleted?: bool, value?: 0–100 (default: the Masking a new raw starts with, 60), dryRun?: bool} (default: the selection) — give the raws among the photos (all the library's with `all`) that are sharpened (Sharpening above 0) with Masking 0 the default Masking; a Masking someone set stays; one undo step → {changed, ids}",
            always,
            raw_sharpen_masking
        ),
    ]
}

/// `develop.rawSharpenMasking`: the library's default Masking for raws already in it.
pub(crate) fn raw_sharpen_masking(s: &mut Session, p: &Value) -> Result<Value> {
    const ID: &str = "develop.rawSharpenMasking";
    let value = p.get("value").and_then(Value::as_f64).unwrap_or(lightcraft_develop::RAW_SHARPEN_MASKING);
    if !(0.0..=100.0).contains(&value) {
        return Err(bad(ID, "`value` must be 0–100"));
    }
    let ids: Vec<PhotoId> = if p.get("all").and_then(Value::as_bool) == Some(true) {
        let deleted_too = p.get("includeDeleted").and_then(Value::as_bool) == Some(true);
        s.catalog.photos().filter(|ph| deleted_too || !ph.deleted).map(|ph| ph.id).collect()
    } else {
        s.targets(p)?
    };
    let mut changed = Vec::new();
    let mut ops: Vec<Op> = Vec::new();
    for id in ids {
        let Some(ph) = s.catalog.photo(id) else { continue };
        if !ph.develops_raw() {
            continue;
        }
        let d = &ph.develop;
        if d.detail.sharpen_masking != 0.0 || d.detail.sharpen_amount <= 0.0 || value == 0.0 {
            continue;
        }
        let mut d = (**d).clone();
        d.detail.sharpen_masking = value;
        changed.push(id.0);
        if p.get("dryRun").and_then(Value::as_bool) != Some(true) {
            ops.extend(s.develop_op(id, d, "Sharpening Masking"));
        }
    }
    if !ops.is_empty() {
        s.commit("Sharpening Masking", Op::Batch { ops })?;
    }
    Ok(json!({"changed": changed.len(), "ids": changed}))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Raws already in the library that sharpen with Masking 0 get the raw default, one undo step;
    /// a Masking someone set, an unsharpened raw and a non-raw stay as they are.
    #[test]
    fn default_masking_reaches_the_library_s_sharpened_raws_only() {
        let mut s = Session::new();
        let mut add = |kind: MediaKind, amount: f64, masking: f64| {
            let id = s.catalog.alloc_photo_id();
            let mut p = lightcraft_catalog::Photo::new(
                id,
                Source::File { path: format!("/x/{}.RAF", id.0) },
                "x.RAF",
                "RAF",
                600,
                400,
                "2026-12-19T10:00:00",
            );
            p.kind = kind;
            let mut d = DevelopSettings::default();
            (d.detail.sharpen_amount, d.detail.sharpen_masking) = (amount, masking);
            p.develop = std::sync::Arc::new(d);
            s.catalog.apply(Op::AddPhoto { photo: Box::new(p) }).unwrap();
            id
        };
        let plain = add(MediaKind::Raw, 40.0, 0.0);
        let own = add(MediaKind::Raw, 40.0, 20.0);
        let unsharpened = add(MediaKind::Raw, 0.0, 0.0);
        let jpeg = add(MediaKind::Image, 40.0, 0.0);
        let gone = add(MediaKind::Raw, 40.0, 0.0);
        s.catalog.apply(Op::SetDeleted { id: gone, deleted: true }).unwrap();
        let dry = s.execute("develop.rawSharpenMasking", &json!({"all": true, "dryRun": true})).unwrap();
        assert_eq!(dry["ids"], json!([plain.0]));
        let masking = |s: &Session, id| s.develop_of(id).unwrap().detail.sharpen_masking;
        assert_eq!(masking(&s, plain), 0.0, "a dry run changes nothing");
        s.execute("develop.rawSharpenMasking", &json!({"all": true})).unwrap();
        assert!(masking(&s, plain) > 0.0);
        assert_eq!((masking(&s, own), masking(&s, unsharpened), masking(&s, jpeg), masking(&s, gone)), (20.0, 0.0, 0.0, 0.0));
        s.execute("edit.undo", &json!({})).unwrap();
        assert_eq!(masking(&s, plain), 0.0, "one undo step");
        assert!(DevelopSettings::for_raw(5500.0, 0.0).detail.sharpen_masking > 0.0, "a new raw starts with it");
    }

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
    fn the_recipe_counts_once() {
        let r = from_rows(rows(&[
            ("Film simulation", "Classic Chrome"),
            ("Highlight / Shadow", "+1 / +1"),
            ("Grain", "Weak / Small"),
            ("Clarity", "+2"),
        ]));
        let get = |d: &DevelopSettings, k: &str| controls::get(d, k).unwrap_or(0.0);
        let plain = DevelopSettings::default();
        // the look fitted to the camera JPEG already holds the tone: only clarity goes on, not the
        // camera's grain
        let mut fitted = plain.clone();
        apply(&mut fitted, &r);
        assert_eq!(get(&fitted, "light.highlights"), get(&plain, "light.highlights"));
        assert_eq!(get(&fitted, "grain.amount"), get(&plain, "grain.amount"));
        assert!(get(&fitted, "effects.clarity") > get(&plain, "effects.clarity"));
        // a photo on a film simulation's camera profile goes back to the fitted look
        // …and to the camera's white balance, which the fitted look was learned at
        let mut other = plain.clone();
        other.profile.id = "dcp:fuji-velvia".into();
        other.wb.mode = lightcraft_develop::WbMode::Custom;
        apply(&mut other, &r);
        assert_eq!(other.profile.id, plain.profile.id);
        assert_eq!(other.wb.mode, lightcraft_develop::WbMode::AsShot);
    }

    #[test]
    fn a_recipe_is_named_by_its_settings_not_by_white_balance() {
        let portra = from_rows(rows(&[
            ("Film simulation", "Classic Chrome"),
            ("Highlight / Shadow", "−1 / −1"),
            ("Color", "+2"),
            ("White balance shift", "R+2 B−4"),
        ]));
        let named = vec![NamedRecipe::of("Portra", &portra)];
        // the X-T30 keeps one white balance shift for all its custom settings: a forgotten shift still names it
        let same = from_rows(rows(&[
            ("Film simulation", "Classic Chrome"),
            ("Highlight / Shadow", "−1 / −1"),
            ("Color", "+2"),
            ("White balance shift", "R0 B0"),
        ]));
        assert_eq!(name_of(&named, &same), Some("Portra"));
        let other = from_rows(rows(&[("Film simulation", "Classic Chrome"), ("Highlight / Shadow", "−2 / −1"), ("Color", "+1")]));
        assert_eq!(name_of(&named, &other), None);
        let provia = from_rows(rows(&[("Film simulation", "Provia"), ("Highlight / Shadow", "−1 / −1"), ("Color", "+2")]));
        assert_eq!(name_of(&named, &provia), None, "another film simulation is another recipe");
        assert_eq!(label(&named, &same), "Classic Chrome · Portra");
        assert_eq!(label(&named, &provia), "Provia");
    }
}
