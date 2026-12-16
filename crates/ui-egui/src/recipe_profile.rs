//! Fork: Make Recipe Profile in the app. The photos shot with the recipe are read on a worker
//! thread (a second or more each), with a row in the activity stack that counts them and can stop;
//! the profile is imported back here through the session's command wrapper. Agents get the same
//! with `wait: true`, which runs the engine's command in place.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use lightcraft_engine::cmd::recipe_profile;
use serde_json::{Value, json};

use crate::LightcraftApp;

/// The activity stack's label while the photos are read.
pub const LABEL: &str = "Making recipe profile";

/// `recipe.makeProfile` from the app: start reading the photos in the background →
/// `{background: true, photos}`. `None` hands the command to the engine (`wait: true`).
pub fn command(app: &mut LightcraftApp, p: &Value) -> Option<Result<Value, String>> {
    if p.get("wait").and_then(Value::as_bool) == Some(true) {
        return None;
    }
    let name = p.get("name").and_then(Value::as_str).unwrap_or_default();
    let plan = match recipe_profile::plan(&app.session, name) {
        Ok(plan) => plan,
        Err(e) => return Some(Err(e.to_string())),
    };
    let photos = plan.files.len();
    let library = app.session.library_generation();
    let cancel = Arc::new(AtomicBool::new(false));
    let flag = cancel.clone();
    let work = move |task: lightcraft_engine::activity::TaskHandle| {
        let total = plan.files.len() as u64;
        task.progress(0, total);
        task.detail(&plan.name);
        recipe_profile::fit(&plan, &flag, &|done| task.progress(done as u64, total))
    };
    let done = move |app: &mut LightcraftApp, ctx: &egui::Context, fitted: Result<recipe_profile::Fitted, String>| {
        if app.session.library_generation() != library {
            return;
        }
        let fitted = match fitted {
            Ok(f) => f,
            Err(e) if e == "stopped" => return,
            Err(e) => return app.toast_error(ctx, e),
        };
        let name = fitted.name.clone();
        match app.session.execute_fn("recipe.makeProfile", |s| recipe_profile::install(s, fitted)) {
            Ok(r) => {
                let n = r["photos"].as_u64().unwrap_or_default();
                app.toast(ctx, crate::i18n::tr_format!("Profile “Recipe {name}” made from {n} photos", name = name, n = n));
            }
            Err(e) => app.toast_error(ctx, e.to_string()),
        }
    };
    if let Err(e) = crate::tasks::spawn_tracked(app, LABEL, "recipeProfile", cancel, work, done) {
        return Some(Err(e));
    }
    Some(Ok(json!({"background": true, "photos": photos})))
}
