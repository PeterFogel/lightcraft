//! Denoise commands (`denoise.*`): the models (list, install, download, test, remove, choose), the settings, and the
//! work (queue, cancel, status, pump, clear). The machinery they drive is [`crate::denoise`].
//!
//! Models live in the folder the host provides (`Session::denoise.models_dir`): one subfolder per model with
//! `model.onnx`, `denoise-model.json` (its manifest) and `installed.json` (what the user accepted and the file's hash),
//! plus `settings.json` beside them. Model files, archives and manifests are hostile input: sizes are capped, ids are
//! validated before they become folder names, and nothing outside a model's own folder is ever touched.

use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError, mpsc};

use lightcraft_catalog::PhotoId;
use lightcraft_denoise::archive;
use lightcraft_denoise::hash::sha256_file;
use lightcraft_denoise::known::{self, Known};
use lightcraft_denoise::manifest::{self, DenoiserManifest, MAX_MANIFEST_BYTES, MAX_MODEL_BYTES};
use serde_json::{Value, json};

use super::{CommandSpec, always, bad, bool_or, cmd, str_param};
use crate::denoise::{Pace, RunOn, Settings, forget_gpu_set_ups, installed_models, read_capped, read_settings, write_atomic, write_settings};
use crate::model_download::State;
use crate::{EngineError, Result, Session};

fn fail(what: &str, e: impl std::fmt::Display) -> EngineError {
    EngineError::Other(format!("{what}: {e}"))
}

fn models_dir(s: &Session, cmd: &str) -> Result<PathBuf> {
    s.denoise.models_dir.clone().ok_or_else(|| bad(cmd, "this build has nowhere to keep denoise models (the desktop app does)"))
}

/// What a command says about a model.
fn row(m: &DenoiserManifest, download_host: Option<String>, installed: bool, selected: bool, accepted: &Value) -> Value {
    json!({
        "id": m.id,
        "name": m.name,
        "version": m.version,
        "licence": m.licence,
        "provenance": m.provenance,
        "source": m.source,
        "sizeBytes": m.size_bytes,
        "sha256": m.sha256,
        "tile": m.tile,
        "domain": m.domain,
        "known": known::find(&m.id).is_some(),
        // a pinned address LightCraft can fetch it from (the user presses Download), and which site that is
        "downloadHost": download_host,
        "installed": installed,
        "selected": selected,
        "accepted": accepted,
    })
}

fn host_of(k: &Known) -> Option<String> {
    k.download.as_ref().map(|d| lightcraft_denoise::known::host(&d.url).to_string())
}

fn list(s: &mut Session, _: &Value) -> Result<Value> {
    s.denoise_refresh_active(true);
    let dir = s.denoise.models_dir.clone();
    let st = dir.as_deref().map(read_settings).unwrap_or_default();
    let installed = dir.as_deref().map(installed_models).unwrap_or_default();
    let on_disk = |id: &str| installed.iter().find(|i| i.manifest.id == id);
    let chosen = |id: &str| st.model.as_deref() == Some(id);
    let mut models: Vec<Value> = Vec::new();
    for k in known::all() {
        let found = on_disk(&k.manifest.id);
        models.push(row(&k.manifest, host_of(&k), found.is_some(), chosen(&k.manifest.id), found.map_or(&Value::Null, |f| &f.accepted)));
    }
    for i in installed.iter().filter(|i| known::find(&i.manifest.id).is_none()) {
        models.push(row(&i.manifest, None, true, chosen(&i.manifest.id), &i.accepted));
    }
    Ok(json!({
        "dir": dir.as_ref().map(|d| d.display().to_string()),
        "productsDir": s.denoise_products_dir().map(|d| d.display().to_string()),
        "model": st.model,
        // whether this build can run denoise models (the `denoise` feature: our pure-Rust CPU/GPU runners)
        "runtime": cfg!(feature = "denoise"),
        "auto": st.auto(),
        "cacheGb": st.cache_bytes() >> 30,
        "threads": st.threads,
        "runOn": st.run_on().name(),
        "models": models,
    }))
}

/// What a file the user pointed at is, as far as installing it goes.
struct Source {
    manifest: DenoiserManifest,
    /// The `.onnx` inside the archive; `None` when the file is the `.onnx`.
    entry: Option<&'static str>,
    file_name: String,
}

/// Read `path` as a model. `expected` is the model id a download was started for: one archive can hold several models, and
/// the hash alone cannot say which of them the user asked for.
fn identify(path: &Path, c: &str, sha_known: Option<&str>, expected: Option<&str>) -> Result<Source> {
    let meta = std::fs::metadata(path).map_err(|e| bad(c, format!("cannot read `{}`: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(bad(c, format!("`{}` is not a file", path.display())));
    }
    if meta.len() == 0 || meta.len() > MAX_MODEL_BYTES {
        return Err(bad(c, "a model file must be between 1 byte and 2 GiB"));
    }
    let sha256 = match sha_known {
        Some(h) => h.to_string(),
        None => sha256_file(path).map_err(|e| fail(&format!("could not read {}", path.display()), e))?,
    };
    let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    // an archive LightCraft knows (the file darktable publishes the models in); `expected` picks the model the download
    // was started for when the archive holds several
    if let Some(k) = known::by_download_sha256(&sha256, expected) {
        return Ok(Source { manifest: k.manifest, entry: k.entry, file_name });
    }
    // the `.onnx` of a known model
    if let Some(m) = known::by_sha256(&sha256) {
        return Ok(Source { manifest: m, entry: None, file_name });
    }
    // an `.onnx` with its manifest beside it
    let sibling = path.with_file_name("denoise-model.json");
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
        && let Some(bytes) = read_capped(&sibling, MAX_MANIFEST_BYTES)
    {
        let m = manifest::parse(&bytes).map_err(|e| bad(c, format!("{}: {e}", sibling.display())))?;
        if m.id == lightcraft_denoise::builtin::ID {
            return Err(bad(c, "the id `builtin` is LightCraft's own denoiser: give the model another id in its denoise-model.json"));
        }
        return Ok(Source { manifest: m, entry: None, file_name });
    }
    Err(bad(
        c,
        "LightCraft does not know this file. A denoise model is an .onnx file with a denoise-model.json beside it that says how to use it \
         (see docs/denoise.md), or an archive LightCraft can fetch itself (`denoise.models.download`)",
    ))
}

/// Install the model in `src`. A model that passes its self-test becomes the one in use (`activate`, the default): installing
/// a model is how someone says they want it. `verified` is for a download whose hash was already checked (`sha_known`, so a
/// finished download is not hashed a second time); `expected` is the model that download was started for, since one archive
/// can hold several.
struct InstallFile<'a> {
    dir: &'a Path,
    run_on: RunOn,
    accepted_at: String,
    command: &'a str,
    src: &'a Path,
    acknowledged: bool,
    verified: bool,
    sha_known: Option<&'a str>,
    expected: Option<&'a str>,
}

fn install_file(loader: &crate::denoise::Loader, request: InstallFile<'_>) -> Result<(Value, Arc<dyn crate::denoise::Model>)> {
    let InstallFile { dir, run_on, accepted_at, command: c, src, acknowledged, verified, sha_known, expected } = request;
    let ident = identify(src, c, sha_known, expected)?;
    let m = ident.manifest.clone();
    manifest::validate(&m).map_err(|e| bad(c, e.to_string()))?;
    if !acknowledged {
        return Err(bad(
            c,
            "the licence has not been accepted: show the user its terms (see `denoise.models.list`) and pass `acknowledged: true` once they agree",
        ));
    }
    let home = dir.join(&m.id);
    if home.join("model.onnx").exists() {
        return Err(bad(c, "that model is already installed; remove it before installing a replacement"));
    }
    std::fs::create_dir_all(&home).map_err(|e| fail("could not create the model's folder", e))?;
    let mut cleanup = InstallCleanup { home: home.clone(), armed: true };
    let (part, final_path) = (home.join("model.onnx.part"), home.join("model.onnx"));
    let _ = std::fs::remove_file(&part);
    let placed: Result<()> = match ident.entry {
        Some(entry) => {
            archive::extract(src, entry, &part, MAX_MODEL_BYTES).map(|_| ()).map_err(|e| fail("could not take the model out of the archive", e))
        }
        None if verified && std::fs::rename(src, &part).is_ok() => Ok(()),
        None => std::fs::copy(src, &part).map(|_| ()).map_err(|e| fail("could not copy the model (is the disk full?)", e)),
    };
    let sha256 = placed.and_then(|_| sha256_file(&part).map_err(|e| fail("could not check the model", e))).and_then(|h| match &m.sha256 {
        Some(want) if *want != h => Err(EngineError::Other("the model file is not the one its description names (its SHA-256 differs)".into())),
        _ => Ok(h),
    });
    let sha256 = match sha256 {
        Ok(h) => h,
        Err(e) => {
            let _ = std::fs::remove_file(&part);
            return Err(e);
        }
    };
    // Test the staged file first. A failed replacement preserves the installed model.
    let model = loader(&part, &m).map_err(|e| bad(c, e))?;
    let test = match model.self_test(run_on) {
        Ok(t) => t,
        Err(e) => {
            let _ = std::fs::remove_file(&part);
            return Err(bad(c, e));
        }
    };
    // An installed id is immutable: installing again must never destroy a usable model.
    if final_path.exists() {
        let _ = std::fs::remove_file(&part);
        return Err(bad(c, "that model is already installed; remove it before installing a replacement"));
    }
    std::fs::rename(&part, &final_path).map_err(|e| fail("could not finish the copy", e))?;
    write_atomic(&home.join("denoise-model.json"), &serde_json::to_vec_pretty(&m).map_err(|e| fail("manifest", e))?).map_err(EngineError::Other)?;
    let accepted = json!({
        "acceptedAt": accepted_at,
        "licence": m.licence.name,
        "commercial": m.licence.commercial,
        "fileName": ident.file_name,
        "sha256": sha256,
        "selfTest": test,
    });
    write_atomic(&home.join("installed.json"), &serde_json::to_vec_pretty(&accepted).map_err(|e| fail("record", e))?).map_err(EngineError::Other)?;
    cleanup.armed = false;
    Ok((json!({"installed": row(&m, known::find(&m.id).and_then(|k| host_of(&k)), true, false, &accepted), "model": m.id}), model))
}

/// Removes only files created for this new installation, including on a worker panic.
struct InstallCleanup {
    home: PathBuf,
    armed: bool,
}
impl Drop for InstallCleanup {
    fn drop(&mut self) {
        if self.armed {
            for name in ["model.onnx.part", "model.onnx", "denoise-model.json", "installed.json"] {
                let _ = std::fs::remove_file(self.home.join(name));
            }
            let _ = std::fs::remove_dir(&self.home);
        }
    }
}

pub(crate) struct InstallJob {
    id: String,
    activate: bool,
    result: mpsc::Receiver<std::result::Result<(Value, Arc<dyn crate::denoise::Model>), String>>,
}

fn activate_install(s: &mut Session, result: &Value, model: Arc<dyn crate::denoise::Model>, activate: bool) -> Result<Value> {
    let dir = models_dir(s, "denoise.models.install")?;
    let id = result["installed"]["id"].as_str().ok_or_else(|| bad("denoise.models.install", "missing installed id"))?;
    let mut st = read_settings(&dir);
    if activate {
        st.model = Some(id.to_string());
        write_settings(&dir, &st).map_err(EngineError::Other)?;
    }
    s.denoise.touch();
    s.denoise_refresh_active(true);
    if let Some(a) = &s.denoise.active
        && a.id == id
    {
        *a.model.lock().unwrap_or_else(PoisonError::into_inner) = Some(model);
    }
    let mut v = result.clone();
    v["installed"]["selected"] = json!(st.model.as_deref() == Some(id));
    v["model"] = json!(st.model);
    Ok(v)
}

/// Install the model at `src` on a worker thread. `sha` is the hash a finished download was checked against: it saves
/// hashing the file again, and `id` says which of an archive's models was asked for.
fn start_install(s: &mut Session, src: PathBuf, id: String, activate: bool, verified: bool, sha: Option<String>) -> Result<Value> {
    const C: &str = "denoise.models.install";
    if s.denoise.install.is_some() {
        return Err(bad(C, "another model is being installed"));
    }
    let dir = models_dir(s, C)?;
    let loader = s.denoise.loader.clone();
    let run_on = s.denoise.settings.run_on();
    let at = (s.clock)();
    // a download knows which model it was started for: the archive may hold more than one
    let expected = known::find(&id).map(|k| k.manifest.id);
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("denoise-model-install".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _held = crate::memory::work_gate().acquire(512 * 1024 * 1024);
                let request = InstallFile {
                    dir: &dir,
                    run_on,
                    accepted_at: at,
                    command: C,
                    src: &src,
                    acknowledged: true,
                    verified,
                    sha_known: sha.as_deref(),
                    expected: expected.as_deref(),
                };
                install_file(&loader, request).map_err(|e| plain(&e))
            }))
            .unwrap_or_else(|_| Err("the model installation stopped unexpectedly".into()));
            if verified {
                let _ = std::fs::remove_file(&src);
            }
            let _ = tx.send(outcome);
        })
        .map_err(|e| bad(C, format!("could not start installation: {e}")))?;
    s.denoise.install = Some(InstallJob { id: id.clone(), activate, result: rx });
    s.denoise.downloads.set_outcome(&id, State::Installing);
    Ok(json!({"started": id}))
}

fn install(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.models.install";
    let path = str_param(p, "path").ok_or_else(|| bad(C, "missing `path`"))?;
    let acknowledged = bool_or(p, "acknowledged", false);
    let activate = bool_or(p, "activate", true);
    if !acknowledged {
        return Err(bad(C, "the licence has not been accepted: show its terms first"));
    }
    if bool_or(p, "background", false) {
        return start_install(s, PathBuf::from(path), "local-install".into(), activate, false, None);
    }
    if s.denoise.install.is_some() {
        return Err(bad(C, "another model is being installed"));
    }
    let (result, model) = install_file(
        &s.denoise.loader,
        InstallFile {
            dir: &models_dir(s, C)?,
            run_on: s.denoise.settings.run_on(),
            accepted_at: (s.clock)(),
            command: C,
            src: Path::new(path),
            acknowledged,
            verified: false,
            sha_known: None,
            expected: None,
        },
    )?;
    activate_install(s, &result, model, activate)
}

/// Read only the small adjacent manifest; hashing and execution happen in the install worker.
fn inspect(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.models.inspect";
    let path = str_param(p, "path").ok_or_else(|| bad(C, "missing `path`"))?;
    let src = Path::new(path);
    if !src.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx")) {
        return Err(bad(C, "choose an .onnx file with denoise-model.json beside it"));
    }
    let sibling = src.with_file_name("denoise-model.json");
    let Some(bytes) = read_capped(&sibling, MAX_MANIFEST_BYTES) else {
        let why = if sibling.is_file() {
            "denoise-model.json could not be read or is too large"
        } else if src.with_file_name("model.json").is_file() {
            // other apps ship their models with a model.json of their own (#1381)
            "No denoise-model.json beside this .onnx file. The model.json there is another app's description, which LightCraft \
             does not read: it needs its own denoise-model.json (see docs/denoise.md)"
        } else {
            "No denoise-model.json beside this .onnx file: LightCraft needs one that says how to use the model (see docs/denoise.md)"
        };
        return Err(bad(C, why));
    };
    let m = manifest::parse(&bytes).map_err(|e| bad(C, format!("denoise-model.json: {e} (see docs/denoise.md)")))?;
    let dir = models_dir(s, C)?;
    Ok(json!({"kind": "model", "domain": "denoise", "path": path, "fileName": src.file_name().map(|n| n.to_string_lossy()), "model": m,
        "sizeBytes": std::fs::metadata(src).ok().map(|m| m.len()), "alreadyInstalled": dir.join(&m.id).join("model.onnx").is_file()}))
}

/// What an error says, without the command it came from (for a line shown to the user).
fn plain(e: &EngineError) -> String {
    match e {
        EngineError::BadParams { msg, .. } => msg.clone(),
        other => other.to_string(),
    }
}

/// Install every download that has arrived: each was accepted when it was started, so it is installed and chosen without
/// another question. Called by `denoise.models.downloads` and by every frame's `denoise.pump`.
pub(crate) fn finish_downloads(s: &mut Session) {
    if let Some(job) = &s.denoise.install {
        let outcome = match job.result.try_recv() {
            Ok(v) => Some(v),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some(Err("the installation worker stopped".into())),
        };
        if let Some(outcome) = outcome
            && let Some(job) = s.denoise.install.take()
        {
            let state = match outcome {
                Ok((v, model)) => match activate_install(s, &v, model, job.activate) {
                    Ok(_) => State::Installed,
                    Err(e) => State::Failed(plain(&e)),
                },
                Err(e) => State::Failed(e),
            };
            s.denoise.downloads.set_outcome(&job.id, state);
        }
    }
    if s.denoise.install.is_none()
        && let Some((id, path, sha)) = s.denoise.downloads.finished().into_iter().next()
        && let Err(e) = start_install(s, path, id.clone(), true, true, Some(sha))
    {
        s.denoise.downloads.set_outcome(&id, State::Failed(plain(&e)));
    }
}

fn download(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.models.download";
    let id = str_param(p, "id").ok_or_else(|| bad(C, "missing `id`"))?;
    let dir = models_dir(s, C)?;
    let k = known::find(id).ok_or_else(|| bad(C, "LightCraft has no download for that model: get the file from its page, then add it"))?;
    let spec = k.download.clone().ok_or_else(|| bad(C, "LightCraft has no download for that model: get the file from its page, then add it"))?;
    if !cfg!(feature = "denoise") {
        return Err(bad(C, "this build cannot run denoise models, so there is nothing to download for it"));
    }
    if !bool_or(p, "acknowledged", false) {
        return Err(bad(
            C,
            "the licence has not been accepted: show the user the model's terms (see `denoise.models.list`) and pass `acknowledged: true` once they agree",
        ));
    }
    if installed_models(&dir).iter().any(|i| i.manifest.id == spec.id) {
        return Err(bad(C, "that model is already installed"));
    }
    let host = lightcraft_denoise::known::host(&spec.url).to_string();
    s.denoise.downloads.start(spec, &dir, &s.activity, &k.manifest.name).map_err(|e| bad(C, e))?;
    Ok(json!({"started": id, "from": host}))
}

fn download_row(id: &str, state: &State) -> Value {
    let from = known::find(id).and_then(|k| host_of(&k));
    match state {
        State::Running { bytes, total } => json!({"id": id, "state": "running", "bytes": bytes, "total": total, "from": from}),
        State::Done { path, .. } => json!({"id": id, "state": "done", "path": path.display().to_string(), "from": from}),
        State::Installing => json!({"id": id, "state": "installing", "from": from}),
        State::Installed => json!({"id": id, "state": "installed", "from": from}),
        State::Failed(why) => json!({"id": id, "state": "failed", "error": why, "from": from}),
        State::Cancelled => json!({"id": id, "state": "cancelled", "from": from}),
    }
}

fn downloads(s: &mut Session, _: &Value) -> Result<Value> {
    finish_downloads(s);
    let all: Vec<Value> = s.denoise.downloads.snapshot().iter().map(|(id, st)| download_row(id, st)).collect();
    Ok(json!({"running": s.denoise.downloads.running(), "downloads": all}))
}

fn download_cancel(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.models.downloadCancel";
    let id = str_param(p, "id").ok_or_else(|| bad(C, "missing `id`"))?;
    Ok(json!({"discarded": s.denoise.downloads.discard(id)}))
}

fn test(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.models.test";
    let id = str_param(p, "id").ok_or_else(|| bad(C, "missing `id`"))?;
    let dir = models_dir(s, C)?;
    let found = installed_models(&dir).into_iter().find(|i| i.manifest.id == id).ok_or_else(|| bad(C, "that model is not installed"))?;
    let run_on = s.denoise.settings.run_on();
    let result = (s.denoise.loader)(&found.onnx, &found.manifest).and_then(|m| m.self_test(run_on));
    let (ok, detail) = match &result {
        Ok(v) => (true, v.clone()),
        Err(e) => (false, json!(e)),
    };
    // keep the latest outcome with the model's record
    let mut record = found.accepted;
    if let Some(o) = record.as_object_mut() {
        o.insert("selfTest".into(), if ok { detail.clone() } else { json!({"ok": false, "error": detail}) });
        write_atomic(&found.onnx.with_file_name("installed.json"), &serde_json::to_vec_pretty(&record).map_err(|e| fail("record", e))?)
            .map_err(EngineError::Other)?;
    }
    Ok(json!({"id": id, "ok": ok, "result": detail}))
}

fn remove(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.models.remove";
    let id = str_param(p, "id").ok_or_else(|| bad(C, "missing `id`"))?;
    let dir = models_dir(s, C)?;
    if !lightcraft_denoise::licence::valid_id(id) {
        return Err(bad(C, "not a model id"));
    }
    let home = dir.join(id);
    // only a folder that is a model (it has a manifest) is ever deleted
    if !home.join("denoise-model.json").is_file() {
        return Err(bad(C, "that model is not installed"));
    }
    std::fs::remove_dir_all(&home).map_err(|e| fail("could not remove the model", e))?;
    let mut st = read_settings(&dir);
    if st.model.as_deref() == Some(id) {
        st.model = installed_models(&dir).into_iter().map(|i| i.manifest.id).find(|m| m != id);
        write_settings(&dir, &st).map_err(EngineError::Other)?;
    }
    s.denoise.touch();
    s.denoise_refresh_active(true);
    Ok(json!({"removed": id, "model": st.model}))
}

fn select(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.models.select";
    let dir = models_dir(s, C)?;
    let id = match p.get("id") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_str().ok_or_else(|| bad(C, "`id` must be a model id or null"))?.to_string()),
    };
    if let Some(id) = &id
        && !installed_models(&dir).iter().any(|i| &i.manifest.id == id)
    {
        return Err(bad(C, "that denoise model is not installed"));
    }
    let mut st = read_settings(&dir);
    st.model = id;
    write_settings(&dir, &st).map_err(EngineError::Other)?;
    s.denoise.touch();
    s.denoise_refresh_active(true);
    Ok(json!({"model": st.model}))
}

fn settings(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.settings";
    let dir = models_dir(s, C)?;
    let mut st: Settings = read_settings(&dir);
    if let Some(v) = p.get("auto") {
        st.auto = Some(v.as_bool().ok_or_else(|| bad(C, "`auto` must be true or false"))?);
    }
    if let Some(v) = p.get("cacheGb") {
        let n =
            v.as_u64().filter(|n| (1..=10_000).contains(n)).ok_or_else(|| bad(C, "`cacheGb` must be a whole number of gigabytes from 1 to 10000"))?;
        st.cache_gb = Some(n as u32);
    }
    if let Some(v) = p.get("threads") {
        st.threads = match v {
            Value::Null => None,
            v => Some(v.as_u64().filter(|n| (1..=64).contains(n)).ok_or_else(|| bad(C, "`threads` must be from 1 to 64, or null"))? as u32),
        };
    }
    let run_on = match p.get("runOn") {
        None => None,
        Some(v) => Some(v.as_str().and_then(RunOn::parse).ok_or_else(|| bad(C, "`runOn` must be auto, gpu or cpu"))?),
    };
    if let Some(r) = run_on {
        st.run_on = Some(r.name().to_string());
        st.gpu = None;
    }
    write_settings(&dir, &st).map_err(EngineError::Other)?;
    // a change that has been written is applied whatever happens to the card's marker: a marker that cannot be cleared
    // only means the card stays off until it is, and the answer says so rather than failing a change that took effect
    let mut warning = None;
    if run_on.is_some() {
        // a choice of where denoise runs is also a go-ahead to try the card again: a set-up that crashed or gave up
        // before is forgotten, and the loaded model sets the card up afresh for the next photo
        warning = forget_gpu_set_ups(&dir).err();
        if let Some(a) = &s.denoise.active {
            *a.model.lock().unwrap_or_else(PoisonError::into_inner) = None;
        }
    }
    s.denoise.touch();
    s.denoise_refresh_active(true);
    // a smaller limit takes effect now
    s.denoise_evict(None);
    let mut out = json!({"auto": st.auto(), "cacheGb": st.cache_bytes() >> 30, "threads": st.threads, "runOn": st.run_on().name()});
    if let Some(why) = warning {
        out["warning"] = Value::String(why);
    }
    Ok(out)
}

fn status_json(s: &Session, photo: Option<PhotoId>) -> Value {
    let (files, bytes) = s.denoise_cache_usage();
    let st = &s.denoise.settings;
    let model = s.denoise.active.as_ref().map(|a| json!({"id": a.id, "name": a.manifest.name}));
    let mut v = json!({
        "enabled": s.denoise.active.is_some(),
        "model": model,
        "runtime": cfg!(feature = "denoise"),
        "productsDir": s.denoise_products_dir().map(|d| d.display().to_string()),
        "queued": s.denoise.queued(),
        "running": s.denoise_running_json(),
        "ready": s.media.denoise.len(),
        "made": s.denoise_made(),
        "auto": st.auto(),
        "runOn": st.run_on().name(),
        "device": s.denoise_device(),
        "cache": {"files": files, "bytes": bytes, "limitBytes": st.cache_bytes()},
        "generation": s.denoise.generation,
    });
    if let (Some(id), Some(o)) = (photo, v.as_object_mut()) {
        o.insert("photo".into(), serde_json::to_value(s.denoise_photo_state(id)).unwrap_or(Value::Null));
    }
    v
}

/// A per-photo switch, independent of the selection and Auto Sync. Turning on starts at 50%.
fn toggle(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.toggle";
    let id = match p.get("id") {
        Some(v) => PhotoId(v.as_u64().ok_or_else(|| bad(C, "`id` must be a photo id"))?),
        None => s.active().ok_or_else(|| bad(C, "select a raw photo"))?,
    };
    let photo = s.catalog.photo(id).cloned().ok_or_else(|| bad(C, "no such photo"))?;
    if !crate::denoise::eligible(&photo) {
        return Err(bad(C, "AI Denoise applies to raw photos developed from their sensor data"));
    }
    let mut d = (*s.develop_of(id).ok_or_else(|| bad(C, "no such photo"))?).clone();
    let on = match p.get("enabled") {
        Some(v) => v.as_bool().ok_or_else(|| bad(C, "`enabled` must be true or false"))?,
        None => !d.enhance.denoise_enabled(),
    };
    if on {
        if !d.enhance.denoise.is_finite() {
            return Err(bad(C, "the photo has an invalid Denoise amount"));
        }
        s.denoise_refresh_active(true);
        if s.denoise.active.is_none() {
            return Err(bad(C, "AI Denoise needs a model: install one in Settings > AI Denoise"));
        }
    }
    // The switch is its own setting: the Amount stays where it is (0 included) when it is flipped, so flipping compares
    // with and without. Fork: a photo that never had an Amount starts at its automatic one (by camera, ISO and
    // exposure; 50 when that cannot be told) the first time.
    let first = on && d.enhance.denoise_on.is_none() && d.enhance.denoise <= 0.0;
    let amount = if first { auto_amount(&photo, &d).map_or(50.0, |a| a.amount.max(AUTO_MIN_ON)) } else { d.enhance.denoise };
    if d.enhance.denoise != amount || d.enhance.denoise_on != Some(on) {
        s.end_interaction()?;
        d.enhance.denoise = amount;
        d.enhance.denoise_on = Some(on);
        let op = s.develop_op(id, d, "AI Denoise").ok_or_else(|| bad(C, "no such photo"))?;
        s.commit("AI Denoise", op)?;
    }
    // Fork: nothing is denoised in the background for it (the hover preview shows it, the export makes it)
    if !on {
        s.denoise_cancel(Some(id), false);
    }
    Ok(json!({"id": id.0, "enabled": on, "amount": amount}))
}

fn queue(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.queue";
    s.denoise_refresh_active(true);
    if s.denoise.active.is_none() {
        return Err(bad(C, "no denoise model is chosen: install one first (`denoise.models.download` or `denoise.models.install`)"));
    }
    if s.denoise_products_dir().is_none() {
        return Err(bad(C, "denoise keeps its pictures in the library's folder: open a library on disk first"));
    }
    let ids = match super::photo_ids(p, C)? {
        Some(ids) => ids,
        None => match str_param(p, "scope").unwrap_or("selected") {
            "selected" => s.selection.active.iter().chain(s.selection.ids.iter()).copied().collect(),
            "visible" => s.visible_cloned().to_vec(),
            "withAmount" => s.catalog.photos().filter(|ph| ph.develop.denoise_amount() > 0.0).map(|ph| ph.id).collect(),
            other => return Err(bad(C, format!("unknown scope `{other}`: use selected, visible or withAmount"))),
        },
    };
    let queued = s.denoise_enqueue(&ids, false, bool_or(p, "retry", false));
    let mut v = status_json(s, None);
    if let Some(o) = v.as_object_mut() {
        o.insert("added".into(), json!(queued));
    }
    Ok(v)
}

/// Fork: the Amount AI Denoise starts at for a photo, from how noisy it is likely to look: its ISO, how far the photo
/// is brightened (the Exposure slider) and how big its sensor is. Points of `(ISO on an APS-C sensor, Amount)` with
/// the Amount straight between them on a log scale of ISO: an X-T30's ISO 800 gets 25, 1600 40, 3200 50, 6400 60. (The
/// slider is shaped so 25 removes about half of the noise, 50 three quarters and 60 five sixths, [`crate::media::denoise_mix`].)
const AUTO_CURVE: &[(f64, f64)] =
    &[(200.0, 0.0), (400.0, 12.0), (800.0, 25.0), (1600.0, 40.0), (3200.0, 50.0), (6400.0, 60.0), (12800.0, 68.0), (25600.0, 75.0)];

/// The smallest Amount switching AI Denoise on gives (a clean photo still gets a touch, so the switch shows something).
const AUTO_MIN_ON: f64 = 10.0;

/// What [`auto_amount`] decided, and from what.
pub(crate) struct AutoDenoise {
    pub amount: f64,
    pub iso: u32,
    /// The ISO an APS-C sensor would need for the same noise in the developed photo.
    pub effective_iso: f64,
    pub sensor: &'static str,
}

/// How much a sensor's noise differs from an APS-C sensor's in the whole picture, as a factor on ISO (its area relative
/// to APS-C's, inverted): Fujifilm's GFX is medium format, its X cameras APS-C. Other cameras count as APS-C.
fn sensor_of(p: &lightcraft_catalog::Photo) -> (f64, &'static str) {
    let camera = p.meta.camera.to_ascii_uppercase();
    if camera.contains("GFX") { (1.0 / 3.96, "medium format") } else { (1.0, "APS-C") }
}

/// The automatic Amount of photo `p` developed with `d` (see [`AUTO_CURVE`]); `None` without an ISO.
pub(crate) fn auto_amount(p: &lightcraft_catalog::Photo, d: &lightcraft_develop::DevelopSettings) -> Option<AutoDenoise> {
    let iso = p.meta.iso.filter(|&i| i > 0)?;
    let (factor, sensor) = sensor_of(p);
    // brightening by the Exposure slider lifts the noise with the picture (darkening does not take it away as much)
    let ev = if d.light.exposure.is_finite() { d.light.exposure.clamp(-1.0, 5.0) } else { 0.0 };
    let effective_iso = f64::from(iso) * factor * 2f64.powf(ev);
    Some(AutoDenoise { amount: amount_for(AUTO_CURVE, effective_iso), iso, effective_iso, sensor })
}

/// The Amount for `iso` on `curve` (sorted by ISO), straight between its points on a log scale of ISO, flat past its ends.
fn amount_for(curve: &[(f64, f64)], iso: f64) -> f64 {
    let (Some(first), Some(last)) = (curve.first(), curve.last()) else { return 0.0 };
    if !iso.is_finite() || iso <= first.0 {
        return first.1;
    }
    if iso >= last.0 {
        return last.1;
    }
    for w in curve.windows(2) {
        if let [(i0, a0), (i1, a1)] = w
            && iso <= *i1
        {
            let t = (iso.ln() - i0.ln()) / (i1.ln() - i0.ln()).max(1e-9);
            return (a0 + (a1 - a0) * t).round();
        }
    }
    last.1
}

/// Fork: `denoise.auto` — set AI Denoise's Amount automatically (by camera, ISO and exposure) on many raw photos at once,
/// as one undo step. A photo that needs some gets AI Denoise switched on with its Amount; one too clean to need any is
/// left as it is (`skipped.clean`). Nothing is denoised in the background: the export makes it.
fn auto(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.auto";
    let ids: Vec<PhotoId> = match super::photo_ids(p, C)? {
        Some(ids) => ids,
        None => match super::photo_id(p, C)? {
            Some(id) => vec![id],
            None => s.selection.active.iter().chain(s.selection.ids.iter()).copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect(),
        },
    };
    if ids.is_empty() {
        return Err(bad(C, "select the photos to denoise"));
    }
    // a custom curve (automation): [{iso, amount}], sorted here
    let curve: Option<Vec<(f64, f64)>> = match p.get("steps") {
        None => None,
        Some(Value::Array(a)) => {
            let mut c = a
                .iter()
                .map(|st| {
                    let iso = st.get("iso").and_then(Value::as_f64).filter(|v| v.is_finite() && *v > 0.0);
                    let amount = st.get("amount").and_then(Value::as_f64).filter(|a| a.is_finite() && (0.0..=100.0).contains(a));
                    iso.zip(amount).ok_or_else(|| bad(C, "each step is {iso: number, amount: 0..100}"))
                })
                .collect::<Result<Vec<_>>>()?;
            c.sort_by(|x, y| x.0.total_cmp(&y.0));
            Some(c)
        }
        Some(_) => return Err(bad(C, "`steps` must be a list of {iso, amount}")),
    };
    s.denoise_refresh_active(true);
    if s.denoise.active.is_none() {
        return Err(bad(C, "AI Denoise needs a model: install one in Settings > AI Denoise"));
    }
    let (mut ops, mut changed, mut skipped) = (Vec::new(), Vec::new(), json!({"notRaw": 0, "noIso": 0, "clean": 0}));
    let mut skip = |k: &str| {
        if let Some(n) = skipped.get_mut(k) {
            *n = json!(n.as_u64().unwrap_or(0) + 1);
        }
    };
    for id in ids {
        let Some(photo) = s.catalog.photo(id) else { continue };
        if !crate::denoise::eligible(photo) {
            skip("notRaw");
            continue;
        }
        let Some(d) = s.develop_of(id) else { continue };
        let Some(mut a) = auto_amount(photo, &d) else {
            skip("noIso");
            continue;
        };
        if let Some(c) = &curve {
            a.amount = amount_for(c, a.effective_iso);
        }
        if a.amount <= 0.0 {
            skip("clean");
            continue;
        }
        changed.push(json!({"id": id.0, "iso": a.iso, "effectiveIso": a.effective_iso.round(), "sensor": a.sensor, "amount": a.amount}));
        if d.enhance.denoise == a.amount && d.enhance.denoise_on == Some(true) {
            continue;
        }
        let mut d = (*d).clone();
        d.enhance.denoise = a.amount;
        d.enhance.denoise_on = Some(true);
        ops.extend(s.develop_op(id, d, "Auto AI Denoise"));
    }
    if !ops.is_empty() {
        s.end_interaction()?;
        s.commit("Auto AI Denoise", lightcraft_catalog::Op::Batch { ops })?;
    }
    Ok(json!({"changed": changed, "skipped": skipped}))
}

/// What `denoise.auto` would set for one photo, without changing it: `{amount, iso, effectiveIso, sensor}` or null.
fn auto_query(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.autoAmount";
    let id = match super::photo_id(p, C)? {
        Some(id) => id,
        None => s.active().ok_or_else(|| bad(C, "select a raw photo"))?,
    };
    let photo = s.catalog.photo(id).ok_or_else(|| bad(C, "no such photo"))?;
    let d = s.develop_of(id).ok_or_else(|| bad(C, "no such photo"))?;
    Ok(auto_amount(photo, &d)
        .map_or(Value::Null, |a| json!({"amount": a.amount, "iso": a.iso, "effectiveIso": a.effective_iso.round(), "sensor": a.sensor})))
}

/// Fork: `denoise.preview {id?, x, y, side?}` — the AI-denoised rectangle under the pointer, made in the background.
fn preview(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.preview";
    let id = match super::photo_id(p, C)? {
        Some(id) => id,
        None => s.active().ok_or_else(|| bad(C, "select a raw photo"))?,
    };
    let coord = |k: &str| p.get(k).and_then(Value::as_f64).filter(|v| v.is_finite() && (0.0..=1.0).contains(v));
    let (Some(x), Some(y)) = (coord("x"), coord("y")) else {
        return Err(bad(C, "`x` and `y` are where on the photo to look, each 0..1 of the photo as shown"));
    };
    let side = p.get("side").and_then(Value::as_u64).map_or(384, |v| v.clamp(32, 1024) as usize);
    s.denoise_preview_request(id, x, y, side, None).map_err(|e| bad(C, e))
}

/// `denoise.previewStatus {path?, image?}`: how the preview is doing, and (when ready) the preview itself as one PNG
/// (without AI Denoise on the left, with it on the right): written to `path`, or in the reply as base64 with `image`.
fn preview_status(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "denoise.previewStatus";
    let mut v = s.denoise_preview_status();
    let path = str_param(p, "path").map(str::trim).filter(|x| !x.is_empty());
    if path.is_none() && !bool_or(p, "image", false) {
        return Ok(v);
    }
    let Some(img) = s.denoise_preview_image() else { return Ok(v) };
    let (w, h) = (img.before.width, img.before.height);
    let mut both = lightcraft_raster::Rgba8 { width: 2 * w, height: h, data: vec![[0, 0, 0, 255]; 2 * w * h] };
    for y in 0..h {
        for x in 0..w {
            if let (Some(b), Some(a)) = (img.before.data.get(y * w + x), img.after.data.get(y * img.after.width + x)) {
                if let Some(d) = both.data.get_mut(y * 2 * w + x) {
                    *d = *b;
                }
                if let Some(d) = both.data.get_mut(y * 2 * w + w + x) {
                    *d = *a;
                }
            }
        }
    }
    let png = lightcraft_codecs::encode_png(&lightcraft_codecs::EncodeImage::rgba8(&both), &lightcraft_codecs::EncodeMeta::default())
        .map_err(|e| crate::EngineError::Other(format!("PNG: {e}")))?;
    match path {
        Some(path) => {
            s.check_write_target(path).map_err(|e| bad(C, e))?;
            crate::export::write_file(path, &png).map_err(crate::EngineError::Other)?;
            v["path"] = json!(path);
        }
        None => v["png"] = json!(craft_mime::transfer::base64(&png)),
    }
    Ok(v)
}

fn preview_clear(s: &mut Session, _: &Value) -> Result<Value> {
    s.denoise_preview_clear();
    Ok(json!({"cleared": true}))
}

fn cancel(s: &mut Session, p: &Value) -> Result<Value> {
    let photo = super::photo_id(p, "denoise.cancel")?;
    let n = s.denoise_cancel(photo, bool_or(p, "all", photo.is_none()));
    Ok(json!({"cancelled": n}))
}

fn status(s: &mut Session, p: &Value) -> Result<Value> {
    s.denoise_refresh_active(false);
    Ok(status_json(s, super::photo_id(p, "denoise.status")?))
}

/// `denoise.pump {pace?}`: cheap to call every frame. Takes in what the background job has finished and keeps one going.
fn pump(s: &mut Session, p: &Value) -> Result<Value> {
    s.denoise_pump(Pace::parse(p.get("pace").and_then(Value::as_str)));
    s.denoise_track();
    Ok(json!({
        "active": s.denoise.active.is_some(),
        "running": s.denoise_running_json(),
        "queued": s.denoise.queued(),
        "ready": s.media.denoise.len(),
        "generation": s.denoise.generation,
        "downloading": s.denoise.downloads.running(),
    }))
}

fn clear(s: &mut Session, _: &Value) -> Result<Value> {
    let (files, bytes) = s.denoise_clear();
    Ok(json!({"deleted": files, "bytes": bytes}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(query "denoise.models.list", "Denoise Models", [], None, "{} → {dir, productsDir, model, runtime, auto, cacheGb, threads, runOn, models: [{id, name, version, licence{name, commercial, url, notice}, provenance, source, sizeBytes, sha256, tile, domain, known, downloadHost, installed, selected, accepted}]}", always, list),
        cmd!(query "denoise.models.inspect", "Inspect Denoise Model", [], None, "{path} → model terms from an adjacent manifest; never executes the file", always, inspect),
        cmd!(query "denoise.models.install", "Install Denoise Model", [], None, "{path, acknowledged: true, activate?: true, background?: false} → {installed, model} or {started} — install a denoise model from a file: an .onnx with a denoise-model.json beside it, or an archive LightCraft knows (the darktable `.dtmodel`). `acknowledged` must be true: the user has been shown the model's licence and accepted it. Unless `activate` is false it becomes the model in use", always, install),
        cmd!(query "denoise.models.download", "Download Denoise Model", [], None, "{id, acknowledged: true} → {started, from} — fetch a model LightCraft has a pinned address for (see `downloadHost` in the list) in the background over HTTPS with lightcraft-fetch. `acknowledged` must be true: the user has been shown the model's terms and accepted them. It is checked against its size and SHA-256, installed and chosen by itself; `denoise.models.downloads` shows how far it is", always, download),
        cmd!(query "denoise.models.downloads", "Denoise Model Downloads", [], None, "{} → {running, downloads: [{id, state: running | done | installed | failed | cancelled, bytes, total, error, from}]} — also installs any download that has arrived", always, downloads),
        cmd!(query "denoise.models.downloadCancel", "Cancel Denoise Model Download", [], None, "{id} → {discarded} — stop a download, or delete a finished one that was not installed", always, download_cancel),
        cmd!(query "denoise.models.test", "Test Denoise Model", [], None, "{id} → {ok, result} — load an installed model and check it gives sensible pictures; needs the denoise runtime", always, test),
        cmd!(query "denoise.models.remove", "Remove Denoise Model", [], None, "{id} → {removed, model} — delete an installed model (its cached pictures stay until they are evicted)", always, remove),
        cmd!(query "denoise.models.select", "Choose Denoise Model", [], None, "{id: installed model | null} → {model} — null uses the built-in denoiser", always, select),
        cmd!(query "denoise.settings", "Denoise Settings", [], None, "{auto?: bool, cacheGb?: 1..10000, threads?: 1..64 | null, runOn?: auto | gpu | cpu} → the settings — `auto`: make the picture of the photos being looked at that have a Denoise amount (off unless set: the hover preview and the export do without); `cacheGb`: how much the cached pictures may take; `threads`: most tiles run at once; `runOn`: where the model runs — `auto` (the default) the graphics card where it is faster than the processor (both timed on this computer when the card is set up), `gpu` the card whenever it can run the model, `cpu` the processor. Setting `runOn` also lets the card be tried again after a set-up that failed or closed LightCraft", always, settings),
        cmd!(
            "denoise.toggle",
            "AI Denoise",
            [],
            None,
            "{id?: photoId, enabled?: bool} → {id, enabled, amount} — turn AI Denoise on or off for one raw photo; the first time it is turned on its Amount is the one `denoise.autoAmount` gives (at least 10; 50 without an ISO). Nothing is made in the background: `denoise.preview` shows a spot, the export applies it, independent of selection and Auto Sync; uses the built-in denoiser when no model is chosen",
            always,
            toggle
        ),
        cmd!(
            "denoise.auto",
            "Auto AI Denoise Selected Photos",
            ["Photo"],
            None,
            "{ids?: [photoId] (default: the selection), id?: photoId, steps?: [{iso, amount: 0..100}] (default: ISO 200 0, 400 12, 800 25, 1600 40, 3200 50, 6400 60, 12800 68, 25600 75, by the ISO an APS-C sensor would need)} → {changed: [{id, iso, effectiveIso, sensor, amount}], skipped: {notRaw, noIso, clean}} — switch AI Denoise on for raw photos with an Amount chosen by their camera's sensor, ISO and Exposure slider, as one undo step; photos too clean to need it are left as they are. Nothing is denoised in the background: hover the photo to preview, the export applies it",
            always,
            auto
        ),
        cmd!(query "denoise.autoAmount", "Automatic AI Denoise Amount", [], None, "{id?} → {amount, iso, effectiveIso, sensor} | null — what `denoise.auto` would set for the photo, without changing it", always, auto_query),
        cmd!(query "denoise.preview", "Preview AI Denoise", [], None, "{id?: photoId (default: the active photo), x: 0..1, y: 0..1, side?: 32..1024 (default 384)} → {state, serial, window, full} — denoise only the square of the full-size photo centred on (x, y) of the photo as shown, the way an export does, and develop it with the photo's other settings, in the background; `denoise.previewStatus` says when it is ready. The photo's AI Denoise must be on", always, preview),
        cmd!(query "denoise.previewStatus", "AI Denoise Preview Status", [], None, "{path?, image?: false} → {state: idle | preparing | running | ready | failed, reason?, photo?, serial?, seconds?, size?, path?, png?} — how the newest `denoise.preview` is doing, and its picture once one is made (without AI Denoise left, with it right) written to `path` or, with `image`, as base64 PNG; `preparing` decodes the photo once (a few seconds), later squares of it take a fraction of a second on a graphics card", always, preview_status),
        cmd!(query "denoise.previewClear", "Clear AI Denoise Preview", [], None, "{} → {cleared} — stop the preview's work and forget what it showed", always, preview_clear),
        cmd!(query "denoise.queue", "Denoise Photos", [], None, "{ids?: [photoId], scope?: selected | visible | withAmount, retry?: false} → {added, …status} — make the denoised pictures of raw photos that have none, in the background. `retry` tries photos that failed before", always, queue),
        cmd!(query "denoise.cancel", "Cancel Denoise", [], None, "{id?, all?} → {cancelled} — stop the photo being made and/or forget the ones waiting (all of them when `id` is omitted)", always, cancel),
        cmd!(query "denoise.status", "Denoise Status", [], None, "{id?} → {enabled, model, runtime, productsDir, queued, running: {photo, done, total, seconds} | null, ready, made, auto, runOn, device: {kind: gpu | cpu | pending | none, adapter?, reason?, cardMs?, cpuMs?, fellBack?, remote?: {address, state: pending | unavailable | used | idle | slower | given up, device?, remoteMs?, localMs?, reason?, failures?, lastError?}}, cache: {files, bytes, limitBytes}, generation, photo?: {state: notApplicable | ready | queued | running | failed | idle, …}}", always, status),
        cmd!(query "denoise.pump", "Denoise Pump", [], None, "{pace?: pause | light | normal | full} → {active, running, queued, ready, generation, downloading} — called every frame by the app: takes in finished work and keeps one photo going", always, pump),
        cmd!(query "denoise.clear", "Clear Denoise Cache", [], None, "{} → {deleted, bytes} — delete every cached denoised picture of this library (they are made again when wanted)", always, clear),
    ]
}
