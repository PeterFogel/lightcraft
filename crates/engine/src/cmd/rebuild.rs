//! `rebuild.model.download` and `rebuild.model.status`: the object removal model behind Rebuild
//! spots ([`crate::rebuild`]).

use serde_json::{Value, json};

use super::{CommandSpec, always, bad, cmd};
use crate::{Result, Session};

fn download(s: &mut Session, _: &Value) -> Result<Value> {
    let started = crate::rebuild::start_download(s).map_err(|e| bad("rebuild.model.download", e))?;
    Ok(json!({"started": started, "installed": crate::rebuild::installed(s)}))
}

fn status(s: &mut Session, _: &Value) -> Result<Value> {
    Ok(json!({
        "available": crate::rebuild::AVAILABLE,
        "installed": crate::rebuild::installed(s),
        "dir": crate::rebuild::model_dir(s).map(|d| d.display().to_string()),
        "download": crate::rebuild::download_status(),
    }))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "rebuild.model.download",
            "Download Object Removal Model",
            ["Photo", "Color & Retouch"],
            None,
            "{} — download the model behind Rebuild spots (LaMa, 204 MB, Apache-2.0; checked against its pinned SHA-256) on a background thread → {started, installed}",
            always,
            download
        ),
        cmd!(
            "rebuild.model.status",
            "Object Removal Model Status",
            [],
            None,
            "{} → {available, installed, dir, download: {running, done, total, error, finished}}",
            always,
            status
        ),
    ]
}
