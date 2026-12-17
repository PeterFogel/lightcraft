//! `depth.model.download` and `depth.model.status`: the depth model behind Depth Range masks
//! ([`crate::depth`]).

use serde_json::{Value, json};

use super::{CommandSpec, always, bad, cmd};
use crate::{Result, Session};

fn download(s: &mut Session, _: &Value) -> Result<Value> {
    let started = crate::depth::start_download(s).map_err(|e| bad("depth.model.download", e))?;
    Ok(json!({"started": started, "installed": crate::depth::installed(s)}))
}

fn status(s: &mut Session, _: &Value) -> Result<Value> {
    Ok(json!({
        "available": crate::depth::AVAILABLE,
        "installed": crate::depth::installed(s),
        "dir": crate::depth::model_dir(s).map(|d| d.display().to_string()),
        "download": crate::depth::download_status(),
    }))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "depth.model.download",
            "Download Depth Model",
            ["Photo", "Color & Retouch"],
            None,
            "{} — download the depth model behind Depth Range masks (Depth Anything V2 Small, 99 MB, Apache-2.0; checked against its pinned SHA-256) on a background thread → {started, installed}",
            always,
            download
        ),
        cmd!(
            "depth.model.status",
            "Depth Model Status",
            [],
            None,
            "{} → {available, installed, dir, download: {running, done, total, error, finished}}",
            always,
            status
        ),
    ]
}
