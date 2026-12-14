//! HEIC export, encoded by macOS itself.
//!
//! No permissively licensed HEVC encoder exists to ship (the read side, `craft-heif`, only
//! decodes), so a HEIC export hands the finished picture to the system: the photo is written as
//! a lossless PNG, with the same ICC profile, EXIF (`eXIf`) and XMP every other format gets, and
//! `/usr/bin/sips` (part of every macOS) re-encodes it with Apple's own HEVC encoder, the one
//! Photos and the camera app use. That conversion carries the profile and the metadata over, so
//! the capture time Photos sorts by survives.
//!
//! Elsewhere (Linux, Windows, the web build) a HEIC export is refused with [`UNAVAILABLE`] before
//! anything is rendered, never written as another format under a `.heic` name.

/// Where macOS keeps `sips`.
pub const SIPS: &str = "/usr/bin/sips";

/// Why this build can't write HEIC.
pub const UNAVAILABLE: &str = "HEIC export needs macOS (it uses the system's own HEVC encoder)";

/// Why a HEIC export can't run here (`None`: it can).
pub fn unsupported() -> Option<&'static str> {
    (!cfg!(target_os = "macos")).then_some(UNAVAILABLE)
}

/// Encode `png` (a finished PNG with its profile and metadata) as HEIC at `quality` (1–100).
pub fn encode(png: &[u8], quality: u8) -> Result<Vec<u8>, String> {
    if let Some(why) = unsupported() {
        return Err(why.into());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        encode_with(std::path::Path::new(SIPS), png, quality)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (png, quality);
        Err(UNAVAILABLE.into())
    }
}

/// [`encode`] with `program` in place of `sips` (it is given sips' arguments).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn encode_with(program: &std::path::Path, png: &[u8], quality: u8) -> Result<Vec<u8>, String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    // A private folder per call: exports run in parallel, and nothing else writes there.
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("lightcraft-heic-{}-{n}", std::process::id()));
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("HEIC export: couldn't make a temporary folder: {e}"))?;
    let _cleanup = Cleanup(dir.clone());
    let (input, output) = (dir.join("in.png"), dir.join("out.heic"));
    std::fs::write(&input, png).map_err(|e| format!("HEIC export: couldn't write the temporary PNG: {e}"))?;
    let out = std::process::Command::new(program)
        .args(["-s", "format", "heic", "-s", "formatOptions"])
        .arg(quality.clamp(1, 100).to_string())
        .arg(&input)
        .arg("--out")
        .arg(&output)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("HEIC export: couldn't run {}: {e}", program.display()))?;
    let made = std::fs::read(&output).ok().filter(|b| b.get(4..8) == Some(&b"ftyp"[..]));
    match (out.status.success(), made) {
        (true, Some(bytes)) => Ok(bytes),
        _ => {
            let why = String::from_utf8_lossy(&out.stderr);
            let why = why.trim();
            Err(if why.is_empty() {
                format!("HEIC export: the system encoder made no HEIC file ({})", out.status)
            } else {
                format!("HEIC export: the system encoder failed: {why}")
            })
        }
    }
}
