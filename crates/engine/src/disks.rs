//! Disks that hold library photos but aren't connected now: an unplugged external drive, a
//! memory card taken out, a share that dropped. A disk counts as disconnected when its mount
//! point (`/Volumes/<name>`, `/media/<user>/<name>`, `D:`…) is gone. The startup disk never is.
//! Answers come from [`crate::availability::Availability`], so in the app they never block
//! (unknown counts as connected).

use lightcraft_catalog::Photo;
use lightcraft_catalog::folders::{is_startup_disk, volume_of};

use crate::Session;

/// The name a disk is shown by: its mount point's last name (`X-T30` for `/Volumes/X-T30`), the
/// mount point itself when it has none (`D:`).
pub fn disk_name(mount: &str) -> String {
    mount.trim_end_matches(['/', '\\']).rsplit(['/', '\\']).find(|n| !n.is_empty()).unwrap_or(mount).to_string()
}

impl Session {
    /// Whether the disk mounted at `mount` is known to be disconnected (never the startup disk).
    pub fn disk_disconnected(&self, mount: &str) -> bool {
        !is_startup_disk(mount) && self.media.availability.is_offline(mount)
    }

    /// The name of the disk `p`'s original is on, when that disk is disconnected. `None` when it
    /// is connected (or not known yet), on the startup disk, or the photo has no file.
    pub fn disconnected_disk_of(&self, p: &Photo) -> Option<String> {
        let mount = volume_of(p)?;
        self.disk_disconnected(&mount).then(|| disk_name(&mount))
    }
}
