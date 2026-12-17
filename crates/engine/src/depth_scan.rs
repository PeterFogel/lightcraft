//! Fork: depth maps worked out in the background, after import and while culling, so Subject &
//! Background and Depth Range masks answer at once instead of waiting for the depth model (2–3 s a
//! photo on a CPU).
//!
//! Which photos: those in view that the background preparation's depth scope takes
//! ([`crate::prep::PrepSettings::depth`]): picks and photos with stars or a colour label by default
//! (a wedding's 1,500 frames, mostly never edited, would be an hour of CPU), every photo, or none.
//! Each map goes into the library's depth cache ([`crate::depth::remember`]); photos already there
//! are skipped. One photo at a time on a worker thread, which waits whenever the photo on screen is
//! being made ([`crate::prep::wait_for_foreground`]), shown as one cancellable row in the activity
//! stack. Nothing runs without the depth model or for a library that is not on disk.

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use std::collections::{HashSet, VecDeque};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{Receiver, Sender, channel};

    use lightcraft_catalog::PhotoId;

    use crate::Session;
    use crate::activity::{Cancel, TaskGuard};
    use crate::prep::Scope;

    /// How often the photos in view are looked at again for ones without a map.
    const LOOK_EVERY: std::time::Duration = std::time::Duration::from_secs(3);

    type Work = (PhotoId, crate::depth::Job);

    /// The running scan.
    pub struct DepthScan {
        work: Sender<Work>,
        done_rx: Receiver<(PhotoId, Result<crate::depth::Computed, String>)>,
        cancel: Arc<AtomicBool>,
        /// Photos waiting, nearest first.
        queue: VecDeque<PhotoId>,
        /// Photos sent to the worker, or done (or failed): not queued again.
        seen: HashSet<PhotoId>,
        in_flight: bool,
        done: u64,
        total: u64,
        row: Option<TaskGuard>,
        looked: Option<web_time::Instant>,
    }

    impl std::fmt::Debug for DepthScan {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("DepthScan").field("queue", &self.queue.len()).field("done", &self.done).field("total", &self.total).finish()
        }
    }

    impl DepthScan {
        fn start() -> Option<DepthScan> {
            let (work, work_rx) = channel::<Work>();
            let (done_tx, done_rx) = channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let flag = cancel.clone();
            std::thread::Builder::new()
                .name("depth-scan".into())
                .spawn(move || {
                    while let Ok((id, job)) = work_rx.recv() {
                        if crate::prep::wait_for_foreground(&flag) {
                            break;
                        }
                        let r = crate::depth::run(job);
                        if done_tx.send((id, r)).is_err() {
                            break;
                        }
                    }
                })
                .ok()?;
            Some(DepthScan {
                work,
                done_rx,
                cancel,
                queue: VecDeque::new(),
                seen: HashSet::new(),
                in_flight: false,
                done: 0,
                total: 0,
                row: None,
                looked: None,
            })
        }
    }

    impl Session {
        /// Whether the background depth scan has work in hand (the frontend keeps ticking while it does).
        pub fn depth_scan_busy(&self) -> bool {
            self.depth_scan.as_ref().is_some_and(|s| s.in_flight || !s.queue.is_empty())
        }

        /// Advance the background depth scan (cheap; called every frame with the background preparation).
        pub fn depth_scan_tick(&mut self) {
            let scope = self.prep_settings().depth.scope;
            let able = crate::depth::installed(self) && self.library.as_ref().is_some_and(|l| l.on_disk);
            if scope == Scope::OnScreen || !able {
                if let Some(scan) = self.depth_scan.take() {
                    scan.cancel.store(true, Ordering::Relaxed);
                }
                return;
            }
            if self.depth_scan_declined {
                return;
            }
            if self.depth_scan.is_none() {
                self.depth_scan = DepthScan::start();
            }
            // results in
            let mut results = Vec::new();
            if let Some(scan) = self.depth_scan.as_mut() {
                while let Ok(r) = scan.done_rx.try_recv() {
                    scan.in_flight = false;
                    scan.done += 1;
                    results.push(r);
                }
            }
            for (id, r) in results {
                match r {
                    Ok(c) => crate::depth::remember(self, id, &c),
                    Err(e) => log::info!("depth map of photo {}: {e}", id.0),
                }
            }
            // stopped from its row: not again until the app starts again
            if self.depth_scan.as_ref().and_then(|s| s.row.as_ref()).is_some_and(TaskGuard::is_cancelled) {
                if let Some(scan) = self.depth_scan.take() {
                    scan.cancel.store(true, Ordering::Relaxed);
                }
                self.depth_scan_declined = true;
                return;
            }
            // the photos in view without a map, every few seconds
            let look = self.depth_scan.as_ref().is_some_and(|s| s.looked.is_none_or(|t| t.elapsed() >= LOOK_EVERY));
            if look {
                let ids = self.visible_cloned();
                let wanted: Vec<PhotoId> = ids
                    .into_iter()
                    .filter(|id| scope == Scope::All || crate::prep::marked(self, *id))
                    .filter(|id| self.catalog.photo(*id).is_some_and(|p| !p.is_video()))
                    .collect();
                let fresh: Vec<PhotoId> = {
                    let Some(scan) = self.depth_scan.as_ref() else { return };
                    wanted.into_iter().filter(|id| !scan.seen.contains(id) && !scan.queue.contains(id)).collect()
                };
                // (a map made before the matte model was installed is made again, with the matte)
                let matte = crate::depth::matte_installed(self);
                let (have, fresh): (Vec<PhotoId>, Vec<PhotoId>) = fresh
                    .into_iter()
                    .partition(|id| crate::depth::has_cache_file(self, *id) && (!matte || crate::depth::cached_matte(self, *id).is_some()));
                if let Some(scan) = self.depth_scan.as_mut() {
                    scan.looked = Some(web_time::Instant::now());
                    scan.seen.extend(have);
                    scan.total += fresh.len() as u64;
                    scan.queue.extend(fresh);
                }
            }
            // one photo at a time
            let next = match self.depth_scan.as_mut() {
                Some(scan) if !scan.in_flight => scan.queue.pop_front(),
                _ => None,
            };
            if let Some(id) = next {
                let job = crate::depth::job(self, id);
                let activity = self.activity.clone();
                let Some(scan) = self.depth_scan.as_mut() else { return };
                scan.seen.insert(id);
                match job {
                    Ok(job) => {
                        if scan.row.is_none() {
                            scan.row = Some(activity.start("depth", "Depth maps", Cancel::Flag(scan.cancel.clone())));
                        }
                        scan.in_flight = scan.work.send((id, job)).is_ok();
                    }
                    Err(e) => {
                        scan.done += 1;
                        log::info!("depth map of photo {}: {e}", id.0);
                    }
                }
            }
            // the row: progress while there is work, gone when there is none
            if let Some(scan) = self.depth_scan.as_mut() {
                if scan.in_flight || !scan.queue.is_empty() {
                    if let Some(row) = &scan.row {
                        row.progress(scan.done, scan.total.max(scan.done));
                    }
                } else {
                    scan.row = None;
                    scan.done = 0;
                    scan.total = 0;
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use imp::DepthScan;

/// The web build computes no depth maps.
#[cfg(target_arch = "wasm32")]
#[derive(Debug)]
pub struct DepthScan;

#[cfg(target_arch = "wasm32")]
impl crate::Session {
    pub fn depth_scan_tick(&mut self) {
        self.depth_scan = None;
        self.depth_scan_declined = true;
    }
    pub fn depth_scan_busy(&self) -> bool {
        self.depth_scan.is_some() && !self.depth_scan_declined
    }
}
