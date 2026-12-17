//! Fork: the AI Denoise hover preview. Nothing is denoised while photos are looked at or edited; when the pointer rests
//! on a photo whose AI Denoise is on, the small rectangle under it is denoised and shown in a window beside the pointer
//! (`docs/denoise.md`, "Hover preview").
//!
//! The rectangle is made the way an export makes the whole photo, so the window shows what the export will: the same
//! model input ([`super::products::linear_input`]), the tiles of the whole photo's grid that touch the rectangle with
//! their own scale matching and blend weights ([`lightcraft_denoise::run::denoise_linear_rgb_region`]), the same way
//! back to the picture the pipeline takes ([`crate::files::Finisher`]), mixed by the Amount the way a render mixes
//! ([`crate::media::DecodedSource::image_for`]), and developed with all the photo's other settings by an ordinary
//! window render. Only the rectangle's pixels of the source picture change; the rest stays plain.
//!
//! One photo at a time is kept ready (its decode, its model input and a copy of its picture to patch, about 1 GB at
//! 26 MP); a request for another photo lets them go. Everything runs on one thread of its own, the newest request wins,
//! and a failure is a message, never a panic.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};

use lightcraft_catalog::PhotoId;
use lightcraft_denoise::manifest::Domain;
use lightcraft_denoise::run::{Control, Params, Rect, denoise_linear_rgb_region};
use lightcraft_geom::Orientation;
use lightcraft_raster::{Rgb32f, Rgba8};
use lightcraft_raw::dcp::DcpProfile;
use serde_json::{Value, json};

use super::model::STACK;
use super::products::{JobSpec, LinearInput, MakeError, linear_input, loaded};
use crate::media::{DecodedSource, RawDecode, RenderJob, SourceRef};

/// Pixels of the source the denoised rectangle reaches past what the window reads, for the window render's own
/// neighbourhoods (sharpening, noise reduction) at its edges.
const MARGIN: f64 = 24.0;

/// What the interface asks for: the window of photo `photo`'s full-size output to show, and how to make it.
pub(crate) struct Request {
    pub serial: u64,
    pub photo: PhotoId,
    /// The photo's denoise job (model, file, key); its key says which photo content and model the preparation is for.
    pub spec: JobSpec,
    pub dcp: Option<Arc<DcpProfile>>,
    pub outliers: bool,
    /// The window render of the photo with its settings (its source is replaced here).
    pub job: RenderJob,
    /// Where the window reads the source, as points on the upright source normalized to 0..1.
    pub reads: Vec<(f64, f64)>,
    /// The Amount, shaped as a render mixes it (0..1 of the denoised picture).
    pub mix: f32,
}

/// The preview of the latest request.
#[derive(Clone)]
pub struct PreviewImage {
    pub serial: u64,
    pub photo: PhotoId,
    /// The window with its edits and without AI Denoise, and the same with it.
    pub before: Arc<Rgba8>,
    pub after: Arc<Rgba8>,
    pub seconds: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Phase {
    Idle,
    /// Decoding the photo and making the model's input (once per photo).
    Preparing,
    /// Denoising and developing the rectangle.
    Running,
    Ready,
    /// Could not be made: why (shown to the user).
    Failed(String),
}

impl Phase {
    fn json(&self) -> Value {
        match self {
            Phase::Idle => json!({"state": "idle"}),
            Phase::Preparing => json!({"state": "preparing"}),
            Phase::Running => json!({"state": "running"}),
            Phase::Ready => json!({"state": "ready"}),
            Phase::Failed(why) => json!({"state": "failed", "reason": why}),
        }
    }
}

#[derive(Default)]
struct Shared {
    phase: Option<(u64, Phase)>,
    image: Option<PreviewImage>,
    /// The newest request's serial: work for an older one stops.
    latest: u64,
}

/// The session's side of the hover preview.
pub(crate) struct Preview {
    shared: Arc<Mutex<Shared>>,
    tx: Option<Sender<Request>>,
    cancel: Arc<AtomicBool>,
    pub(crate) serial: u64,
    /// What the newest request was for (photo, window, settings, amount): the same again is not asked twice.
    pub(crate) last_key: Option<u64>,
}

impl Default for Preview {
    fn default() -> Self {
        Preview { shared: Arc::new(Mutex::new(Shared::default())), tx: None, cancel: Arc::new(AtomicBool::new(false)), serial: 0, last_key: None }
    }
}

impl Preview {
    /// Hand `r` to the preview thread (started the first time), stopping the request before it.
    pub(crate) fn submit(&mut self, r: Request) -> Result<(), String> {
        {
            let mut s = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            s.latest = r.serial;
            s.phase = Some((r.serial, Phase::Running));
        }
        self.cancel.store(true, Ordering::Relaxed);
        if self.tx.is_none() {
            let (tx, rx) = channel::<Request>();
            let (shared, cancel) = (self.shared.clone(), self.cancel.clone());
            std::thread::Builder::new()
                .name("denoise-preview".into())
                .stack_size(STACK)
                .spawn(move || worker(&rx, &shared, &cancel))
                .map_err(|e| format!("the preview could not start: {e}"))?;
            self.tx = Some(tx);
        }
        match &self.tx {
            Some(tx) => tx.send(r).map_err(|_| {
                self.tx = None;
                "the preview stopped; try again".to_string()
            }),
            None => Err("the preview could not start".into()),
        }
    }

    /// Stop any work and forget the shown preview (the pointer left the photo).
    pub(crate) fn clear(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.serial += 1;
        self.last_key = None;
        let mut s = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        s.latest = self.serial;
        s.phase = None;
        s.image = None;
    }

    /// The newest preview made, and the phase of the newest request.
    pub(crate) fn state(&self) -> (Option<PreviewImage>, Phase) {
        let s = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let phase = match &s.phase {
            Some((serial, p)) if *serial == s.latest => p.clone(),
            _ => Phase::Idle,
        };
        (s.image.clone(), phase)
    }

    pub(crate) fn status_json(&self) -> Value {
        let (image, phase) = self.state();
        let mut v = phase.json();
        if let (Some(o), Some(i)) = (v.as_object_mut(), image) {
            o.insert("photo".into(), json!(i.photo.0));
            o.insert("serial".into(), json!(i.serial));
            o.insert("seconds".into(), json!((i.seconds * 100.0).round() / 100.0));
            o.insert("size".into(), json!([i.after.width, i.after.height]));
        }
        v
    }
}

/// What is kept of the photo being previewed.
struct Prepared {
    /// [`JobSpec::key`] plus the decode's own choices: another key prepares again.
    key: String,
    plain: Arc<Rgb32f>,
    info: lightcraft_pipeline::SourceInfo,
    finisher: crate::files::Finisher,
    input: LinearInput,
    /// The plain picture with the last rectangle patched in, and that rectangle.
    patched: Option<(Arc<Rgb32f>, Rect)>,
}

fn worker(rx: &Receiver<Request>, shared: &Arc<Mutex<Shared>>, cancel: &Arc<AtomicBool>) {
    let mut prepared: Option<Prepared> = None;
    while let Ok(mut r) = rx.recv() {
        // only the newest of the requests waiting counts
        while let Ok(newer) = rx.try_recv() {
            r = newer;
        }
        cancel.store(false, Ordering::Relaxed);
        let serial = r.serial;
        let set = |p: Phase| {
            let mut s = shared.lock().unwrap_or_else(PoisonError::into_inner);
            if s.latest == serial {
                s.phase = Some((serial, p));
            }
        };
        let began = web_time::Instant::now();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(&r, &mut prepared, cancel, &set)))
            .unwrap_or_else(|_| Err(MakeError::Failed("the preview stopped on an internal error".into())));
        match outcome {
            Ok((before, after)) => {
                let mut s = shared.lock().unwrap_or_else(PoisonError::into_inner);
                if s.latest == serial {
                    s.image = Some(PreviewImage {
                        serial,
                        photo: r.photo,
                        before: Arc::new(before),
                        after: Arc::new(after),
                        seconds: began.elapsed().as_secs_f64(),
                    });
                    s.phase = Some((serial, Phase::Ready));
                }
            }
            Err(MakeError::Cancelled) => {}
            Err(MakeError::Unsupported(why) | MakeError::Failed(why)) => set(Phase::Failed(why)),
        }
    }
}

type Made = Result<(Rgba8, Rgba8), MakeError>;

fn make(r: &Request, prepared: &mut Option<Prepared>, cancel: &AtomicBool, set: &dyn Fn(Phase)) -> Made {
    let stopped = || cancel.load(Ordering::Relaxed);
    if r.spec.manifest.domain != Domain::LinearRgb {
        return Err(MakeError::Unsupported("the hover preview needs a linear-RGB denoise model (the one used for Fujifilm X-Trans raws)".into()));
    }
    let key = format!("{}|{}|{}", r.spec.key, r.dcp.as_ref().map_or(0, |p| Arc::as_ptr(p) as usize), r.outliers);
    if prepared.as_ref().is_none_or(|p| p.key != key) {
        // the previous photo's pictures go before this one's are made
        *prepared = None;
        set(Phase::Preparing);
        *prepared = Some(prepare(r, key)?);
    }
    let Some(p) = prepared.as_mut() else { return Err(MakeError::Failed("the photo could not be prepared".into())) };
    if stopped() {
        return Err(MakeError::Cancelled);
    }
    set(Phase::Running);
    let (sw, sh) = (p.plain.width, p.plain.height);
    // the window's reads, on the upright source, then on the sensor before it was turned upright and in the active area
    let crop = p.finisher.crop;
    let (cw, ch) = (crop.width, crop.height);
    let back = p.finisher.orientation.inverse();
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for &(nx, ny) in &r.reads {
        let (x, y) = orient_point(back, sw as f64, sh as f64, (nx * sw as f64, ny * sh as f64));
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    if !(x0.is_finite() && y0.is_finite() && x1 > x0 && y1 > y0) {
        return Err(MakeError::Failed("the pointer is not over the photo".into()));
    }
    let clamp = |v: f64, hi: usize| v.clamp(0.0, hi as f64) as usize;
    let (rx0, ry0) = (clamp((x0 - MARGIN).floor(), cw), clamp((y0 - MARGIN).floor(), ch));
    let (rx1, ry1) = (clamp((x1 + MARGIN).ceil(), cw), clamp((y1 + MARGIN).ceil(), ch));
    if rx1 <= rx0 || ry1 <= ry0 {
        return Err(MakeError::Failed("the pointer is not over the photo".into()));
    }
    // (camera RGB of the active area at (x, y) is the plain development's (x - crop.x, y - crop.y))
    let rect = (rx0 + crop.x, ry0 + crop.y, rx1 - rx0, ry1 - ry0);
    let model = loaded(&r.spec)?;
    let (runner, parallel) = model.runner(r.spec.run_on, r.spec.parallel.max(1));
    let params = Params {
        tile: r.spec.manifest.tile as usize,
        overlap: r.spec.manifest.overlap as usize,
        gain: r.spec.manifest.gain,
        clip: Some(super::products::CLIP),
        parallel: parallel.max(1),
    };
    let ctl = Control { cancel: Some(cancel), progress: None };
    let (mut piece, at) = denoise_linear_rgb_region(&p.input.camera_rgb, p.input.clip_from.as_deref(), runner, &params, &ctl, rect)?;
    if let Some(t) = &p.input.color_transform {
        t.to_camera(&mut piece);
    }
    if stopped() {
        return Err(MakeError::Cancelled);
    }
    // into the source picture's terms, then turned upright like it
    p.finisher.develop(&mut piece);
    let piece = piece.into_oriented(p.finisher.orientation);
    let (dx, dy) = (at.0 - crop.x, at.1 - crop.y);
    let a = orient_point(p.finisher.orientation, cw as f64, ch as f64, (dx as f64, dy as f64));
    let b = orient_point(p.finisher.orientation, cw as f64, ch as f64, ((dx + at.2) as f64, (dy + at.3) as f64));
    let upright: Rect = (a.0.min(b.0).round() as usize, a.1.min(b.1).round() as usize, piece.width, piece.height);
    if upright.0 + upright.2 > sw || upright.1 + upright.3 > sh {
        return Err(MakeError::Failed("the denoised piece does not fit the photo".into()));
    }
    // patch the reused copy: the last rectangle back to plain, this one mixed by the Amount
    let (mut buffer, last) = match p.patched.take() {
        Some(x) => x,
        None => (Arc::new((*p.plain).clone()), (0, 0, 0, 0)),
    };
    let Some(img) = Arc::get_mut(&mut buffer) else { return Err(MakeError::Failed("the preview picture is still in use".into())) };
    copy_rect(&p.plain, img, last);
    let mix = r.mix.clamp(0.0, 1.0);
    for y in 0..upright.3 {
        for x in 0..upright.2 {
            let k = (upright.1 + y) * sw + upright.0 + x;
            if let (Some(dst), Some(src), Some(d)) = (img.data.get_mut(k), p.plain.data.get(k), piece.data.get(y * piece.width + x)) {
                *dst = std::array::from_fn(|c| src[c] + (d[c] - src[c]) * mix);
            }
        }
    }
    let render = |image: Arc<Rgb32f>| -> Result<Rgba8, MakeError> {
        let source = DecodedSource::new(image, Some(p.info.clone()));
        let mut job = r.job.clone();
        job.source = SourceRef::Loaded(Box::new(source));
        job.run().rendered.map(|x| x.image).map_err(|e| MakeError::Failed(format!("the preview could not be developed: {e}")))
    };
    let after = render(buffer.clone());
    let before = render(p.plain.clone());
    p.patched = Some((buffer, upright));
    Ok((before?, after?))
}

/// Decode the photo for the preview: its plain picture at full size, how it was made, and the model's input.
fn prepare(r: &Request, key: String) -> Result<Prepared, MakeError> {
    let bytes = match &r.spec.read {
        Some(read) => read(&r.spec.path).map_err(MakeError::Failed)?,
        None => std::fs::read(&r.spec.path).map_err(|e| MakeError::Failed(format!("{}: {e}", r.spec.path)))?,
    };
    if lightcraft_raw::probe(&bytes).is_none() {
        return Err(MakeError::Unsupported("not a raw file".into()));
    }
    let info = lightcraft_raw::probe_info(&bytes).map_err(|e| MakeError::Failed(e.to_string()))?;
    // the plain picture, its copy to patch, the model's input and its clip map: about 40 B a pixel
    // (counted while it is made, as interactive work: background work waits for it, it waits for nothing)
    let need = info.active_area.width.saturating_mul(info.active_area.height).saturating_mul(40);
    let _held = crate::memory::work_gate().acquire_urgent(need);
    let with = RawDecode { dcp: r.dcp.as_deref(), outliers: r.outliers };
    let (plain, source_info, finisher) = crate::files::load_full_keeping(&bytes, with).map_err(MakeError::Failed)?;
    let Some(finisher) = finisher.filter(|f| f.local) else {
        return Err(MakeError::Unsupported("this raw file is developed in a way the preview cannot do in pieces".into()));
    };
    let raw = lightcraft_raw::decode(&bytes).map_err(|e| MakeError::Failed(e.to_string()))?;
    drop(bytes);
    let input = linear_input(raw, r.spec.manifest.space)?;
    Ok(Prepared { key, plain: Arc::new(plain), info: source_info, finisher, input, patched: None })
}

/// Copy rectangle `r` of `from` into `to` (same size pictures).
fn copy_rect(from: &Rgb32f, to: &mut Rgb32f, r: Rect) {
    if from.width != to.width || from.height != to.height {
        return;
    }
    for y in r.1..(r.1 + r.3).min(from.height) {
        let (a, b) = (y * from.width + r.0.min(from.width), y * from.width + (r.0 + r.2).min(from.width));
        if let (Some(src), Some(dst)) = (from.data.get(a..b), to.data.get_mut(a..b)) {
            dst.copy_from_slice(src);
        }
    }
}

/// Where point `p` of a `w × h` picture lands when the picture is turned by `o` (as [`Rgb32f::oriented`] turns it:
/// mirrored first, then turned clockwise), in continuous pixel coordinates.
pub(crate) fn orient_point(o: Orientation, w: f64, h: f64, p: (f64, f64)) -> (f64, f64) {
    let (flip, turns) = o.to_parts();
    let (mut x, mut y, mut w, mut h) = (p.0, p.1, w, h);
    if flip {
        x = w - x;
    }
    for _ in 0..turns % 4 {
        (x, y, w, h) = (h - y, x, h, w);
    }
    let _ = w;
    (x, y)
}

impl crate::Session {
    /// Fork: show the AI-denoised rectangle under the pointer. `(cx, cy)` is the pointer on the photo as drawn (0..1 of
    /// the cropped output), `side` the preview's side in pixels of the full-size output. Starts the work in the
    /// background (`denoise.previewStatus` and [`Self::denoise_preview_image`] tell how it went) and answers at once.
    pub fn denoise_preview_request(
        &mut self,
        id: PhotoId,
        cx: f64,
        cy: f64,
        side: usize,
        display: Option<std::sync::Arc<crate::display::Display>>,
    ) -> Result<Value, String> {
        let p = self.catalog.photo(id).cloned().ok_or("no such photo")?;
        if !super::eligible(&p) {
            return Err("AI Denoise applies to raw photos developed from their sensor data".into());
        }
        let d = self.develop_of(id).ok_or("no such photo")?;
        if d.denoise_amount() <= 0.0 {
            return Err("AI Denoise is off for this photo".into());
        }
        self.denoise_refresh_active(false);
        let parallel = super::Pace::Full.parallel(std::thread::available_parallelism().map_or(1, |n| n.get()), None);
        let spec = self.denoise_job_spec(&p, parallel).ok_or("AI Denoise needs a model and a library on disk")?;
        let frame =
            lightcraft_pipeline::geometry::Frame::with_lens(p.width.max(1) as usize, p.height.max(1) as usize, &d, true, p.embedded_lens.as_deref());
        let (nw, nh) = frame.native_size();
        let (fw, fh) = ((nw.round() as usize).max(1), (nh.round() as usize).max(1));
        let side = side.clamp(32, 1024);
        let (w, h) = (side.min(fw), side.min(fh));
        let at = |c: f64, full: usize, len: usize| ((c.clamp(0.0, 1.0) * full as f64 - len as f64 / 2.0).round().max(0.0) as usize).min(full - len);
        let window = lightcraft_pipeline::PixelWindow { x: at(cx, fw, w), y: at(cy, fh, h), w, h };
        let mix = crate::media::denoise_mix(d.denoise_amount());
        let key = lightcraft_preview::Hasher128::new()
            .u64(id.0)
            .u64(window.x as u64)
            .u64(window.y as u64)
            .u64(side as u64)
            .u64(d.hash64())
            .u64(u64::from(mix.to_bits()))
            .str(&spec.key)
            .u64(display.as_ref().map_or(0, |d| d.id()))
            .finish()
            .0 as u64;
        if self.denoise.preview.last_key == Some(key) && !matches!(self.denoise.preview.state().1, Phase::Failed(_)) {
            return Ok(self.denoise.preview.status_json());
        }
        let mut job = self.region_job(id, fw, fh, window, true).ok_or("this photo's retouching reaches too far for a preview")?;
        job.cache = None;
        job.view_cache = None;
        job.stages = None;
        job.on_screen = false;
        job.display_fit = None;
        let job = job.with_display(display);
        // where the window reads the upright source: its edge (every few pixels) through crop, rotation, flips and
        // lens corrections back to the source
        let to_oriented = frame.out_to_oriented(fw, fh);
        let back = frame.orient.inverse();
        let (src_w, src_h) = (frame.src_w.max(1) as f64, frame.src_h.max(1) as f64);
        let mut reads = Vec::new();
        let step = 8usize;
        let mut edge = |x: f64, y: f64| {
            let mut q = to_oriented.apply(lightcraft_geom::Point::new(x, y));
            if let Some(warp) = &frame.warp {
                q = warp.to_source(q, 1);
            }
            let s = orient_point(back, frame.ow, frame.oh, (q.x, q.y));
            reads.push((s.0 / src_w, s.1 / src_h));
        };
        let (x0, y0, x1, y1) = (window.x as f64, window.y as f64, (window.x + w) as f64, (window.y + h) as f64);
        for i in 0..=w.div_ceil(step) {
            let x = (x0 + (i * step) as f64).min(x1);
            edge(x, y0);
            edge(x, y1);
        }
        for j in 0..=h.div_ceil(step) {
            let y = (y0 + (j * step) as f64).min(y1);
            edge(x0, y);
            edge(x1, y);
        }
        let dcp = self.media.camera_profile_of(&p).map(|(_, profile)| profile);
        self.denoise.preview.serial += 1;
        let serial = self.denoise.preview.serial;
        self.denoise.preview.last_key = Some(key);
        self.denoise.preview.submit(Request { serial, photo: id, spec, dcp, outliers: d.removes_hot_pixels(), job, reads, mix })?;
        Ok(json!({"state": "running", "serial": serial, "window": [window.x, window.y, window.w, window.h], "full": [fw, fh]}))
    }

    /// Fork: whether the hover preview can show photo `id`: a raw whose AI Denoise runs a linear-RGB model (the one
    /// Fujifilm X-Trans raws use). Photos denoised from their Bayer mosaic show it once the whole photo is made.
    pub fn denoise_preview_supported(&mut self, id: PhotoId) -> bool {
        self.denoise_refresh_active(false);
        self.catalog
            .photo(id)
            .filter(|p| super::eligible(p))
            .and_then(|p| self.denoise_active_for(p))
            .is_some_and(|a| a.manifest.domain == Domain::LinearRgb)
    }

    /// Fork: the newest hover preview made (for the interface to draw), whichever request it was for.
    pub fn denoise_preview_image(&self) -> Option<PreviewImage> {
        self.denoise.preview.state().0
    }

    /// Fork: how the newest hover preview request is doing.
    pub fn denoise_preview_phase(&self) -> Phase {
        self.denoise.preview.state().1
    }

    /// Fork: the pointer left the photo: stop the preview's work and forget what it showed.
    pub fn denoise_preview_clear(&mut self) {
        self.denoise.preview.clear();
    }

    /// Fork: the status of the hover preview, as `denoise.previewStatus` answers.
    pub(crate) fn denoise_preview_status(&self) -> Value {
        self.denoise.preview.status_json()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A point follows its pixel through every orientation, and the inverse brings it back.
    #[test]
    fn points_turn_with_their_pixels() {
        let (w, h) = (7usize, 4usize);
        let mut img = Rgb32f::new(w, h);
        let (px, py) = (5usize, 1usize);
        img.data[py * w + px] = [1.0, 1.0, 1.0];
        for v in 1..=8u16 {
            let o = Orientation::from_exif(v);
            let turned = img.oriented(o);
            let k = turned.data.iter().position(|p| p[0] == 1.0).unwrap();
            let (tx, ty) = (k % turned.width, k / turned.width);
            let (x, y) = orient_point(o, w as f64, h as f64, (px as f64 + 0.5, py as f64 + 0.5));
            assert_eq!((x.floor() as usize, y.floor() as usize), (tx, ty), "orientation {v}");
            let back = orient_point(o.inverse(), turned.width as f64, turned.height as f64, (x, y));
            assert!((back.0 - (px as f64 + 0.5)).abs() < 1e-9 && (back.1 - (py as f64 + 0.5)).abs() < 1e-9, "orientation {v} back");
        }
    }

    #[test]
    fn a_rectangle_is_put_back() {
        let plain = Rgb32f { width: 4, height: 3, data: (0..12).map(|i| [i as f32; 3]).collect() };
        let mut patched = Rgb32f { width: 4, height: 3, data: vec![[-1.0; 3]; 12] };
        copy_rect(&plain, &mut patched, (1, 1, 2, 5));
        assert_eq!(patched.data[5], [5.0; 3]);
        assert_eq!(patched.data[10], [10.0; 3]);
        assert_eq!(patched.data[0], [-1.0; 3]);
        assert_eq!(patched.data[7], [-1.0; 3]);
    }
}
