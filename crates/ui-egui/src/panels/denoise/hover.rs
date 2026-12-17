//! Fork: the AI Denoise preview beside the pointer. Nothing is denoised while photos are looked at or edited: when the
//! pointer rests on a photo whose AI Denoise is on, the engine denoises the small square under it the way the export
//! will (`denoise.preview`) and a window beside the pointer shows that square at 100 %, without AI Denoise on the left
//! and with it on the right. Moving on asks for the next square; the window keeps the last one until it is replaced,
//! so it is never empty once something was shown.

use egui::{Align2, Color32, Pos2, Rect, Stroke, TextureHandle, pos2, vec2};
use lightcraft_catalog::PhotoId;
use lightcraft_engine::denoise::{PhotoState, PreviewPhase};

use crate::LightcraftApp;
use crate::i18n::{tr, tr_format};
use crate::theme::Tokens;
use crate::widgets::register;

/// How long the pointer rests before a square is asked for (s).
const DWELL: f64 = 0.3;
/// How far the pointer may drift and still be resting (points).
const STILL: f32 = 3.0;
/// Each half of the window, in points; the square is this many screen pixels of the photo, so it shows at 100 %.
const HALF: f32 = 220.0;
/// Space between the pointer and the window (points).
const OFFSET: f32 = 28.0;

/// What the preview keeps between frames.
#[derive(Default)]
pub struct Hover {
    /// Where the pointer came to rest on the photo, since when, and whether a square was asked for there.
    rest: Option<(Pos2, f64, bool)>,
    /// The square last asked for.
    asked: Option<Asked>,
    /// The last preview made, as textures.
    shown: Option<Shown>,
    /// Why the last request was refused.
    refused: Option<String>,
    /// The window is up: the pointer rested on the photo since it came onto it.
    open: bool,
}

struct Asked {
    photo: PhotoId,
    /// The square in the photo's full-size output (x, y, w, h), and that output's size.
    window: [f64; 4],
    full: [f64; 2],
}

struct Shown {
    serial: u64,
    photo: PhotoId,
    before: TextureHandle,
    after: TextureHandle,
    size: [usize; 2],
}

impl Hover {
    fn close(&mut self) {
        *self = Hover { shown: self.shown.take(), ..Hover::default() };
    }
}

/// Whether the loupe offers the preview for photo `id` now: AI Denoise is on, its whole picture is not made yet (the
/// loupe then shows it already), and the model can preview a square.
fn offered(app: &mut LightcraftApp, id: PhotoId) -> bool {
    let on = app.session.catalog.photo(id).is_some_and(|p| p.develop.denoise_amount() > 0.0);
    on && !matches!(app.session.denoise_photo_state(id), PhotoState::Ready | PhotoState::NotApplicable) && app.session.denoise_preview_supported(id)
}

/// Run the preview for the loupe: `img` is where photo `id` is drawn, `visible` the part of the canvas it shows in,
/// `allowed` whether the view and the tool in use let it show (the Edit panel, no gesture).
pub fn show(app: &mut LightcraftApp, ui: &egui::Ui, resp: &egui::Response, id: PhotoId, img: Rect, visible: Rect, allowed: bool) {
    let area = img.intersect(visible);
    let pointer = resp.hover_pos().filter(|p| area.contains(*p));
    let pressed = ui.input(|i| i.pointer.any_down());
    let Some(pos) = pointer.filter(|_| allowed && !pressed && app.ui.denoise_hover && offered(app, id)) else {
        if app.caches.denoise.hover.open || app.caches.denoise.hover.asked.is_some() {
            app.session.denoise_preview_clear();
        }
        app.caches.denoise.hover.close();
        return;
    };
    let now = ui.input(|i| i.time);
    let h = &mut app.caches.denoise.hover;
    let (at, since, done) = match h.rest {
        Some((at, since, done)) if at.distance(pos) <= STILL => (at, since, done),
        _ => (pos, now, false),
    };
    h.rest = Some((at, since, done));
    if !done {
        if now - since < DWELL {
            ui.ctx().request_repaint_after(std::time::Duration::from_secs_f64(DWELL - (now - since) + 0.01));
        } else {
            ask(app, ui, id, img, pos);
        }
    }
    let h = &mut app.caches.denoise.hover;
    if !h.open {
        return;
    }
    take_image(app, ui.ctx(), id);
    let phase = app.session.denoise_preview_phase();
    if matches!(phase, PreviewPhase::Preparing | PreviewPhase::Running) {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
    }
    outline(app, ui, id, img, visible);
    paint(app, ui, id, pos, visible, &phase);
}

/// Ask the engine for the square under `pos`.
fn ask(app: &mut LightcraftApp, ui: &egui::Ui, id: PhotoId, img: Rect, pos: Pos2) {
    let ppp = ui.ctx().pixels_per_point();
    let (cx, cy) = (f64::from((pos.x - img.left()) / img.width()), f64::from((pos.y - img.top()) / img.height()));
    let side = (HALF * ppp).round() as usize;
    let display = app.renderer.display().cloned();
    let answer = app.session.denoise_preview_request(id, cx, cy, side, display);
    let h = &mut app.caches.denoise.hover;
    if let Some(rest) = h.rest.as_mut() {
        rest.2 = true;
    }
    h.open = true;
    match answer {
        Ok(v) => {
            h.refused = None;
            let num = |k: &str, i: usize| v[k][i].as_f64();
            if let (Some(x), Some(y), Some(w), Some(hh), Some(fw), Some(fh)) =
                (num("window", 0), num("window", 1), num("window", 2), num("window", 3), num("full", 0), num("full", 1))
            {
                h.asked = Some(Asked { photo: id, window: [x, y, w, hh], full: [fw, fh] });
            }
        }
        Err(e) => h.refused = Some(e),
    }
}

/// Turn a new preview of photo `id` into textures.
fn take_image(app: &mut LightcraftApp, ctx: &egui::Context, id: PhotoId) {
    let Some(img) = app.session.denoise_preview_image().filter(|i| i.photo == id) else { return };
    let h = &mut app.caches.denoise.hover;
    if h.shown.as_ref().is_some_and(|s| s.serial == img.serial && s.photo == id) {
        return;
    }
    let texture = |name: &str, px: &lightcraft_raster::Rgba8| {
        let color = egui::ColorImage::from_rgba_unmultiplied([px.width, px.height], &px.as_bytes());
        ctx.load_texture(name, color, egui::TextureOptions::NEAREST)
    };
    h.shown = Some(Shown {
        serial: img.serial,
        photo: id,
        before: texture("denoise-preview-before", &img.before),
        after: texture("denoise-preview-after", &img.after),
        size: [img.after.width, img.after.height],
    });
}

/// A thin frame on the photo around the square being shown.
fn outline(app: &LightcraftApp, ui: &egui::Ui, id: PhotoId, img: Rect, visible: Rect) {
    let Some(a) = app.caches.denoise.hover.asked.as_ref().filter(|a| a.photo == id && a.full[0] > 0.0 && a.full[1] > 0.0) else { return };
    let (sx, sy) = (img.width() / a.full[0] as f32, img.height() / a.full[1] as f32);
    let r = Rect::from_min_size(
        pos2(img.left() + a.window[0] as f32 * sx, img.top() + a.window[1] as f32 * sy),
        vec2(a.window[2] as f32 * sx, a.window[3] as f32 * sy),
    );
    if r.width() < 6.0 || r.height() < 6.0 {
        return;
    }
    let t = Tokens::get(ui.ctx());
    let p = ui.painter().with_clip_rect(visible);
    p.rect_stroke(r, 0.0, Stroke::new(2.0, Color32::from_black_alpha(140)), egui::StrokeKind::Outside);
    p.rect_stroke(r, 0.0, Stroke::new(1.0, t.text), egui::StrokeKind::Outside);
}

/// The window beside the pointer.
fn paint(app: &LightcraftApp, ui: &egui::Ui, id: PhotoId, pos: Pos2, visible: Rect, phase: &PreviewPhase) {
    let t = Tokens::get(ui.ctx());
    let ppp = ui.ctx().pixels_per_point();
    let h = &app.caches.denoise.hover;
    let shown = h.shown.as_ref().filter(|s| s.photo == id);
    let pad = 8.0;
    let head = 20.0;
    let foot = 20.0;
    let half = match shown {
        Some(s) => vec2(s.size[0] as f32 / ppp, s.size[1] as f32 / ppp),
        None => vec2(HALF, HALF * 0.5),
    };
    let size = vec2(pad * 2.0 + half.x * 2.0 + 2.0, pad + head + half.y + foot);
    // right of and below the pointer, flipped where the canvas ends
    let mut at = pos + vec2(OFFSET, OFFSET);
    if at.x + size.x > visible.right() {
        at.x = pos.x - OFFSET - size.x;
    }
    if at.y + size.y > visible.bottom() {
        at.y = pos.y - OFFSET - size.y;
    }
    at.x = at.x.clamp(visible.left(), (visible.right() - size.x).max(visible.left()));
    at.y = at.y.clamp(visible.top(), (visible.bottom() - size.y).max(visible.top()));
    let amount = app.session.catalog.photo(id).map_or(0.0, |p| p.develop.denoise_amount() * 100.0);
    let busy = matches!(phase, PreviewPhase::Preparing | PreviewPhase::Running);
    let status: Option<(String, Color32)> = match (phase, &h.refused) {
        (_, Some(why)) => Some((super::sentence(crate::i18n::tr(why)), t.caution)),
        (PreviewPhase::Failed(why), _) => Some((super::sentence(crate::i18n::tr(why)), t.caution)),
        (PreviewPhase::Preparing, _) => Some((tr("Preparing this photo… the first preview takes a few seconds").to_string(), t.text_dim)),
        (PreviewPhase::Running, _) => Some((tr("Denoising this spot…").to_string(), t.text_dim)),
        _ => None,
    };
    egui::Area::new(egui::Id::unique("denoise-hover-preview")).order(egui::Order::Tooltip).interactable(false).fixed_pos(at).show(ui.ctx(), |ui| {
        let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
        crate::widgets::announce_region(ui, egui::accesskit::Role::Group, tr("AI Denoise preview: before on the left, after on the right"));
        register(ui, "denoise:hoverPreview", rect);
        let p = ui.painter();
        p.rect_filled(rect.expand(1.0), 6.0, Color32::from_black_alpha(90));
        p.rect_filled(rect, 6.0, t.chrome);
        p.rect_stroke(rect, 6.0, Stroke::new(1.0, t.divider), egui::StrokeKind::Inside);
        let left = Rect::from_min_size(pos2(rect.left() + pad, rect.top() + head), half);
        let right = Rect::from_min_size(pos2(left.right() + 2.0, left.top()), half);
        let label_y = rect.top() + head / 2.0 + 1.0;
        p.text(pos2(left.left(), label_y), Align2::LEFT_CENTER, tr("Before"), t.font(11.5), t.text_label);
        p.text(pos2(right.left(), label_y), Align2::LEFT_CENTER, tr_format!("After · AI Denoise {}", amount.round()), t.font(11.5), t.text_label);
        p.text(pos2(right.right(), label_y), Align2::RIGHT_CENTER, tr("100 %"), t.font(11.0), t.text_dim);
        let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        match shown {
            Some(s) => {
                p.image(s.before.id(), left, uv, Color32::WHITE);
                p.image(s.after.id(), right, uv, Color32::WHITE);
            }
            None => {
                p.rect_filled(left, 0.0, t.canvas);
                p.rect_filled(right, 0.0, t.canvas);
            }
        }
        let foot_y = left.bottom() + foot / 2.0;
        let mut text_x = rect.left() + pad;
        if busy {
            let spin = Rect::from_center_size(pos2(text_x + 6.0, foot_y), vec2(12.0, 12.0));
            crate::progress::paint_spinner(p, spin, t.text_dim, ui.input(|i| i.time), crate::motion::reduced(ui.ctx()));
            text_x += 18.0;
        }
        let (text, color) = status.unwrap_or_else(|| (tr("Applied when you export").to_string(), t.text_dim));
        let galley = p.layout(text, t.font(11.0), color, rect.right() - pad - text_x);
        p.galley(pos2(text_x, foot_y - galley.size().y / 2.0), galley, color);
    });
}
