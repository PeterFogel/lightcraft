//! Fork: the top bar's Delete Rejected button, beside the filter icon. It counts the rejected
//! photos where the grid looks (whatever the filter bar hides) and opens a dialog that shows them
//! before they move to Recently Deleted (`library.deleteRejected`); nothing moves without its
//! Delete. Hidden while there is nothing to delete.

use egui::{Color32, Rect, Sense, pos2, vec2};
use lightcraft_catalog::PhotoId;

use crate::LightcraftApp;
use crate::icons::{Icon, paint};
use crate::state::Dialog;
use crate::theme::Tokens;
use crate::widgets::register;

/// Edge of one photo in the dialog's preview.
const CELL: f32 = 92.0;

/// The rejected photos where the grid looks, worked out again only when the library or the view changed.
fn rejected(app: &mut LightcraftApp) -> Vec<u64> {
    let s = &app.session;
    let key = format!("{}|{:?}|{:?}|{:?}|{:?}", s.catalog.revision, s.source, s.browse, s.library_folder, s.sort);
    if let Some((k, ids)) = &app.ui.rejected_cache
        && *k == key
    {
        return ids.clone();
    }
    let ids: Vec<u64> = s.rejected_in_view().into_iter().map(|id| id.0).collect();
    app.ui.rejected_cache = Some((key, ids.clone()));
    ids
}

/// Open the dialog with the rejected photos where the grid looks (a dialog saying there are none
/// when there are none).
pub fn open(app: &mut LightcraftApp) {
    let ids = rejected(app);
    app.ui.dialog = Some(Dialog::DeleteRejected { ids, open: None });
}

/// The trash icon with the number of rejected photos, at `r`; nothing when there are none.
pub fn button(app: &mut LightcraftApp, ui: &mut egui::Ui, t: &Tokens, r: Rect) {
    let n = rejected(app).len();
    if n == 0 {
        return;
    }
    let resp = ui.interact(r, egui::Id::unique("delete-rejected-btn"), Sense::click());
    let tip = crate::i18n::tr_format!("Delete Rejected Photos… — {n} rejected photo{} here", if n == 1 { "" } else { "s" }, n = n);
    crate::widgets::announce(&resp, tip.clone());
    register(ui, "icon:deleteRejected", r);
    if resp.has_focus() {
        ui.painter().rect_stroke(r, 4.0, egui::Stroke::new(1.5, t.accent), egui::StrokeKind::Inside);
    }
    paint(ui.painter(), r.shrink(6.0), Icon::Trash, if resp.hovered() { t.text } else { t.icon });
    // the count, in the reject colour, so it reads as "this many to throw away"
    let c = r.right_top() + vec2(-3.0, 8.0);
    let label = if n > 99 { "99+".to_string() } else { n.to_string() };
    let g = ui.painter().layout_no_wrap(label, t.semibold(9.5), Color32::WHITE);
    let w = (g.size().x + 6.0).max(14.0);
    ui.painter().rect_filled(Rect::from_center_size(c, vec2(w, 14.0)), 7.0, t.reject);
    ui.painter().galley(c - g.size() / 2.0, g, Color32::WHITE);
    let resp = resp.on_hover_text(tip);
    if resp.clicked() {
        open(app);
    }
}

/// The dialog's body: how many, where they go, and the photos themselves: a scrolling grid, or one
/// of them large (a click on it). Either can take a photo's reject flag off, which takes it out of the list.
pub fn body(app: &mut LightcraftApp, ui: &mut egui::Ui, t: &Tokens, body_max: f32, ids: &mut Vec<u64>, open: &mut Option<u64>) {
    if ids.is_empty() {
        ui.label(crate::i18n::tr("There are no rejected photos here."));
        return;
    }
    let n = ids.len();
    ui.label(egui::RichText::new(crate::i18n::tr_format!("Move {n} rejected photo{} to Recently Deleted?", if n == 1 { "" } else { "s" }, n = n)));
    ui.label(egui::RichText::new(crate::i18n::tr("The files on disk stay; Recently Deleted can restore them.")).color(t.text_dim));
    ui.add_space(4.0);
    // the room the dialog has for the photos: its body, less the lines above and the buttons
    let room = (body_max - 150.0).max(2.0 * (CELL + GAP));
    match open.and_then(|o| ids.iter().position(|id| *id == o)) {
        Some(at) => large(app, ui, t, room, ids, open, at),
        None => {
            *open = None;
            grid(app, ui, t, room, ids, open);
        }
    }
}

/// Gap between two photos of the grid.
const GAP: f32 = 8.0;

/// Take the reject flag off one photo: it leaves the list (and stays in the library).
fn keep(app: &mut LightcraftApp, ids: &mut Vec<u64>, id: u64) {
    if app.run("photo.unflag", serde_json::json!({"ids": [id]})).is_ok() {
        ids.retain(|i| *i != id);
    }
}

/// Every photo, in rows that scroll.
fn grid(app: &mut LightcraftApp, ui: &mut egui::Ui, t: &Tokens, room: f32, ids: &mut Vec<u64>, open: &mut Option<u64>) {
    ui.label(egui::RichText::new(crate::i18n::tr("Click a photo to see it large.")).color(t.text_dim));
    let ppp = ui.ctx().pixels_per_point();
    let width = ui.available_width();
    let cols = ((width + GAP) / (CELL + GAP)).floor().max(1.0) as usize;
    let rows = ids.len().div_ceil(cols);
    let mut kept = None;
    egui::ScrollArea::vertical().id_salt("delete-rejected-grid").max_height(room).auto_shrink([false, true]).show(ui, |ui| {
        let (area, _) = ui.allocate_exact_size(vec2(cols as f32 * (CELL + GAP) - GAP, rows as f32 * (CELL + GAP) - GAP), Sense::hover());
        for (i, id) in ids.iter().enumerate() {
            let r = Rect::from_min_size(area.min + vec2((i % cols) as f32 * (CELL + GAP), (i / cols) as f32 * (CELL + GAP)), vec2(CELL, CELL));
            if !ui.is_rect_visible(r) {
                continue;
            }
            match cell(app, ui, t, PhotoId(*id), r, ppp) {
                Some(Hit::Open) => *open = Some(*id),
                Some(Hit::Keep) => kept = Some(*id),
                None => {}
            }
        }
    });
    if let Some(id) = kept {
        keep(app, ids, id);
    }
}

/// What a click on a photo of the grid asked for.
enum Hit {
    Open,
    Keep,
}

/// One photo of the grid: its thumbnail, and the reject flag in its corner, which a click takes off.
fn cell(app: &mut LightcraftApp, ui: &mut egui::Ui, t: &Tokens, id: PhotoId, r: Rect, ppp: f32) -> Option<Hit> {
    let photo = app.session.catalog.photo(id).cloned()?;
    crate::panels::grid::request_thumb(app, id, (CELL * ppp).ceil() as usize, 12);
    let shown = picture(app, ui, id, r);
    let flag = Rect::from_min_size(pos2(shown.right() - 26.0, shown.bottom() - 26.0), vec2(22.0, 22.0));
    let fresp = ui.interact(flag, egui::Id::unique(("delete-rejected-keep", id.0)), Sense::click());
    let resp = ui.interact(r, egui::Id::unique(("delete-rejected-cell", id.0)), Sense::click());
    crate::widgets::announce(&resp, photo.file_name.clone());
    crate::widgets::announce(&fresp, crate::i18n::tr_format!("Not Rejected: {name}", name = photo.file_name.clone()));
    register(ui, format!("rejected:{}", id.0), r);
    let p = ui.painter();
    if resp.hovered() || resp.has_focus() {
        p.rect_stroke(shown, 0.0, egui::Stroke::new(2.0, t.text), egui::StrokeKind::Outside);
    }
    p.rect_filled(flag, 4.0, if fresp.hovered() { t.field } else { Color32::from_black_alpha(140) });
    paint(p, flag.shrink(4.0), Icon::FlagReject, t.reject);
    let fresp = fresp.on_hover_text(crate::i18n::tr("Not Rejected: keep this photo"));
    let resp = resp.on_hover_text(&photo.file_name);
    if fresp.clicked() {
        Some(Hit::Keep)
    } else if resp.clicked() {
        Some(Hit::Open)
    } else {
        None
    }
}

/// The photo's best texture fitted into `r` (a grey box until there is one); the rect it fills.
fn picture(app: &mut LightcraftApp, ui: &mut egui::Ui, id: PhotoId, r: Rect) -> Rect {
    let p = ui.painter();
    p.rect_filled(r, 3.0, Color32::from_gray(30));
    match app.renderer.thumb(id) {
        Some(tex) => {
            let fit = crate::panels::detail::fit_texture_rect(r, tex.size);
            p.image(tex.tex.id(), fit, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
            fit
        }
        None => {
            ui.ctx().request_repaint();
            r
        }
    }
}

/// One photo large, with the way back to all of them, the ones before and after (also ← →), and
/// Not Rejected.
fn large(app: &mut LightcraftApp, ui: &mut egui::Ui, t: &Tokens, room: f32, ids: &mut Vec<u64>, open: &mut Option<u64>, at: usize) {
    let id = ids[at];
    let name = app.session.catalog.photo(PhotoId(id)).map(|p| p.file_name.clone()).unwrap_or_default();
    let mut step: i32 = 0;
    let mut kept = false;
    ui.horizontal(|ui| {
        if ui.button(crate::i18n::tr("← All Rejected Photos")).clicked() {
            *open = None;
        }
        ui.label(egui::RichText::new(format!("{name} · {} / {}", at + 1, ids.len())).color(t.text_dim));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button(crate::i18n::tr("Not Rejected")).on_hover_text(crate::i18n::tr("Keep this photo: it leaves the list")).clicked() {
                kept = true;
            }
            if ui.add_enabled(at + 1 < ids.len(), egui::Button::new("→")).on_hover_text(crate::i18n::tr("Next (→)")).clicked() {
                step = 1;
            }
            if ui.add_enabled(at > 0, egui::Button::new("←")).on_hover_text(crate::i18n::tr("Previous (←)")).clicked() {
                step = -1;
            }
        });
    });
    if open.is_none() {
        return;
    }
    let ppp = ui.ctx().pixels_per_point();
    let (area, resp) = ui.allocate_exact_size(vec2(ui.available_width(), room - 36.0), Sense::click());
    crate::widgets::announce(&resp, name.clone());
    register(ui, "rejected:large", area);
    crate::panels::grid::request_thumb(app, PhotoId(id), (area.width().max(area.height()) * ppp).ceil() as usize, 20);
    picture(app, ui, PhotoId(id), area);
    // a click on the photo goes back to all of them
    if resp.clicked() {
        *open = None;
    }
    ui.input(|i| {
        if i.key_pressed(egui::Key::ArrowRight) && at + 1 < ids.len() {
            step = 1;
        }
        if i.key_pressed(egui::Key::ArrowLeft) && at > 0 {
            step = -1;
        }
    });
    if kept {
        keep(app, ids, id);
        // the next one, else the one before, else back to the (empty) list
        *open = ids.get(at).or_else(|| at.checked_sub(1).and_then(|b| ids.get(b))).copied();
    } else if step != 0 {
        *open = ids.get((at as i32 + step) as usize).copied();
    }
}
