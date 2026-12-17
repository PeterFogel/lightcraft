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
    app.ui.dialog = Some(Dialog::DeleteRejected { ids });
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
    let g = ui.painter().layout_no_wrap(label, t.semibold(9.5), t.canvas);
    let w = (g.size().x + 6.0).max(14.0);
    ui.painter().rect_filled(Rect::from_center_size(c, vec2(w, 14.0)), 7.0, t.reject);
    ui.painter().galley(c - g.size() / 2.0, g, t.canvas);
    let resp = resp.on_hover_text(tip);
    if resp.clicked() {
        open(app);
    }
}

/// The dialog's body: how many, where they go, and the photos themselves.
pub fn body(app: &mut LightcraftApp, ui: &mut egui::Ui, t: &Tokens, ids: &[u64]) {
    if ids.is_empty() {
        ui.label(crate::i18n::tr("There are no rejected photos here."));
        return;
    }
    let n = ids.len();
    ui.label(egui::RichText::new(crate::i18n::tr_format!("Move {n} rejected photo{} to Recently Deleted?", if n == 1 { "" } else { "s" }, n = n)));
    ui.label(
        egui::RichText::new(crate::i18n::tr(
            "The files on disk stay. A RAW+JPEG pair goes as a whole. They can be restored from Recently Deleted until it is emptied.",
        ))
        .color(t.text_dim),
    );
    ui.add_space(8.0);
    let ppp = ui.ctx().pixels_per_point();
    let width = ui.available_width().clamp(3.0 * CELL, 6.0 * (CELL + 6.0));
    let cols = ((width + 6.0) / (CELL + 6.0)).floor().max(1.0) as usize;
    let rows = n.div_ceil(cols);
    egui::ScrollArea::vertical().max_height(3.2 * (CELL + 6.0)).auto_shrink([false, true]).show(ui, |ui| {
        let (area, _) = ui.allocate_exact_size(vec2(cols as f32 * (CELL + 6.0) - 6.0, rows as f32 * (CELL + 6.0) - 6.0), Sense::hover());
        for (i, id) in ids.iter().enumerate() {
            let (row, col) = (i / cols, i % cols);
            let r = Rect::from_min_size(area.min + vec2(col as f32 * (CELL + 6.0), row as f32 * (CELL + 6.0)), vec2(CELL, CELL));
            if !ui.is_rect_visible(r) {
                continue;
            }
            cell(app, ui, t, PhotoId(*id), r, ppp);
        }
    });
}

/// One photo of the preview: its thumbnail, dimmed as the grid dims a reject, with its name on hover.
fn cell(app: &mut LightcraftApp, ui: &mut egui::Ui, t: &Tokens, id: PhotoId, r: Rect, ppp: f32) {
    let Some(photo) = app.session.catalog.photo(id).cloned() else { return };
    if app.renderer.thumb(id).is_none() && !app.renderer.is_pending(crate::render::Slot::Thumb(id)) {
        crate::panels::grid::request_thumb(app, id, (CELL * ppp).ceil() as usize, 12);
        ui.ctx().request_repaint();
    }
    let p = ui.painter();
    p.rect_filled(r, 3.0, Color32::from_gray(30));
    let shown = match app.renderer.thumb(id) {
        Some(tex) => {
            let fit = crate::panels::detail::fit_texture_rect(r, tex.size);
            p.image(tex.tex.id(), fit, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
            fit
        }
        None => r,
    };
    paint(p, Rect::from_min_size(pos2(shown.right() - 17.0, shown.bottom() - 17.0), vec2(14.0, 14.0)), Icon::FlagReject, t.reject);
    let resp = ui.interact(r, egui::Id::unique(("delete-rejected-cell", id.0)), Sense::hover());
    crate::widgets::announce(&resp, photo.file_name.clone());
    resp.on_hover_text(&photo.file_name);
}
