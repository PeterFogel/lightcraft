//! Fork: the other file of a RAW+JPEG pair, one point away in the loupe.
//!
//! A raw imported with the JPEG the camera wrote next to it is stacked with it as one photo
//! (`stack.rawJpegPairs`, Settings ▸ Import). The loupe then tags the photo at its bottom left with
//! the other file's kind ("JPEG" on the raw, "RAW" when the JPEG is the main photo). While the
//! pointer rests on the tag (or it has the keyboard focus), the loupe shows that other file instead,
//! so the camera's JPEG and the raw compare in place; it is rendered ahead into the hover slot once
//! the photo is on screen, so the swap is immediate. It is rendered as sharp as the photo it
//! replaces: at the loupe's size, and zoomed in, with its own window render (`Slot::HoverRegion`).
//! The tag's chevron opens a menu: which of the two is the main photo (`stack.setTop`), and keeping
//! the JPEG as a photo of its own (`stack.ungroup`).

use egui::{Color32, Rect, Sense, pos2, vec2};
use lightcraft_catalog::PhotoId;
use serde_json::json;

use crate::LightcraftApp;
use crate::icons::{Icon, paint as paint_icon};
use crate::render::Slot;
use crate::theme::Tokens;
use crate::widgets::register;

/// Room between the tag and the photo's (visible) bottom-left corner.
const INSET: f32 = 12.0;
/// The tag's height, and the width of its chevron part.
const HEIGHT: f32 = 20.0;
const CHEVRON_W: f32 = 18.0;

/// The tag on a photo that is one half of a RAW+JPEG pair.
pub(super) struct CameraJpeg {
    /// The other file of the pair (shown while the tag is pointed at).
    pub other: PhotoId,
    /// The other file is the raw (the JPEG is the main photo).
    pub other_is_raw: bool,
    /// The part that shows the other file, and the chevron that opens the menu.
    pub rect: Rect,
    pub chevron: Rect,
    /// The pointer is on the tag, or it has the keyboard focus: show the other file.
    pub showing: bool,
    /// The chevron's menu is open.
    pub menu_open: bool,
}

impl CameraJpeg {
    fn label(&self) -> &'static str {
        if self.other_is_raw { "RAW" } else { "JPEG" }
    }

    /// The label over the photo while the other file is shown.
    pub fn shown_label(&self) -> &'static str {
        crate::i18n::tr(if self.other_is_raw { "RAW" } else { "Camera JPEG" })
    }
}

/// The other file of the RAW+JPEG pair `id` belongs to, and whether it is the raw.
pub(super) fn partner(app: &LightcraftApp, id: PhotoId) -> Option<(PhotoId, bool)> {
    let pair = app.session.catalog.raw_jpeg_pair_stack(id)?;
    if pair.raw == id { Some((pair.jpeg, false)) } else { Some((pair.raw, true)) }
}

/// The tag's place: the bottom-left corner of the part of the photo on screen.
fn tag_rects(ui: &egui::Ui, label: &str, [img_rect, canvas]: [Rect; 2]) -> (Rect, Rect) {
    let t = Tokens::get(ui.ctx());
    let g = ui.painter().layout_no_wrap(label.to_string(), t.semibold(11.0), Color32::WHITE);
    let over = img_rect.intersect(canvas);
    let over = if over.is_positive() { over } else { canvas };
    let main = Rect::from_min_size(pos2(over.left() + INSET, over.bottom() - INSET - HEIGHT), vec2(g.size().x + 16.0, HEIGHT));
    let chevron = Rect::from_min_size(main.right_top(), vec2(CHEVRON_W, HEIGHT));
    (main, chevron)
}

/// Lays out and senses the tag for the photo `id` (`None` when it has no partner file or the view
/// can't swap it: before/after, a tool, a preset being hovered), runs what its menu chose, and asks
/// for the other file's render (at the loupe's render size, with its display fit): ahead at a low priority once the photo is settled (`prefetch`), at
/// once while it is shown.
pub(super) fn sense(
    app: &mut LightcraftApp,
    ui: &mut egui::Ui,
    id: PhotoId,
    plain_view: bool,
    rects: [Rect; 2],
    [[w, h], fit_px]: [[usize; 2]; 2],
    prefetch: bool,
) -> Option<CameraJpeg> {
    let (other, other_is_raw) = partner(app, id).filter(|_| plain_view)?;
    let label = if other_is_raw { "RAW" } else { "JPEG" };
    let (rect, chevron) = tag_rects(ui, label, rects);
    let resp = ui.interact(rect, egui::Id::unique(("camera-jpeg-tag", id.0)), Sense::click());
    let name = if other_is_raw {
        "RAW: point here or focus to show the raw instead of the JPEG"
    } else {
        "JPEG: point here or focus to show the camera JPEG instead of the raw"
    };
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, crate::i18n::tr(name)));
    register(ui, "loupe:cameraJpeg", rect);
    let chev = ui.interact(chevron, egui::Id::unique(("camera-jpeg-menu", id.0)), Sense::click());
    register(ui, "loupe:cameraJpegMenu", chevron);
    let menu_open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&chev));
    chev.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, crate::i18n::tr("RAW+JPEG options")));
    ui.ctx().accesskit_node_builder(chev.id, |node| node.set_expanded(menu_open));
    if let Some(choice) = menu(&chev, other_is_raw) {
        run_choice(app, id, other, choice);
    }
    let showing = resp.hovered() || resp.has_focus();
    // at the loupe's own size and display fit, not a stand-in's: the two files are compared for
    // sharpness, so the other one must not be a smaller render the GPU magnifies
    if (showing || prefetch)
        && let Some(job) = app.session.loupe_job(other, w.max(8), h.max(8), true)
    {
        app.renderer.request(Slot::Hover, job.with_display_fit(fit_px[0], fit_px[1]), if showing { 105 } else { 60 });
    }
    Some(CameraJpeg { other, other_is_raw, rect, chevron, showing, menu_open })
}

/// What the tag's menu can do.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Choice {
    /// Make the other file the main photo of the pair.
    SwapMain,
    /// Take the pair apart: the JPEG becomes a photo of its own.
    Separate,
    /// The raw and the JPEG side by side in Compare.
    SideBySide,
}

/// The chevron's menu: which file is the main photo (the current one ticked), and separating the JPEG.
fn menu(chev: &egui::Response, other_is_raw: bool) -> Option<Choice> {
    let mut chosen = None;
    egui::Popup::menu(chev).show(|ui| {
        // (the main photo now is the raw unless the other file is the raw)
        let raw_main = !other_is_raw;
        for (is_raw, text, key) in [(true, "RAW as the main photo", "raw"), (false, "JPEG as the main photo", "jpeg")] {
            let item = ui.selectable_label(raw_main == is_raw, crate::i18n::tr(text));
            register(ui, format!("cameraJpegMenu:{key}"), item.rect);
            if item.clicked() && raw_main != is_raw {
                chosen = Some(Choice::SwapMain);
            }
        }
        ui.separator();
        let item = ui.button(crate::i18n::tr("Compare RAW and JPEG Side by Side"));
        register(ui, "cameraJpegMenu:compare", item.rect);
        if item.clicked() {
            chosen = Some(Choice::SideBySide);
        }
        let item = ui.button(crate::i18n::tr("Keep the JPEG as a separate photo"));
        register(ui, "cameraJpegMenu:separate", item.rect);
        if item.clicked() {
            chosen = Some(Choice::Separate);
        }
    });
    chosen
}

/// Runs a menu choice through the registered stack commands (so automation can do the same).
fn run_choice(app: &mut LightcraftApp, id: PhotoId, other: PhotoId, choice: Choice) {
    let result = match choice {
        // the other file goes on top and becomes the photo on screen
        Choice::SwapMain => app.run("stack.setTop", json!({"id": other.0})).and_then(|_| app.run("library.select", json!({"ids": [other.0]}))),
        Choice::Separate => app.run("stack.ungroup", json!({"ids": [id.0]})),
        // the photo on screen as the select, the other file as the candidate
        // (both selected first: the other file is hidden in the collapsed stack, so Compare can't find it in the view)
        Choice::SideBySide => app
            .run("library.select", json!({"ids": [id.0, other.0], "active": id.0}))
            .and_then(|_| app.run("view.compare", json!({})))
            // the photo on screen stays the active one (the edit panel keeps showing it)
            .and_then(|_| app.run("compare.set", json!({"id": id.0, "side": "select"}))),
    };
    if let Err(e) = result {
        log::warn!("RAW+JPEG menu: {e}");
    }
}

/// The other file's render to draw instead of the photo: while the tag is pointed at, once it is ready.
pub(super) fn shown<'a>(app: &'a LightcraftApp, tag: Option<&CameraJpeg>) -> Option<&'a crate::render::Tex> {
    let tag = tag.filter(|t| t.showing)?;
    app.renderer.textures.get(&Slot::Hover).filter(|t| t.photo == tag.other)
}

/// Paints the tag and its chevron: the part that is active brighter.
pub(super) fn paint(ui: &egui::Ui, canvas: Rect, tag: Option<&CameraJpeg>) {
    let Some(tag) = tag else { return };
    let t = Tokens::get(ui.ctx());
    let p = ui.painter_at(canvas);
    let colors = |on: bool| if on { (Color32::from_gray(235), Color32::from_gray(20)) } else { (Color32::from_black_alpha(170), Color32::WHITE) };
    let whole = tag.rect.union(tag.chevron);
    let (fill, text) = colors(tag.showing);
    p.rect_filled(tag.rect, egui::CornerRadius { nw: 4, sw: 4, ne: 0, se: 0 }, fill);
    let (cfill, ctext) = colors(tag.menu_open);
    p.rect_filled(tag.chevron, egui::CornerRadius { nw: 0, sw: 0, ne: 4, se: 4 }, cfill);
    p.rect_stroke(whole, 4.0, egui::Stroke::new(1.0, Color32::from_white_alpha(90)), egui::StrokeKind::Inside);
    p.vline(tag.chevron.left(), tag.chevron.y_range().shrink(4.0), egui::Stroke::new(1.0, Color32::from_white_alpha(70)));
    let g = p.layout_no_wrap(tag.label().to_string(), t.semibold(11.0), text);
    p.galley(pos2(tag.rect.center().x - g.size().x / 2.0, tag.rect.center().y - g.size().y / 2.0), g, text);
    paint_icon(&p, Rect::from_center_size(tag.chevron.center(), vec2(10.0, 10.0)), Icon::ChevronDown, ctext);
}
