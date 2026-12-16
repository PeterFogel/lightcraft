//! Fork: the camera's JPEG of a RAW+JPEG pair, one point away in the loupe.
//!
//! A raw imported with the JPEG the camera wrote next to it is stacked with it as one photo
//! (`stack.rawJpegPairs`, Settings ▸ Import). The loupe then marks the raw with a small "JPEG" tag
//! at its bottom left; while the pointer rests on the tag (or it has the keyboard focus), the loupe
//! shows the camera's JPEG instead of the raw, so the two renderings compare in place. The JPEG is
//! rendered ahead into the hover slot once the raw is on screen, so the swap is immediate.

use egui::{Color32, Rect, Sense, pos2, vec2};
use lightcraft_catalog::PhotoId;

use crate::LightcraftApp;
use crate::render::Slot;
use crate::theme::Tokens;
use crate::widgets::register;

/// Room between the tag and the photo's (visible) bottom-left corner.
const INSET: f32 = 12.0;

/// The tag on a raw that has the camera's JPEG beside it.
pub(super) struct CameraJpeg {
    /// The camera's JPEG (the other photo of the pair).
    pub jpeg: PhotoId,
    /// Where the tag is drawn.
    pub rect: Rect,
    /// The pointer is on the tag, or it has the keyboard focus: show the JPEG.
    pub showing: bool,
}

/// The JPEG partner of `id` when `id` is the raw of a stacked RAW+JPEG pair.
pub(super) fn partner(app: &LightcraftApp, id: PhotoId) -> Option<PhotoId> {
    app.session.catalog.raw_jpeg_pair_stack(id).filter(|pair| pair.raw == id).map(|pair| pair.jpeg)
}

/// The tag's place: the bottom-left corner of the part of the photo on screen.
fn tag_rect(ui: &egui::Ui, [img_rect, canvas]: [Rect; 2]) -> Rect {
    let t = Tokens::get(ui.ctx());
    let g = ui.painter().layout_no_wrap("JPEG".to_string(), t.semibold(11.0), Color32::WHITE);
    let size = vec2(g.size().x + 16.0, 20.0);
    let over = img_rect.intersect(canvas);
    let over = if over.is_positive() { over } else { canvas };
    Rect::from_min_size(pos2(over.left() + INSET, over.bottom() - INSET - size.y), size)
}

/// Lays out and senses the tag for the photo `id` (`None` when it has no camera JPEG or the view
/// can't swap it: before/after, a tool, a preset being hovered), and asks for the JPEG's render:
/// ahead at a low priority once the raw is settled (`prefetch`), at once while it is shown.
pub(super) fn sense(
    app: &mut LightcraftApp,
    ui: &mut egui::Ui,
    id: PhotoId,
    plain_view: bool,
    rects: [Rect; 2],
    [w, h]: [usize; 2],
    prefetch: bool,
) -> Option<CameraJpeg> {
    let jpeg = partner(app, id).filter(|_| plain_view)?;
    let rect = tag_rect(ui, rects);
    let resp = ui.interact(rect, egui::Id::unique(("camera-jpeg-tag", id.0)), Sense::click());
    resp.widget_info(|| {
        egui::WidgetInfo::labeled(egui::Role::Button, true, crate::i18n::tr("JPEG: point here or focus to show the camera JPEG instead of the raw"))
    });
    register(ui, "loupe:cameraJpeg", rect);
    let showing = resp.hovered() || resp.has_focus();
    if (showing || prefetch)
        && let Some(job) = app.session.loupe_job(jpeg, w.max(8), h.max(8), true)
    {
        app.renderer.request(Slot::Hover, job, if showing { 105 } else { 60 });
    }
    Some(CameraJpeg { jpeg, rect, showing })
}

/// The JPEG's render to draw instead of the raw: while the tag is pointed at, once it is ready.
pub(super) fn shown<'a>(app: &'a LightcraftApp, tag: Option<&CameraJpeg>) -> Option<&'a crate::render::Tex> {
    let tag = tag.filter(|t| t.showing)?;
    app.renderer.textures.get(&Slot::Hover).filter(|t| t.photo == tag.jpeg)
}

/// Paints the tag: brighter while the JPEG is shown.
pub(super) fn paint(ui: &egui::Ui, canvas: Rect, tag: Option<&CameraJpeg>) {
    let Some(tag) = tag else { return };
    let t = Tokens::get(ui.ctx());
    let p = ui.painter_at(canvas);
    let (fill, text) = if tag.showing { (Color32::from_gray(235), Color32::from_gray(20)) } else { (Color32::from_black_alpha(170), Color32::WHITE) };
    p.rect_filled(tag.rect, 4.0, fill);
    p.rect_stroke(tag.rect, 4.0, egui::Stroke::new(1.0, Color32::from_white_alpha(90)), egui::StrokeKind::Inside);
    let g = p.layout_no_wrap("JPEG".to_string(), t.semibold(11.0), text);
    p.galley(pos2(tag.rect.center().x - g.size().x / 2.0, tag.rect.center().y - g.size().y / 2.0), g, text);
}
