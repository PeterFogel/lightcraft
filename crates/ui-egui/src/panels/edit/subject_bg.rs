//! Fork: the Subject & Background section: lighten or darken the subject and the background, found by
//! depth (`subjectBg.find`), and open either part in Masking for any other adjustment.

use egui::RichText;
use lightcraft_develop::{DevelopSettings, SubjectBackground, controls};
use serde_json::json;

use crate::LightcraftApp;
use crate::theme::Tokens;
use crate::widgets::{register, slider, text_button};

use super::sliders::apply_slider_out;

/// The id of the managed mask called `name`.
fn mask_id(d: &DevelopSettings, name: &str) -> Option<u32> {
    d.masks.iter().find(|m| m.name == name).map(|m| m.id)
}

/// A dim note under the section's title.
fn note(ui: &mut egui::Ui, text: &str) {
    let t = Tokens::get(ui.ctx());
    egui::Frame::NONE.inner_margin(egui::Margin { left: 24, right: 22, top: 2, bottom: 6 }).show(ui, |ui| {
        ui.label(RichText::new(crate::i18n::tr(text)).color(t.text_dim).size(11.5));
    });
}

pub(super) fn subject_bg(app: &mut LightcraftApp, ui: &mut egui::Ui, d: &DevelopSettings) {
    let found = mask_id(d, SubjectBackground::SUBJECT_MASK).is_some();
    if !found && !lightcraft_engine::depth::AVAILABLE {
        note(ui, "Needs the depth model, which this version of the app does not include");
        return;
    }
    let ready = lightcraft_engine::depth::installed(&app.session) && lightcraft_engine::depth::matte_installed(&app.session);
    let busy = lightcraft_engine::depth::download_status().get("running").and_then(serde_json::Value::as_bool).unwrap_or(false);
    if !found && !ready {
        note(ui, "Finds the people and the depth in the photo: needs two models (125 MB, Apache-2.0, run on this computer)");
        egui::Frame::NONE.inner_margin(egui::Margin { left: 24, right: 22, top: 0, bottom: 8 }).show(ui, |ui| {
            if text_button(ui, "subjectBgDownload", if busy { "Downloading…" } else { "Download Models" }, false).clicked() && !busy {
                match app.run("depth.model.download", json!({})) {
                    Ok(_) => app.toast(ui.ctx(), crate::i18n::tr("Downloading the subject and depth models… The sliders work once they are done")),
                    Err(e) => app.toast(ui.ctx(), e),
                }
            }
        });
        return;
    }
    if !found {
        note(ui, "Moving a slider finds the people in the photo (or, without people, what is in focus)");
    }
    for id in ["subjectBg.subject", "subjectBg.background", "subjectBg.separation"] {
        let Some(spec) = controls::find(id) else { continue };
        let v = controls::get(d, id).unwrap_or(spec.default);
        let out = slider(ui, spec, v, true, None);
        // the first move finds the subject (the depth map, once), then sets the value
        let first = !found && (out.drag_started || out.value.is_some()) && !out.reset;
        if first && app.ui.dragging_control.is_none() {
            match app.run("subjectBg.find", json!({})) {
                Ok(r) => {
                    // say so when no person was found: the subject then comes from the depth alone
                    let from = r.pointer("/photos/0/from").and_then(serde_json::Value::as_str).unwrap_or("");
                    if !matches!(from, "person" | "point") {
                        app.toast(ui.ctx(), crate::i18n::tr("No person found: the subject is what is in focus, by depth"));
                    }
                }
                Err(e) => {
                    app.toast(ui.ctx(), e);
                    continue;
                }
            }
        }
        apply_slider_out(app, spec, out, |app, v| app.run("develop.set", json!({"control": id, "value": v})));
    }
    if !found {
        return;
    }
    ui.add_space(4.0);
    egui::Frame::NONE.inner_margin(egui::Margin { left: 24, right: 22, top: 2, bottom: 2 }).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            let active = app.ui.tool == "subjectPick";
            let r = text_button(ui, "subjectPick", "Pick Subject", active)
                .on_hover_text(crate::i18n::tr("Click the photo on the subject: a person, or anything else (then everything at its distance)"));
            if r.clicked() {
                let _ = app.run("tool.subjectPick", json!({"on": !active}));
            }
            for (key, label, name) in [
                ("subjectBgEditSubject", "Edit Subject", SubjectBackground::SUBJECT_MASK),
                ("subjectBgEditBackground", "Edit Background", SubjectBackground::BACKGROUND_MASK),
            ] {
                let r = text_button(ui, key, label, false).on_hover_text(crate::i18n::tr("Opens this part in Masking, for any adjustment"));
                if r.clicked()
                    && let Some(mid) = mask_id(d, name)
                {
                    let _ = app.run("panel.masking", json!({}));
                    if let Err(e) = app.run("mask.select", json!({"id": mid})) {
                        app.toast(ui.ctx(), e);
                    }
                }
            }
        });
    });
    egui::Frame::NONE.inner_margin(egui::Margin { left: 24, right: 22, top: 2, bottom: 2 }).show(ui, |ui| {
        let mut v = app.ui.subject_visualize;
        let r = ui.checkbox(&mut v, crate::i18n::tr("Show Subject"));
        register(ui, "check:subjectVisualize", r.rect);
        if r.on_hover_text(crate::i18n::tr("Shows the subject's area in colour")).changed()
            && let Err(e) = app.run("view.visualizeSubject", json!({"on": v}))
        {
            app.toast(ui.ctx(), e);
        }
    });
}
