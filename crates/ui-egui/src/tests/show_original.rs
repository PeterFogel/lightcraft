//! Fork: the bottom bar's Show Original button toggles the photo as it was in place of the edit;
//! the Before side never stands in with the edited photo while its own render is on its way; a
//! second Pick or Reject on a photo that carries that flag clears it.

use std::time::Duration;

use lightcraft_catalog::Flag;
use serde_json::json;

use crate::headless::Headless;
use crate::render::Slot;
use crate::state::{BeforeAfter, ViewMode};
use crate::{LightcraftApp, Services};

const T: Duration = Duration::from_secs(20);
const SETTLE: Duration = Duration::from_secs(120);

fn detail() -> Headless {
    let app = LightcraftApp::new(lightcraft_engine::Session::with_demo(), Services { png: None, ..Default::default() });
    let mut h = Headless::new(app, [1400.0, 900.0], 1.0);
    let id = h.app.session.visible_cloned()[2];
    h.request("engine.execute", json!({"command": "library.select", "params": {"ids": [id.0], "active": id.0}}), T);
    h.app.ui.view = ViewMode::Detail;
    h.settle(SETTLE);
    h
}

#[test]
fn the_show_original_button_toggles_the_original() {
    let mut h = detail();
    assert_eq!(h.request("ui.clickWidget", json!({"id": "icon:showOriginal"}), T)["ok"], true);
    assert_eq!(h.app.ui.before_after, BeforeAfter::Original);
    h.settle(SETTLE);
    assert_eq!(h.request("ui.clickWidget", json!({"id": "icon:showOriginal"}), T)["ok"], true);
    assert_eq!(h.app.ui.before_after, BeforeAfter::Off);
}

#[test]
fn the_before_side_does_not_stand_in_with_the_edit() {
    let mut h = detail();
    h.request("engine.execute", json!({"command": "develop.set", "params": {"control": "light.exposure", "value": 2.0}}), T);
    h.settle(SETTLE);
    h.app.ui.before_after = BeforeAfter::Original;
    h.settle(SETTLE);
    assert_eq!(h.app.loupe_shown.map(|l| l.1), Some("render"));
    // the Before render gone (as when stepping to the next photo): what stands in is not the edit
    h.app.renderer.textures.remove(&Slot::Before);
    h.step();
    let shown = h.app.loupe_shown.map(|l| l.1);
    assert!(!matches!(shown, Some("cached" | "small" | "thumb" | "preview")), "the edited photo stood in for the Before: {shown:?}");
    h.settle(SETTLE);
    assert!(h.app.renderer.textures.keys().any(|s| matches!(s, Slot::Variant(_))), "a small Before render was asked for");
}

fn flag(h: &Headless) -> Flag {
    let id = h.app.session.active().unwrap();
    h.app.session.catalog.photo(id).unwrap().flag
}

fn key(h: &mut Headless, key: egui::Key) {
    h.events.push(egui::Event::Key { key, physical_key: Some(key), pressed: true, repeat: false, modifiers: egui::Modifiers::NONE });
    h.step();
    h.events.push(egui::Event::Key { key, physical_key: Some(key), pressed: false, repeat: false, modifiers: egui::Modifiers::NONE });
    h.step();
}

#[test]
fn a_second_reject_or_pick_clears_the_flag() {
    let mut h = detail();
    h.app.ui.auto_advance = false;
    for (k, f) in [(egui::Key::X, Flag::Reject), (egui::Key::P, Flag::Pick)] {
        key(&mut h, k);
        assert_eq!(flag(&h), f);
        key(&mut h, k);
        assert_eq!(flag(&h), Flag::None, "{k:?} again clears the flag");
    }
    for (id, f) in [("flag:reject", Flag::Reject), ("flag:pick", Flag::Pick)] {
        assert_eq!(h.request("ui.clickWidget", json!({"id": id}), T)["ok"], true);
        assert_eq!(flag(&h), f);
        assert_eq!(h.request("ui.clickWidget", json!({"id": id}), T)["ok"], true);
        assert_eq!(flag(&h), Flag::None, "a second click on {id} clears it");
    }
}

#[test]
fn m_toggles_the_original_on_the_open_photo() {
    let mut h = detail();
    key(&mut h, egui::Key::M);
    assert_eq!(h.app.ui.before_after, BeforeAfter::Original);
    key(&mut h, egui::Key::M);
    assert_eq!(h.app.ui.before_after, BeforeAfter::Off, "M again shows the edit");
}
