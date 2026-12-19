//! Fork: in Detail the arrows are the photo keys even after a slider was used with the pointer:
//! ←/→ step through the photos, ↑ flags a Pick and ↓ a Reject (again: cleared). A slider reached
//! with Tab still takes ↑/↓.

use std::time::Duration;

use lightcraft_catalog::Flag;
use serde_json::json;

use crate::headless::Headless;
use crate::{LightcraftApp, Services};

const T: Duration = Duration::from_secs(20);
const SETTLE: Duration = Duration::from_secs(120);
const SLIDER: &str = "slider:light.exposure";

fn detail_with_edit_panel() -> Headless {
    let app = LightcraftApp::new(lightcraft_engine::Session::with_demo(), Services { png: None, ..Default::default() });
    let mut h = Headless::new(app, [1400.0, 900.0], 1.0);
    let id = h.app.session.visible_cloned()[2];
    h.request("engine.execute", json!({"command": "library.select", "params": {"ids": [id.0], "active": id.0}}), T);
    assert_eq!(h.request("ui.set", json!({"view": "detail", "right": "edit"}), T)["ok"], true);
    h.app.ui.auto_advance = false;
    h.settle(SETTLE);
    h
}

fn exposure(h: &Headless) -> f64 {
    let id = h.app.session.active().unwrap();
    h.app.session.develop_of(id).unwrap().light.exposure
}

fn flag(h: &Headless) -> Flag {
    let id = h.app.session.active().unwrap();
    h.app.session.catalog.photo(id).unwrap().flag
}

fn key(h: &mut Headless, key: &str) {
    assert_eq!(h.request("ui.key", json!({"key": key}), T)["ok"], true);
    h.step();
}

#[test]
fn after_a_slider_click_the_arrows_step_and_flag_the_photos() {
    let mut h = detail_with_edit_panel();
    assert_eq!(h.request("ui.clickWidget", json!({"id": SLIDER, "fx": 0.7}), T)["ok"], true);
    h.settle(SETTLE);
    let first = h.app.session.active();
    let ev = exposure(&h);
    // the pointer still on the slider, as after a drag
    h.request("ui.hoverWidget", json!({"id": SLIDER}), T);
    key(&mut h, "ArrowDown");
    assert_eq!(flag(&h), Flag::Reject, "↓ rejects");
    key(&mut h, "ArrowDown");
    assert_eq!(flag(&h), Flag::None, "↓ again clears it");
    key(&mut h, "ArrowUp");
    assert_eq!(flag(&h), Flag::Pick, "↑ picks");
    assert_eq!(exposure(&h), ev, "the slider was left alone");
    key(&mut h, "ArrowRight");
    assert_ne!(h.app.session.active(), first, "→ steps to the next photo");
    key(&mut h, "ArrowRight");
    let third = h.app.session.active();
    key(&mut h, "ArrowLeft");
    assert_ne!(h.app.session.active(), third, "← steps back, again and again");
}
