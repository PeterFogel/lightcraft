//! Rebuild spots (`spot.add` mode `rebuild`): refused with what to do when the model is missing, and
//! a moved one drops its drawing (it renders as Fill until it is drawn again).

use lightcraft_develop::{SpotGuide, SpotMode};
use serde_json::json;

use crate::Session;

#[test]
fn a_rebuild_spot_without_the_model_is_refused_and_a_moved_one_is_drawn_again() {
    let mut s = Session::with_demo();
    s.segmenter.dir = Some(std::env::temp_dir().join(format!("lc-no-lama-{}", std::process::id())).join("sam3"));
    let id = s.active().unwrap();
    let e = s.execute("spot.add", &json!({"mode": "rebuild", "points": [[0.5, 0.5]], "size": 0.03})).unwrap_err().to_string();
    assert!(e.contains("model"), "says what is missing: {e}");
    assert!(s.develop_of(id).unwrap().spots.is_empty(), "no spot is left behind");

    // a Rebuild spot with a drawing (as the app stores it), then moved: the drawing no longer fits
    s.execute("spot.add", &json!({"mode": "fill", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    let mut d = (*s.develop_of(id).unwrap()).clone();
    d.spots[0].mode = SpotMode::Rebuild;
    d.spots[0].guide = Some(SpotGuide::from_colors(4, 4, &[[0.5; 3]; 16], &[true; 16], [0.4, 0.4, 0.6, 0.6]));
    s.set_develop(id, d, "t").unwrap();
    s.execute("spot.update", &json!({"index": 0, "feather": 20})).unwrap();
    assert!(s.develop_of(id).unwrap().spots[0].guide.is_some(), "a softer edge keeps the drawing");
    s.execute("spot.update", &json!({"index": 0, "move": [0.1, 0.0]})).unwrap();
    assert!(s.develop_of(id).unwrap().spots[0].guide.is_none(), "a moved spot is drawn again");
    let e = s.execute("spot.rebuild", &json!({"index": 0})).unwrap_err().to_string();
    assert!(e.contains("model"), "drawing again needs the model too: {e}");
}
