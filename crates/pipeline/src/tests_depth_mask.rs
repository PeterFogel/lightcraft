//! Depth Range masks: a stored depth map selects the photo's near or far part, and the selection
//! stays on the content under a crop.

use std::sync::Arc;

use lightcraft_develop::{DevelopSettings, LocalAdjustments, Mask, MaskComponent, MaskOp, MaskShape, SegMask};
use lightcraft_geom::{CropGeometry, Rect};
use lightcraft_raster::{Rgb32f, Rgba8};

use crate::{RenderRequest, SourceInfo, render};

const W: usize = 120;
const H: usize = 80;

/// A depth map whose top half is far (1) and bottom half near (0).
fn far_on_top() -> SegMask {
    const SIDE: usize = 32;
    let d: Vec<f32> = (0..SIDE * SIDE).map(|i| if i / SIDE < SIDE / 2 { 1.0 } else { 0.0 }).collect();
    SegMask::from_depth(SIDE, &d)
}

fn brightened(lo: f64, hi: f64) -> DevelopSettings {
    let mut s = DevelopSettings::default();
    s.masks.push(Mask {
        id: 1,
        components: vec![MaskComponent {
            name: None,
            op: MaskOp::Add,
            invert: false,
            shape: MaskShape::DepthRange { lo, hi, feather: 0.1, depth: Some(far_on_top()) },
        }],
        adjust: LocalAdjustments { exposure: 2.0, ..Default::default() },
        ..Default::default()
    });
    s
}

/// Mean brightness of the rows between `y0` and `y1` (fractions of the height).
fn rows(img: &Rgba8, y0: f64, y1: f64) -> f64 {
    let (w, h) = (img.width, img.height);
    let (a, b) = ((y0 * h as f64) as usize, (y1 * h as f64) as usize);
    let px = &img.data[a * w..b * w];
    px.iter().map(|p| f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])).sum::<f64>() / (3 * px.len()) as f64
}

#[test]
fn a_depth_range_selects_the_far_or_the_near_part() {
    let src = Arc::new(Rgb32f::from_fn(W, H, |_, _| [0.1; 3]));
    let info = SourceInfo::default();
    let req = RenderRequest::fit(W, H);
    let far = render(&src, &info, &brightened(0.6, 1.0), &req).image;
    assert!(rows(&far, 0.05, 0.4) > rows(&far, 0.6, 0.95) + 20.0, "far (top) brighter: {} vs {}", rows(&far, 0.05, 0.4), rows(&far, 0.6, 0.95));
    let near = render(&src, &info, &brightened(0.0, 0.4), &req).image;
    assert!(rows(&near, 0.6, 0.95) > rows(&near, 0.05, 0.4) + 20.0, "near (bottom) brighter");
    // cropped to the top half, the far selection covers the whole output
    let mut cropped = brightened(0.6, 1.0);
    cropped.crop.geometry = CropGeometry { rect: Rect::new(0.0, 0.0, 1.0, 0.45), angle: 0.0 };
    let top = render(&src, &info, &cropped, &req).image;
    assert!(rows(&top, 0.6, 0.95) > rows(&far, 0.6, 0.95) + 20.0, "the crop keeps the selection on the far part");
    // without a depth map nothing is selected
    let mut none = brightened(0.0, 1.0);
    if let MaskShape::DepthRange { depth, .. } = &mut none.masks[0].components[0].shape {
        *depth = None;
    }
    let plain = render(&src, &info, &DevelopSettings::default(), &req).image;
    assert_eq!(rows(&render(&src, &info, &none, &req).image, 0.0, 1.0), rows(&plain, 0.0, 1.0));
}
