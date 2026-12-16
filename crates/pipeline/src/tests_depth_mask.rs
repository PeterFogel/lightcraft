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

/// How sharp the rows between `y0` and `y1` are: the mean difference between neighbouring pixels.
fn detail(img: &Rgba8, y0: f64, y1: f64) -> f64 {
    let (w, h) = (img.width, img.height);
    let (a, b) = ((y0 * h as f64) as usize, (y1 * h as f64) as usize);
    let mut sum = 0.0;
    for y in a..b {
        for x in 1..w {
            sum += (f64::from(img.data[y * w + x][1]) - f64::from(img.data[y * w + x - 1][1])).abs();
        }
    }
    sum / ((b - a) * (w - 1)) as f64
}

#[test]
fn lens_blur_by_depth_blurs_more_the_farther_from_the_focus() {
    // fine stripes everywhere: only the blur tells the rows apart
    let src = Arc::new(Rgb32f::from_fn(W, H, |x, _| if (x / 2) % 2 == 0 { [0.6; 3] } else { [0.05; 3] }));
    let info = SourceInfo::default();
    let req = RenderRequest::fit(W, H);
    let blurred = |depth: SegMask, focal: f64, transition: f64| {
        let mut s = DevelopSettings::default();
        s.lens_blur.enabled = true;
        s.lens_blur.amount = 80.0;
        s.lens_blur.transition = transition;
        s.lens_blur.focal_distance = focal;
        s.lens_blur.depth = Some(depth);
        render(&src, &info, &s, &req).image
    };
    // focused near (the bottom half): the far top is blurred, the bottom stays sharp; focused far,
    // the other way round
    let near = blurred(far_on_top(), 0.0, 0.0);
    assert!(detail(&near, 0.6, 0.95) > 2.0 * detail(&near, 0.05, 0.4), "near focus: {} vs {}", detail(&near, 0.6, 0.95), detail(&near, 0.05, 0.4));
    let far = blurred(far_on_top(), 100.0, 0.0);
    assert!(detail(&far, 0.05, 0.4) > 2.0 * detail(&far, 0.6, 0.95), "far focus");
    // depth growing smoothly up the photo, focused at the bottom: sharper the nearer
    const SIDE: usize = 32;
    let ramp: Vec<f32> = (0..SIDE * SIDE).map(|i| 1.0 - (i / SIDE) as f32 / (SIDE - 1) as f32).collect();
    let soft = blurred(SegMask::from_depth(SIDE, &ramp), 0.0, 100.0);
    let (top, mid, bottom) = (detail(&soft, 0.05, 0.25), detail(&soft, 0.4, 0.6), detail(&soft, 0.8, 0.95));
    assert!(bottom > mid && mid > top, "the blur grows with depth: {bottom} > {mid} > {top}");
}
