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
    // fine noise everywhere: only the blur tells the rows apart
    let noise = |x: usize, y: usize| ((x * 7919 + y * 104_729) ^ (x * y * 31)).wrapping_mul(2_654_435_761) >> 13 & 1 == 0;
    let src = Arc::new(Rgb32f::from_fn(W, H, |x, y| if noise(x, y) { [0.6; 3] } else { [0.05; 3] }));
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
    // depth growing smoothly up the photo (a ground running away), focused at the bottom: the blur
    // grows all the way up, as a lens's does, not full half way (at an amount whose lens stays
    // under the largest blur drawn)
    const SIDE: usize = 32;
    let (bw, bh) = (600, 400);
    let big = Arc::new(Rgb32f::from_fn(bw, bh, |x, y| if noise(x, y) { [0.6; 3] } else { [0.05; 3] }));
    let ramp: Vec<f32> = (0..SIDE * SIDE).map(|i| 1.0 - (i / SIDE) as f32 / (SIDE - 1) as f32).collect();
    let mut s = DevelopSettings::default();
    s.lens_blur.enabled = true;
    s.lens_blur.amount = 25.0;
    s.lens_blur.focal_distance = 0.0;
    s.lens_blur.focal_range = 0.0;
    s.lens_blur.depth = Some(SegMask::from_depth(SIDE, &ramp));
    let soft = render(&big, &info, &s, &RenderRequest::fit(bw, bh)).image;
    let (top, mid, bottom) = (detail(&soft, 0.05, 0.25), detail(&soft, 0.4, 0.6), detail(&soft, 0.8, 0.95));
    assert!(bottom > mid && mid > top, "the blur grows with depth: {bottom} > {mid} > {top}");
}

#[test]
fn lens_blur_by_depth_softens_a_little_just_past_the_focus() {
    // just past the focus a lens blurs a little: fine noise smooths out, rather than staying sharp
    // under a veil of a wider blur
    const W: usize = 600;
    const H: usize = 400;
    let noise = |x: usize, y: usize| ((x * 7919 + y * 104_729) ^ (x * y * 31)).wrapping_mul(2_654_435_761) >> 13 & 1 == 0;
    let src = Arc::new(Rgb32f::from_fn(W, H, |x, y| if noise(x, y) { [0.6; 3] } else { [0.05; 3] }));
    let req = RenderRequest::fit(W, H);
    let at = |depth: f32| {
        let mut s = DevelopSettings::default();
        s.lens_blur.enabled = true;
        s.lens_blur.amount = 100.0;
        s.lens_blur.focal_distance = 0.0;
        s.lens_blur.focal_range = 0.0;
        s.lens_blur.depth = Some(SegMask::from_depth(8, &[depth; 64]));
        render(&src, &SourceInfo::default(), &s, &req).image
    };
    let (sharp, slight) = (detail(&at(0.0), 0.1, 0.9), detail(&at(0.14), 0.1, 0.9));
    assert!(slight < 0.2 * sharp, "a few pixels' blur smooths pixel noise: {slight} vs {sharp}");
}

#[test]
fn lens_blur_by_depth_spreads_what_is_nearer_over_what_is_behind() {
    // a white left half against a dark, sharp right half in focus: blurred in front of the focus,
    // the white spreads its soft edge over the dark half (as a lens shows an out-of-focus
    // foreground); blurred behind it, the dark half stays clean (a background never bleeds over
    // what is in front of it)
    const W: usize = 400;
    const H: usize = 100;
    const SIDE: usize = 32;
    let src = Arc::new(Rgb32f::from_fn(W, H, |x, _| if x < W / 2 { [0.8; 3] } else { [0.02; 3] }));
    let req = RenderRequest::fit(W, H);
    let with_left_at = |depth: f32| {
        let d: Vec<f32> = (0..SIDE * SIDE).map(|i| if i % SIDE < SIDE / 2 { depth } else { 0.5 }).collect();
        let mut s = DevelopSettings::default();
        s.lens_blur.enabled = true;
        s.lens_blur.amount = 100.0;
        s.lens_blur.focal_distance = 50.0;
        s.lens_blur.focal_range = 0.0;
        s.lens_blur.depth = Some(SegMask::from_depth(SIDE, &d));
        render(&src, &SourceInfo::default(), &s, &req).image
    };
    // a few pixels into the dark half
    let past_edge = |img: &Rgba8| (H / 4..3 * H / 4).map(|y| f64::from(img.data[y * W + W / 2 + 4][1])).sum::<f64>() / (H / 2) as f64;
    let (near, far) = (past_edge(&with_left_at(0.0)), past_edge(&with_left_at(1.0)));
    let dark = past_edge(&render(&src, &SourceInfo::default(), &DevelopSettings::default(), &req).image);
    assert!(near > dark + 30.0, "a blurred foreground spreads over the focus: {near} vs {dark}");
    assert!(far < dark + 10.0, "a blurred background stays behind it: {far} vs {dark}");
}

#[test]
fn lens_blur_by_depth_blurs_the_background_less_focused_farther_away() {
    // as with a lens: focused on something half way back, the far background is nearer the focus
    // in inverse distance, so it blurs less than when the focus is at the nearest depth
    const W: usize = 600;
    const H: usize = 400;
    let noise = |x: usize, y: usize| ((x * 7919 + y * 104_729) ^ (x * y * 31)).wrapping_mul(2_654_435_761) >> 13 & 1 == 0;
    let src = Arc::new(Rgb32f::from_fn(W, H, |x, y| if noise(x, y) { [0.6; 3] } else { [0.05; 3] }));
    let at = |focal: f64| {
        let mut s = DevelopSettings::default();
        s.lens_blur.enabled = true;
        s.lens_blur.amount = 20.0;
        s.lens_blur.focal_distance = focal;
        s.lens_blur.focal_range = 0.0;
        s.lens_blur.depth = Some(far_on_top());
        detail(&render(&src, &SourceInfo::default(), &s, &RenderRequest::fit(W, H)).image, 0.05, 0.4)
    };
    let (near, half_way) = (at(0.0), at(50.0));
    assert!(half_way > 1.3 * near, "the far half keeps more detail focused half way: {half_way} vs {near}");
}

#[test]
fn lens_blur_by_depth_does_not_blur_twice_what_is_already_soft() {
    // a background the photo already shows out of focus gets only the blur it lacks: it ends up
    // about as soft as a sharp one blurred, not softer
    const W: usize = 600;
    const H: usize = 400;
    let noise = |x: usize, y: usize| ((x * 7919 + y * 104_729) ^ (x * y * 31)).wrapping_mul(2_654_435_761) >> 13 & 1 == 0;
    // patches with sharp edges, as a photo has
    let sharp = Rgb32f::from_fn(W, H, |x, y| if noise(x / 8, y / 8) { [0.6; 3] } else { [0.05; 3] });
    let soft = lightcraft_raster::blur::gaussian(&sharp, 3.0);
    let req = RenderRequest::fit(W, H);
    let mut s = DevelopSettings::default();
    s.lens_blur.enabled = true;
    s.lens_blur.amount = 50.0;
    s.lens_blur.focal_distance = 0.0;
    s.lens_blur.focal_range = 0.0;
    s.lens_blur.depth = Some(far_on_top());
    // the far top half of each photo (the near bottom half sharp in both)
    let far = |top: &Rgb32f| {
        let src = Arc::new(Rgb32f::from_fn(W, H, |x, y| if y < H / 2 { top.get(x, y) } else { sharp.get(x, y) }));
        detail(&render(&src, &SourceInfo::default(), &s, &req).image, 0.05, 0.4)
    };
    let (from_sharp, from_soft) = (far(&sharp), far(&soft));
    assert!(from_soft > 0.85 * from_sharp, "already soft, it is not blurred twice: {from_soft} vs {from_sharp}");
}

/// A pale sky and, in the middle, a near subject patterned with dark spots and pale patches as light
/// as the sky (only their colour tells them from it), with a depth map that says so.
fn spotted_subject() -> (Rgb32f, SegMask) {
    const SIDE: usize = 32;
    let inside = |u: f64, v: f64| (0.25..0.75).contains(&u) && (0.25..0.75).contains(&v);
    let d: Vec<f32> =
        (0..SIDE * SIDE).map(|i| if inside((i % SIDE) as f64 / SIDE as f64, (i / SIDE) as f64 / SIDE as f64) { 0.0 } else { 1.0 }).collect();
    let img = Rgb32f::from_fn(W, H, |x, y| {
        if !inside((x as f64 + 0.5) / W as f64, (y as f64 + 0.5) / H as f64) {
            [0.42, 0.5, 0.52]
        } else if (x / 4 + y / 4) % 2 == 0 {
            [0.08, 0.05, 0.03]
        } else {
            [0.55, 0.45, 0.3]
        }
    });
    (img, SegMask::from_depth(SIDE, &d))
}

#[test]
fn a_depth_range_keeps_to_the_map_inside_a_textured_subject() {
    let (img, depth) = spotted_subject();
    let log_l = img.map(crate::local::log_lum);
    let frame = crate::geometry::Frame::new(W, H, &DevelopSettings::default(), false);
    let near = MaskShape::DepthRange { lo: 0.0, hi: 0.4, feather: 0.05, depth: Some(depth) };
    let a = crate::masks::shape_alpha(&near, &frame, W, H, &img, &log_l, 0.0, None);
    // the whole subject, its pale patches as much as its dark spots, a few pixels in from its edge
    let (x0, x1, y0, y1) = (W / 4 + 3, 3 * W / 4 - 3, H / 4 + 3, 3 * H / 4 - 3);
    let least = (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).map(|(x, y)| a.data[y * W + x]).fold(1.0f32, f32::min);
    assert!(least > 0.9, "the subject is selected throughout: {least}");
    // and nothing of the sky a few pixels out
    let most = (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .filter(|(x, y)| *x + 4 < W / 4 || *y + 4 < H / 4)
        .map(|(x, y)| a.data[y * W + x])
        .fold(0.0f32, f32::max);
    assert!(most < 0.1, "the sky is left out: {most}");
}

#[test]
fn lens_blur_by_depth_keeps_strands_past_the_maps_edge() {
    // a pale near block (its top edge on a boundary of the map's cells) with strands of it reaching
    // up into a dark far background, past what the depth map sees: thinner than a pixel, so they
    // are a mix of the block's colour and the background's
    const SIDE: usize = 32;
    let edge = 10 * H / SIDE;
    let d: Vec<f32> = (0..SIDE * SIDE).map(|i| if (i / SIDE) * H >= edge * SIDE { 0.0 } else { 1.0 }).collect();
    let strand = |x: usize, y: usize| x.is_multiple_of(6) && y + 6 >= edge && y < edge;
    let src = Arc::new(Rgb32f::from_fn(W, H, |x, y| {
        if y >= edge {
            [0.6; 3]
        } else if strand(x, y) {
            [0.45; 3]
        } else {
            [0.03; 3]
        }
    }));
    let mut s = DevelopSettings::default();
    s.lens_blur.enabled = true;
    s.lens_blur.amount = 80.0;
    s.lens_blur.depth = Some(SegMask::from_depth(SIDE, &d));
    let out = render(&src, &SourceInfo::default(), &s, &RenderRequest::fit(W, H)).image;
    let rows = edge - 4..edge - 1;
    let mean = |on: bool| {
        let px: Vec<f64> = rows
            .clone()
            .flat_map(|y| (6..W - 6).map(move |x| (x, y)))
            .filter(|(x, y)| strand(*x, *y) == on)
            .map(|(x, y)| f64::from(out.data[y * W + x][1]))
            .collect();
        px.iter().sum::<f64>() / px.len() as f64
    };
    let (on, off) = (mean(true), mean(false));
    assert!(on > off + 40.0, "the strands stay apart from the background between them: {on} vs {off}");
}
