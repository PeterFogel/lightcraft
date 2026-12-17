//! Match Colors: the selected photos take the colours of a reference photo.
//!
//! The reference (the active photo, or `from`) and each target are rendered small, and their
//! colours are measured in OKLab:
//!
//! - the colour cast of the shadows, midtones and highlights (the mean a/b of each tone range's
//!   near-neutral pixels, where a cast shows; the more neutral, the more a pixel weighs), and
//! - for each of the colour mixer's eight hues, how saturated and which exact hue its pixels are,
//!   where both photos have enough of that colour (not how light: that depends on what the colour
//!   is, a dark coat or a light sky, more than on the look).
//!
//! The target's own Color Grading wheels and colour mixer are then moved until its measurements are
//! as close to the reference's as they can be: each control's effect on the measurements is found
//! by rendering the photo with that control nudged: the wheels then answer the tone casts (least
//! squares) and each mixer slider its own colour, in three steps, each from where the last one left
//! the photo. Everything stays ordinary,
//! editable slider values: nothing is painted into the photo, and Undo takes it back in one step.
//! Exposure, white balance, profile, crop and masks are not touched.

use lightcraft_catalog::{Op, PhotoId};
use lightcraft_develop::{DevelopSettings, Hsl, Wheel};
use lightcraft_pipeline::{RenderRequest, SourceInfo};
use lightcraft_raster::Rgb32f;
use serde_json::{Value, json};

use super::{CommandSpec, bad, cmd, f64_or, has_selection};
use crate::{Result, Session, media::SourceLevel};

/// The history label of this command's edits.
pub(crate) const LABEL: &str = "Match Colors";

/// Long edge of the renders that are measured.
const EDGE: usize = 160;

/// OKLab hue (degrees) that stands for each colour-mixer band, in the mixer's order.
const BAND_HUES: [f32; 8] = [25.0, 60.0, 100.0, 140.0, 195.0, 255.0, 300.0, 345.0];

/// Above this chroma a pixel tells nothing of a cast (skin is about 0.05 to 0.08).
const NEUTRAL: f32 = 0.04;

/// Below this chroma a pixel has no hue that counts.
const COLOURFUL: f32 = 0.03;

/// The share of a photo a tone range or a hue must cover before it is compared.
const MIN_TONE_SHARE: f32 = 0.03;
const MIN_HUE_SHARE: f32 = 0.015;

/// Tone ranges × (a, b) + bands × (chroma, lightness, hue).
const N_MEAS: usize = 6 + 8 * 3;
/// Wheels (shadows, midtones, highlights) × (x, y) + bands × (sat, lum, hue).
const N_PARAM: usize = 6 + 8 * 3;

/// How far each control is nudged to find its effect.
const WHEEL_STEP: f64 = 15.0;
const MIXER_STEP: f64 = 25.0;

/// Ridge term: a control whose effect no measurement sees stays put.
const RIDGE: f64 = 0.002;

/// A photo's colours: each measurement and whether it can be compared.
#[derive(Clone, Copy, Debug)]
struct Colours {
    v: [f64; N_MEAS],
    ok: [bool; N_MEAS],
}

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

/// OKLab of an sRGB pixel (Björn Ottosson's published matrices).
fn oklab(px: [u8; 4]) -> [f32; 3] {
    let [r, g, b] = [px[0], px[1], px[2]].map(|c| srgb_to_linear(f32::from(c) / 255.0));
    let l = 0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b;
    let m = 0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b;
    let s = 0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b;
    let [l, m, s] = [l, m, s].map(f32::cbrt);
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Signed difference `a − b` of two angles in degrees, in −180..180.
fn angle_diff(a: f64, b: f64) -> f64 {
    (a - b + 540.0).rem_euclid(360.0) - 180.0
}

fn measure(img: &lightcraft_raster::Rgba8) -> Colours {
    let n = img.data.len().max(1) as f32;
    // tone ranges: [weight, a, b]; bands: [weight, chroma, lightness, hue x, hue y]
    let mut tone = [[0f64; 3]; 3];
    let mut tone_share = [0f32; 3];
    let mut band = [[0f64; 5]; 8];
    let mut band_share = [0f32; 8];
    for &px in &img.data {
        let [l, a, b] = oklab(px);
        let c = a.hypot(b);
        let sh = 1.0 - smoothstep(0.3, 0.55, l);
        let hi = smoothstep(0.55, 0.8, l);
        let ranges = [sh, (1.0 - sh - hi).max(0.0), hi];
        // a cast shows in the near-neutral pixels: colourful ones don't count
        let neutral = (1.0 - c / NEUTRAL).max(0.0);
        for (r, w) in ranges.into_iter().enumerate() {
            tone_share[r] += w;
            let w = f64::from(w * neutral);
            tone[r][0] += w;
            tone[r][1] += w * f64::from(a);
            tone[r][2] += w * f64::from(b);
        }
        if c < COLOURFUL {
            continue;
        }
        let h = b.atan2(a).to_degrees().rem_euclid(360.0);
        // shared between the two nearest bands, by how near
        for (i, &centre) in BAND_HUES.iter().enumerate() {
            let next = BAND_HUES[(i + 1) % 8];
            let span = (next - centre).rem_euclid(360.0);
            let into = (h - centre).rem_euclid(360.0);
            if into < span {
                let t = into / span;
                for (j, w) in [(i, 1.0 - t), ((i + 1) % 8, t)] {
                    band_share[j] += w;
                    let w = f64::from(w);
                    band[j][0] += w;
                    band[j][1] += w * f64::from(c);
                    band[j][2] += w * f64::from(l);
                    band[j][3] += w * f64::from(a / c);
                    band[j][4] += w * f64::from(b / c);
                }
                break;
            }
        }
    }
    let mut out = Colours { v: [0.0; N_MEAS], ok: [false; N_MEAS] };
    for r in 0..3 {
        let [w, a, b] = tone[r];
        if tone_share[r] / n >= MIN_TONE_SHARE && w > 0.0 {
            out.v[2 * r] = a / w;
            out.v[2 * r + 1] = b / w;
            out.ok[2 * r] = true;
            out.ok[2 * r + 1] = true;
        }
    }
    for i in 0..8 {
        let [w, c, l, hx, hy] = band[i];
        if band_share[i] / n >= MIN_HUE_SHARE && w > 0.0 {
            let base = 6 + 3 * i;
            out.v[base] = c / w;
            out.v[base + 1] = l / w;
            out.v[base + 2] = hy.atan2(hx).to_degrees();
            out.ok[base..base + 3].fill(true);
        }
    }
    out
}

/// The residual `reference − photo`, in a common unit (OKLab × 100; a hue difference as the arc it
/// makes at the colour's chroma). Measurements either photo lacks are 0.
fn residual(reference: &Colours, photo: &Colours) -> [f64; N_MEAS] {
    let mut r = [0.0; N_MEAS];
    for k in 0..N_MEAS {
        // (a colour's lightness is measured but not matched: see the module's notes)
        if !(reference.ok[k] && photo.ok[k]) || (k >= 6 && (k - 6) % 3 == 1) {
            continue;
        }
        r[k] = if k >= 6 && (k - 6) % 3 == 2 {
            let chroma = 0.5 * (reference.v[k - 2] + photo.v[k - 2]);
            angle_diff(reference.v[k], photo.v[k]).to_radians() * chroma * 100.0
        } else {
            (reference.v[k] - photo.v[k]) * 100.0
        };
    }
    r
}

fn rms(r: &[f64; N_MEAS]) -> f64 {
    let used = r.iter().filter(|v| **v != 0.0).count().max(1);
    (r.iter().map(|v| v * v).sum::<f64>() / used as f64).sqrt()
}

/// The parameters of `d` this command moves, as a vector.
fn params(d: &DevelopSettings) -> [f64; N_PARAM] {
    let mut p = [0.0; N_PARAM];
    for (i, w) in [d.grading.shadows, d.grading.midtones, d.grading.highlights].iter().enumerate() {
        let h = w.hue.to_radians();
        p[2 * i] = w.sat * h.cos();
        p[2 * i + 1] = w.sat * h.sin();
    }
    for (i, b) in d.mixer.bands().iter().enumerate() {
        p[6 + 3 * i] = b.sat;
        p[6 + 3 * i + 1] = b.lum;
        p[6 + 3 * i + 2] = b.hue;
    }
    p
}

/// `d` with its moved parameters set to `p` (each within its slider's range).
fn with_params(d: &DevelopSettings, p: &[f64; N_PARAM]) -> DevelopSettings {
    let mut d = d.clone();
    let wheel = |w: Wheel, x: f64, y: f64| {
        let sat = x.hypot(y).min(100.0);
        // (no colour: the wheel keeps its hue, so a wheel that is moved back reads as before)
        let hue = if sat < 1e-6 { w.hue } else { y.atan2(x).to_degrees().rem_euclid(360.0) };
        Wheel { hue, sat, lum: w.lum }
    };
    d.grading.shadows = wheel(d.grading.shadows, p[0], p[1]);
    d.grading.midtones = wheel(d.grading.midtones, p[2], p[3]);
    d.grading.highlights = wheel(d.grading.highlights, p[4], p[5]);
    let band = |i: usize| Hsl {
        sat: p[6 + 3 * i].clamp(-100.0, 100.0),
        lum: p[6 + 3 * i + 1].clamp(-100.0, 100.0),
        hue: p[6 + 3 * i + 2].clamp(-100.0, 100.0),
    };
    let m = &mut d.mixer;
    [m.red, m.orange, m.yellow, m.green, m.aqua, m.blue, m.purple, m.magenta] = std::array::from_fn(band);
    d
}

/// Solve `(JᵀJ + RIDGE·I) x = Jᵀ r` (Gaussian elimination with partial pivoting).
fn solve(j: &[[f64; N_PARAM]; N_MEAS], r: &[f64; N_MEAS]) -> [f64; N_PARAM] {
    let mut a = [[0.0; N_PARAM + 1]; N_PARAM];
    for p in 0..N_PARAM {
        for q in 0..N_PARAM {
            a[p][q] = (0..N_MEAS).map(|k| j[k][p] * j[k][q]).sum::<f64>() + if p == q { RIDGE } else { 0.0 };
        }
        a[p][N_PARAM] = (0..N_MEAS).map(|k| j[k][p] * r[k]).sum();
    }
    for col in 0..N_PARAM {
        let pivot = (col..N_PARAM).max_by(|x, y| a[*x][col].abs().total_cmp(&a[*y][col].abs())).unwrap_or(col);
        a.swap(col, pivot);
        let d = a[col][col];
        if d.abs() < 1e-12 {
            continue;
        }
        for row in 0..N_PARAM {
            if row != col {
                let f = a[row][col] / d;
                if f != 0.0 {
                    for c in col..=N_PARAM {
                        a[row][c] -= f * a[col][c];
                    }
                }
            }
        }
    }
    std::array::from_fn(|p| if a[p][p].abs() < 1e-12 { 0.0 } else { a[p][N_PARAM] / a[p][p] })
}

/// Keep the moves modest: a wheel moves at most 30 (of saturation) from where it was, a mixer
/// slider within ±40 (±15 for hue) of where it was.
fn limit(base: &[f64; N_PARAM], p: &mut [f64; N_PARAM]) {
    for i in 0..3 {
        let (dx, dy) = (p[2 * i] - base[2 * i], p[2 * i + 1] - base[2 * i + 1]);
        let m = dx.hypot(dy);
        if m > 30.0 {
            p[2 * i] = base[2 * i] + dx * 30.0 / m;
            p[2 * i + 1] = base[2 * i + 1] + dy * 30.0 / m;
        }
    }
    for i in 0..8 {
        for (k, lim) in [(0, 40.0), (1, 0.0), (2, 15.0)] {
            let at = 6 + 3 * i + k;
            p[at] = p[at].clamp(base[at] - lim, base[at] + lim);
        }
    }
}

/// The colours of `src` developed with `d`.
fn colours(src: &Rgb32f, info: &SourceInfo, d: &DevelopSettings) -> Colours {
    measure(&lightcraft_pipeline::render(src, info, d, &RenderRequest::fit(EDGE, EDGE)).image)
}

/// Settings for `own` (developing `src`) whose colours come as close to `reference` as the wheels
/// and mixer take them, and the residual before and after.
fn fit(src: &Rgb32f, info: &SourceInfo, own: &DevelopSettings, reference: &Colours, amount: f64) -> (DevelopSettings, f64, f64) {
    let base = params(own);
    let start = colours(src, info, own);
    let r0 = residual(reference, &start);
    // each control's effect: the photo rendered with that control nudged
    let mut j = [[0.0; N_PARAM]; N_MEAS];
    for p in 0..N_PARAM {
        // (the mixer's luminance sliders stay: nothing is matched to them)
        if p >= 6 && (p - 6) % 3 == 1 {
            continue;
        }
        let step = if p < 6 { WHEEL_STEP } else { MIXER_STEP };
        let mut nudged = base;
        nudged[p] += step;
        let c = colours(src, info, &with_params(own, &nudged));
        // the change it makes, in the residual's unit (residual(c, start) = c − start)
        let effect = residual(&c, &start);
        for k in 0..N_MEAS {
            j[k][p] = effect[k] / step;
        }
    }
    // the wheels answer for the tone casts only, and each mixer slider for its own colour's
    // measurement only: a wheel never chases a colour, nor a slider a cast; a colour that either
    // photo lacks keeps its sliders
    for (k, row) in j.iter_mut().enumerate() {
        for (q, v) in row.iter_mut().enumerate() {
            // (lightness is left alone: how light a colour is depends on what it is, a dark blue
            // coat or a light blue sky, more than on the look)
            let own = if q < 6 { k < 6 } else { k == q && (q - 6) % 3 != 1 };
            if !own {
                *v = 0.0;
            }
        }
    }
    let (mut p, mut r) = (base, r0);
    // the nearest it got: a step that leads away (the effects are not linear) is not kept, and a
    // photo no step brings nearer stays as it is
    let mut best = (rms(&r0), base);
    // a few steps, each from the photo as the last one left it
    for _ in 0..3 {
        let step = solve(&j, &r);
        for k in 0..N_PARAM {
            p[k] += step[k];
        }
        limit(&base, &mut p);
        r = residual(reference, &colours(src, info, &with_params(own, &p)));
        if rms(&r) < best.0 {
            best = (rms(&r), p);
        }
    }
    let p = best.1;
    let mut out = base;
    for k in 0..N_PARAM {
        out[k] = base[k] + amount * (p[k] - base[k]);
    }
    let d = with_params(own, &out);
    let after = residual(reference, &colours(src, info, &d));
    (d, rms(&r0), rms(&after))
}

fn match_colors(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "develop.matchColors";
    let amount = f64_or(p, "amount", 100.0).clamp(0.0, 100.0) / 100.0;
    let reference = match p.get("from") {
        None | Some(Value::Null) => s.active().ok_or_else(|| bad(C, "no active photo to take the colours from"))?,
        Some(v) => v.as_u64().map(PhotoId).ok_or_else(|| bad(C, "`from` must be a photo id"))?,
    };
    if s.catalog.photo(reference).is_none() {
        return Err(bad(C, format!("no such photo: {}", reference.0)));
    }
    let targets: Vec<PhotoId> = s.targets(p)?.into_iter().filter(|id| *id != reference).collect();
    if let Some(id) = targets.iter().find(|id| s.catalog.photo(**id).is_none()) {
        return Err(bad(C, format!("no such photo: {}", id.0)));
    }
    if targets.is_empty() {
        return Err(bad(C, "select the photos to match as well as the one to take the colours from"));
    }

    let ids: Vec<PhotoId> = std::iter::once(reference).chain(targets.iter().copied()).collect();
    let mut sources = s.sources_now(&ids, SourceLevel::Thumb).into_iter();
    let reference_colours = match sources.next() {
        Some((_, Ok((img, info)))) => {
            let d = s.develop_of(reference).unwrap_or_default();
            colours(&img, &info, &d)
        }
        _ => return Err(bad(C, format!("the pixels of photo {} could not be read", reference.0))),
    };

    let mut fits = Vec::new();
    let mut unread = Vec::new();
    for (id, r) in sources {
        let (Ok((img, info)), Some(own)) = (r, s.develop_of(id)) else {
            unread.push(id.0);
            continue;
        };
        fits.push((id, img, info, own));
    }
    let results: Vec<(PhotoId, DevelopSettings, f64, f64)> = {
        use rayon::prelude::*;
        fits.into_par_iter()
            .map(|(id, img, info, own)| {
                let (d, before, after) = fit(&img, &info, &own, &reference_colours, amount);
                (id, d, before, after)
            })
            .collect()
    };

    let (mut ops, mut matched) = (Vec::new(), Vec::new());
    for (id, d, before, after) in results {
        // (nothing that brings it nearer: the photo keeps its settings)
        if s.develop_of(id).is_some_and(|own| *own == d) {
            matched.push(json!({"id": id.0, "before": before, "after": before}));
            continue;
        }
        matched.push(json!({"id": id.0, "before": before, "after": after}));
        ops.extend(s.develop_op(id, d, LABEL));
    }
    let n = ops.len();
    if n > 0 {
        s.commit(LABEL, Op::Batch { ops })?;
    }
    Ok(json!({"changed": n, "from": reference.0, "matched": matched, "unread": unread}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "develop.matchColors",
        "Match Colors to Active Photo",
        ["Photo", "Color & Retouch"],
        None,
        "{ids?, from?: photo id (default: the active photo), amount?: 0..100 (default 100)} — the other selected photos (or `ids`) take the colours of `from`: the cast of its shadows, midtones and highlights and the saturation and hue of each of its colours, set as their own Color Grading wheels and colour mixer sliders (within 30 of wheel saturation, ±40 mixer saturation, ±15 mixer hue) (exposure, white balance, profile, crop and masks stay); colours one photo has and the other lacks are left alone; one undo step → {changed, from, matched: [{id, before, after}] (how far each photo's colours were from the reference's before and after, OKLab × 100), unread: ids whose pixels could not be read}",
        has_selection,
        match_colors
    )]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A photo's own strong grading is kept: the limit bounds the move, not the wheel.
    #[test]
    fn the_limit_bounds_the_move_and_keeps_a_strong_wheel() {
        let mut base = [0.0; N_PARAM];
        base[0] = 60.0;
        let mut p = base;
        p[0] = 62.0;
        p[1] = 3.0;
        limit(&base, &mut p);
        assert!(p[0].hypot(p[1]) > 55.0, "the wheel keeps its strength: {:?}", &p[..2]);
        let mut far = base;
        far[0] = 200.0;
        limit(&base, &mut far);
        assert!((far[0] - base[0]).abs() <= 30.0 + 1e-9, "a big move is cut to 30: {}", far[0]);
    }
}
