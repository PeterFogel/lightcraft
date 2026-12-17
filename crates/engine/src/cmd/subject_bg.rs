//! Fork: Subject & Background: lighten or darken the photo's subject and its background with three
//! sliders (Subject, Background, and Separation, which moves both at once in opposite directions).
//!
//! The subject is the people in the photo, from the matte model ([`crate::depth::cached_matte`]): the
//! person the user clicked or the camera focused on, else the prominent ones. The depth map then
//! leaves out what the matte takes in far behind them. Without a person (or without the matte model)
//! the subject is a depth band: the depth where the camera focused (or where the user clicked),
//! widened to the valleys of the depth histogram around it. A photo without a clear subject (the band
//! covering most of the frame: a landscape) gets its near part instead, and says so.
//!
//! The effect renders through two ordinary masks the engine keeps ([`sync`], from
//! [`Session::develop_op`](crate::Session::develop_op)): "Subject (Auto)", the people (a segmentation)
//! or a Depth Range of that band, and "Background (Auto)", the same area inverted, so every pixel is exactly one part subject and the
//! rest background. The sliders' values ([`DevelopSettings::subject_bg`]) are the truth; each edit moves
//! the two masks' Exposure, Highlights, Shadows, Contrast and Saturation by the change its values make,
//! so anything else the user sets on those masks in Masking (or a tweak of those same fields there) is
//! kept. Deleting one of the masks zeroes its slider (and Separation).
//!
//! Lightening is not plain exposure (skin highlights would clip): a little Highlights recovery and
//! Shadows lift go with it; darkening also adds a touch of contrast and takes a little saturation, so a
//! dimmed background stays clear rather than going grey and muddy. Separation is asymmetric: darkening
//! the surround reads as natural light where lifting the subject as much would look pasted on.

use lightcraft_catalog::PhotoId;
use lightcraft_develop::{DevelopSettings, LocalAdjustments, Mask, MaskComponent, MaskOp, MaskShape, SegMask, SubjectBackground};
use lightcraft_geom::Point;
use serde_json::{Value, json};

use super::{CommandSpec, bad, cmd, has_active, has_selection};
use crate::{Result, Session};

const SUBJECT: &str = SubjectBackground::SUBJECT_MASK;
const BACKGROUND: &str = SubjectBackground::BACKGROUND_MASK;
/// Refine Edges on the two masks: the depth grid is coarse (a cell is ~16 px of a 6K photo), so the
/// edge snaps to the photo's.
const REFINE: f64 = 50.0;
/// The falloff on each side of the subject's band (depth units).
const FEATHER: f64 = 0.03;
/// Separation's share of the subject's and the background's strength (subject +0.35 EV, background −0.6 EV at 100).
const SEP_SUBJECT: f64 = 0.5;
const SEP_BACKGROUND: f64 = 0.75;
/// The most a part's strength reaches with its slider and Separation together (1 = one slider at 100).
const MAX_STRENGTH: f64 = 1.25;
/// A band covering more of the frame than this is no subject (a landscape focused on its middle).
const MAX_COVER: f64 = 0.7;

/// The managed fields of a mask's adjustments: Exposure, Highlights, Shadows, Contrast, Saturation.
type Fields = [f64; 5];

/// How a part at strength `k` (−1.25..1.25; above 0 lighter) is adjusted.
fn fields(k: f64) -> Fields {
    let k = k.clamp(-MAX_STRENGTH, MAX_STRENGTH);
    if k >= 0.0 {
        [0.7 * k, -30.0 * k, 15.0 * k, 0.0, 0.0]
    } else {
        let k = -k;
        [-0.8 * k, -20.0 * k, 0.0, 8.0 * k, -8.0 * k]
    }
}

/// The subject's and the background's strengths for these slider values.
fn strengths(v: &SubjectBackground) -> (f64, f64) {
    ((v.subject + SEP_SUBJECT * v.separation) / 100.0, (v.background - SEP_BACKGROUND * v.separation) / 100.0)
}

fn add(a: &mut LocalAdjustments, f: Fields, sign: f64) {
    a.exposure = (a.exposure + sign * f[0]).clamp(-5.0, 5.0);
    a.highlights = (a.highlights + sign * f[1]).clamp(-100.0, 100.0);
    a.shadows = (a.shadows + sign * f[2]).clamp(-100.0, 100.0);
    a.contrast = (a.contrast + sign * f[3]).clamp(-100.0, 100.0);
    a.saturation = (a.saturation + sign * f[4]).clamp(-100.0, 100.0);
}

/// Where the subject is: what the user clicked, else where the camera focused, else the photo's near part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Source {
    /// The people the matte model sees.
    Person,
    Point,
    Camera,
    /// The depth the photo is sharpest at ([`crate::depth::sharpest_depth`]).
    Sharp,
    Near,
}

impl Source {
    fn name(self) -> &'static str {
        match self {
            Source::Person => "person",
            Source::Point => "point",
            Source::Camera => "camera",
            Source::Sharp => "sharp",
            Source::Near => "near",
        }
    }
}

/// How far the subject's band reaches from the focus at most, each way (depth units).
const MAX_REACH: f64 = 0.15;

/// The subject's depth band (`lo`, `hi`) in `map` around the depth `focus` (0 nearest … 1 farthest): the
/// histogram of the map's depths walked out from the focus to where it falls under a quarter of the
/// focus's own height (a valley between the subject and what is in front of or behind it), at most
/// [`MAX_REACH`] each way. `None` when there is no subject at that depth: the band would cover most of
/// the frame (a landscape).
pub(crate) fn band(map: &SegMask, focus: f64) -> Option<(f64, f64)> {
    const BINS: usize = 64;
    let logits = map.logits()?;
    if logits.is_empty() || !focus.is_finite() {
        return None;
    }
    let mut hist = [0f64; BINS];
    for l in &logits {
        hist[((SegMask::depth_of(*l) * BINS as f32) as usize).min(BINS - 1)] += 1.0;
    }
    // smoothed over three bins, so one empty bin is no valley
    let smooth: Vec<f64> = (0..BINS).map(|i| (hist[i.saturating_sub(1)] + hist[i] + hist[(i + 1).min(BINS - 1)]) / 3.0).collect();
    let at = ((focus.clamp(0.0, 1.0) * BINS as f64) as usize).min(BINS - 1);
    let reach = (MAX_REACH * BINS as f64).ceil() as usize;
    // the height to fall under: a quarter of the highest bin near the focus (the subject's own peak)
    let peak = smooth[at.saturating_sub(2)..=(at + 2).min(BINS - 1)].iter().copied().fold(0.0, f64::max);
    let floor = 0.25 * peak;
    let mut lo = at;
    while lo > 0 && lo + reach > at && smooth[lo - 1] >= floor {
        lo -= 1;
    }
    let top = (at + reach).min(BINS);
    let mut hi = at + 1;
    while hi < top && smooth[hi] >= floor {
        hi += 1;
    }
    let (mut lo, mut hi) = (lo as f64 / BINS as f64, hi as f64 / BINS as f64);
    // at least a little depth on each side of the focus, and the nearest edge reaches the front
    lo = lo.min(focus - 0.02).max(0.0);
    hi = hi.max(focus + 0.02).min(1.0);
    if lo < 0.03 {
        lo = 0.0;
    }
    let cover = logits.iter().filter(|l| (lo as f32..=hi as f32).contains(&SegMask::depth_of(**l))).count() as f64 / logits.len() as f64;
    (cover <= MAX_COVER).then_some((lo, hi))
}

/// Where photo `id`'s camera focused, on the upright, uncropped photo (normalized).
fn camera_focus(s: &Session, id: PhotoId, d: &DevelopSettings) -> Option<Point> {
    let f = s.catalog.photo(id)?.meta.focus.clone()?;
    let r = d.orientation.map_norm_rect(f.rect);
    Some(Point::new((r.x0 + r.x1) / 2.0, (r.y0 + r.y1) / 2.0))
}

/// The Subject mask's component for photo `id`: the people of its `matte` (the one clicked at `point`
/// or under the camera's focus, else the prominent ones), else from its depth map `map` the band at
/// `point`, else at the camera's focus, else at the sharpest depth, else the photo's near part.
pub(crate) fn subject_shape(
    s: &Session,
    id: PhotoId,
    d: &DevelopSettings,
    map: &SegMask,
    matte: Option<&SegMask>,
    point: Option<Point>,
    sharp: Option<f64>,
) -> (MaskShape, Source) {
    if let Some(seg) = matte.and_then(|m| people(m, map, point, camera_focus(s, id, d))) {
        return (MaskShape::Object { hint: vec![], exclude: vec![], seg: Some(seg), detail: vec![], edge: 0.0 }, Source::Person);
    }
    let picked = point.and_then(|p| Some((crate::depth::depth_at(map, p)?, Source::Point)));
    let focus =
        picked.or_else(|| Some((crate::depth::depth_at(map, camera_focus(s, id, d)?)?, Source::Camera))).or_else(|| Some((sharp?, Source::Sharp)));
    let (lo, hi, from) = match focus.and_then(|(f, from)| Some((band(map, f)?, from))) {
        Some(((lo, hi), from)) => (lo, hi, from),
        None => (0.0, crate::depth::split(map), Source::Near),
    };
    (MaskShape::DepthRange { lo, hi, feather: FEATHER, depth: Some(map.clone()) }, from)
}

/// Least share of the frame the people cover to count as a subject.
const MIN_PEOPLE: f64 = 0.01;
/// Most of the frame the matte may cover before it is not trusted (it took in the scene).
const MAX_PEOPLE: f64 = 0.85;
/// People this large beside the largest one are subjects too (a group), unless one was picked.
const GROUP_SHARE: f64 = 0.3;
/// How far the kept area reaches past the chosen people's solid part (grid cells), for soft hair.
const GROW: usize = 4;
/// How far behind the people's own depths (their 95th percentile) the matte is still believed.
const BEHIND: f32 = 0.1;

/// The people of `matte` (logits over the photo: high on people) as the subject's segmentation: the
/// person at `point` (a click: `None` when it is not on a person), else the one at the camera's
/// `focus`, else the largest and those about as large; what the matte takes in far behind them in the
/// depth `map` is left out. `None` when the matte holds no person (or the whole scene).
pub(crate) fn people(matte: &SegMask, map: &SegMask, point: Option<Point>, focus: Option<Point>) -> Option<SegMask> {
    let side = matte.side as usize;
    let logits = matte.logits()?;
    let depth = map.logits()?;
    let dside = map.side as usize;
    if side < 8 || logits.len() != side * side || dside == 0 || depth.len() != dside * dside {
        return None;
    }
    let alpha: Vec<f32> = logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect();
    let solid: Vec<bool> = alpha.iter().map(|a| *a > 0.5).collect();
    let share = solid.iter().filter(|v| **v).count() as f64 / solid.len() as f64;
    if !(MIN_PEOPLE..=MAX_PEOPLE).contains(&share) {
        return None;
    }
    // connected parts of the solid matte
    let mut label = vec![0u32; side * side];
    let mut sizes = vec![0usize];
    for start in 0..side * side {
        if !solid[start] || label[start] != 0 {
            continue;
        }
        let l = sizes.len() as u32;
        let mut stack = vec![start];
        label[start] = l;
        let mut n = 0;
        while let Some(i) = stack.pop() {
            n += 1;
            let (x, y) = (i % side, i / side);
            let near = [(x > 0).then(|| i - 1), (x + 1 < side).then(|| i + 1), (y > 0).then(|| i - side), (y + 1 < side).then(|| i + side)];
            for j in near.into_iter().flatten() {
                if solid[j] && label[j] == 0 {
                    label[j] = l;
                    stack.push(j);
                }
            }
        }
        sizes.push(n);
    }
    let cell = |p: Point| {
        let at = |v: f64| ((v.clamp(0.0, 1.0) * side as f64) as usize).min(side - 1);
        at(p.y) * side + at(p.x)
    };
    // a part under the point, grown a little (a click on a hair's edge still means that person)
    let under = |p: Point| -> Option<u32> {
        let c = cell(p);
        let (cx, cy) = ((c % side) as isize, (c / side) as isize);
        let r = (side / 64).max(1) as isize;
        (-r..=r).flat_map(|dy| (-r..=r).map(move |dx| (cx + dx, cy + dy))).find_map(|(x, y)| {
            (x >= 0 && y >= 0 && x < side as isize && y < side as isize).then(|| label[y as usize * side + x as usize]).filter(|l| *l != 0)
        })
    };
    let largest = sizes.iter().copied().max().unwrap_or(0);
    let chosen: Vec<u32> = match point {
        Some(p) => vec![under(p)?],
        None => match focus.and_then(under) {
            Some(l) => vec![l],
            None => (1..sizes.len() as u32).filter(|l| sizes[*l as usize] as f64 >= GROUP_SHARE * largest as f64).collect(),
        },
    };
    let keep: Vec<bool> = label.iter().map(|l| *l != 0 && chosen.contains(l)).collect();
    // depth at a matte cell
    let depth_at = |i: usize| {
        let (x, y) = (i % side, i / side);
        let dx = ((x * dside) / side).min(dside - 1);
        let dy = ((y * dside) / side).min(dside - 1);
        SegMask::depth_of(depth[dy * dside + dx])
    };
    let mut theirs: Vec<f32> = (0..side * side).filter(|i| keep[*i]).map(depth_at).collect();
    if theirs.is_empty() {
        return None;
    }
    theirs.sort_by(f32::total_cmp);
    let limit = theirs[((theirs.len() - 1) as f32 * 0.95) as usize] + BEHIND;
    let grown = grow(&keep, side, GROW);
    let mut ahead: Vec<f32> = (0..side * side).map(|i| if depth_at(i) <= limit { 1.0 } else { 0.0 }).collect();
    ahead = soften(&soften(&ahead, side, 2), side, 2);
    let out: Vec<f32> = (0..side * side)
        .map(|i| {
            let a = (alpha[i] * if grown[i] { 1.0 } else { 0.0 } * ahead[i]).clamp(1e-4, 1.0 - 1e-4);
            (a / (1.0 - a)).ln().clamp(-15.0, 15.0)
        })
        .collect();
    Some(SegMask::from_logits(side, &out))
}

/// `on` (a `side × side` grid) grown by `r` cells (a square).
fn grow(on: &[bool], side: usize, r: usize) -> Vec<bool> {
    let pass = |src: &[bool], horizontal: bool| -> Vec<bool> {
        (0..side * side)
            .map(|i| {
                let (x, y) = (i % side, i / side);
                let c = if horizontal { x } else { y };
                (c.saturating_sub(r)..=(c + r).min(side - 1)).any(|k| if horizontal { src[y * side + k] } else { src[k * side + x] })
            })
            .collect()
    };
    pass(&pass(on, true), false)
}

/// `v` (a `side × side` grid) averaged over a square of radius `r`.
fn soften(v: &[f32], side: usize, r: usize) -> Vec<f32> {
    let pass = |src: &[f32], horizontal: bool| -> Vec<f32> {
        (0..side * side)
            .map(|i| {
                let (x, y) = (i % side, i / side);
                let c = if horizontal { x } else { y };
                let range = c.saturating_sub(r)..=(c + r).min(side - 1);
                let n = range.clone().count() as f32;
                range.map(|k| if horizontal { src[y * side + k] } else { src[k * side + x] }).sum::<f32>() / n
            })
            .collect()
    };
    pass(&pass(v, true), false)
}

fn one(shape: MaskShape) -> MaskComponent {
    MaskComponent { name: None, op: MaskOp::Add, invert: false, shape }
}

/// Keep the two masks in step with the settings' values (called for every edit of a photo, with its
/// settings `before` the edit, and `fresh`, which works the Subject's shape out from the photo's own
/// depth map without running the model, when the photo has one):
/// - a deleted mask zeroes its slider and Separation;
/// - values set on a photo without the masks (a paste, Auto Sync) create them, when its depth is known;
/// - a Subject mask brought in from another photo (its depth map is not this photo's) is worked out again;
/// - the Background mask is the Subject's area inverted;
/// - the masks' managed fields move by the change the values make.
pub(crate) fn sync(d: &mut DevelopSettings, before: Option<&DevelopSettings>, fresh: impl FnOnce(&DevelopSettings) -> Option<MaskShape>) {
    let had = |name: &str| before.is_some_and(|b| b.masks.iter().any(|m| m.name == name));
    let has = |d: &DevelopSettings, name: &str| d.masks.iter().any(|m| m.name == name);
    let old = before.map(|b| b.subject_bg).unwrap_or_default();
    // a mask the user deleted takes its slider (and Separation, which moves both) with it
    if had(SUBJECT) && !has(d, SUBJECT) {
        d.subject_bg.subject = 0.0;
        d.subject_bg.separation = 0.0;
    }
    if had(BACKGROUND) && !has(d, BACKGROUND) {
        d.subject_bg.background = 0.0;
        d.subject_bg.separation = 0.0;
    }
    let new = d.subject_bg;
    let (os, ob) = strengths(&old);
    let (ns, nb) = strengths(&new);
    // the subject's shape: worked out for a mask brought in from elsewhere (its map may be another
    // photo's), or for values set on a photo that never had the masks
    let brought = has(d, SUBJECT) && !had(SUBJECT);
    let needed = !has(d, SUBJECT) && !had(SUBJECT) && (ns != 0.0 || nb != 0.0);
    let mut created = [false; 2];
    if (brought || needed)
        && let Some(shape) = fresh(d)
    {
        match d.masks.iter_mut().find(|m| m.name == SUBJECT) {
            Some(m) => {
                // another photo's subject (one of this photo's, as an undo brings back, is kept)
                if m.components.first().map(|c| &c.shape) != Some(&shape) {
                    m.components = vec![one(shape)];
                }
            }
            None => {
                let id = d.next_mask_id();
                d.masks.push(Mask { id, name: SUBJECT.into(), components: vec![one(shape)], refine: REFINE, ..Default::default() });
                created[0] = true;
            }
        }
    }
    let Some(subject) = d.masks.iter().find(|m| m.name == SUBJECT).cloned() else { return };
    if !has(d, BACKGROUND) && !had(BACKGROUND) && (created[0] || nb != 0.0) {
        let id = d.next_mask_id();
        d.masks.push(Mask { id, name: BACKGROUND.into(), ..Default::default() });
        created[1] = true;
    }
    // the background: the subject's area inverted, always (a brush that refines the subject refines both)
    if let Some(b) = d.masks.iter_mut().find(|m| m.name == BACKGROUND) {
        b.components = subject.components.clone();
        b.invert = !subject.invert;
        b.refine = subject.refine;
        b.on_photo = subject.on_photo;
    }
    // the values' change, on each mask: a new mask takes the values whole, one brought in already
    // carries them (from its photo, an undo, a paste)
    for (i, name, o, n) in [(0, SUBJECT, os, ns), (1, BACKGROUND, ob, nb)] {
        let brought_in = has(d, name) && !had(name) && !created[i];
        let Some(m) = d.masks.iter_mut().find(|m| m.name == name) else { continue };
        if created[i] {
            add(&mut m.adjust, fields(n), 1.0);
        } else if !brought_in && o != n {
            add(&mut m.adjust, fields(o), -1.0);
            add(&mut m.adjust, fields(n), 1.0);
        }
    }
}

/// Work out photo `id`'s subject from its depth map (the depth model computes it once, then the library
/// keeps it) and create or re-aim the two masks; then set any values given.
fn find(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "subjectBg.find";
    let point = match p.get("point") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let xy = v.as_array().and_then(|a| Some(Point::new(a.first()?.as_f64()?, a.get(1)?.as_f64()?)));
            Some(xy.filter(|q| q.x.is_finite() && q.y.is_finite()).ok_or_else(|| bad(C, "`point` must be [x, y]"))?)
        }
    };
    let num = |k: &str| p.get(k).and_then(Value::as_f64).filter(|v| v.is_finite()).map(|v| v.clamp(-100.0, 100.0));
    let (subject, background, separation) = (num("subject"), num("background"), num("separation"));
    let ids = s.targets(p)?;
    if ids.is_empty() {
        return Err(bad(C, "no photo selected"));
    }
    let mut ops = Vec::new();
    let mut found = Vec::new();
    for id in ids {
        let Some(own) = s.develop_of(id) else { return Err(bad(C, format!("no such photo: {}", id.0))) };
        let mut map = crate::depth::depth_map(s, id)?;
        // the matte and where the photo is sharpest go with a map the model works out (and the library
        // keeps); one taken from a mask has neither
        let mut sharp = crate::depth::cached_focus(s, id);
        let mut matte = crate::depth::cached_matte(s, id);
        let want_matte = matte.is_none() && crate::depth::matte_installed(s);
        let want_sharp = point.is_none() && sharp.is_none() && camera_focus(s, id, &own).is_none();
        if (want_matte || want_sharp) && crate::depth::installed(s) {
            let c = crate::depth::compute(s, id)?;
            crate::depth::remember(s, id, &c);
            (map, sharp, matte) = (c.map, c.focus, c.matte);
        }
        let mut d = (*own).clone();
        let (shape, from) = subject_shape(s, id, &d, &map, matte.as_ref(), point, sharp);
        let (lo, hi) = match &shape {
            MaskShape::DepthRange { lo, hi, .. } => (*lo, *hi),
            _ => (0.0, 0.0),
        };
        match d.masks.iter_mut().find(|m| m.name == SUBJECT) {
            Some(m) => m.components = vec![one(shape)],
            None => {
                let mid = d.next_mask_id();
                d.masks.push(Mask { id: mid, name: SUBJECT.into(), components: vec![one(shape)], refine: REFINE, ..Default::default() });
            }
        }
        if !d.masks.iter().any(|m| m.name == BACKGROUND) {
            let mid = d.next_mask_id();
            d.masks.push(Mask { id: mid, name: BACKGROUND.into(), ..Default::default() });
        }
        if let Some(v) = subject {
            d.subject_bg.subject = v;
        }
        if let Some(v) = background {
            d.subject_bg.background = v;
        }
        if let Some(v) = separation {
            d.subject_bg.separation = v;
        }
        // a new pair takes the values whole ([`sync`] leaves masks an edit brings in as they are)
        if !own.masks.iter().any(|m| m.name == SUBJECT) {
            let (ks, kb) = strengths(&d.subject_bg);
            for (name, k) in [(SUBJECT, ks), (BACKGROUND, kb)] {
                if let Some(m) = d.masks.iter_mut().find(|m| m.name == name) {
                    m.adjust = LocalAdjustments::default();
                    add(&mut m.adjust, fields(k), 1.0);
                }
            }
        }
        d.set_section_enabled("subjectBg", true);
        found.push(json!({"id": id.0, "from": from.name(), "depths": [lo, hi]}));
        ops.extend(s.develop_op(id, d, "Find Subject"));
    }
    let n = ops.len();
    if n > 0 {
        s.commit("Find Subject", lightcraft_catalog::Op::Batch { ops })?;
    }
    Ok(json!({"changed": n, "photos": found}))
}

/// A Depth Range component picked at a depth: the band [`band`] finds around it, else (in the far part)
/// the whole far part, else ±0.05 around it.
fn picked_range(map: &SegMask, depth: f64) -> (f64, f64) {
    match band(map, depth) {
        Some(b) => b,
        // in the far part: all of it from where the near part ends
        None if depth > crate::depth::split(map) => (crate::depth::split(map) - 0.02, 1.0),
        None => ((depth - 0.05).max(0.0), (depth + 0.05).min(1.0)),
    }
}

/// Pick Depth: the selected mask's Depth Range takes the depths at the point clicked.
fn depth_pick(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "mask.depthPick";
    let id = s.active().ok_or_else(|| bad(C, "no active photo"))?;
    let point = p
        .get("point")
        .and_then(Value::as_array)
        .and_then(|a| Some(Point::new(a.first()?.as_f64()?, a.get(1)?.as_f64()?)))
        .filter(|q| q.x.is_finite() && q.y.is_finite())
        .ok_or_else(|| bad(C, "`point` must be [x, y]"))?;
    let extend = p.get("extend").and_then(Value::as_bool).unwrap_or(false);
    let mid = match p.get("mask").and_then(Value::as_u64) {
        Some(m) => u32::try_from(m).map_err(|_| bad(C, "no such mask"))?,
        None => s.active_mask.ok_or_else(|| bad(C, "no mask selected"))?,
    };
    let mut d = (*s.develop_of(id).unwrap_or_default()).clone();
    let m = d.masks.iter_mut().find(|m| m.id == mid).ok_or_else(|| bad(C, "no such mask"))?;
    let want = p.get("component").and_then(Value::as_u64).map(|c| c as usize);
    let (at, comp) = m
        .components
        .iter_mut()
        .enumerate()
        .find(|(i, c)| want.is_none_or(|w| w == *i) && matches!(c.shape, MaskShape::DepthRange { depth: Some(_), .. }))
        .ok_or_else(|| bad(C, "the mask has no Depth Range with a depth map"))?;
    let MaskShape::DepthRange { lo, hi, feather, depth: Some(map) } = &comp.shape else {
        return Err(bad(C, "the mask has no Depth Range with a depth map"));
    };
    let depth = crate::depth::depth_at(map, point).ok_or_else(|| bad(C, "no depth at that point"))?;
    let (plo, phi) = picked_range(map, depth);
    let (nlo, nhi) = if extend { (lo.min(plo), hi.max(phi)) } else { (plo, phi) };
    comp.shape = MaskShape::DepthRange { lo: nlo, hi: nhi, feather: *feather, depth: Some(map.clone()) };
    s.set_develop(id, d, "Pick Depth")?;
    Ok(json!({"component": at, "depth": depth, "lo": nlo, "hi": nhi}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "mask.depthPick",
            "Pick Depth",
            [],
            None,
            "{point: [x,y], extend?: bool, mask?: id, component?: index} — the selected mask's (or `mask`'s) Depth Range takes the depths at `point` (normalized, on the upright uncropped photo): the band of the depth map around the depth there (to the valleys of its depth histogram), or ±0.05 around it; `extend` widens the current range to include it instead → {component, depth, lo, hi}",
            has_active,
            depth_pick
        ),
        cmd!(
            "subjectBg.find",
            "Find Subject",
            ["Photo", "Color & Retouch"],
            None,
            "{ids?, point?: [x,y], subject?, background?, separation?: −100..100} — Subject & Background: finds the photo's subject: the people the matte model sees (the person at `point`, normalized on the upright uncropped photo, or under the camera's focus, else the prominent ones; what the matte takes in far behind them in the depth map is left out), else in the depth map the band at `point`, else where the camera focused (when the file records it), else the depth the photo is sharpest at, else the photo's near part (also when the band would cover most of the frame: no clear subject). The models run once a photo, then the library keeps their results. Creates or re-aims the masks \"Subject (Auto)\" (Refine Edges 50) and \"Background (Auto)\" (the same area inverted), editable in Masking for any adjustment, and sets the values given; the sliders `subjectBg.subject`, `subjectBg.background` and `subjectBg.separation` (develop.set) then lighten (above 0) or darken each part (Exposure with Highlights/Shadows, and when darkening a little Contrast and less Saturation; Separation moves the subject up by half and the background down by three quarters of its amount). Needs the depth model (`depth.model.download`, which also fetches the matte model) unless the photo's depth map is known; one undo step → {changed, photos: [{id, from: \"person\"|\"point\"|\"camera\"|\"sharp\"|\"near\", depths: [lo, hi] (the depth band; [0, 0] for people)}]}",
            has_selection,
            find
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A depth map: the left `1/part` of each row at `near`, the rest at `far` (with a little spread).
    fn split_map(near: f32, far: f32, part: usize) -> SegMask {
        let side = 64;
        let depths: Vec<f32> = (0..side * side)
            .map(|i| {
                let (x, y) = (i % side, i / side);
                let jitter = ((x * 7 + y * 13) % 5) as f32 * 0.004;
                if x < side / part { near + jitter } else { far + jitter }
            })
            .collect();
        SegMask::from_depth(side, &depths)
    }

    /// The left third near, the rest far.
    fn map(near: f32, far: f32) -> SegMask {
        split_map(near, far, 3)
    }

    fn mask(name: &str) -> Mask {
        Mask {
            id: 1,
            name: name.into(),
            components: vec![one(MaskShape::DepthRange { lo: 0.0, hi: 0.4, feather: FEATHER, depth: Some(map(0.2, 0.8)) })],
            ..Default::default()
        }
    }

    #[test]
    fn the_band_holds_the_focus_and_leaves_the_background_out() {
        let m = map(0.2, 0.8);
        let (lo, hi) = band(&m, 0.21).expect("a subject at the focus");
        assert!(lo <= 0.21 && hi >= 0.22, "the focus is inside: {lo}..{hi}");
        assert!(hi < 0.6, "the far part is outside: {lo}..{hi}");
        let (lo, _) = band(&m, 0.81).map_or((1.0, 1.0), |b| b);
        assert!(lo > 0.3 || band(&m, 0.81).is_none(), "focused on the far part: the near part is not the subject");
    }

    #[test]
    fn a_band_over_most_of_the_frame_is_no_subject() {
        // five sixths far, focused on it: a landscape, no subject
        assert!(band(&split_map(0.2, 0.75, 6), 0.76).is_none());
    }

    #[test]
    fn lightening_holds_back_highlights_and_darkening_keeps_colour_clear() {
        let up = fields(1.0);
        assert!(up[0] > 0.0 && up[1] < 0.0, "lighter, highlights held: {up:?}");
        let down = fields(-1.0);
        assert!(down[0] < 0.0 && down[3] > 0.0 && down[4] < 0.0, "darker, a little contrast, less saturation: {down:?}");
        assert_eq!(fields(0.0), [0.0; 5].map(|v: f64| v.abs()), "no change at 0");
    }

    #[test]
    fn separation_lightens_the_subject_and_darkens_the_background() {
        let (s, b) = strengths(&SubjectBackground { separation: 60.0, ..Default::default() });
        assert!(s > 0.0 && b < 0.0);
        assert!(b.abs() > s.abs(), "the surround moves more than the subject");
    }

    fn with_pair(v: SubjectBackground) -> DevelopSettings {
        let mut d = DevelopSettings::default();
        d.masks.push(mask(SUBJECT));
        let mut b = mask(BACKGROUND);
        b.id = 2;
        b.invert = true;
        d.masks.push(b);
        d.subject_bg = v;
        let (s, bg) = strengths(&v);
        add(&mut d.masks[0].adjust, fields(s), 1.0);
        add(&mut d.masks[1].adjust, fields(bg), 1.0);
        d
    }

    #[test]
    fn a_slider_moves_its_mask_and_keeps_what_the_user_set_there() {
        let before = with_pair(SubjectBackground { background: -40.0, ..Default::default() });
        let mut d = before.clone();
        d.masks[1].adjust.temp = 12.0; // set by the user in Masking
        let darker = d.masks[1].adjust.exposure;
        d.subject_bg.background = -80.0;
        sync(&mut d, Some(&before), |_| None);
        assert!(d.masks[1].adjust.exposure < darker, "darker background");
        assert_eq!(d.masks[1].adjust.temp, 12.0, "the user's own adjustment stays");
        assert_eq!(d.masks[0].adjust, before.masks[0].adjust, "the subject is untouched");
        // back to 0: no effect left from the slider
        let before = d.clone();
        d.subject_bg.background = 0.0;
        sync(&mut d, Some(&before), |_| None);
        assert!(d.masks[1].adjust.exposure.abs() < 1e-9);
    }

    #[test]
    fn deleting_a_mask_zeroes_its_slider() {
        let before = with_pair(SubjectBackground { subject: 30.0, separation: 20.0, background: -10.0 });
        let mut d = before.clone();
        d.masks.retain(|m| m.name != SUBJECT);
        sync(&mut d, Some(&before), |_| None);
        assert_eq!(d.subject_bg.subject, 0.0);
        assert_eq!(d.subject_bg.separation, 0.0, "Separation moved the deleted part too");
        assert_eq!(d.subject_bg.background, -10.0);
    }

    #[test]
    fn values_pasted_onto_a_photo_with_a_known_depth_create_the_masks() {
        let before = DevelopSettings::default();
        let mut d = before.clone();
        d.subject_bg.separation = 50.0;
        let m = map(0.3, 0.9);
        sync(&mut d, Some(&before), |_| Some(MaskShape::DepthRange { lo: 0.0, hi: 0.4, feather: FEATHER, depth: Some(m.clone()) }));
        let s = d.masks.iter().find(|m| m.name == SUBJECT).expect("subject");
        let b = d.masks.iter().find(|m| m.name == BACKGROUND).expect("background");
        assert!(s.adjust.exposure > 0.0 && b.adjust.exposure < 0.0);
        assert_eq!(b.components, s.components, "the background is the subject's area…");
        assert!(b.invert != s.invert, "…inverted");
    }

    #[test]
    fn a_subject_mask_from_another_photo_is_worked_out_again() {
        let before = DevelopSettings::default();
        let mut d = with_pair(SubjectBackground { subject: 20.0, ..Default::default() });
        let exposure = d.masks[0].adjust.exposure;
        let own = map(0.1, 0.6);
        let shape = MaskShape::DepthRange { lo: 0.0, hi: 0.3, feather: FEATHER, depth: Some(own.clone()) };
        sync(&mut d, Some(&before), |_| Some(shape.clone()));
        assert_eq!(d.masks[0].components[0].shape, shape, "this photo's own subject");
        assert_eq!(d.masks[1].components, d.masks[0].components);
        assert!((d.masks[0].adjust.exposure - exposure).abs() < 1e-9, "the values it came with are kept, not added again");
    }

    /// A matte grid (`side`²) with two people, a big one on the left and a small one on the right.
    fn two_people(side: usize) -> SegMask {
        let logits: Vec<f32> = (0..side * side)
            .map(|i| {
                let (x, y) = (i % side, i / side);
                let big = (side / 8..side * 3 / 8).contains(&x) && y > side / 4;
                let small = (side * 3 / 4..side * 7 / 8).contains(&x) && y > side / 2;
                if big || small { 8.0 } else { -8.0 }
            })
            .collect();
        SegMask::from_logits(side, &logits)
    }

    fn covered(seg: &SegMask, x: f64, y: f64) -> bool {
        let side = seg.side as usize;
        let l = seg.logits().expect("logits");
        l[((y * side as f64) as usize).min(side - 1) * side + ((x * side as f64) as usize).min(side - 1)] > 0.0
    }

    #[test]
    fn the_person_clicked_is_the_subject_and_a_click_beside_the_people_is_not_one() {
        let m = two_people(64);
        let depth = map(0.3, 0.9);
        let seg = people(&m, &depth, Some(Point::new(0.8, 0.8)), None).expect("the small person");
        assert!(covered(&seg, 0.8, 0.8) && !covered(&seg, 0.25, 0.6), "only the one clicked");
        assert!(people(&m, &depth, Some(Point::new(0.55, 0.1)), None).is_none(), "nobody there: the depth decides");
        let all = people(&m, &depth, None, None).expect("people");
        assert!(covered(&all, 0.25, 0.6), "without a click the largest is in");
    }

    #[test]
    fn what_the_matte_takes_in_far_behind_the_people_is_left_out() {
        let side = 128;
        // a person on the left half, and the matte also takes in a strip of the far wall beside their arm
        let logits: Vec<f32> = (0..side * side)
            .map(|i| {
                let (x, y) = (i % side, i / side);
                if (x < side / 2 && y > side / 4) || (x < side / 2 + 8 && y > side * 3 / 4) { 8.0 } else { -8.0 }
            })
            .collect();
        let m = SegMask::from_logits(side, &logits);
        let depths: Vec<f32> = (0..side * side).map(|i| if (i % side) < side / 2 { 0.3 } else { 0.95 }).collect();
        let d = SegMask::from_depth(side, &depths);
        let seg = people(&m, &d, None, None).expect("a person");
        assert!(covered(&seg, 0.2, 0.6));
        assert!(!covered(&seg, 0.54, 0.9), "the far part is not the subject");
    }

    #[test]
    fn a_matte_of_nobody_or_of_everything_is_no_subject() {
        let depth = map(0.3, 0.9);
        assert!(people(&SegMask::from_logits(32, &vec![-8.0; 32 * 32]), &depth, None, None).is_none());
        assert!(people(&SegMask::from_logits(32, &vec![8.0; 32 * 32]), &depth, None, None).is_none());
    }
}
