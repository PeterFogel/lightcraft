//! Patches of the photo arranged after a drawing: the hole of a Rebuild spot gets real pixels from
//! the rest of its box. A first round picks each patch because its blurred look matches the blurred
//! drawing there; later rounds match whole patches of that estimate at a finer look, the hole's own
//! pixels included, so neighbouring patches come to agree and the leaves, bricks or grain read as
//! one surface instead of a collage (PatchMatch: C. Barnes, E. Shechtman, A. Finkelstein,
//! D. B. Goldman, *PatchMatch: A Randomized Correspondence Algorithm for Structural Image
//! Editing*, SIGGRAPH 2009: random start, propagation from neighbours, shrinking random search).
//! The drawing decides what goes where, the photo gives the texture; the result's coarse tones are
//! then matched to the drawing. Deterministic (a fixed-seed hash RNG).

use lightcraft_raster::Rgb32f;

/// Patch radius.
const PATCH: i32 = 4;
/// The result keeps the drawing's tones blurred by this many times the look's blur.
const ANCHOR: f32 = 4.0;
/// Rounds at the photo's full sharpness, and how much a hole pixel's estimate counts in a match
/// there (a pixel of the photo counts 1).
const SHARP_ROUNDS: usize = 6;
const HOLE_TRUST: f32 = 0.3;
/// Votes come from the patches of this many neighbours each way.
const VOTE: i32 = 1;

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn blur(img: &[[f32; 3]], w: usize, h: usize, sigma: f32) -> Vec<[f32; 3]> {
    lightcraft_raster::blur::gaussian(&Rgb32f { width: w, height: h, data: img.to_vec() }, sigma).data
}

/// `tgt` (`w × h`) with its `hole` filled from patches of the rest, arranged after `drawn` (the
/// picture wanted in the hole, coarse; outside the hole it is ignored). `sigma` is the blur (px) at
/// which the two are compared, about the size of the drawing's finest detail; the result's tones
/// are matched to the drawing at twice that. `None` when the box holds no whole patch outside the
/// hole.
pub fn fill(tgt: &[[f32; 3]], drawn: &[[f32; 3]], hole: &[bool], w: usize, h: usize, sigma: f32) -> Option<Vec<[f32; 3]>> {
    if tgt.len() != w * h || drawn.len() != w * h || hole.len() != w * h || w < (2 * PATCH + 1) as usize || h < (2 * PATCH + 1) as usize {
        return None;
    }
    let (wi, hi) = (w as i32, h as i32);
    let wanted: Vec<[f32; 3]> = (0..w * h).map(|i| if hole[i] { drawn[i] } else { tgt[i] }).collect();
    // source centres: the whole patch (and the vote's reach) outside the hole
    let reach = PATCH + VOTE;
    let mut sum = vec![0u32; (w + 1) * (h + 1)];
    for y in 0..h {
        for x in 0..w {
            sum[(y + 1) * (w + 1) + x + 1] =
                sum[y * (w + 1) + x + 1] + sum[(y + 1) * (w + 1) + x] - sum[y * (w + 1) + x] + u32::from(hole[y * w + x]);
        }
    }
    let holes_in = |x0: i32, y0: i32, x1: i32, y1: i32| -> u32 {
        let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, (x1 + 1) as usize, (y1 + 1) as usize);
        sum[y1 * (w + 1) + x1] + sum[y0 * (w + 1) + x0] - sum[y0 * (w + 1) + x1] - sum[y1 * (w + 1) + x0]
    };
    let valid = |x: i32, y: i32| -> bool {
        x >= reach && y >= reach && x < wi - reach && y < hi - reach && holes_in(x - reach, y - reach, x + reach, y + reach) == 0
    };
    let sources: Vec<(i32, i32)> = (reach..hi - reach).flat_map(|y| (reach..wi - reach).map(move |x| (x, y))).filter(|&(x, y)| valid(x, y)).collect();
    if sources.is_empty() {
        return None;
    }
    let targets: Vec<usize> = (0..w * h).filter(|&i| hole[i]).collect();
    let mut rng = Rng(0x5EED_0F11);
    let mut nnf: Vec<(i32, i32)> = vec![(0, 0); w * h];
    for &i in &targets {
        nnf[i] = sources[rng.below(sources.len())];
    }
    let mut best = vec![f32::INFINITY; w * h];
    let longest = wi.max(hi);
    // the estimate of the hole: first the drawing, then the photo's patches arranged after it, again
    // and again at a finer look (each round matches whole patches of the estimate, the hole's own
    // pixels included, so neighbouring patches come to agree: Y. Wexler, E. Shechtman, M. Irani,
    // *Space-Time Completion of Video*, PAMI 2007)
    let mut est = wanted.clone();
    // (blur, search passes, sample step, weight of the hole's own pixels in a match): coarse
    // rounds on the drawing, then sharp ones that trust the hole's estimate less than the photo
    // around it, so what the photo shows at the hole's edge grows inwards
    let mut rounds = vec![(sigma, 5usize, 2i32, 1.0f32), (sigma * 0.5, 3, 2, 1.0)];
    rounds.extend([(0.0, 3, 1, HOLE_TRUST); SHARP_ROUNDS]);
    for (round, &(sg, passes, step, kw)) in rounds.iter().enumerate() {
        let look = if sg >= 0.7 { blur(&est, w, h, sg) } else { est.clone() };
        let feat: Vec<[f32; 3]> = look.iter().map(|c| c.map(|v| v.max(0.0).sqrt())).collect();
        let cost = |p: (i32, i32), q: (i32, i32), best: f32| -> f32 {
            let mut c = 0.0;
            let mut dy = -PATCH;
            while dy <= PATCH {
                let mut dx = -PATCH;
                while dx <= PATCH {
                    let (px, py) = ((p.0 + dx).clamp(0, wi - 1), (p.1 + dy).clamp(0, hi - 1));
                    let a = feat[(py * wi + px) as usize];
                    let b = feat[((q.1 + dy) * wi + q.0 + dx) as usize];
                    let k = if hole[(py * wi + px) as usize] { kw } else { 1.0 };
                    c += k * ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2));
                    dx += step;
                }
                if c >= best {
                    return c;
                }
                dy += step;
            }
            c
        };
        for &i in &targets {
            best[i] = cost(((i % w) as i32, (i / w) as i32), nnf[i], f32::INFINITY);
        }
        for pass in 0..passes {
            let forward = pass % 2 == 0;
            let d: i32 = if forward { -1 } else { 1 };
            let order: Box<dyn Iterator<Item = &usize>> = if forward { Box::new(targets.iter()) } else { Box::new(targets.iter().rev()) };
            for &i in order {
                let p = ((i % w) as i32, (i / w) as i32);
                // propagation: the neighbour's source, shifted along
                for n in [(p.0 + d, p.1), (p.0, p.1 + d)] {
                    if n.0 < 0 || n.1 < 0 || n.0 >= wi || n.1 >= hi {
                        continue;
                    }
                    let ni = (n.1 * wi + n.0) as usize;
                    if !hole[ni] {
                        continue;
                    }
                    let q = (nnf[ni].0 - d * i32::from(n.0 != p.0), nnf[ni].1 - d * i32::from(n.1 != p.1));
                    if valid(q.0, q.1) {
                        let c = cost(p, q, best[i]);
                        if c < best[i] {
                            (nnf[i], best[i]) = (q, c);
                        }
                    }
                }
                // random search around the current source, the window halving
                let mut radius = longest;
                while radius >= 1 {
                    let q = (
                        nnf[i].0 + (rng.below(2 * radius as usize + 1) as i32 - radius),
                        nnf[i].1 + (rng.below(2 * radius as usize + 1) as i32 - radius),
                    );
                    if valid(q.0, q.1) {
                        let c = cost(p, q, best[i]);
                        if c < best[i] {
                            (nnf[i], best[i]) = (q, c);
                        }
                    }
                    radius /= 2;
                }
            }
        }
        // vote: each hole pixel takes what its neighbours' patches put there, the closer matches
        // weighing more; the last round takes its own patch's pixel (sharp where neighbours agree)
        let last = round + 1 == rounds.len();
        let vote = if last { 0 } else { VOTE };
        let typical = {
            let mut c: Vec<f32> = targets.iter().map(|&i| best[i]).filter(|c| c.is_finite()).collect();
            c.sort_by(f32::total_cmp);
            c.get(c.len() / 2).copied().unwrap_or(1.0).max(1e-6)
        };
        let mut next = est.clone();
        for &i in &targets {
            let p = ((i % w) as i32, (i / w) as i32);
            let (mut acc, mut n) = ([0.0f32; 3], 0.0f32);
            for dy in -vote..=vote {
                for dx in -vote..=vote {
                    let (nx, ny) = (p.0 + dx, p.1 + dy);
                    if nx < 0 || ny < 0 || nx >= wi || ny >= hi || !hole[(ny * wi + nx) as usize] {
                        continue;
                    }
                    let ni = (ny * wi + nx) as usize;
                    let q = nnf[ni];
                    let v = tgt[((q.1 - dy) * wi + q.0 - dx) as usize];
                    let wt = (-best[ni] / typical).exp();
                    for c in 0..3 {
                        acc[c] += v[c] * wt;
                    }
                    n += wt;
                }
            }
            if n > 0.0 {
                next[i] = acc.map(|v| v / n);
            }
        }
        est = next;
    }
    // the coarse tones of the drawing, the texture of the patches
    // (coarse: finer, the drawing's own blotches would come back)
    let (bw_, bo) = (blur(&wanted, w, h, ANCHOR * sigma), blur(&est, w, h, ANCHOR * sigma));
    let mut out = tgt.to_vec();
    for &i in &targets {
        out[i] = std::array::from_fn(|c| (est[i][c] + bw_[i][c] - bo[i][c]).max(0.0));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hole across two flat halves with fine noise: each side of the hole takes the side's own
    /// tone where the drawing says so, and keeps the noise (no flat smear).
    #[test]
    fn the_hole_takes_the_drawing_with_the_photos_grain() {
        let (w, h) = (80, 60);
        let mut rng = Rng(7);
        let mut tgt = vec![[0.0f32; 3]; w * h];
        let mut drawn = vec![[0.0f32; 3]; w * h];
        let mut hole = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let base = if x < w / 2 { 0.2 } else { 0.6 };
                let n = (rng.below(1000) as f32 / 1000.0 - 0.5) * 0.1;
                tgt[y * w + x] = [base + n; 3];
                drawn[y * w + x] = [base; 3];
                hole[y * w + x] = (20..40).contains(&y) && (25..55).contains(&x);
                if hole[y * w + x] {
                    // the object to remove
                    tgt[y * w + x] = [1.0, 0.0, 0.0];
                }
            }
        }
        let Some(out) = fill(&tgt, &drawn, &hole, w, h, 2.0) else { panic!("the box has patches") };
        let (mut left, mut right, mut var) = (0.0, 0.0, 0.0);
        let (mut nl, mut nr) = (0.0, 0.0);
        for y in 22..38 {
            for x in 27..53 {
                let v = out[y * w + x][0];
                if x < 37 {
                    (left, nl) = (left + v, nl + 1.0);
                } else if x > 43 {
                    (right, nr) = (right + v, nr + 1.0);
                }
                var += (v - out[y * w + x - 1][0]).abs();
            }
        }
        assert!(left / nl < 0.3 && right / nr > 0.5, "tones follow the drawing: {} {}", left / nl, right / nr);
        assert!(var / (16.0 * 26.0) > 0.01, "the grain is kept");
        assert!(out.iter().zip(&hole).all(|(v, h)| !h || v[0] < 0.9), "nothing of the object is left");
    }
    /// A hole in a fine texture whose drawing only has the texture's average: the hole continues
    /// the texture as one surface (stripes that line up with the photo's), not a smear or a
    /// collage of patches that disagree with their neighbours.
    #[test]
    fn the_hole_continues_a_texture_as_one_surface() {
        let (w, h) = (96, 72);
        let truth = |x: usize, y: usize| if (x + y) % 6 < 3 { 0.15 } else { 0.55 };
        let mut tgt = vec![[0.0f32; 3]; w * h];
        let mut hole = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                hole[y * w + x] = (24..48).contains(&y) && (36..60).contains(&x);
                tgt[y * w + x] = if hole[y * w + x] { [1.0, 0.0, 0.0] } else { [truth(x, y); 3] };
            }
        }
        let drawn = vec![[0.35f32; 3]; w * h];
        let Some(out) = fill(&tgt, &drawn, &hole, w, h, 2.0) else { panic!("the box has patches") };
        // the error against the stripes, shifted by up to one period (the phase may slip)
        let err = (0..6)
            .map(|k| {
                let (mut e, mut n) = (0.0f32, 0.0f32);
                for y in 26..46 {
                    for x in 38..58 {
                        e += (out[y * w + x][0] - truth(x + k, y)).abs();
                        n += 1.0;
                    }
                }
                e / n
            })
            .fold(f32::MAX, f32::min);
        assert!(err < 0.06, "the stripes run through the hole: {err}");
    }
}
