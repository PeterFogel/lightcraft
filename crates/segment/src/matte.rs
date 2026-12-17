//! Fork: who is in the photo, as a soft matte: MODNet portrait matting (Ke et al., 2022), run on
//! candle from its ONNX export. The matte is 1 on the people (hair included, softly), 0 elsewhere;
//! Subject & Background combines it with the depth map to choose the subject and leave out what
//! is in front of it.
//!
//! The weights are not part of LightCraft: they are the `Xenova/modnet` ONNX export of the MODNet
//! portrait checkpoint (Apache-2.0, 26 MB), downloaded only when the user asks for it ([`FILES`],
//! pinned by size and SHA-256). The file is read with the bounded ONNX reader of
//! `lightcraft-faces` and run by the small interpreter below, which knows exactly the operators
//! this graph uses (anything else is refused when the model loads).

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use lightcraft_faces::graph::{Attr, Data, Graph, Node};

use crate::{Error, Result};

/// The model file of a matte model directory.
pub const MODEL_FILE: &str = "model.onnx";
/// Size of the pinned file.
pub const MODEL_SIZE: u64 = 25_888_640;

/// The file [`MatteModel::load`] needs, pinned to the `Xenova/modnet` export (checked 2026-12-17).
pub const FILES: &[crate::fetch::FileSpec] = &[crate::fetch::FileSpec {
    name: MODEL_FILE,
    size: Some(MODEL_SIZE),
    sha256: Some("07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9"),
    max: MODEL_SIZE,
}];

/// Where the file is downloaded from (a public Apache-2.0 repository).
pub const DEFAULT_MIRRORS: &[&str] = &["https://huggingface.co/Xenova/modnet/resolve/main/onnx"];

/// Environment variable with extra mirrors, tried before the default.
pub const MIRRORS_ENV: &str = "LIGHTCRAFT_MATTE_MIRRORS";

/// The mirrors to try, in order: the environment variable's, then [`DEFAULT_MIRRORS`].
pub fn mirrors(env: Option<&str>) -> Vec<String> {
    lightcraft_fetch::mirrors(env, None, DEFAULT_MIRRORS)
}

/// Whether `dir` holds the model.
pub fn is_model_dir(dir: &Path) -> bool {
    dir.join(MODEL_FILE).is_file()
}

/// The short side the model sees (its training size).
pub const SHORT_SIDE: usize = 512;
/// The longest side it is given.
const MAX_LONG: usize = 1024;
/// Sizes are multiples of this (the network downsamples five times).
const STEP: usize = 32;

/// The operators the interpreter runs.
const OPS: &[&str] = &[
    "Constant",
    "Conv",
    "Clip",
    "Slice",
    "Concat",
    "Relu",
    "Sigmoid",
    "BatchNormalization",
    "InstanceNormalization",
    "Add",
    "Mul",
    "Resize",
    "Shape",
    "Gather",
    "Unsqueeze",
    "Reshape",
    "MatMul",
    "Expand",
    "GlobalAveragePool",
];

/// A matte: `width × height` values 0 (background) … 1 (person), rows top to bottom.
#[derive(Clone, Debug)]
pub struct Matte {
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
}

pub struct MatteModel {
    graph: Graph,
    weights: HashMap<String, Tensor>,
    device: Device,
}

/// A value while the graph runs: a tensor, or a small integer list (shapes, indices).
#[derive(Clone)]
enum V {
    T(Tensor),
    I(Vec<i64>),
}

fn bad<T>(why: impl Into<String>) -> Result<T> {
    Err(Error::Model(format!("matte model: {}", why.into())))
}

fn ints(node: &Node, name: &str) -> Vec<i64> {
    node.ints(name).map(<[i64]>::to_vec).unwrap_or_default()
}

fn float_attr(node: &Node, name: &str, default: f32) -> f32 {
    match node.attrs.get(name) {
        Some(Attr::Float(v)) => *v,
        _ => default,
    }
}

impl MatteModel {
    /// Load from `dir` on the best device here (Metal on macOS, else the CPU).
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_on(dir, crate::best_device())
    }

    pub fn load_on(dir: &Path, device: Device) -> Result<Self> {
        let path = dir.join(MODEL_FILE);
        let meta = std::fs::metadata(&path).map_err(|_| Error::Model(format!("matte model not found in {}", dir.display())))?;
        if meta.len() > MODEL_SIZE * 2 {
            return bad("the file is too large");
        }
        let bytes = std::fs::read(&path).map_err(|e| Error::Model(format!("matte model: {e}")))?;
        let graph = lightcraft_faces::graph::load(&bytes).map_err(|e| Error::Model(format!("matte model: {e}")))?;
        if let Some(n) = graph.nodes.iter().find(|n| !OPS.contains(&n.op.as_str())) {
            return bad(format!("unsupported operator `{}`", n.op));
        }
        let mut weights = HashMap::new();
        for (name, w) in &graph.weights {
            if let Data::F32(v) = &w.data {
                weights.insert(name.clone(), Tensor::from_vec(v.clone(), w.dims.clone(), &device)?);
            }
        }
        Ok(Self { graph, weights, device })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The input size for a `w × h` image: the short side [`SHORT_SIDE`] (the long side at most
    /// `MAX_LONG`), both multiples of 32.
    pub fn input_size(w: usize, h: usize) -> (usize, usize) {
        let (w, h) = (w.max(1) as f64, h.max(1) as f64);
        let s = (SHORT_SIDE as f64 / w.min(h)).min(MAX_LONG as f64 / w.max(h));
        let snap = |v: f64| (((v * s) / STEP as f64).round() as usize).max(1) * STEP;
        (snap(w), snap(h))
    }

    /// The matte of an sRGB image (`rgb`: `w × h` RGB bytes), at the model's input size
    /// ([`MatteModel::input_size`]).
    pub fn infer(&self, rgb: &[u8], w: usize, h: usize) -> Result<Matte> {
        if w < 16 || h < 16 || rgb.len() < w * h * 3 {
            return bad(format!("the image is too small ({w} × {h})"));
        }
        let (iw, ih) = Self::input_size(w, h);
        let px = crate::depth::resample(rgb, w, h, iw, ih);
        let n = iw * ih;
        let mut planar = vec![0f32; 3 * n];
        for i in 0..n {
            for c in 0..3 {
                planar[c * n + i] = px[i * 3 + c] * 2.0 - 1.0;
            }
        }
        let x = Tensor::from_vec(planar, (1, 3, ih, iw), &Device::Cpu)?.to_device(&self.device)?;
        let out = self.run(x)?;
        let values = out.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        if values.len() != n || values.iter().any(|v| !v.is_finite()) {
            return bad("the result does not fit the image");
        }
        Ok(Matte { width: iw, height: ih, values })
    }

    fn run(&self, input: Tensor) -> Result<Tensor> {
        let g = &self.graph;
        let Some((input_name, _)) = g.inputs.first() else { return bad("no input") };
        let Some(output_name) = g.outputs.first() else { return bad("no output") };
        // when each value is read last, so the large full-resolution ones go as soon as they can
        let mut last: HashMap<&str, usize> = HashMap::new();
        for (i, n) in g.nodes.iter().enumerate() {
            for name in &n.inputs {
                last.insert(name.as_str(), i);
            }
        }
        let mut values: HashMap<String, V> = HashMap::new();
        values.insert(input_name.clone(), V::T(input));
        for (i, node) in g.nodes.iter().enumerate() {
            let out = self.step(node, &values)?;
            let Some(name) = node.outputs.first() else { return bad("a node without an output") };
            values.insert(name.clone(), out);
            for name in &node.inputs {
                if last.get(name.as_str()) == Some(&i) && name != output_name {
                    values.remove(name);
                }
            }
        }
        match values.remove(output_name) {
            Some(V::T(t)) => Ok(t),
            _ => bad("no output was computed"),
        }
    }

    /// Input `k` of `node`: a value computed earlier, a weight, or `None` for an omitted one.
    fn input(&self, node: &Node, k: usize, values: &HashMap<String, V>) -> Result<Option<V>> {
        let Some(name) = node.inputs.get(k) else { return Ok(None) };
        if name.is_empty() {
            return Ok(None);
        }
        if let Some(v) = values.get(name) {
            return Ok(Some(v.clone()));
        }
        if let Some(t) = self.weights.get(name) {
            return Ok(Some(V::T(t.clone())));
        }
        if let Some(w) = self.graph.weights.get(name)
            && let Data::I64(v) = &w.data
        {
            return Ok(Some(V::I(v.clone())));
        }
        bad(format!("`{name}` is read before it is computed"))
    }

    fn tensor(&self, node: &Node, k: usize, values: &HashMap<String, V>) -> Result<Tensor> {
        match self.input(node, k, values)? {
            Some(V::T(t)) => Ok(t),
            Some(V::I(v)) => Ok(Tensor::from_vec(v.iter().map(|x| *x as f32).collect::<Vec<_>>(), v.len(), &self.device)?),
            None => bad(format!("{} is missing input {k}", node.op)),
        }
    }

    fn list(&self, node: &Node, k: usize, values: &HashMap<String, V>) -> Result<Option<Vec<i64>>> {
        Ok(match self.input(node, k, values)? {
            Some(V::I(v)) => Some(v),
            Some(V::T(t)) => Some(t.flatten_all()?.to_device(&Device::Cpu)?.to_vec1::<f32>()?.iter().map(|v| *v as i64).collect()),
            None => None,
        })
    }

    fn scalar(&self, node: &Node, k: usize, values: &HashMap<String, V>) -> Result<Option<f32>> {
        Ok(match self.input(node, k, values)? {
            Some(V::T(t)) => t.flatten_all()?.to_device(&Device::Cpu)?.to_vec1::<f32>()?.first().copied(),
            Some(V::I(v)) => v.first().map(|x| *x as f32),
            None => None,
        })
    }

    fn step(&self, node: &Node, values: &HashMap<String, V>) -> Result<V> {
        let t = |k: usize| self.tensor(node, k, values);
        Ok(match node.op.as_str() {
            "Constant" => match node.attrs.get("value") {
                Some(Attr::Tensor(w)) => match &w.data {
                    Data::F32(v) => V::T(Tensor::from_vec(v.clone(), w.dims.clone(), &self.device)?),
                    Data::I64(v) => V::I(v.clone()),
                },
                _ => return bad("a Constant without a tensor"),
            },
            "Conv" => V::T(self.conv(node, &t(0)?, &t(1)?, self.input(node, 2, values)?)?),
            "Clip" => {
                let x = t(0)?;
                let lo = self.scalar(node, 1, values)?.unwrap_or(f32::MIN);
                let hi = self.scalar(node, 2, values)?.unwrap_or(f32::MAX);
                V::T(x.clamp(lo, hi)?)
            }
            "Relu" => V::T(t(0)?.relu()?),
            "Sigmoid" => V::T(candle_nn::ops::sigmoid(&t(0)?)?),
            "Add" => V::T(t(0)?.broadcast_add(&t(1)?)?),
            "Mul" => V::T(t(0)?.broadcast_mul(&t(1)?)?),
            "MatMul" => V::T(t(0)?.broadcast_matmul(&t(1)?)?),
            "GlobalAveragePool" => V::T(t(0)?.mean_keepdim(3)?.mean_keepdim(2)?),
            "BatchNormalization" => {
                let (x, scale, bias, mean, var) = (t(0)?, t(1)?, t(2)?, t(3)?, t(4)?);
                let eps = f64::from(float_attr(node, "epsilon", 1e-5));
                let c = scale.dims1()?;
                let shape = (1, c, 1, 1);
                let inv = (var + eps)?.sqrt()?.recip()?.mul(&scale)?;
                let shift = bias.sub(&mean.mul(&inv)?)?;
                V::T(x.broadcast_mul(&inv.reshape(shape)?)?.broadcast_add(&shift.reshape(shape)?)?)
            }
            "InstanceNormalization" => {
                let (x, scale, bias) = (t(0)?, t(1)?, t(2)?);
                let eps = f64::from(float_attr(node, "epsilon", 1e-5));
                let c = scale.dims1()?;
                let mean = x.mean_keepdim(3)?.mean_keepdim(2)?;
                let d = x.broadcast_sub(&mean)?;
                let var = d.sqr()?.mean_keepdim(3)?.mean_keepdim(2)?;
                let y = d.broadcast_div(&(var + eps)?.sqrt()?)?;
                V::T(y.broadcast_mul(&scale.reshape((1, c, 1, 1))?)?.broadcast_add(&bias.reshape((1, c, 1, 1))?)?)
            }
            "Slice" => {
                let x = self.input(node, 0, values)?;
                let starts = self.list(node, 1, values)?.unwrap_or_default();
                let ends = self.list(node, 2, values)?.unwrap_or_default();
                let axes = self.list(node, 3, values)?;
                let steps = self.list(node, 4, values)?;
                if steps.as_ref().is_some_and(|s| s.iter().any(|v| *v != 1)) || starts.len() != ends.len() {
                    return bad("Slice with steps");
                }
                match x {
                    Some(V::T(mut x)) => {
                        let rank = x.rank() as i64;
                        for (k, (s, e)) in starts.iter().zip(&ends).enumerate() {
                            let a = axes.as_ref().and_then(|a| a.get(k).copied()).unwrap_or(k as i64);
                            let a = if a < 0 { a + rank } else { a };
                            let a = usize::try_from(a).map_err(|_| Error::Model("matte model: Slice axis".into()))?;
                            let dim = x.dim(a)? as i64;
                            let clamp = |v: i64| if v < 0 { (v + dim).max(0) } else { v.min(dim) };
                            let (s, e) = (clamp(*s), clamp(*e));
                            if e <= s {
                                return bad("an empty Slice");
                            }
                            x = x.narrow(a, s as usize, (e - s) as usize)?;
                        }
                        V::T(x)
                    }
                    Some(V::I(v)) => {
                        let (Some(s), Some(e)) = (starts.first(), ends.first()) else { return bad("Slice of a list") };
                        let n = v.len() as i64;
                        let clamp = |x: i64| if x < 0 { (x + n).max(0) } else { x.min(n) };
                        V::I(v.get(clamp(*s) as usize..clamp(*e).max(clamp(*s)) as usize).unwrap_or_default().to_vec())
                    }
                    None => return bad("Slice without data"),
                }
            }
            "Concat" => {
                let parts = (0..node.inputs.len()).map(|k| self.input(node, k, values)).collect::<Result<Vec<_>>>()?;
                if parts.iter().all(|p| matches!(p, Some(V::I(_)))) {
                    V::I(parts.into_iter().flat_map(|p| if let Some(V::I(v)) = p { v } else { Vec::new() }).collect())
                } else {
                    let ts = (0..node.inputs.len()).map(t).collect::<Result<Vec<_>>>()?;
                    let axis = node.int("axis").unwrap_or(0);
                    let rank = ts.first().map_or(0, |t| t.rank()) as i64;
                    let axis = if axis < 0 { axis + rank } else { axis };
                    V::T(Tensor::cat(&ts, axis as usize)?)
                }
            }
            "Shape" => V::I(t(0)?.dims().iter().map(|d| *d as i64).collect()),
            "Gather" => {
                let (Some(V::I(v)), Some(idx)) = (self.input(node, 0, values)?, self.list(node, 1, values)?) else {
                    return bad("Gather on a tensor");
                };
                let n = v.len() as i64;
                V::I(idx.iter().map(|i| v.get((if *i < 0 { i + n } else { *i }) as usize).copied().unwrap_or(0)).collect())
            }
            "Unsqueeze" => match self.input(node, 0, values)? {
                Some(V::I(v)) => V::I(v),
                Some(V::T(mut x)) => {
                    let mut axes = ints(node, "axes");
                    axes.sort_unstable();
                    for a in axes {
                        x = x.unsqueeze(a.max(0) as usize)?;
                    }
                    V::T(x)
                }
                None => return bad("Unsqueeze without data"),
            },
            "Reshape" => {
                let x = t(0)?;
                let Some(spec) = self.list(node, 1, values)? else { return bad("Reshape without a shape") };
                let mut shape: Vec<usize> = Vec::new();
                let mut infer = None;
                for (k, d) in spec.iter().enumerate() {
                    match d {
                        0 => shape.push(x.dim(k)?),
                        -1 => {
                            infer = Some(k);
                            shape.push(1);
                        }
                        d if *d > 0 => shape.push(*d as usize),
                        _ => return bad("a Reshape size"),
                    }
                }
                if let Some(k) = infer {
                    let known: usize = shape.iter().product();
                    shape[k] = x.elem_count() / known.max(1);
                }
                V::T(x.reshape(shape)?)
            }
            "Expand" => {
                let x = t(0)?;
                let Some(spec) = self.list(node, 1, values)? else { return bad("Expand without a shape") };
                let shape: Vec<usize> = spec.iter().map(|d| (*d).max(1) as usize).collect();
                V::T(x.broadcast_as(shape)?)
            }
            "Resize" => {
                let x = t(0)?;
                let (_, _, h, w) = x.dims4()?;
                let sizes = if node.inputs.len() > 3 { self.list(node, 3, values)?.filter(|s| s.len() == 4) } else { None };
                let (oh, ow) = match sizes {
                    Some(s) => (s[2].max(1) as usize, s[3].max(1) as usize),
                    None => {
                        let scales = match self.input(node, 2, values)? {
                            Some(V::T(s)) => s.flatten_all()?.to_device(&Device::Cpu)?.to_vec1::<f32>()?,
                            _ => return bad("Resize without scales"),
                        };
                        let [_, _, sh, sw] = scales[..] else { return bad("Resize scales") };
                        (((h as f32) * sh).floor().max(1.0) as usize, ((w as f32) * sw).floor().max(1.0) as usize)
                    }
                };
                if node.string("mode").is_some_and(|m| m != "linear") {
                    return bad("Resize that is not linear");
                }
                V::T(x.upsample_bilinear2d(oh, ow, false)?)
            }
            other => return bad(format!("unsupported operator `{other}`")),
        })
    }

    fn conv(&self, node: &Node, x: &Tensor, w: &Tensor, b: Option<V>) -> Result<Tensor> {
        let groups = node.int("group").unwrap_or(1).max(1) as usize;
        let pads = ints(node, "pads");
        let strides = ints(node, "strides");
        let dil = ints(node, "dilations");
        let one = |v: &[i64], what: &str| -> Result<usize> {
            match v {
                [] => Ok(1),
                [a, rest @ ..] if rest.iter().all(|r| r == a) && *a >= 1 => Ok(*a as usize),
                _ => bad(format!("Conv with uneven {what}")),
            }
        };
        let (stride, dilation) = (one(&strides, "strides")?, one(&dil, "dilations")?);
        let pad = match pads.as_slice() {
            [] => 0,
            [a, rest @ ..] if rest.iter().all(|r| r == a) && *a >= 0 => *a as usize,
            _ => return bad("Conv with uneven padding"),
        };
        let (_, cin, _, _) = x.dims4()?;
        let (cout, per, kh, kw) = w.dims4()?;
        let mut y = if groups > 1 && groups == cin && cout == cin && per == 1 && dilation == 1 {
            depthwise(x, w, kh, kw, pad, stride)?
        } else {
            x.conv2d(w, pad, stride, dilation, groups)?
        };
        if let Some(V::T(b)) = b {
            let c = b.dims1()?;
            y = y.broadcast_add(&b.reshape((1, c, 1, 1))?)?;
        }
        Ok(y)
    }
}

/// A depthwise convolution (one `kh × kw` filter per channel), on the CPU with a thread per channel
/// band: candle runs a grouped convolution as one convolution per group, hundreds of tiny ones.
fn depthwise(x: &Tensor, w: &Tensor, kh: usize, kw: usize, pad: usize, stride: usize) -> Result<Tensor> {
    use rayon::prelude::*;
    let (n, c, h, wd) = x.dims4()?;
    let device = x.device().clone();
    let xs = x.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let ks = w.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let oh = (h + 2 * pad).saturating_sub(kh) / stride + 1;
    let ow = (wd + 2 * pad).saturating_sub(kw) / stride + 1;
    let mut out = vec![0f32; n * c * oh * ow];
    out.par_chunks_mut(oh * ow).enumerate().for_each(|(nc, o)| {
        let ch = nc % c;
        let src = &xs[nc * h * wd..(nc + 1) * h * wd];
        let k = &ks[ch * kh * kw..(ch + 1) * kh * kw];
        for oy in 0..oh {
            for ox in 0..ow {
                let mut acc = 0f32;
                for ky in 0..kh {
                    let iy = (oy * stride + ky) as isize - pad as isize;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    let row = &src[iy as usize * wd..(iy as usize + 1) * wd];
                    for kx in 0..kw {
                        let ix = (ox * stride + kx) as isize - pad as isize;
                        if ix >= 0 && ix < wd as isize {
                            acc += row[ix as usize] * k[ky * kw + kx];
                        }
                    }
                }
                o[oy * ow + ox] = acc;
            }
        }
    });
    Ok(Tensor::from_vec(out, (n, c, oh, ow), &Device::Cpu)?.to_device(&device)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_sizes_are_multiples_of_the_step_with_the_short_side_near_512() {
        for (w, h) in [(6240, 4160), (4160, 6240), (1000, 1000), (3000, 500)] {
            let (iw, ih) = MatteModel::input_size(w, h);
            assert!(iw % STEP == 0 && ih % STEP == 0);
            assert!(iw.max(ih) <= MAX_LONG + STEP);
            let (a, b) = (iw as f64 / ih as f64, w as f64 / h as f64);
            assert!((a / b - 1.0).abs() < 0.1, "{w}×{h} → {iw}×{ih}");
        }
    }

    /// The real model in `$LIGHTCRAFT_MATTE_DIR`, when it is there: a bright disc on a dark field is
    /// not a person, but whatever it says, the matte must be finite, 0..1 and the input's size.
    #[test]
    fn the_model_runs_end_to_end() {
        let Some(dir) = std::env::var_os("LIGHTCRAFT_MATTE_DIR").map(std::path::PathBuf::from).filter(|d| is_model_dir(d)) else {
            lightcraft_testkit::skip!(Model, "LIGHTCRAFT_MATTE_DIR is not set");
            return;
        };
        let m = match MatteModel::load_on(&dir, Device::Cpu) {
            Ok(m) => m,
            Err(e) => panic!("the model should load: {e}"),
        };
        let (w, h) = (300, 200);
        let rgb: Vec<u8> = (0..w * h)
            .flat_map(|i| if ((i % w) as i32 - 150).pow(2) + ((i / w) as i32 - 100).pow(2) < 60 * 60 { [230u8; 3] } else { [20u8; 3] })
            .collect();
        let out = m.infer(&rgb, w, h).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(out.values.len(), out.width * out.height);
        assert!(out.values.iter().all(|v| (0.0..=1.0).contains(v)));
    }
}
