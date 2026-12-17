//! Depth from one photo: Depth Anything V2 Small (Yang et al., 2024) on candle — a DINOv2
//! ViT-S/14 backbone, a DPT neck (reassemble + fusion) and a small convolutional head. The model
//! predicts relative inverse depth (larger = nearer), up to an unknown scale and shift.
//!
//! The weights are not part of LightCraft: they are the `depth-anything/Depth-Anything-V2-Small-hf`
//! checkpoint (Apache-2.0, 99 MB, safetensors only: no pickled code is ever read), downloaded only
//! when the user asks for it ([`FILES`], pinned by size and SHA-256).
//!
//! Modified work (Apache License 2.0, §4(b)): written by the LightCraft contributors in 2026 after
//! the Depth Anything and DINOv2 model code of Hugging Face Transformers
//! (`models/depth_anything`, `models/dinov2`), Copyright The HuggingFace Team; translated to Rust
//! on candle. See NOTICE.

use std::path::Path;

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig, LayerNorm, Linear, VarBuilder};

use crate::nn::{linear, ln, sdpa};
use crate::weights::{Backend, Weights};
use crate::{Error, Result};

/// The checkpoint file of a depth model directory.
pub const WEIGHTS_FILE: &str = "model.safetensors";
/// Size of the official checkpoint.
pub const WEIGHTS_SIZE: u64 = 99_173_660;

/// The file [`DepthModel::load`] needs, pinned to the official checkpoint (checked 2026-12-16).
pub const FILES: &[crate::fetch::FileSpec] = &[crate::fetch::FileSpec {
    name: WEIGHTS_FILE,
    size: Some(WEIGHTS_SIZE),
    sha256: Some("3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"),
    max: WEIGHTS_SIZE,
}];

/// Where the checkpoint is downloaded from (its repository is public, Apache-2.0).
pub const DEFAULT_MIRRORS: &[&str] = &["https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/main"];

/// Environment variable with extra mirrors, tried before the default.
pub const MIRRORS_ENV: &str = "LIGHTCRAFT_DEPTH_MIRRORS";

/// The mirrors to try, in order: the environment variable's, then [`DEFAULT_MIRRORS`].
pub fn mirrors(env: Option<&str>) -> Vec<String> {
    lightcraft_fetch::mirrors(env, None, DEFAULT_MIRRORS)
}

/// Whether `dir` holds the checkpoint.
pub fn is_model_dir(dir: &Path) -> bool {
    dir.join(WEIGHTS_FILE).is_file()
}

const PATCH: usize = 14;
const HIDDEN: usize = 384;
const HEADS: usize = 6;
const LAYERS: usize = 12;
/// The pretrained position grid (518 / 14).
const POS_GRID: usize = 37;
/// The short side the model sees (its training size).
pub const SHORT_SIDE: usize = 518;
/// The longest side it is given (a panorama is squeezed rather than given thousands of tokens).
const MAX_LONG: usize = 1036;
const NECK: [usize; 4] = [48, 96, 192, 384];
const FUSION: usize = 64;
const HEAD: usize = 32;
const LN_EPS: f64 = 1e-6;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

struct Layer {
    norm1: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    ls1: Tensor,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    ls2: Tensor,
}

impl Layer {
    fn new(vb: VarBuilder) -> Result<Self> {
        let a = vb.pp("attention");
        Ok(Self {
            norm1: ln(HIDDEN, LN_EPS, vb.pp("norm1"))?,
            q: linear(HIDDEN, HIDDEN, a.pp("attention.query"))?,
            k: linear(HIDDEN, HIDDEN, a.pp("attention.key"))?,
            v: linear(HIDDEN, HIDDEN, a.pp("attention.value"))?,
            o: linear(HIDDEN, HIDDEN, a.pp("output.dense"))?,
            ls1: vb.get(HIDDEN, "layer_scale1.lambda1")?,
            norm2: ln(HIDDEN, LN_EPS, vb.pp("norm2"))?,
            fc1: linear(HIDDEN, 4 * HIDDEN, vb.pp("mlp.fc1"))?,
            fc2: linear(4 * HIDDEN, HIDDEN, vb.pp("mlp.fc2"))?,
            ls2: vb.get(HIDDEN, "layer_scale2.lambda1")?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        let h = self.norm1.forward(x)?;
        let split = |t: Tensor| -> Result<Tensor> { Ok(t.reshape((b, l, HEADS, HIDDEN / HEADS))?.transpose(1, 2)?.contiguous()?) };
        let q = split(self.q.forward(&h)?)?;
        let k = split(self.k.forward(&h)?)?;
        let v = split(self.v.forward(&h)?)?;
        let a = sdpa(&q, &k, &v, None, ((HIDDEN / HEADS) as f64).powf(-0.5))?;
        let a = self.o.forward(&a.transpose(1, 2)?.reshape((b, l, HIDDEN))?)?;
        let x = (x + a.broadcast_mul(&self.ls1)?)?;
        let m = self.fc2.forward(&self.fc1.forward(&self.norm2.forward(&x)?)?.gelu_erf()?)?;
        Ok((x + m.broadcast_mul(&self.ls2)?)?)
    }
}

/// `PreActResidualLayer`: x + conv2(relu(conv1(relu(x)))).
struct Residual {
    c1: Conv2d,
    c2: Conv2d,
}

impl Residual {
    fn new(vb: VarBuilder) -> Result<Self> {
        let p1 = Conv2dConfig { padding: 1, ..Default::default() };
        Ok(Self {
            c1: candle_nn::conv2d(FUSION, FUSION, 3, p1, vb.pp("convolution1"))?,
            c2: candle_nn::conv2d(FUSION, FUSION, 3, p1, vb.pp("convolution2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.c2.forward(&self.c1.forward(&x.relu()?)?.relu()?)?;
        Ok((x + h)?)
    }
}

struct Fusion {
    r1: Residual,
    r2: Residual,
    proj: Conv2d,
}

impl Fusion {
    fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            r1: Residual::new(vb.pp("residual_layer1"))?,
            r2: Residual::new(vb.pp("residual_layer2"))?,
            proj: candle_nn::conv2d(FUSION, FUSION, 1, Conv2dConfig::default(), vb.pp("projection"))?,
        })
    }

    /// `hidden` (+ `residual` through the first residual unit), the second unit, ×2 (or to `size`), projected.
    fn forward(&self, hidden: &Tensor, residual: Option<&Tensor>, size: Option<(usize, usize)>) -> Result<Tensor> {
        let mut h = hidden.clone();
        if let Some(r) = residual {
            let (_, _, hh, hw) = h.dims4()?;
            let r = if r.dims4()?.2 != hh || r.dims4()?.3 != hw { r.upsample_bilinear2d(hh, hw, false)? } else { r.clone() };
            h = (h + self.r1.forward(&r)?)?;
        }
        h = self.r2.forward(&h)?;
        let (_, _, hh, hw) = h.dims4()?;
        let (th, tw) = size.unwrap_or((hh * 2, hw * 2));
        Ok(self.proj.forward(&h.upsample_bilinear2d(th, tw, true)?)?)
    }
}

enum Resize {
    Up(ConvTranspose2d),
    Same,
    Down(Conv2d),
}

/// Depth Anything V2 Small, loaded.
pub struct DepthModel {
    patch: Conv2d,
    cls: Tensor,
    /// The pretrained position embeddings: `[1 + 37², 384]` on the CPU, interpolated per input size.
    pos: Vec<f32>,
    layers: Vec<Layer>,
    norm: LayerNorm,
    project: Vec<Conv2d>,
    resize: Vec<Resize>,
    convs: Vec<Conv2d>,
    fusion: Vec<Fusion>,
    head1: Conv2d,
    head2: Conv2d,
    head3: Conv2d,
    device: Device,
}

/// A depth map: `width × height` relative inverse depths (larger = nearer), over the whole image.
#[derive(Clone, Debug)]
pub struct Depth {
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
}

impl DepthModel {
    /// Load from `dir` on the best device here (Metal on macOS, else the CPU).
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_on(dir, crate::best_device())
    }

    pub fn load_on(dir: &Path, device: Device) -> Result<Self> {
        let path = dir.join(WEIGHTS_FILE);
        if !path.is_file() {
            return Err(Error::Model(format!("depth model not found in {}", dir.display())));
        }
        let w = Weights::open(&path)?;
        let vb = VarBuilder::from_backend(Box::new(Backend(w)), DType::F32, device.clone());
        let bb = vb.pp("backbone");
        let e = bb.pp("embeddings");
        let patch = candle_nn::conv2d(3, HIDDEN, PATCH, Conv2dConfig { stride: PATCH, ..Default::default() }, e.pp("patch_embeddings.projection"))?;
        let cls = e.get((1, 1, HIDDEN), "cls_token")?;
        let pos = e.get((1, 1 + POS_GRID * POS_GRID, HIDDEN), "position_embeddings")?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let layers = (0..LAYERS).map(|i| Layer::new(bb.pp(format!("encoder.layer.{i}")))).collect::<Result<_>>()?;
        let norm = ln(HIDDEN, LN_EPS, bb.pp("layernorm"))?;
        let n = vb.pp("neck");
        let mut project = Vec::new();
        let mut resize = Vec::new();
        for (i, &c) in NECK.iter().enumerate() {
            let r = n.pp(format!("reassemble_stage.layers.{i}"));
            project.push(candle_nn::conv2d(HIDDEN, c, 1, Conv2dConfig::default(), r.pp("projection"))?);
            resize.push(match i {
                0 | 1 => {
                    let k = if i == 0 { 4 } else { 2 };
                    Resize::Up(candle_nn::conv_transpose2d(c, c, k, ConvTranspose2dConfig { stride: k, ..Default::default() }, r.pp("resize"))?)
                }
                2 => Resize::Same,
                _ => Resize::Down(candle_nn::conv2d(c, c, 3, Conv2dConfig { stride: 2, padding: 1, ..Default::default() }, r.pp("resize"))?),
            });
        }
        let p1 = Conv2dConfig { padding: 1, ..Default::default() };
        let convs = NECK
            .iter()
            .enumerate()
            .map(|(i, &c)| Ok(candle_nn::conv2d_no_bias(c, FUSION, 3, p1, n.pp(format!("convs.{i}")))?))
            .collect::<Result<_>>()?;
        let fusion = (0..4).map(|i| Fusion::new(n.pp(format!("fusion_stage.layers.{i}")))).collect::<Result<_>>()?;
        let h = vb.pp("head");
        Ok(Self {
            patch,
            cls,
            pos,
            layers,
            norm,
            project,
            resize,
            convs,
            fusion,
            head1: candle_nn::conv2d(FUSION, HEAD, 3, p1, h.pp("conv1"))?,
            head2: candle_nn::conv2d(HEAD, HEAD, 3, p1, h.pp("conv2"))?,
            head3: candle_nn::conv2d(HEAD, 1, 1, Conv2dConfig::default(), h.pp("conv3"))?,
            device,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The input size for a `w × h` image: the short side [`SHORT_SIDE`] (the long side at most
    /// [`MAX_LONG`]), both multiples of the patch size.
    pub fn input_size(w: usize, h: usize) -> (usize, usize) {
        let (w, h) = (w.max(1) as f64, h.max(1) as f64);
        let s = (SHORT_SIDE as f64 / w.min(h)).min(MAX_LONG as f64 / w.max(h));
        let snap = |v: f64| (((v * s) / PATCH as f64).round() as usize).max(1) * PATCH;
        (snap(w), snap(h))
    }

    /// Relative inverse depth of an sRGB image (`rgb`: `w × h` RGB bytes, rows top to bottom),
    /// at the model's input size ([`DepthModel::input_size`]).
    pub fn infer(&self, rgb: &[u8], w: usize, h: usize) -> Result<Depth> {
        if w < 8 || h < 8 || rgb.len() < w * h * 3 {
            return Err(Error::Model(format!("the image is too small for depth ({w} × {h})")));
        }
        let (iw, ih) = Self::input_size(w, h);
        let pixels = normalize(&resample(rgb, w, h, iw, ih), iw, ih);
        let x = Tensor::from_vec(pixels, (1, 3, ih, iw), &Device::Cpu)?.to_device(&self.device)?;
        let (gh, gw) = (ih / PATCH, iw / PATCH);
        // embeddings: patches, the class token, position embeddings at this grid
        let p = self.patch.forward(&x)?.flatten_from(2)?.transpose(1, 2)?;
        let mut t = Tensor::cat(&[&self.cls, &p], 1)?;
        let pos = Tensor::from_vec(position_embeddings(&self.pos, gh, gw), (1, 1 + gh * gw, HIDDEN), &self.device)?;
        t = (t + pos)?;
        let mut feats = Vec::with_capacity(4);
        for (i, l) in self.layers.iter().enumerate() {
            t = l.forward(&t)?;
            if matches!(i + 1, 3 | 6 | 9 | 12) {
                feats.push(self.norm.forward(&t)?);
            }
        }
        // reassemble: tokens back to a grid, projected and resized to 4×, 2×, 1×, ½×
        let mut maps = Vec::with_capacity(4);
        for (i, f) in feats.iter().enumerate() {
            let g = f.narrow(1, 1, gh * gw)?.transpose(1, 2)?.reshape((1, HIDDEN, gh, gw))?;
            let g = self.project[i].forward(&g)?;
            let g = match &self.resize[i] {
                Resize::Up(c) => c.forward(&g)?,
                Resize::Same => g,
                Resize::Down(c) => c.forward(&g)?,
            };
            maps.push(self.convs[i].forward(&g)?);
        }
        // fusion, from the coarsest map up
        let rev: Vec<&Tensor> = maps.iter().rev().collect();
        let mut fused: Option<Tensor> = None;
        for (i, layer) in self.fusion.iter().enumerate() {
            let size = match rev.get(i + 1) {
                Some(next) => {
                    let (_, _, a, b) = next.dims4()?;
                    Some((a, b))
                }
                None => None,
            };
            fused = Some(match &fused {
                None => layer.forward(rev[i], None, size)?,
                Some(prev) => layer.forward(prev, Some(rev[i]), size)?,
            });
        }
        let fused = fused.ok_or_else(|| Error::Model("no fusion output".into()))?;
        let d = self.head1.forward(&fused)?.upsample_bilinear2d(ih, iw, true)?;
        let d = self.head3.forward(&self.head2.forward(&d)?.relu()?)?.relu()?;
        let values = d.flatten_all()?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
        Ok(Depth { width: iw, height: ih, values })
    }
}

/// Bilinear resample of `w × h` RGB bytes to `nw × nh`, as floats 0..1 (area-averaged first when
/// shrinking by 2× or more, so a large render does not alias).
pub(crate) fn resample(rgb: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<f32> {
    let mut src: Vec<f32> = rgb.iter().take(w * h * 3).map(|&b| f32::from(b) / 255.0).collect();
    let (mut w, mut h) = (w, h);
    while w >= nw * 2 && h >= nh * 2 {
        let (hw, hh) = (w / 2, h / 2);
        let mut half = vec![0.0; hw * hh * 3];
        for y in 0..hh {
            for x in 0..hw {
                for c in 0..3 {
                    let at = |xx: usize, yy: usize| src[(yy * w + xx) * 3 + c];
                    half[(y * hw + x) * 3 + c] = 0.25 * (at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1));
                }
            }
        }
        (src, w, h) = (half, hw, hh);
    }
    let mut out = vec![0.0; nw * nh * 3];
    let (sx, sy) = (w as f32 / nw as f32, h as f32 / nh as f32);
    for y in 0..nh {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
        let (y0, ty) = (fy.floor() as usize, fy.fract());
        let y1 = (y0 + 1).min(h - 1);
        for x in 0..nw {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
            let (x0, tx) = (fx.floor() as usize, fx.fract());
            let x1 = (x0 + 1).min(w - 1);
            for c in 0..3 {
                let at = |xx: usize, yy: usize| src[(yy * w + xx) * 3 + c];
                let top = at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx;
                let bot = at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx;
                out[(y * nw + x) * 3 + c] = top * (1.0 - ty) + bot * ty;
            }
        }
    }
    out
}

/// Interleaved RGB 0..1 → planar CHW, ImageNet-normalized.
fn normalize(rgb: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut out = vec![0.0; 3 * n];
    for i in 0..n {
        for c in 0..3 {
            out[c * n + i] = (rgb[i * 3 + c] - MEAN[c]) / STD[c];
        }
    }
    out
}

/// PyTorch's bicubic kernel (A = −0.75).
fn cubic(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let far = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)]
}

/// The pretrained `[1 + 37², 384]` position embeddings for a `gh × gw` grid: the class token's as
/// is, the grid's resized bicubically (align_corners = false).
fn position_embeddings(pos: &[f32], gh: usize, gw: usize) -> Vec<f32> {
    let n = POS_GRID;
    let mut out = Vec::with_capacity((1 + gh * gw) * HIDDEN);
    out.extend_from_slice(&pos[..HIDDEN]);
    let grid = &pos[HIDDEN..];
    let taps = |len: usize| -> Vec<([usize; 4], [f32; 4])> {
        let scale = n as f32 / len as f32;
        (0..len)
            .map(|i| {
                let x = (i as f32 + 0.5) * scale - 0.5;
                let x0 = x.floor();
                let idx = [-1i64, 0, 1, 2].map(|o| (x0 as i64 + o).clamp(0, n as i64 - 1) as usize);
                (idx, cubic(x - x0))
            })
            .collect()
    };
    let (ty, tx) = (taps(gh), taps(gw));
    for (iy, wy) in &ty {
        for (ix, wx) in &tx {
            let mut acc = [0.0f32; HIDDEN];
            for (a, &yy) in iy.iter().enumerate() {
                for (b, &xx) in ix.iter().enumerate() {
                    let wgt = wy[a] * wx[b];
                    let row = &grid[(yy * n + xx) * HIDDEN..(yy * n + xx + 1) * HIDDEN];
                    for (o, v) in acc.iter_mut().zip(row) {
                        *o += wgt * v;
                    }
                }
            }
            out.extend_from_slice(&acc);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_sizes_keep_the_shape_on_the_patch_grid() {
        for (w, h) in [(6000, 4000), (4000, 6000), (1000, 1000), (12000, 2000)] {
            let (iw, ih) = DepthModel::input_size(w, h);
            assert!(iw % PATCH == 0 && ih % PATCH == 0, "{iw} × {ih}");
            assert!(iw.min(ih) <= SHORT_SIDE + PATCH && iw.max(ih) <= MAX_LONG + PATCH, "{iw} × {ih}");
            let (a, b) = (w as f64 / h as f64, iw as f64 / ih as f64);
            assert!((a / b - 1.0).abs() < 0.05 || w.max(h) / w.min(h) > 3, "{w}×{h} → {iw}×{ih}");
        }
    }

    #[test]
    fn position_embeddings_at_the_pretrained_size_are_unchanged() {
        let pos: Vec<f32> = (0..(1 + POS_GRID * POS_GRID) * HIDDEN).map(|i| ((i * 7919) % 1000) as f32 / 1000.0).collect();
        let same = position_embeddings(&pos, POS_GRID, POS_GRID);
        assert!(same.iter().zip(&pos).all(|(a, b)| (a - b).abs() < 1e-5));
        let wide = position_embeddings(&pos, POS_GRID, 55);
        assert_eq!(wide.len(), (1 + POS_GRID * 55) * HIDDEN);
    }

    /// With the downloaded model (`LIGHTCRAFT_DEPTH_DIR`): a floor that recedes up the frame reads
    /// nearer at the bottom than at the top.
    #[test]
    fn a_receding_floor_is_nearer_at_the_bottom() {
        let Some(dir) = std::env::var_os("LIGHTCRAFT_DEPTH_DIR").map(std::path::PathBuf::from).filter(|d| is_model_dir(d)) else {
            lightcraft_testkit::skip!(Model, "no depth model (set LIGHTCRAFT_DEPTH_DIR)");
            return;
        };
        let Ok(m) = DepthModel::load_on(&dir, Device::Cpu) else {
            panic!("the depth model loads");
        };
        // a checkerboard floor in perspective under a plain sky
        let (w, h) = (640, 480);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = if y < h / 3 {
                    [150, 190, 235]
                } else {
                    let depth = 40.0 / (y as f32 - h as f32 / 3.0 + 1.0);
                    let u = (x as f32 - w as f32 / 2.0) * depth / 40.0;
                    if ((u * 0.5).floor() as i64 + (depth * 4.0).floor() as i64) % 2 == 0 { [200, 200, 200] } else { [60, 60, 60] }
                };
                rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&v);
            }
        }
        let Ok(d) = m.infer(&rgb, w, h) else {
            panic!("inference runs");
        };
        let row = |fy: f32| {
            let y = (fy * d.height as f32) as usize;
            d.values[y * d.width..(y + 1) * d.width].iter().sum::<f32>() / d.width as f32
        };
        assert!(row(0.9) > row(0.5), "bottom {} nearer than middle {}", row(0.9), row(0.5));
        assert!(d.values.iter().all(|v| v.is_finite()));
    }
}
