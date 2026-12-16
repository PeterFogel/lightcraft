//! Filling a hole in a photo: LaMa (Suvorov et al., 2021, "Resolution-robust Large Mask
//! Inpainting with Fourier Convolutions"), the big-LaMa generator on candle. A ResNet of fast
//! Fourier convolutions sees the whole image at once, so the hole is filled with structure that
//! continues what surrounds it (lines, horizons, repeating patterns), not only nearby texture.
//!
//! LightCraft uses the model as a guide at a low resolution; the pixels that end up in the photo
//! come from the photo itself (`lightcraft-inpaint`'s patch search, steered by the guide).
//!
//! The weights are not part of LightCraft: they are the big-LaMa checkpoint (Apache-2.0) converted
//! to safetensors (204 MB, no pickled code is ever read), downloaded only when the user asks for
//! it ([`FILES`], pinned by size and SHA-256). The model runs in f32 only: it loses its detail at
//! half precision.
//!
//! Modified work (Apache License 2.0, §4(b)): written by the LightCraft contributors in 2026 after
//! the FFC ResNet generator of LaMa (`saicinpainting/training/modules/ffc.py`, Copyright Samsung AI
//! Center Moscow and the LaMa authors); translated to Rust on candle, with the 2-D real FFT done as
//! matrix products. See NOTICE.

use std::path::Path;

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig, VarBuilder};

use crate::weights::{Backend, Weights};
use crate::{Error, Result};

/// The checkpoint file of a LaMa model directory.
pub const WEIGHTS_FILE: &str = "big-lama.safetensors";
/// Size of the pinned checkpoint.
pub const WEIGHTS_SIZE: u64 = 204_342_884;

/// The file [`LamaModel::load`] needs, pinned to one checkpoint (checked 2026-12-16).
pub const FILES: &[crate::fetch::FileSpec] = &[crate::fetch::FileSpec {
    name: WEIGHTS_FILE,
    size: Some(WEIGHTS_SIZE),
    sha256: Some("326ae1889b92d07c8819c35eaf561f8b290d057536eeb12524b72997f31005ec"),
    max: WEIGHTS_SIZE,
}];

/// Where the checkpoint is downloaded from (a public safetensors conversion of the Apache-2.0
/// big-LaMa release).
pub const DEFAULT_MIRRORS: &[&str] = &["https://huggingface.co/biali/big-lama/resolve/main"];

/// Environment variable with extra mirrors, tried before the default.
pub const MIRRORS_ENV: &str = "LIGHTCRAFT_LAMA_MIRRORS";

/// The mirrors to try, in order: the environment variable's, then [`DEFAULT_MIRRORS`].
pub fn mirrors(env: Option<&str>) -> Vec<String> {
    lightcraft_fetch::mirrors(env, None, DEFAULT_MIRRORS)
}

/// Whether `dir` holds the checkpoint.
pub fn is_model_dir(dir: &Path) -> bool {
    dir.join(WEIGHTS_FILE).is_file()
}

/// The side the model works best at (its training crops were 256–512).
pub const SIDE: usize = 512;
/// Input sizes are padded to a multiple of this (three stride-2 stages).
const MULTIPLE: usize = 8;
const LOCAL: usize = 128;
const GLOBAL: usize = 384;
const BLOCKS: usize = 18;
const BN_EPS: f64 = 1e-5;

/// Inference-time batch norm: `x · scale + shift` per channel.
struct Norm {
    scale: Tensor,
    shift: Tensor,
}

impl Norm {
    fn new(c: usize, vb: VarBuilder) -> Result<Self> {
        let w = vb.get(c, "weight")?;
        let b = vb.get(c, "bias")?;
        let mean = vb.get(c, "running_mean")?;
        let var = vb.get(c, "running_var")?;
        let scale = (w / (var + BN_EPS)?.sqrt()?)?;
        let shift = (b - (&mean * &scale)?)?;
        Ok(Self { scale: scale.reshape((1, c, 1, 1))?, shift: shift.reshape((1, c, 1, 1))? })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.broadcast_mul(&self.scale)?.broadcast_add(&self.shift)?)
    }
}

/// Reflection padding of the last two dimensions (PyTorch `ReflectionPad2d` / `padding_mode="reflect"`).
fn reflect_pad(x: &Tensor, p: usize) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    if p == 0 {
        return Ok(x.clone());
    }
    if p >= h || p >= w {
        return Err(Error::Model(format!("image too small to pad by {p}: {w} × {h}")));
    }
    let idx = |n: usize| -> Result<Tensor> {
        let v: Vec<u32> = (0..n + 2 * p)
            .map(|i| {
                let i = i as isize - p as isize;
                let r = if i < 0 {
                    -i
                } else if i >= n as isize {
                    2 * (n as isize - 1) - i
                } else {
                    i
                };
                r as u32
            })
            .collect();
        Ok(Tensor::from_vec(v, n + 2 * p, x.device())?)
    };
    Ok(x.index_select(&idx(h)?, 2)?.index_select(&idx(w)?, 3)?)
}

/// A convolution without bias that pads by reflection first.
struct ReflectConv {
    conv: Conv2d,
    pad: usize,
}

impl ReflectConv {
    fn new(i: usize, o: usize, k: usize, stride: usize, vb: VarBuilder) -> Result<Self> {
        let conv = candle_nn::conv2d_no_bias(i, o, k, Conv2dConfig { stride, ..Default::default() }, vb)?;
        Ok(Self { conv, pad: k / 2 })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.conv.forward(&reflect_pad(x, self.pad)?)?)
    }
}

/// The DFT matrices of one bottleneck size, for the orthonormal 2-D real FFT and its inverse.
struct Dft {
    h: usize,
    w: usize,
    /// `[W, W/2+1]`: cos and −sin of the forward transform along a row
    fw_cos: Tensor,
    fw_sin: Tensor,
    /// `[H, H]`: cos and sin along a column (symmetric)
    col_cos: Tensor,
    col_sin: Tensor,
    /// `[W/2+1, W]`: cos and sin of the inverse along a row, with the Hermitian weights folded in
    inv_cos: Tensor,
    inv_sin: Tensor,
}

impl Dft {
    fn new(h: usize, w: usize, device: &Device) -> Result<Self> {
        let wf = w / 2 + 1;
        let tau = std::f64::consts::TAU;
        let mut fc = vec![0f32; w * wf];
        let mut fs = vec![0f32; w * wf];
        let mut ic = vec![0f32; wf * w];
        let mut is = vec![0f32; wf * w];
        for n in 0..w {
            for k in 0..wf {
                let a = tau * ((n * k) % w) as f64 / w as f64;
                fc[n * wf + k] = a.cos() as f32;
                fs[n * wf + k] = -a.sin() as f32;
                // the bins that stand for two (k and W − k) count twice; DC and Nyquist once
                let weight = if k == 0 || (w.is_multiple_of(2) && k == w / 2) { 1.0 } else { 2.0 };
                ic[k * w + n] = (weight * a.cos()) as f32;
                is[k * w + n] = (weight * a.sin()) as f32;
            }
        }
        let mut cc = vec![0f32; h * h];
        let mut cs = vec![0f32; h * h];
        for n in 0..h {
            for k in 0..h {
                let a = tau * ((n * k) % h) as f64 / h as f64;
                cc[n * h + k] = a.cos() as f32;
                cs[n * h + k] = a.sin() as f32;
            }
        }
        Ok(Self {
            h,
            w,
            fw_cos: Tensor::from_vec(fc, (w, wf), device)?,
            fw_sin: Tensor::from_vec(fs, (w, wf), device)?,
            col_cos: Tensor::from_vec(cc, (h, h), device)?,
            col_sin: Tensor::from_vec(cs, (h, h), device)?,
            inv_cos: Tensor::from_vec(ic, (wf, w), device)?,
            inv_sin: Tensor::from_vec(is, (wf, w), device)?,
        })
    }

    /// Multiplies every row (last dimension) of `x` by `m`.
    fn rows(x: &Tensor, m: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let o = m.dim(1)?;
        Ok(x.reshape((b * c * h, w))?.matmul(m)?.reshape((b, c, h, o))?)
    }

    /// Multiplies every column (third dimension) of `x` by the symmetric `m`.
    fn cols(x: &Tensor, m: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let t = x.transpose(2, 3)?.contiguous()?.reshape((b * c * w, h))?.matmul(m)?;
        Ok(t.reshape((b, c, w, h))?.transpose(2, 3)?.contiguous()?)
    }

    /// `rfft2(x, norm="ortho")` of `[B, C, H, W]`: real and imaginary parts, `[B, C, H, W/2+1]` each.
    fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let s = 1.0 / ((self.h * self.w) as f64).sqrt();
        let re = Self::rows(x, &self.fw_cos)?;
        let im = Self::rows(x, &self.fw_sin)?;
        // along the columns, multiply by e^{−iθ} = cos − i·sin
        let r = (Self::cols(&re, &self.col_cos)? + Self::cols(&im, &self.col_sin)?)?;
        let i = (Self::cols(&im, &self.col_cos)? - Self::cols(&re, &self.col_sin)?)?;
        Ok(((r * s)?, (i * s)?))
    }

    /// `irfft2(re + i·im, s=(H, W), norm="ortho")`.
    fn inverse(&self, re: &Tensor, im: &Tensor) -> Result<Tensor> {
        let s = 1.0 / ((self.h * self.w) as f64).sqrt();
        // along the columns, multiply by e^{+iθ}
        let r = (Self::cols(re, &self.col_cos)? - Self::cols(im, &self.col_sin)?)?;
        let i = (Self::cols(re, &self.col_sin)? + Self::cols(im, &self.col_cos)?)?;
        let x = (Self::rows(&r, &self.inv_cos)? - Self::rows(&i, &self.inv_sin)?)?;
        Ok((x * s)?)
    }
}

/// The global branch's spectral transform: 1×1 conv down to half, a convolution in the frequency
/// domain, and 1×1 conv back up, with a residual around the frequency part.
struct Spectral {
    conv1: Conv2d,
    norm1: Norm,
    fu_conv: Conv2d,
    fu_norm: Norm,
    conv2: Conv2d,
}

impl Spectral {
    fn new(vb: VarBuilder) -> Result<Self> {
        let half = GLOBAL / 2;
        let k1 = Conv2dConfig::default();
        Ok(Self {
            conv1: candle_nn::conv2d_no_bias(GLOBAL, half, 1, k1, vb.pp("conv1.0"))?,
            norm1: Norm::new(half, vb.pp("conv1.1"))?,
            fu_conv: candle_nn::conv2d_no_bias(2 * half, 2 * half, 1, k1, vb.pp("fu.conv_layer"))?,
            fu_norm: Norm::new(2 * half, vb.pp("fu.bn"))?,
            conv2: candle_nn::conv2d_no_bias(half, GLOBAL, 1, k1, vb.pp("conv2"))?,
        })
    }

    fn forward(&self, x: &Tensor, dft: &Dft) -> Result<Tensor> {
        let x = self.norm1.forward(&self.conv1.forward(x)?)?.relu()?;
        let (b, c, h, _) = x.dims4()?;
        let (re, im) = dft.forward(&x)?;
        let wf = re.dim(3)?;
        // channels interleaved as (c, real/imag), the layout the weights were trained on
        let f = Tensor::stack(&[&re, &im], 2)?.reshape((b, 2 * c, h, wf))?;
        let f = self.fu_norm.forward(&self.fu_conv.forward(&f)?)?.relu()?;
        let f = f.reshape((b, c, 2, h, wf))?;
        let re = f.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
        let im = f.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?;
        let fu = dft.inverse(&re, &im)?;
        Ok(self.conv2.forward(&(x + fu)?)?)
    }
}

/// One fast Fourier convolution with batch norm and ReLU on its local and global branches.
struct Ffc {
    l2l: ReflectConv,
    g2l: ReflectConv,
    l2g: ReflectConv,
    g2g: Spectral,
    bn_l: Norm,
    bn_g: Norm,
}

impl Ffc {
    fn new(vb: VarBuilder) -> Result<Self> {
        let f = vb.pp("ffc");
        Ok(Self {
            l2l: ReflectConv::new(LOCAL, LOCAL, 3, 1, f.pp("convl2l"))?,
            g2l: ReflectConv::new(GLOBAL, LOCAL, 3, 1, f.pp("convg2l"))?,
            l2g: ReflectConv::new(LOCAL, GLOBAL, 3, 1, f.pp("convl2g"))?,
            g2g: Spectral::new(f.pp("convg2g"))?,
            bn_l: Norm::new(LOCAL, vb.pp("bn_l"))?,
            bn_g: Norm::new(GLOBAL, vb.pp("bn_g"))?,
        })
    }

    fn forward(&self, l: &Tensor, g: &Tensor, dft: &Dft) -> Result<(Tensor, Tensor)> {
        let ol = (self.l2l.forward(l)? + self.g2l.forward(g)?)?;
        let og = (self.l2g.forward(l)? + self.g2g.forward(g, dft)?)?;
        Ok((self.bn_l.forward(&ol)?.relu()?, self.bn_g.forward(&og)?.relu()?))
    }
}

/// A convolution, batch norm and ReLU of the local branch alone (the stem and the downsampling).
struct ConvNormRelu {
    conv: ReflectConv,
    norm: Norm,
}

impl ConvNormRelu {
    fn new(i: usize, o: usize, k: usize, stride: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self { conv: ReflectConv::new(i, o, k, stride, vb.pp("ffc.convl2l"))?, norm: Norm::new(o, vb.pp("bn_l"))? })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.norm.forward(&self.conv.forward(x)?)?.relu()?)
    }
}

struct Up {
    conv: ConvTranspose2d,
    norm: Norm,
}

impl Up {
    fn new(i: usize, o: usize, vb: VarBuilder, n: usize) -> Result<Self> {
        let cfg = ConvTranspose2dConfig { padding: 1, output_padding: 1, stride: 2, dilation: 1 };
        Ok(Self { conv: candle_nn::conv_transpose2d(i, o, 3, cfg, vb.pp(n.to_string()))?, norm: Norm::new(o, vb.pp((n + 1).to_string()))? })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.norm.forward(&self.conv.forward(x)?)?.relu()?)
    }
}

/// The big-LaMa generator.
pub struct LamaModel {
    device: Device,
    stem: ConvNormRelu,
    down: [ConvNormRelu; 2],
    split_l: ConvNormRelu,
    split_g: ReflectConv,
    split_bn_g: Norm,
    blocks: Vec<[Ffc; 2]>,
    up: [Up; 3],
    out: Conv2d,
}

impl LamaModel {
    /// Loads the checkpoint in `dir` on the best device available (Metal on a Mac, else the CPU).
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_on(dir, crate::best_device())
    }

    pub fn load_on(dir: &Path, device: Device) -> Result<Self> {
        let path = dir.join(WEIGHTS_FILE);
        if !path.is_file() {
            return Err(Error::Model(format!("{} not found", path.display())));
        }
        let w = Weights::open(&path)?;
        let vb = VarBuilder::from_backend(Box::new(Backend(w)), DType::F32, device.clone());
        let m = vb.pp("generator.model");
        let blocks = (0..BLOCKS)
            .map(|i| {
                let b = m.pp((5 + i).to_string());
                Ok([Ffc::new(b.pp("conv1"))?, Ffc::new(b.pp("conv2"))?])
            })
            .collect::<Result<Vec<_>>>()?;
        let s = m.pp("4");
        Ok(Self {
            stem: ConvNormRelu::new(4, 64, 7, 1, m.pp("1"))?,
            down: [ConvNormRelu::new(64, 128, 3, 2, m.pp("2"))?, ConvNormRelu::new(128, 256, 3, 2, m.pp("3"))?],
            split_l: ConvNormRelu::new(256, LOCAL, 3, 2, s.clone())?,
            split_g: ReflectConv::new(256, GLOBAL, 3, 2, s.pp("ffc.convl2g"))?,
            split_bn_g: Norm::new(GLOBAL, s.pp("bn_g"))?,
            blocks,
            up: [Up::new(512, 256, m.clone(), 24)?, Up::new(256, 128, m.clone(), 27)?, Up::new(128, 64, m.clone(), 30)?],
            out: candle_nn::conv2d(64, 3, 7, Conv2dConfig::default(), m.pp("34"))?,
            device,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Fills the hole in a `w × h` image. `rgb` is interleaved RGB in 0..1, `hole` one value per
    /// pixel (above 0.5 = to fill). Returns interleaved RGB 0..1 of the same size, the known
    /// pixels unchanged. Sizes are padded to a multiple of 8 by reflection; for a good result keep
    /// the longer side near [`SIDE`].
    pub fn infer(&self, rgb: &[f32], hole: &[f32], w: usize, h: usize) -> Result<Vec<f32>> {
        if w < 8 || h < 8 || rgb.len() != w * h * 3 || hole.len() != w * h {
            return Err(Error::Model(format!("bad inpainting input: {w} × {h}")));
        }
        let pw = w.div_ceil(MULTIPLE) * MULTIPLE;
        let ph = h.div_ceil(MULTIPLE) * MULTIPLE;
        // planar [masked image, mask], padded by reflection on the right and bottom
        let mut planes = vec![0f32; 4 * pw * ph];
        for y in 0..ph {
            let sy = if y < h { y } else { 2 * (h - 1) - y.min(2 * (h - 1)) };
            for x in 0..pw {
                let sx = if x < w { x } else { 2 * (w - 1) - x.min(2 * (w - 1)) };
                let i = sy * w + sx;
                let m = if hole[i] > 0.5 { 1.0 } else { 0.0 };
                for c in 0..3 {
                    planes[c * pw * ph + y * pw + x] = rgb[i * 3 + c].clamp(0.0, 1.0) * (1.0 - m);
                }
                planes[3 * pw * ph + y * pw + x] = m;
            }
        }
        let x = Tensor::from_vec(planes, (1, 4, ph, pw), &Device::Cpu)?.to_device(&self.device)?;
        let out = self.forward(&x)?;
        let out = out.flatten_all()?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
        let mut res = rgb.to_vec();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if hole[i] > 0.5 {
                    for c in 0..3 {
                        res[i * 3 + c] = out[c * pw * ph + y * pw + x];
                    }
                }
            }
        }
        Ok(res)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.stem.forward(x)?;
        let x = self.down[1].forward(&self.down[0].forward(&x)?)?;
        let mut l = self.split_l.forward(&x)?;
        let mut g = self.split_bn_g.forward(&self.split_g.forward(&x)?)?.relu()?;
        let (_, _, bh, bw) = l.dims4()?;
        let dft = Dft::new(bh, bw, &self.device)?;
        for [a, b] in &self.blocks {
            let (l1, g1) = a.forward(&l, &g, &dft)?;
            let (l2, g2) = b.forward(&l1, &g1, &dft)?;
            l = (l + l2)?;
            g = (g + g2)?;
        }
        let mut x = Tensor::cat(&[&l, &g], 1)?;
        for u in &self.up {
            x = u.forward(&x)?;
        }
        let x = self.out.forward(&reflect_pad(&x, 3)?)?;
        Ok(candle_nn::ops::sigmoid(&x)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_rfft2(x: &[f32], h: usize, w: usize) -> (Vec<f64>, Vec<f64>) {
        let wf = w / 2 + 1;
        let mut re = vec![0.0; h * wf];
        let mut im = vec![0.0; h * wf];
        let s = 1.0 / ((h * w) as f64).sqrt();
        for k1 in 0..h {
            for k2 in 0..wf {
                for n1 in 0..h {
                    for n2 in 0..w {
                        let a = -std::f64::consts::TAU * ((k1 * n1) as f64 / h as f64 + (k2 * n2) as f64 / w as f64);
                        re[k1 * wf + k2] += x[n1 * w + n2] as f64 * a.cos() * s;
                        im[k1 * wf + k2] += x[n1 * w + n2] as f64 * a.sin() * s;
                    }
                }
            }
        }
        (re, im)
    }

    #[test]
    fn the_matrix_fft_matches_the_definition_and_inverts() {
        for (h, w) in [(6, 8), (5, 7)] {
            let x: Vec<f32> = (0..h * w).map(|i| ((i * 37 % 11) as f32 - 5.0) / 3.0).collect();
            let t = Tensor::from_vec(x.clone(), (1, 1, h, w), &Device::Cpu).unwrap();
            let dft = Dft::new(h, w, &Device::Cpu).unwrap();
            let (re, im) = dft.forward(&t).unwrap();
            let (wr, wi) = naive_rfft2(&x, h, w);
            let re = re.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let im = im.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            for i in 0..wr.len() {
                assert!((re[i] as f64 - wr[i]).abs() < 1e-4 && (im[i] as f64 - wi[i]).abs() < 1e-4, "bin {i} of {h}×{w}");
            }
            let (re, im) = dft.forward(&t).unwrap();
            let back = dft.inverse(&re, &im).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            for (a, b) in back.iter().zip(&x) {
                assert!((a - b).abs() < 1e-4, "round trip of {h}×{w}");
            }
        }
    }

    #[test]
    fn reflection_padding_mirrors_without_repeating_the_edge() {
        let t = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (1, 1, 2, 3), &Device::Cpu).unwrap();
        let p = reflect_pad(&t, 1).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // row −1 mirrors row 1, column −1 mirrors column 1
        assert_eq!(&p[..5], &[5., 4., 5., 6., 5.]);
        assert_eq!(&p[5..10], &[2., 1., 2., 3., 2.]);
    }

    /// With the downloaded model (`LIGHTCRAFT_LAMA_DIR`): a hole across vertical stripes is filled
    /// with the stripes, not with their average.
    #[test]
    fn a_hole_in_stripes_is_filled_with_stripes() {
        let Some(dir) = std::env::var_os("LIGHTCRAFT_LAMA_DIR").map(std::path::PathBuf::from).filter(|d| is_model_dir(d)) else {
            lightcraft_testkit::skip!(Model, "no LaMa model (set LIGHTCRAFT_LAMA_DIR)");
            return;
        };
        let Ok(m) = LamaModel::load_on(&dir, Device::Cpu) else {
            panic!("the LaMa model loads");
        };
        let (w, h) = (256, 200);
        let light = |x: usize| (x / 16).is_multiple_of(2);
        let mut rgb = vec![0f32; w * h * 3];
        let mut hole = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let v = if light(x) { [0.85, 0.8, 0.7] } else { [0.15, 0.2, 0.3] };
                rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&v);
                if (70..130).contains(&y) && (90..170).contains(&x) {
                    hole[y * w + x] = 1.0;
                }
            }
        }
        let Ok(out) = m.infer(&rgb, &hole, w, h) else {
            panic!("inference runs");
        };
        let (mut on, mut off, mut n_on, mut n_off) = (0.0, 0.0, 0, 0);
        for y in 75..125 {
            for x in 90..170 {
                // the middle of each stripe, away from its edges
                if x % 16 < 4 || x % 16 > 11 {
                    continue;
                }
                let v = out[(y * w + x) * 3];
                if light(x) {
                    (on, n_on) = (on + v, n_on + 1);
                } else {
                    (off, n_off) = (off + v, n_off + 1);
                }
            }
        }
        let (on, off) = (on / n_on as f32, off / n_off as f32);
        assert!(on > off + 0.3, "light stripes {on} vs dark {off}");
    }
}
