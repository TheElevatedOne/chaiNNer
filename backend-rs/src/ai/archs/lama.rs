//! LaMa inpainting: fast Fourier convolution ResNet (`FFCResNetGenerator`).

use anyhow::{Result, bail};
use burn::tensor::activation::{relu, sigmoid};
use burn::tensor::module::conv_transpose2d;
use burn::tensor::ops::ConvTransposeOptions;
use burn::tensor::{Device, Tensor, TensorCreationOptions, TensorData};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

fn mat(rows: usize, cols: usize, dev: &Device, like: &Tensor<4>, f: impl Fn(usize, usize) -> f64) -> Tensor<2> {
    let v: Vec<f32> = (0..rows * cols).map(|i| f(i / cols, i % cols) as f32).collect();
    Tensor::<2>::from_data(TensorData::new(v, [rows, cols]), TensorCreationOptions::new(dev.clone()).with_dtype(like.dtype()))
}

fn mm_last(x: Tensor<4>, m: &Tensor<2>) -> Tensor<4> {
    let [a, b, c, d] = x.dims();
    let n = m.dims()[1];
    x.reshape([a * b * c, d]).matmul(m.clone()).reshape([a, b, c, n])
}

/// DFT matrices for an H x W real signal: (cos_w, -sin_w) W x Wf, (cos_h, -sin_h) H x H,
/// and the c2r inverse along W (Wf x W).
struct Dft {
    cw: Tensor<2>,
    sw: Tensor<2>,
    ch: Tensor<2>,
    sh: Tensor<2>,
    icw: Tensor<2>,
    isw: Tensor<2>,
    scale: f64,
}

impl Dft {
    fn new(h: usize, w: usize, like: &Tensor<4>) -> Dft {
        use std::f64::consts::TAU;
        let dev = like.device();
        let wf = w / 2 + 1;
        let ang = |a: usize, b: usize, n: usize| TAU * ((a * b) % n) as f64 / n as f64;
        let wl = |l: usize| if l == 0 || (w % 2 == 0 && l == w / 2) { 1.0 } else { 2.0 };
        Dft {
            cw: mat(w, wf, &dev, like, |n, l| ang(n, l, w).cos()),
            sw: mat(w, wf, &dev, like, |n, l| -ang(n, l, w).sin()),
            ch: mat(h, h, &dev, like, |k, m| ang(k, m, h).cos()),
            sh: mat(h, h, &dev, like, |k, m| -ang(k, m, h).sin()),
            icw: mat(wf, w, &dev, like, |l, n| wl(l) * ang(n, l, w).cos()),
            isw: mat(wf, w, &dev, like, |l, n| -wl(l) * ang(n, l, w).sin()),
            scale: 1.0 / ((h * w) as f64).sqrt(),
        }
    }

    /// `rfftn(x, dim=(-2, -1), norm="ortho")` as (re, im).
    fn rfft2(&self, x: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let ar = mm_last(x.clone(), &self.cw).swap_dims(2, 3);
        let ai = mm_last(x, &self.sw).swap_dims(2, 3);
        let yr = mm_last(ar.clone(), &self.ch) - mm_last(ai.clone(), &self.sh);
        let yi = mm_last(ai, &self.ch) + mm_last(ar, &self.sh);
        (yr.swap_dims(2, 3) * self.scale, yi.swap_dims(2, 3) * self.scale)
    }

    /// `irfftn(re + i im, s=(H, W), norm="ortho")`.
    fn irfft2(&self, yr: Tensor<4>, yi: Tensor<4>) -> Tensor<4> {
        let (yr, yi) = (yr.swap_dims(2, 3), yi.swap_dims(2, 3));
        let zr = (mm_last(yr.clone(), &self.ch) + mm_last(yi.clone(), &self.sh)).swap_dims(2, 3);
        let zi = (mm_last(yi, &self.ch) - mm_last(yr, &self.sh)).swap_dims(2, 3);
        (mm_last(zr, &self.icw) + mm_last(zi, &self.isw)) * self.scale
    }
}

fn bn(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    nn::batch_norm(p, name, x, 1e-5)
}

/// `FourierUnit` (no SE, no positional encoding, no spatial scaling).
fn fourier_unit(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let [b, c, h, w] = x.dims();
    let dft = Dft::new(h, w, &x);
    let (re, im) = dft.rfft2(x);
    let wf = w / 2 + 1;
    let f: Tensor<4> = Tensor::stack::<5>(vec![re, im], 2).reshape([b, 2 * c, h, wf]);
    let f = relu(bn(p, &format!("{pre}.bn"), nn::conv(p, &format!("{pre}.conv_layer"), f, 1, 0)?)?);
    let oc = f.dims()[1] / 2;
    let f = f.reshape([b, oc, 2, h, wf]);
    let re = f.clone().slice([0..b, 0..oc, 0..1, 0..h, 0..wf]).reshape([b, oc, h, wf]);
    let im = f.slice([0..b, 0..oc, 1..2, 0..h, 0..wf]).reshape([b, oc, h, wf]);
    Ok(dft.irfft2(re, im))
}

fn spectral(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let x = relu(bn(p, &format!("{pre}.conv1.1"), nn::conv(p, &format!("{pre}.conv1.0"), x, 1, 0)?)?);
    let fu = fourier_unit(p, &format!("{pre}.fu"), x.clone())?;
    nn::conv(p, &format!("{pre}.conv2"), x + fu, 1, 0)
}

/// Conv2d with `padding_mode="reflect"`.
fn conv_reflect(p: &Params, name: &str, x: Tensor<4>, stride: usize) -> Result<Tensor<4>> {
    let k = p.shape(&format!("{name}.weight")).map(|s| s[2]).unwrap_or(3);
    let pad = if k == 3 { 1 } else { 0 };
    let x = if pad > 0 { nn::pad_reflect4(x, pad, pad, pad, pad) } else { x };
    nn::conv(p, name, x, stride, 0)
}

type Pair = (Tensor<4>, Option<Tensor<4>>);

/// `FFC_BN_ACT` with ReLU.
fn ffc_bn_act(p: &Params, pre: &str, (xl, xg): Pair, stride: usize) -> Result<Pair> {
    let f = format!("{pre}.ffc");
    let mut l = None;
    let mut g = None;
    if p.has(&format!("{f}.convl2l.weight")) {
        let mut v = conv_reflect(p, &format!("{f}.convl2l"), xl.clone(), stride)?;
        if let (true, Some(xg)) = (p.has(&format!("{f}.convg2l.weight")), &xg) {
            v = v + conv_reflect(p, &format!("{f}.convg2l"), xg.clone(), stride)?;
        }
        l = Some(v);
    }
    if p.has(&format!("{f}.convl2g.weight")) {
        let mut v = conv_reflect(p, &format!("{f}.convl2g"), xl, stride)?;
        if let (true, Some(xg)) = (p.has(&format!("{f}.convg2g.conv1.0.weight")), xg) {
            v = v + spectral(p, &format!("{f}.convg2g"), xg)?;
        }
        g = Some(v);
    }
    let Some(l) = l else { bail!("LaMa: no local output at {pre}") };
    let l = relu(bn(p, &format!("{pre}.bn_l"), l)?);
    let g = match g {
        Some(g) => Some(relu(bn(p, &format!("{pre}.bn_g"), g)?)),
        None => None,
    };
    Ok((l, g))
}

struct LaMa {
    len: usize,
}

impl LaMa {
    fn generator(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let m = "model.model";
        let mut pair: Pair = (nn::pad_reflect4(x, 3, 3, 3, 3), None);
        let mut i = 1;
        let mut first = true;
        while p.has(&format!("{m}.{i}.ffc.convl2l.weight")) {
            pair = ffc_bn_act(p, &format!("{m}.{i}"), pair, if first { 1 } else { 2 })?;
            first = false;
            i += 1;
        }
        while p.has(&format!("{m}.{i}.conv1.ffc.convl2l.weight")) {
            let (il, ig) = pair.clone();
            let a = ffc_bn_act(p, &format!("{m}.{i}.conv1"), pair, 1)?;
            let (l, g) = ffc_bn_act(p, &format!("{m}.{i}.conv2"), a, 1)?;
            pair = (il + l, match (ig, g) {
                (Some(a), Some(b)) => Some(a + b),
                (a, b) => a.or(b),
            });
            i += 1;
        }
        let mut x = match pair {
            (l, Some(g)) => Tensor::cat(vec![l, g], 1),
            (l, None) => l,
        };
        i += 1; // ConcatTupleLayer
        while p.has(&format!("{m}.{}.running_mean", i + 1)) {
            let w = p.get::<4>(&format!("{m}.{i}.weight"))?;
            let b = p.opt::<1>(&format!("{m}.{i}.bias"))?;
            x = conv_transpose2d(x, w, b, ConvTransposeOptions::new([2, 2], [1, 1], [1, 1], [1, 1], 1));
            x = relu(bn(p, &format!("{m}.{}", i + 1), x)?);
            i += 3;
        }
        let last = self.len - 1;
        Ok(sigmoid(nn::conv(p, &format!("{m}.{last}"), nn::pad_reflect4(x, 3, 3, 3, 3), 1, 0)?))
    }
}

impl Network for LaMa {
    fn forward(&self, _p: &Params, _x: Tensor<4>) -> Result<Tensor<4>> {
        bail!("LaMa needs an image and a mask")
    }

    fn forward_masked(&self, p: &Params, img: Tensor<4>, mask: Tensor<4>) -> Result<Tensor<4>> {
        let inv = mask.clone().neg() + 1.0;
        let masked = img.clone() * inv.clone();
        let out = self.generator(p, Tensor::cat(vec![masked, mask.clone()], 1))?;
        Ok(mask * out + inv * img)
    }
}

pub fn load(mut sd: StateDict) -> Result<ModelDescriptor> {
    for k in sd.keys.clone() {
        if k.contains("generator.model") {
            sd.rename(&k, &k.replace("generator.model", "model.model"));
        }
    }
    let in_nc = dim(&sd, "model.model.1.ffc.convl2l.weight", 1)?;
    let len = seq_len(&sd, "model.model");
    let out_nc = dim(&sd, &format!("model.model.{}.weight", len - 1), 0)?;
    let mut d = Desc::sr(1, in_nc - 1, out_nc, vec![]);
    d.purpose = "Inpainting";
    d.supports_half = false;
    d.size_req = SizeReq::new(16, 8, false);
    Ok(ModelDescriptor::new("LaMa", "LaMa", d, Box::new(LaMa { len }), sd))
}
