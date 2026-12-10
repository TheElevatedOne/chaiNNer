//! NCNN inference on Burn: interprets the layers of a param/bin model.
//! Blobs are batch-less ncnn mats: dims 1 (w), 2 (h, w), 3 (c, h, w), stored as
//! [1, c, h, w] tensors.

use std::collections::HashMap;

use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::tensor::activation::{gelu, leaky_relu, prelu, relu, sigmoid, softmax};
use burn::tensor::module::{avg_pool2d, conv_transpose2d, conv2d, interpolate, max_pool2d};
use burn::tensor::ops::{AvgPoolOptions, ConvOptions, ConvTransposeOptions, InterpolateMode, InterpolateOptions, MaxPoolOptions, PadMode};
use burn::tensor::{DType, Device, Int, Tensor, TensorCreationOptions, TensorData};

use super::model::{Layer, Model};

#[derive(Clone)]
pub struct Blob {
    pub t: Tensor<4>,
    pub dims: usize,
}

impl Blob {
    fn chw(&self) -> [usize; 3] {
        let [_, c, h, w] = self.t.dims();
        [c, h, w]
    }
}

pub struct Net {
    model: Model,
    dev: Device,
    weights: HashMap<(usize, usize), Tensor<4>>,
}

fn act(x: Tensor<4>, ty: i64, p: &[f64]) -> Tensor<4> {
    match ty {
        1 => relu(x),
        2 => leaky_relu(x, p.first().copied().unwrap_or(0.0)),
        3 => x.clamp(p.first().copied().unwrap_or(f32::MIN as f64), p.get(1).copied().unwrap_or(f32::MAX as f64)),
        4 => sigmoid(x),
        5 => x.clone() * (x.exp() + 1.0).log().tanh(),
        6 => {
            let (a, b) = (p.first().copied().unwrap_or(0.2), p.get(1).copied().unwrap_or(0.5));
            x.clone() * (x * a + b).clamp(0.0, 1.0)
        }
        _ => x,
    }
}

impl Net {
    pub fn new(model: Model, dev: &Device) -> Result<Net> {
        let mut weights = HashMap::new();
        let opts = || TensorCreationOptions::new(dev.clone()).with_dtype(DType::F32);
        for (i, l) in model.layers.iter().enumerate() {
            if l.op == "ncnnfused" {
                continue;
            }
            // ncnn reads weights sequentially, so they are addressed by position (converted
            // models name them differently, e.g. InnerProduct "B"/"C")
            for (k, (_, w)) in l.weights.iter().enumerate() {
                let n = w.data.len();
                let conv = matches!(l.op.as_str(), "Convolution" | "ConvolutionDepthWise" | "Deconvolution") && k == 0;
                let shape = if conv {
                    // [out, in / groups, kh, kw] from the params
                    let (no, kw, kh) = (l.p(0).i().max(1) as usize, l.p(1).i().max(1) as usize, l.p(11).i().max(1) as usize);
                    ensure!(n % (no * kw * kh) == 0, "bad weight size in {}", l.name);
                    [no, n / (no * kw * kh), kh, kw]
                } else {
                    [1, 1, 1, n]
                };
                weights.insert((i, k), Tensor::<4>::from_data(TensorData::new(w.data.clone(), shape), opts()));
            }
        }
        Ok(Net { model, dev: dev.clone(), weights })
    }

    fn w(&self, i: usize, name: &str) -> Result<Tensor<4>> {
        let k = match name {
            "weight" | "slope" | "scale" => 0,
            "mean" | "bias" => 1,
            "variance" => 2,
            _ => 3,
        };
        let k = if self.model.layers[i].op == "BatchNorm" && name == "bias" { 3 } else { k };
        self.weights.get(&(i, k)).cloned().ok_or_else(|| anyhow!("layer {} has no {name} weight", self.model.layers[i].name))
    }

    fn per_channel(&self, i: usize, name: &str, c: usize) -> Result<Tensor<4>> {
        Ok(self.w(i, name)?.reshape([1, c, 1, 1]))
    }

    /// Run with a [1, c, h, w] input; returns blob `output`.
    pub fn run(&self, input: Tensor<4>, output: &str, check: &dyn Fn() -> Result<()>) -> Result<Tensor<4>> {
        let mut blobs: HashMap<String, Blob> = HashMap::new();
        for (i, l) in self.model.layers.iter().enumerate() {
            if l.op == "ncnnfused" {
                continue;
            }
            if i % 32 == 0 {
                check()?;
            }
            let outs = if l.op == "Input" {
                vec![Blob { t: input.clone(), dims: 3 }]
            } else {
                let ins: Vec<Blob> = l.inputs.iter().map(|n| blobs.get(n).cloned().ok_or_else(|| anyhow!("NCNN layer {} uses unknown blob {n}", l.name))).collect::<Result<_>>()?;
                self.layer(i, l, ins).with_context(|| format!("NCNN layer {} ({})", l.name, l.op))?
            };
            for (name, b) in l.outputs.iter().zip(outs) {
                blobs.insert(name.clone(), b);
            }
            if let Some(b) = blobs.remove(output) {
                return Ok(b.t);
            }
        }
        bail!("NCNN model has no blob named {output}")
    }

    fn layer(&self, i: usize, l: &Layer, ins: Vec<Blob>) -> Result<Vec<Blob>> {
        let p = |k: i64| l.p(k);
        let pi = |k: i64| l.p(k).i();
        let pf = |k: i64| l.p(k).f();
        let x = || ins.first().cloned().ok_or_else(|| anyhow!("missing input"));
        let one = |t: Tensor<4>, dims: usize| Ok(vec![Blob { t, dims }]);
        let actp: Vec<f64> = p(10).list().iter().skip(1).map(|v| v.f()).collect();
        match l.op.as_str() {
            "Split" => {
                let b = x()?;
                Ok(vec![b; l.num_outputs])
            }
            "Noop" | "Dropout" => {
                let b = x()?;
                let s = if l.op == "Dropout" { pf(0) } else { 1.0 };
                one(if s != 1.0 { b.t * s } else { b.t }, b.dims)
            }
            "Convolution" | "ConvolutionDepthWise" => {
                let b = x()?;
                let [c, h, w] = b.chw();
                let (kw, kh) = (pi(1) as usize, pi(11) as usize);
                let (dw, dh) = (pi(2) as usize, pi(12) as usize);
                let (sw, sh) = (pi(3) as usize, pi(13) as usize);
                let (mut pl, mut pr, mut pt, mut pb) = (pi(4), pi(15), pi(14), pi(16));
                if pl == -233 || pl == -234 {
                    // SAME_UPPER / SAME_LOWER
                    let tw = ((w as i64 - 1) / sw as i64 * sw as i64 + (dw * (kw - 1) + 1) as i64 - w as i64).max(0);
                    let th = ((h as i64 - 1) / sh as i64 * sh as i64 + (dh * (kh - 1) + 1) as i64 - h as i64).max(0);
                    let upper = pl == -233;
                    (pl, pr) = if upper { (tw / 2, tw - tw / 2) } else { (tw - tw / 2, tw / 2) };
                    (pt, pb) = if upper { (th / 2, th - th / 2) } else { (th - th / 2, th / 2) };
                }
                let groups = if l.op == "ConvolutionDepthWise" { pi(7) as usize } else { 1 };
                let wt = self.w(i, "weight")?;
                let bias = if pi(5) != 0 { Some(self.w(i, "bias")?.reshape([pi(0) as usize])) } else { None };
                let mut xt = b.t;
                let padv = pf(18);
                if pl != pr || pt != pb || padv != 0.0 {
                    xt = xt.pad((pl as usize, pr as usize, pt as usize, pb as usize), PadMode::Constant(padv as f32));
                    (pl, pt) = (0, 0);
                }
                let _ = c;
                let y = conv2d(xt, wt, bias, ConvOptions::new([sh, sw], [pt as usize, pl as usize], [dh, dw], groups));
                one(act(y, pi(9), &actp), 3)
            }
            "Deconvolution" => {
                let b = x()?;
                let (kw, kh) = (pi(1) as usize, pi(11) as usize);
                let (dw, dh) = (pi(2) as usize, pi(12) as usize);
                let (sw, sh) = (pi(3) as usize, pi(13) as usize);
                let (pl, pr, pt, pb) = (pi(4), pi(15), pi(14), pi(16));
                let (opr, opb) = (pi(18), pi(19));
                ensure!(pl >= 0 && pt >= 0, "SAME padding in Deconvolution is not supported");
                // ncnn stores [out, in, kh, kw]; burn wants [in, out, kh, kw]
                let wt = self.w(i, "weight")?.swap_dims(0, 1);
                let bias = if pi(5) != 0 { Some(self.w(i, "bias")?.reshape([pi(0) as usize])) } else { None };
                let y = conv_transpose2d(b.t, wt, bias, ConvTransposeOptions::new([sh, sw], [0, 0], [0, 0], [dh, dw], 1));
                let [n, c, h, w] = y.dims();
                let _ = (kw, kh);
                let (oh, ow) = (pi(21), pi(20));
                let y = if oh > 0 && ow > 0 {
                    // output_w/h given: pad split like ncnn (extra on the right/bottom)
                    let (ew, eh) = (w as i64 - ow, h as i64 - oh);
                    let (l0, t0) = (ew / 2, eh / 2);
                    y.slice([0..n, 0..c, t0 as usize..(t0 + oh) as usize, l0 as usize..(l0 + ow) as usize])
                } else {
                    let y = if opr > 0 || opb > 0 { y.pad((0, opr as usize, 0, opb as usize), PadMode::Constant(0.0)) } else { y };
                    let [n, c, h, w] = y.dims();
                    y.slice([0..n, 0..c, pt as usize..h - pb as usize, pl as usize..w - pr as usize])
                };
                one(act(y, pi(9), &actp), 3)
            }
            "ReLU" => {
                let b = x()?;
                let s = pf(0);
                one(if s == 0.0 { relu(b.t) } else { act(b.t, 2, &[s]) }, b.dims)
            }
            "PReLU" => {
                let b = x()?;
                let [c, _, _] = b.chw();
                let n = pi(0) as usize;
                if b.dims == 3 && (n == 1 || n == c) {
                    // (exports as PRelu)
                    let w = self.w(i, "slope")?.reshape([n]);
                    one(prelu(b.t, w), b.dims)
                } else {
                    let slope = if n == 1 { self.w(i, "slope")? } else { self.per_channel(i, "slope", c)? };
                    let m = b.t.clone().lower_elem(0.0);
                    one(b.t.clone().mask_where(m, b.t * slope), b.dims)
                }
            }
            "Sigmoid" => {
                let b = x()?;
                one(sigmoid(b.t), b.dims)
            }
            "Swish" => {
                let b = x()?;
                one(b.t.clone() * sigmoid(b.t), b.dims)
            }
            "Mish" => {
                let b = x()?;
                one(act(b.t, 5, &[]), b.dims)
            }
            "TanH" => {
                let b = x()?;
                one(b.t.tanh(), b.dims)
            }
            "ELU" => {
                let b = x()?;
                let a = pf(0);
                let m = b.t.clone().lower_elem(0.0);
                one(b.t.clone().mask_where(m, (b.t.exp() - 1.0) * a), b.dims)
            }
            "Clip" => {
                let b = x()?;
                one(b.t.clamp(pf(0), pf(1)), b.dims)
            }
            "HardSigmoid" => {
                let b = x()?;
                one((b.t * pf(0) + pf(1)).clamp(0.0, 1.0), b.dims)
            }
            "HardSwish" => {
                let b = x()?;
                one(act(b.t, 6, &[pf(0), pf(1)]), b.dims)
            }
            "GELU" => {
                let b = x()?;
                one(gelu(b.t), b.dims)
            }
            "AbsVal" => {
                let b = x()?;
                one(b.t.abs(), b.dims)
            }
            "Exp" | "Log" | "Power" => {
                let b = x()?;
                let t = match l.op.as_str() {
                    "Exp" => {
                        let (base, scale, shift) = (pf(0), pf(1), pf(2));
                        let y = b.t * scale + shift;
                        if base == -1.0 { y.exp() } else { (y * base.ln()).exp() }
                    }
                    "Log" => {
                        let (base, scale, shift) = (pf(0), pf(1), pf(2));
                        let y = (b.t * scale + shift).log();
                        if base == -1.0 { y } else { y / base.ln() }
                    }
                    _ => (b.t * pf(1) + pf(2)).powf_scalar(pf(0)),
                };
                one(t, b.dims)
            }
            "UnaryOp" => {
                let b = x()?;
                let t = b.t;
                let y = match pi(0) {
                    0 => t.abs(),
                    1 => t.neg(),
                    2 => t.floor(),
                    3 => t.ceil(),
                    4 => t.powi_scalar(2),
                    5 => t.sqrt(),
                    6 => t.sqrt().recip(),
                    7 => t.exp(),
                    8 => t.log(),
                    9 => t.sin(),
                    10 => t.cos(),
                    11 => t.tan(),
                    14 => t.atan(),
                    15 => t.recip(),
                    16 => t.tanh(),
                    op => bail!("unsupported UnaryOp {op}"),
                };
                one(y, b.dims)
            }
            "BinaryOp" => {
                let op = pi(0);
                let a = x()?;
                let (bt, dims) = if pi(1) != 0 || ins.len() == 1 {
                    (None, a.dims)
                } else {
                    let b = ins[1].clone();
                    let bt = self.bcast(&a, &b);
                    (Some(bt), a.dims.max(b.dims))
                };
                let s = pf(2);
                let y = match bt {
                    None => match op {
                        0 => a.t + s,
                        1 => a.t - s,
                        2 => a.t * s,
                        3 => a.t / s,
                        4 => a.t.clamp_min(s),
                        5 => a.t.clamp_max(s),
                        6 => a.t.powf_scalar(s),
                        7 => a.t.neg() + s,
                        8 => a.t.recip() * s,
                        9 => (a.t * s.ln()).exp(),
                        o => bail!("unsupported BinaryOp {o}"),
                    },
                    Some(b) => {
                        let (a2, b2) = self.expand_pair(a.t, b);
                        match op {
                            0 => a2 + b2,
                            1 => a2 - b2,
                            2 => a2 * b2,
                            3 => a2 / b2,
                            4 => a2.max_pair(b2),
                            5 => a2.min_pair(b2),
                            6 => a2.powf(b2),
                            7 => b2 - a2,
                            8 => b2 / a2,
                            9 => b2.powf(a2),
                            o => bail!("unsupported BinaryOp {o}"),
                        }
                    }
                };
                one(y, dims)
            }
            "Eltwise" => {
                let op = pi(0);
                let coeffs: Vec<f64> = p(1).list().iter().skip(1).map(|v| v.f()).collect();
                let mut acc: Option<Tensor<4>> = None;
                for (k, b) in ins.iter().enumerate() {
                    let t = b.t.clone();
                    acc = Some(match (acc, op) {
                        (None, 1) if !coeffs.is_empty() => t * coeffs[k],
                        (None, _) => t,
                        (Some(a), 0) => a * t,
                        (Some(a), 1) if !coeffs.is_empty() => a + t * coeffs[k],
                        (Some(a), 1) => a + t,
                        (Some(a), _) => a.max_pair(t),
                    });
                }
                one(acc.ok_or_else(|| anyhow!("Eltwise without inputs"))?, ins[0].dims)
            }
            "Concat" => {
                let dims = ins[0].dims;
                let mut axis = pi(0);
                if axis < 0 {
                    axis += dims as i64;
                }
                // ncnn axis counts from the outermost of the blob's dims; our tensor is [1, c, h, w]
                let d = 4 - dims + axis as usize;
                one(Tensor::cat(ins.iter().map(|b| b.t.clone()).collect(), d), dims)
            }
            "PixelShuffle" => {
                let b = x()?;
                let r = pi(0) as usize;
                let [c, h, w] = b.chw();
                let oc = c / (r * r);
                ensure!(pi(1) == 0, "PixelShuffle mode 1 is not supported");
                let _ = (oc, h, w);
                one(crate::ai::nn::pixel_shuffle(b.t, r), 3)
            }
            "Interp" => {
                let b = x()?;
                let [_, h, w] = b.chw();
                let (oh, ow) = if pi(3) > 0 && pi(4) > 0 {
                    (pi(3) as usize, pi(4) as usize)
                } else {
                    ((h as f64 * pf(1)) as usize, (w as f64 * pf(2)) as usize)
                };
                one(self.interp(b.t, pi(0), oh, ow, pf(1), pf(2), pi(6) != 0, pi(3) > 0 && pi(4) > 0)?, b.dims)
            }
            "Padding" => {
                let b = x()?;
                let (top, bottom, left, right) = (pi(0) as usize, pi(1) as usize, pi(2) as usize, pi(3) as usize);
                let mode = match pi(4) {
                    0 => PadMode::Constant(pf(5) as f32),
                    1 => PadMode::Edge,
                    _ => PadMode::Reflect,
                };
                ensure!(pi(7) == 0 && pi(8) == 0, "channel padding is not supported");
                one(b.t.pad((left, right, top, bottom), mode), b.dims)
            }
            "Crop" => {
                let b = x()?;
                let [c, h, w] = b.chw();
                let (woff, hoff, coff) = (pi(0) as usize, pi(1) as usize, pi(2) as usize);
                let (mut ow, mut oh, mut oc) = (pi(3), pi(4), pi(5));
                let (wpad, hpad, cpad) = (pi(6), pi(7), pi(8));
                if ow <= 0 {
                    ow = w as i64 - woff as i64 - wpad.max(0);
                }
                if oh <= 0 {
                    oh = h as i64 - hoff as i64 - hpad.max(0);
                }
                if oc <= 0 {
                    oc = c as i64 - coff as i64 - cpad.max(0);
                }
                let t = b.t.slice([0..1, coff..coff + oc as usize, hoff..hoff + oh as usize, woff..woff + ow as usize]);
                one(t, b.dims)
            }
            "Pooling" => {
                let b = x()?;
                let [c, h, w] = b.chw();
                let ty = pi(0);
                if pi(4) != 0 {
                    // global pooling -> 1-D blob of c
                    let t = if ty == 0 { b.t.max_dim(2).max_dim(3) } else { b.t.mean_dim(2).mean_dim(3) };
                    return one(t.reshape([1, 1, 1, c]), 1);
                }
                if pi(18) != 0 {
                    // adaptive pooling
                    bail!("adaptive Pooling is not supported");
                }
                let (kw, kh) = (pi(1) as usize, pi(11) as usize);
                let (sw, sh) = (pi(2) as usize, pi(12) as usize);
                let (pl, pr, pt, pb) = (pi(3) as usize, pi(14) as usize, pi(13) as usize, pi(15) as usize);
                let ceil = pi(5) == 0; // pad_mode 0 = full padding (ceil)
                let _ = (h, w);
                let t = if ty == 0 {
                    max_pool2d(b.t, MaxPoolOptions::new([kh, kw]).with_stride([sh, sw]).with_padding_pairs([(pt, pb), (pl, pr)]).with_ceil_mode(ceil))
                } else {
                    avg_pool2d(
                        b.t,
                        AvgPoolOptions::new([kh, kw]).with_stride([sh, sw]).with_padding_pairs([(pt, pb), (pl, pr)]).with_count_include_pad(pi(6) != 0).with_ceil_mode(ceil),
                    )
                };
                one(t, 3)
            }
            "Reduction" => {
                let b = x()?;
                let d = b.dims;
                let all = pi(1) != 0;
                let keep = pi(4) != 0;
                let coeff = pf(2);
                // tensor indexes of the reduced axes (ncnn axes count from c, or from the end)
                let mut axes: Vec<usize> = if all {
                    (4 - d..4).collect()
                } else {
                    p(3).list().iter().skip(1).map(|v| {
                        let a = v.i();
                        let a = if a < 0 { a + d as i64 } else { a };
                        4 - d + a as usize
                    }).collect()
                };
                axes.sort_unstable();
                axes.dedup();
                let mut t = b.t;
                for &ax in &axes {
                    t = match pi(0) {
                        0 => t.sum_dim(ax),
                        2 => (t.clone() * t).sum_dim(ax),
                        3 => t.mean_dim(ax),
                        4 => t.max_dim(ax),
                        5 => t.min_dim(ax),
                        6 => t.prod_dim(ax),
                        o => bail!("unsupported Reduction operation {o}"),
                    };
                }
                if coeff != 1.0 {
                    t = t * coeff;
                }
                if keep {
                    one(t, d)
                } else {
                    // drop the reduced axes, keeping the [1, c, h, w] layout right-aligned
                    let dims = t.dims();
                    let rest: Vec<usize> = (4 - d..4).filter(|i| !axes.contains(i)).map(|i| dims[i]).collect();
                    let nd = rest.len().max(1);
                    let mut shape = [1usize; 4];
                    for (k, v) in rest.iter().enumerate() {
                        shape[4 - rest.len() + k] = *v;
                    }
                    one(t.reshape(shape), nd)
                }
            }
            "Softmax" => {
                let b = x()?;
                let mut axis = pi(0);
                if axis < 0 {
                    axis += b.dims as i64;
                }
                one(softmax(b.t, 4 - b.dims + axis as usize), b.dims)
            }
            "InnerProduct" => {
                let b = x()?;
                let no = pi(0) as usize;
                let n: usize = b.t.dims().iter().product();
                let wt = self.w(i, "weight")?.reshape([no, n]);
                let mut y = b.t.reshape([1, n]).matmul(wt.transpose());
                if pi(1) != 0 {
                    y = y + self.w(i, "bias")?.reshape([1, no]);
                }
                one(act(y.reshape([1, 1, 1, no]), pi(9), &actp), 1)
            }
            "Flatten" => {
                let b = x()?;
                let n: usize = b.t.dims().iter().product();
                one(b.t.reshape([1, 1, 1, n]), 1)
            }
            "Scale" => {
                let b = x()?;
                let [c, _, _] = b.chw();
                let (s, bias) = if pi(0) == -233 {
                    (ins.get(1).ok_or_else(|| anyhow!("Scale without scale blob"))?.t.clone().reshape([1, c, 1, 1]), None)
                } else {
                    (self.per_channel(i, "weight", c)?, if pi(1) != 0 { Some(self.per_channel(i, "bias", c)?) } else { None })
                };
                let mut y = b.t * s;
                if let Some(bb) = bias {
                    y = y + bb;
                }
                one(y, b.dims)
            }
            "BatchNorm" => {
                let b = x()?;
                let [c, _, _] = b.chw();
                let eps = pf(1);
                let y = (b.t - self.per_channel(i, "mean", c)?) / (self.per_channel(i, "variance", c)? + eps).sqrt() * self.per_channel(i, "slope", c)? + self.per_channel(i, "bias", c)?;
                one(y, b.dims)
            }
            "Reshape" => {
                let b = x()?;
                let total: usize = b.t.dims().iter().product();
                let (w, h, c) = (pi(0), pi(1), pi(2));
                let dims = if c != -233 { 3 } else if h != -233 { 2 } else { 1 };
                let mut sh = match dims {
                    3 => vec![c, h, w],
                    2 => vec![h, w],
                    _ => vec![w],
                };
                // 0 copies the input dim, -1 infers
                let ichw = b.chw();
                for (k, v) in sh.iter_mut().enumerate() {
                    if *v == 0 {
                        *v = ichw[3 - dims + k] as i64;
                    }
                }
                if let Some(pos) = sh.iter().position(|&v| v == -1) {
                    let known: i64 = sh.iter().filter(|&&v| v != -1).product();
                    sh[pos] = total as i64 / known;
                }
                let mut s4 = [1usize; 4];
                for (k, v) in sh.iter().enumerate() {
                    s4[4 - dims + k] = *v as usize;
                }
                ensure!(s4.iter().product::<usize>() == total, "Reshape size mismatch");
                one(b.t.reshape(s4), dims)
            }
            "Permute" => {
                let b = x()?;
                ensure!(b.dims == 3, "Permute is only supported on 3-D blobs");
                // order types for 3-D blobs, as (c, h, w) source axes of the new (c, h, w)
                let perm = match pi(0) {
                    0 => [1, 2, 3],
                    1 => [1, 3, 2],
                    2 => [2, 1, 3],
                    3 => [2, 3, 1],
                    4 => [3, 1, 2],
                    5 => [3, 2, 1],
                    o => bail!("unsupported Permute order {o}"),
                };
                one(b.t.permute([0, perm[0], perm[1], perm[2]]), 3)
            }
            "InstanceNorm" | "GroupNorm" => {
                let b = x()?;
                let [c, h, w] = b.chw();
                let (groups, eps, affine) = if l.op == "InstanceNorm" { (c, pf(1), pi(2)) } else { (pi(0) as usize, pf(2), pi(3)) };
                ensure!(groups > 0 && c % groups == 0, "bad group count");
                let t = b.t.reshape([1, groups, c / groups * h, w]);
                let mean = t.clone().mean_dim(2).mean_dim(3);
                let d = t - mean;
                let var = d.clone().powi_scalar(2).mean_dim(2).mean_dim(3);
                let mut y = (d / (var + eps).sqrt()).reshape([1, c, h, w]);
                if affine != 0 {
                    y = y * self.per_channel(i, "scale", c)? + self.per_channel(i, "bias", c)?;
                }
                one(y, b.dims)
            }
            "Softplus" => {
                let b = x()?;
                one((b.t.exp() + 1.0).log(), b.dims)
            }
            "ShuffleChannel" => {
                let b = x()?;
                let [c, h, w] = b.chw();
                let g = pi(0) as usize;
                ensure!(g > 0 && c % g == 0, "bad ShuffleChannel group");
                let (a, bb) = if pi(1) != 0 { (c / g, g) } else { (g, c / g) };
                one(b.t.reshape([a, bb, h, w]).swap_dims(0, 1).reshape([1, c, h, w]), 3)
            }
            "Reorg" => {
                let b = x()?;
                let [c, h, w] = b.chw();
                let s = pi(0) as usize;
                // [c, h/s, s, w/s, s] -> [c, s, s, h/s, w/s]
                let t = b.t.reshape([c, h / s, s, w / s * s]).reshape([c * (h / s), s, w / s, s]);
                let t = t.permute([0, 1, 3, 2]).reshape([c, h / s, s * s, w / s]).swap_dims(1, 2);
                one(t.reshape([1, c * s * s, h / s, w / s]), 3)
            }
            "Normalize" => {
                let b = x()?;
                let [c, _, _] = b.chw();
                ensure!(pi(1) == 1 && pi(0) == 0, "only channel-wise Normalize is supported");
                let n = b.t.clone().powi_scalar(2).sum_dim(1).sqrt().clamp_min(pf(2));
                let s = self.w(i, "scale")?.reshape([1, 1, 1, 1]);
                let _ = c;
                one(b.t / n * s, b.dims)
            }
            "MemoryData" => bail!("MemoryData layers are not supported"),
            op => bail!("Unsupported NCNN layer type: {op}"),
        }
    }

    /// ncnn's broadcasting of a second operand: a 1-D blob with w == channels is per channel.
    fn bcast(&self, a: &Blob, b: &Blob) -> Tensor<4> {
        let [c, _, _] = a.chw();
        let n: usize = b.t.dims().iter().product();
        if a.dims == 3 && b.dims == 1 && n == c && c != 1 {
            return b.t.clone().reshape([1, c, 1, 1]);
        }
        b.t.clone()
    }

    fn expand_pair(&self, a: Tensor<4>, b: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let (da, db) = (a.dims(), b.dims());
        let s: [usize; 4] = std::array::from_fn(|k| da[k].max(db[k]));
        (a.expand(s), b.expand(s))
    }

    /// ncnn `Interp` (nearest / bilinear / bicubic).
    #[allow(clippy::too_many_arguments)]
    fn interp(&self, t: Tensor<4>, ty: i64, oh: usize, ow: usize, hs: f64, ws: f64, align: bool, sized: bool) -> Result<Tensor<4>> {
        let [_, _, h, w] = t.dims();
        let it = |v: Vec<i64>| {
            let n = v.len();
            Tensor::<1, Int>::from_data(TensorData::new(v, [n]), &self.dev)
        };
        let up = |v: Vec<f32>, n: usize, along_h: bool| -> Tensor<4> {
            let shape = if along_h { [1, 1, n, 1] } else { [1, 1, 1, n] };
            Tensor::<4>::from_data(TensorData::new(v, shape), TensorCreationOptions::new(self.dev.clone()).with_dtype(DType::F32))
        };
        // integer factors: the same as interpolate (which exports as a size-independent Resize)
        let int = |f: f64| f >= 1.0 && f.fract() == 0.0;
        if !sized && int(hs) && int(ws) && (ty == 1 || (ty == 2 && !align)) {
            let mode = if ty == 1 { InterpolateMode::Nearest } else { InterpolateMode::Bilinear };
            return Ok(interpolate(t, InterpolateOptions::new(mode).with_align_corners(false).with_output_size([oh, ow])));
        }
        match ty {
            1 => {
                let fy = if sized { h as f32 / oh as f32 } else { 1.0 / hs as f32 };
                let fx = if sized { w as f32 / ow as f32 } else { 1.0 / ws as f32 };
                let iy: Vec<i64> = (0..oh).map(|y| ((y as f32 * fy) as i64).min(h as i64 - 1)).collect();
                let ix: Vec<i64> = (0..ow).map(|x| ((x as f32 * fx) as i64).min(w as i64 - 1)).collect();
                Ok(t.select(2, it(iy)).select(3, it(ix)))
            }
            2 => {
                let coeffs = |inn: usize, out: usize| -> (Vec<i64>, Vec<i64>, Vec<f32>, Vec<f32>) {
                    let scale = if align && out > 1 { (inn as f64 - 1.0) / (out as f64 - 1.0) } else { inn as f64 / out as f64 };
                    let (mut i0, mut i1, mut a0, mut a1) = (vec![], vec![], vec![], vec![]);
                    for d in 0..out {
                        let mut f = if align { (d as f64 * scale) as f32 } else { ((d as f64 + 0.5) * scale - 0.5) as f32 };
                        let mut s = f.floor() as i64;
                        f -= s as f32;
                        if s < 0 {
                            s = 0;
                            f = 0.0;
                        }
                        if s >= inn as i64 - 1 {
                            s = (inn as i64 - 2).max(0);
                            f = if inn > 1 { 1.0 } else { 0.0 };
                        }
                        i0.push(s);
                        i1.push((s + 1).min(inn as i64 - 1));
                        a0.push(1.0 - f);
                        a1.push(f);
                    }
                    (i0, i1, a0, a1)
                };
                let (x0, x1, ax0, ax1) = coeffs(w, ow);
                let (y0, y1, ay0, ay1) = coeffs(h, oh);
                let rows = t.clone().select(3, it(x0)) * up(ax0, ow, false) + t.select(3, it(x1)) * up(ax1, ow, false);
                Ok(rows.clone().select(2, it(y0)) * up(ay0, oh, true) + rows.select(2, it(y1)) * up(ay1, oh, true))
            }
            3 => {
                const A: f32 = -0.75;
                let coeffs = |inn: usize, out: usize| -> (Vec<Vec<i64>>, Vec<Vec<f32>>) {
                    let scale = if align && out > 1 { (inn as f64 - 1.0) / (out as f64 - 1.0) } else { inn as f64 / out as f64 };
                    let mut idx = vec![vec![]; 4];
                    let mut wts = vec![vec![]; 4];
                    for d in 0..out {
                        let mut f = if align { (d as f64 * scale) as f32 } else { ((d as f64 + 0.5) * scale - 0.5) as f32 };
                        let s = f.floor() as i64;
                        f -= s as f32;
                        let c = [
                            ((A * (f + 1.0) - 5.0 * A) * (f + 1.0) + 8.0 * A) * (f + 1.0) - 4.0 * A,
                            ((A + 2.0) * f - (A + 3.0)) * f * f + 1.0,
                            ((A + 2.0) * (1.0 - f) - (A + 3.0)) * (1.0 - f) * (1.0 - f) + 1.0,
                            0.0,
                        ];
                        let c3 = 1.0 - c[0] - c[1] - c[2];
                        let c = [c[0], c[1], c[2], c3];
                        for k in 0..4 {
                            idx[k].push((s - 1 + k as i64).clamp(0, inn as i64 - 1));
                            wts[k].push(c[k]);
                        }
                    }
                    (idx, wts)
                };
                let (ix, wx) = coeffs(w, ow);
                let (iy, wy) = coeffs(h, oh);
                let mut rows: Option<Tensor<4>> = None;
                for k in 0..4 {
                    let v = t.clone().select(3, it(ix[k].clone())) * up(wx[k].clone(), ow, false);
                    rows = Some(match rows {
                        Some(r) => r + v,
                        None => v,
                    });
                }
                let rows = rows.unwrap();
                let mut out: Option<Tensor<4>> = None;
                for k in 0..4 {
                    let v = rows.clone().select(2, it(iy[k].clone())) * up(wy[k].clone(), oh, true);
                    out = Some(match out {
                        Some(r) => r + v,
                        None => v,
                    });
                }
                Ok(out.unwrap())
            }
            o => bail!("unsupported Interp resize type {o}"),
        }
    }
}
