//! MAT (Mask-Aware Transformer) inpainting: a masked Swin first stage and a
//! StyleGAN2-style second stage (StyleGAN2-ADA layers with [1, 3, 3, 1] resampling).
//!
//! Like the Python model, the latent `z` is random per load and the two
//! `F.dropout(training=True)` feature mixes are random per run;
//! `CHAINNER_TEST_NO_DROPOUT=1` keeps every feature (parity testing).

use anyhow::{Result, bail};
use burn::tensor::activation::{leaky_relu, softmax};
use burn::tensor::module::{conv_transpose2d, conv2d, interpolate};
use burn::tensor::ops::{ConvOptions, ConvTransposeOptions, InterpolateMode, InterpolateOptions, PadMode};
use burn::tensor::{Distribution, Tensor, TensorCreationOptions, TensorData};

use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

const SQRT2: f64 = std::f64::consts::SQRT_2;
const HEADS: usize = 6;

fn act<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    leaky_relu(x, 0.2) * SQRT2
}

/// `FullyConnectedLayer` on (N, in).
fn fc(p: &Params, pre: &str, x: Tensor<2>, lrelu: bool, lr: f64) -> Result<Tensor<2>> {
    let w = p.get::<2>(&format!("{pre}.weight"))?;
    let [o, i] = w.dims();
    let mut y = x.matmul((w * (lr / (i as f64).sqrt())).transpose());
    if let Some(b) = p.opt::<1>(&format!("{pre}.bias"))? {
        y = y + (b * lr).reshape([1, o]);
    }
    Ok(if lrelu { act(y) } else { y })
}

fn fc3(p: &Params, pre: &str, x: Tensor<3>, lrelu: bool) -> Result<Tensor<3>> {
    let [b, n, c] = x.dims();
    let y = fc(p, pre, x.reshape([b * n, c]), lrelu, 1.0)?;
    let o = y.dims()[1];
    Ok(y.reshape([b, n, o]))
}

/// `upfirdn2d` with the normalized [1, 3, 3, 1] filter: zero-insert `up`, pad, filter.
fn upfirdn(x: Tensor<4>, up: usize, pad: [usize; 4], gain: f64) -> Tensor<4> {
    let [b, c, h, w] = x.dims();
    let x = if up == 2 {
        let x6 = x.reshape([b, c, h, 1, w, 1]);
        let x6 = Tensor::cat(vec![x6.clone(), x6.zeros_like()], 5);
        let x6 = Tensor::cat(vec![x6.clone(), x6.zeros_like()], 3);
        x6.reshape([b, c, h * 2, w * 2])
    } else {
        x
    };
    let x = x.pad((pad[0], pad[1], pad[2], pad[3]), PadMode::Constant(0.0));
    let k = [1.0f64, 3.0, 3.0, 1.0];
    let mut f = Vec::with_capacity(c * 16);
    for _ in 0..c {
        for a in k {
            for bb in k {
                f.push((a * bb / 64.0 * gain) as f32);
            }
        }
    }
    let f = Tensor::<4>::from_data(TensorData::new(f, [c, 1, 4, 4]), TensorCreationOptions::new(x.device()).with_dtype(x.dtype()));
    conv2d(x, f, None, ConvOptions::new([1, 1], [0, 0], [1, 1], c))
}

/// `conv2d_resample` (groups 1) with padding k/2.
fn resample_conv(x: Tensor<4>, w: Tensor<4>, up: usize, down: usize) -> Result<Tensor<4>> {
    let k = w.dims()[2];
    let p = k / 2;
    match (up, down) {
        (1, 1) => Ok(conv2d(x, w, None, ConvOptions::new([1, 1], [p, p], [1, 1], 1))),
        (1, 2) if k > 1 => {
            let x = upfirdn(x, 1, [p + 1, p + 1, p + 1, p + 1], 1.0);
            Ok(conv2d(x, w, None, ConvOptions::new([2, 2], [0, 0], [1, 1], 1)))
        }
        (2, 1) if k > 1 => {
            let (px0, px1) = (p + 2 - (k - 1), p + 1 + 2 - k);
            let w = w.swap_dims(0, 1).flip([2, 3]);
            let x = conv_transpose2d(x, w, None, ConvTransposeOptions::new([2, 2], [0, 0], [0, 0], [1, 1], 1));
            Ok(upfirdn(x, 1, [px0, px1, px0, px1], 4.0))
        }
        _ => bail!("MAT: unsupported resampling up={up} down={down} k={k}"),
    }
}

/// `Conv2dLayer` (bias, optional lrelu).
fn conv_layer(p: &Params, pre: &str, x: Tensor<4>, lrelu: bool, up: usize, down: usize) -> Result<Tensor<4>> {
    let w = p.get::<4>(&format!("{pre}.weight"))?;
    let [o, i, k, _] = w.dims();
    let mut y = resample_conv(x, w * (1.0 / ((i * k * k) as f64).sqrt()), up, down)?;
    if let Some(b) = p.opt::<1>(&format!("{pre}.bias"))? {
        y = y + b.reshape([1, o, 1, 1]);
    }
    Ok(if lrelu { act(y) } else { y })
}

/// `Conv2dLayerPartial` (lrelu); the mask is renormalized like a partial convolution.
fn partial(p: &Params, pre: &str, x: Tensor<4>, mask: Option<Tensor<4>>, up: usize, down: usize) -> Result<(Tensor<4>, Option<Tensor<4>>)> {
    let y = conv_layer(p, &format!("{pre}.conv"), x, true, up, down)?;
    let Some(m) = mask else { return Ok((y, None)) };
    let k = p.shape(&format!("{pre}.conv.weight")).map(|s| s[2]).unwrap_or(3);
    let ones = Tensor::<4>::ones([1, 1, k, k], &m.device()).cast(m.dtype());
    let upd = conv2d(m, ones, None, ConvOptions::new([down, down], [k / 2, k / 2], [1, 1], 1));
    let ratio = (upd.clone() + 1e-8).recip() * (k * k) as f64;
    let upd = upd.clamp(0.0, 1.0);
    let ratio = ratio * upd.clone();
    Ok((y * ratio, Some(upd)))
}

/// `ModulatedConv2d` for batch 1.
fn mod_conv(p: &Params, pre: &str, x: Tensor<4>, style: Tensor<2>, demod: bool, up: usize) -> Result<Tensor<4>> {
    let w = p.get::<5>(&format!("{pre}.weight"))?;
    let [_, o, i, k, _] = w.dims();
    let s = fc(p, &format!("{pre}.affine"), style, false, 1.0)?;
    let mut w = w.reshape([o, i, k, k]) * (1.0 / ((i * k * k) as f64).sqrt()) * s.reshape([1, i, 1, 1]);
    if demod {
        let d = (w.clone().powi_scalar(2).sum_dim(1).sum_dim(2).sum_dim(3) + 1e-8).sqrt().recip();
        w = w * d;
    }
    resample_conv(x, w, up, 1)
}

fn style_conv(p: &Params, pre: &str, x: Tensor<4>, style: Tensor<2>, up: usize) -> Result<Tensor<4>> {
    let y = mod_conv(p, &format!("{pre}.conv"), x, style, true, up)?;
    let o = y.dims()[1];
    Ok(act(y + p.get::<1>(&format!("{pre}.bias"))?.reshape([1, o, 1, 1])))
}

fn to_rgb(p: &Params, pre: &str, x: Tensor<4>, style: Tensor<2>, skip: Option<Tensor<4>>) -> Result<Tensor<4>> {
    let y = mod_conv(p, &format!("{pre}.conv"), x, style, false, 1)?;
    let o = y.dims()[1];
    let y = y + p.get::<1>(&format!("{pre}.bias"))?.reshape([1, o, 1, 1]);
    Ok(match skip {
        Some(s) if s.dims() != y.dims() => y + upfirdn(s, 2, [2, 1, 2, 1], 4.0),
        Some(s) => y + s,
        None => y,
    })
}

fn to_feature(x: Tensor<3>, h: usize, w: usize) -> Tensor<4> {
    let [b, _, c] = x.dims();
    x.swap_dims(1, 2).reshape([b, c, h, w])
}

fn to_token(x: Tensor<4>) -> Tensor<3> {
    let [b, c, h, w] = x.dims();
    x.reshape([b, c, h * w]).swap_dims(1, 2)
}

/// `SwinTransformerBlock` (no residual around the MLP, like MAT).
fn swin_block(p: &Params, pre: &str, x: Tensor<3>, (h, w): (usize, usize), mask: Option<Tensor<3>>, win: usize, shift: usize) -> Result<(Tensor<3>, Option<Tensor<3>>)> {
    let [b, l, c] = x.dims();
    let shortcut = x.clone();
    let s = shift as isize;
    let mut xs = x.reshape([b, h, w, c]);
    let mut ms = mask.map(|m| m.reshape([b, h, w, 1]));
    if shift > 0 {
        xs = swin::roll_hw(xs, -s, -s);
        ms = ms.map(|m| swin::roll_hw(m, -s, -s));
    }
    let xw = swin::window_partition(xs, win);
    let mw = ms.map(|m| swin::window_partition(m, win));
    let [bw, n, _] = xw.dims();
    let hd = c / HEADS;
    let nx = nn::l2_normalize(xw.clone());
    let heads = |t: Tensor<3>| t.reshape([bw, n, HEADS, hd]).swap_dims(1, 2);
    let q = heads(fc3(p, &format!("{pre}.attn.q"), nx.clone(), false)?);
    let k = heads(fc3(p, &format!("{pre}.attn.k"), nx, false)?);
    let v = heads(fc3(p, &format!("{pre}.attn.v"), xw, false)?);
    let mut attn = q.matmul(k.swap_dims(2, 3)) * (hd as f64).powf(-0.5);
    if shift > 0 {
        let sm = swin::shift_mask(h, w, win, shift, &shortcut);
        let nw = sm.dims()[0];
        attn = (attn.reshape([bw / nw, nw, HEADS, n, n]) + sm.reshape([1, nw, 1, n, n])).reshape([bw, HEADS, n, n]);
    }
    let mw = match mw {
        Some(m) => {
            attn = attn + (m.clone().reshape([bw, 1, 1, n]) - 1.0) * 100.0;
            Some(m.sum_dim(1).clamp(0.0, 1.0).expand([bw, n, 1]))
        }
        None => None,
    };
    let o = softmax(attn, 3).matmul(v).swap_dims(1, 2).reshape([bw, n, c]);
    let o = fc3(p, &format!("{pre}.attn.proj"), o, false)?;
    let mut xr = swin::window_reverse(o, win, h, w);
    let mut mr = mw.map(|m| swin::window_reverse(m, win, h, w));
    if shift > 0 {
        xr = swin::roll_hw(xr, s, s);
        mr = mr.map(|m| swin::roll_hw(m, s, s));
    }
    let x = fc3(p, &format!("{pre}.fuse"), Tensor::cat(vec![shortcut, xr.reshape([b, l, c])], 2), true)?;
    let x = fc3(p, &format!("{pre}.mlp.fc2"), fc3(p, &format!("{pre}.mlp.fc1"), x, true)?, false)?;
    Ok((x, mr.map(|m| m.reshape([b, l, 1]))))
}

struct Mat {
    no_dropout: bool,
    z: Vec<f32>,
}

impl Mat {
    fn mul_map(&self, like: &Tensor<4>) -> Tensor<4> {
        if self.no_dropout {
            like.ones_like()
        } else {
            Tensor::<4>::random(like.dims(), Distribution::Bernoulli(0.5), &like.device()).cast(like.dtype())
        }
    }

    fn first_stage(&self, p: &Params, img: Tensor<4>, m: Tensor<4>, w: Tensor<2>) -> Result<Tensor<4>> {
        let f = "model.synthesis.first_stage";
        let x = Tensor::cat(vec![m.clone() - 0.5, img.clone() * m.clone()], 1);
        let (mut x, mut mask) = partial(p, &format!("{f}.conv_first"), x, Some(m.clone()), 1, 1)?;
        let mut skips = vec![x.clone()];
        let mut n_enc = 0;
        while p.has(&format!("{f}.enc_conv.{n_enc}.conv.weight")) {
            n_enc += 1;
        }
        for i in 0..n_enc {
            (x, mask) = partial(p, &format!("{f}.enc_conv.{i}"), x, mask, 1, 2)?;
            if i != n_enc - 1 {
                skips.push(x.clone());
            }
        }
        let [_, _, mut h, mut ww] = x.dims();
        let mut t = to_token(x);
        let mut tm = mask.map(to_token);
        // (constructor resolution for a 512px model, window size, resampling)
        let stages = [(64, 8, 0), (32, 16, -1), (16, 16, -1), (32, 16, 1), (64, 8, 1)];
        let mid = stages.len() / 2;
        let mut tskips: Vec<Tensor<3>> = vec![];
        let mut style = None;
        for (i, &(res, win, rs)) in stages.iter().enumerate() {
            let pre = format!("{f}.tran.{i}");
            let use_mask = if i < mid { tm.clone() } else { None };
            let mut cur_mask = use_mask;
            if rs != 0 {
                let (y, mm) = partial(
                    p,
                    &format!("{pre}.downsample.conv"),
                    to_feature(t, h, ww),
                    cur_mask.map(|mm| to_feature(mm, h, ww)),
                    if rs > 0 { 2 } else { 1 },
                    if rs < 0 { 2 } else { 1 },
                )?;
                (h, ww) = (y.dims()[2], y.dims()[3]);
                t = to_token(y);
                cur_mask = mm.map(to_token);
            }
            let identity = t.clone();
            let (win, can_shift) = if res <= win { (res, false) } else { (win, true) };
            let mut j = 0;
            while p.has(&format!("{pre}.blocks.{j}.fuse.weight")) {
                let shift = if can_shift && j % 2 == 1 { win / 2 } else { 0 };
                (t, cur_mask) = swin_block(p, &format!("{pre}.blocks.{j}"), t, (h, ww), cur_mask, win, shift)?;
                j += 1;
            }
            let (y, mm) = partial(p, &format!("{pre}.conv"), to_feature(t, h, ww), cur_mask.map(|mm| to_feature(mm, h, ww)), 1, 1)?;
            t = to_token(y) + identity;
            let out_mask = mm.map(to_token);
            if i < mid {
                tm = out_mask;
                tskips.push(t.clone());
            } else if i > mid {
                t = t + tskips[tskips.len() + mid - i].clone();
            } else {
                let ws = fc(p, &format!("{f}.ws_style"), w.clone(), true, 1.0)?;
                let sq = fc(p, &format!("{f}.to_square"), ws.clone(), true, 1.0)?; // b, 256
                let [b, l, c] = t.dims();
                let add = interpolate(
                    sq.reshape([b, 1, 1, 256]),
                    InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false).with_output_size([1, l]),
                )
                .reshape([b, l, 1]);
                let mm = self.mul_map(&t.clone().reshape([b, l, c, 1])).reshape([b, l, c]);
                t = t * mm.clone() + add * (mm.neg() + 1.0);
                let mut d = to_feature(t.clone(), h, ww);
                for k in 0..4 {
                    d = conv_layer(p, &format!("{f}.down_conv.{k}"), d, true, 1, 2)?;
                }
                let [db, dc, _, _] = d.dims();
                let gs = fc(p, &format!("{f}.to_style"), d.mean_dim(2).mean_dim(3).reshape([db, dc]), true, 1.0)?;
                style = Some(Tensor::cat(vec![gs, ws], 1));
            }
        }
        let Some(style) = style else { bail!("MAT: no style") };
        let mut x = to_feature(t, h, ww);
        let mut rgb: Option<Tensor<4>> = None;
        let mut i = 0;
        while p.has(&format!("{f}.dec_conv.{i}.conv0.bias")) {
            let pre = format!("{f}.dec_conv.{i}");
            x = style_conv(p, &format!("{pre}.conv0"), x, style.clone(), 2)?;
            x = x + skips[n_enc - i - 1].clone();
            x = style_conv(p, &format!("{pre}.conv1"), x, style.clone(), 1)?;
            rgb = Some(to_rgb(p, &format!("{pre}.toRGB"), x.clone(), style.clone(), rgb)?);
            i += 1;
        }
        let Some(out) = rgb else { bail!("MAT: no first stage output") };
        Ok(out * (m.clone().neg() + 1.0) + img * m)
    }

    fn generate(&self, p: &Params, img: Tensor<4>, m: Tensor<4>) -> Result<Tensor<4>> {
        // mapping network (truncation 1)
        let dev = img.device();
        let z = Tensor::<2>::from_data(TensorData::new(self.z.clone(), [1, self.z.len()]), TensorCreationOptions::new(dev).with_dtype(img.dtype()));
        let mut w = z.clone() * (z.powi_scalar(2).mean_dim(1) + 1e-8).sqrt().recip();
        let mut i = 0;
        while p.has(&format!("model.mapping.fc{i}.weight")) {
            w = fc(p, &format!("model.mapping.fc{i}"), w, true, 0.01)?;
            i += 1;
        }
        let s = "model.synthesis";
        let stg1 = self.first_stage(p, img.clone(), m.clone(), w.clone())?;
        let inv = m.clone().neg() + 1.0;
        let x = img.clone() * m.clone() + stg1 * inv.clone();
        let x = Tensor::cat(vec![m.clone() - 0.5, x, img.clone() * m.clone()], 1);
        let mut feats: Vec<(usize, Tensor<4>)> = vec![];
        let mut x = x;
        for lg in (4..=9).rev() {
            let r = 1 << lg;
            let pre = format!("{s}.enc.EncConv_Block_{r}x{r}");
            x = if lg == 9 {
                conv_layer(p, &format!("{pre}.conv0"), x, true, 1, 1)?
            } else {
                conv_layer(p, &format!("{pre}.conv0"), x, true, 1, 2)?
            };
            x = conv_layer(p, &format!("{pre}.conv1"), x, true, 1, 1)?;
            feats.push((lg, x.clone()));
        }
        let feat = |lg: usize| feats.iter().find(|(l, _)| *l == lg).map(|(_, f)| f.clone()).unwrap();
        let fea16 = feat(4);
        let [b, _, fh, fw] = fea16.dims();
        let sq = fc(p, &format!("{s}.to_square"), w.clone(), true, 1.0)?.reshape([b, 1, 16, 16]);
        let add = if (fh, fw) == (16, 16) {
            sq
        } else {
            interpolate(sq, InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false).with_output_size([fh, fw]))
        };
        let mm = self.mul_map(&fea16);
        let fea16 = fea16 * mm.clone() + add * (mm.neg() + 1.0);
        let mut g = fea16.clone();
        for k in 0..3 {
            g = conv_layer(p, &format!("{s}.to_style.conv.{k}"), g, true, 1, 2)?;
        }
        let [gb, gc, _, _] = g.dims();
        let gs = fc(p, &format!("{s}.to_style.fc"), g.mean_dim(2).mean_dim(3).reshape([gb, gc]), true, 1.0)?;
        let style = Tensor::cat(vec![w, gs], 1);
        let d = format!("{s}.dec.Dec_16x16");
        let mut x = conv_layer(p, &format!("{d}.conv0"), fea16.clone(), true, 1, 1)? + fea16;
        x = style_conv(p, &format!("{d}.conv1"), x, style.clone(), 1)?;
        let mut rgb = to_rgb(p, &format!("{d}.toRGB"), x.clone(), style.clone(), None)?;
        for lg in 5..=9 {
            let r = 1 << lg;
            let d = format!("{s}.dec.Dec_{r}x{r}");
            x = style_conv(p, &format!("{d}.conv0"), x, style.clone(), 2)? + feat(lg);
            x = style_conv(p, &format!("{d}.conv1"), x, style.clone(), 1)?;
            rgb = to_rgb(p, &format!("{d}.toRGB"), x.clone(), style.clone(), Some(rgb))?;
        }
        Ok(rgb * inv + img * m)
    }
}

impl Network for Mat {
    fn forward(&self, _p: &Params, _x: Tensor<4>) -> Result<Tensor<4>> {
        bail!("MAT needs an image and a mask")
    }

    fn forward_masked(&self, p: &Params, img: Tensor<4>, mask: Tensor<4>) -> Result<Tensor<4>> {
        let y = self.generate(p, img * 2.0 - 1.0, mask.neg() + 1.0)?;
        Ok(y * 0.5 + 0.5)
    }
}

pub fn load(mut sd: StateDict) -> Result<ModelDescriptor> {
    for k in sd.keys.clone() {
        if k.starts_with("synthesis.") || k.starts_with("mapping.") {
            sd.rename(&k, &format!("model.{k}"));
        }
    }
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let mut rng = crate::ops::nprandom::Generator::new(seed);
    let z = (0..512).map(|_| rng.standard_normal() as f32).collect();
    let no_dropout = std::env::var("CHAINNER_TEST_NO_DROPOUT").is_ok_and(|v| v == "1");
    let mut d = Desc::sr(1, 3, 3, vec![]);
    d.purpose = "Inpainting";
    d.supports_half = false;
    d.size_req = SizeReq::new(512, 512, true);
    Ok(ModelDescriptor::new("MAT", "MAT", d, Box::new(Mat { no_dropout, z }), sd))
}
