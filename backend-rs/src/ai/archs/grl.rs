//! GRL (Global, Regional, Local attention): window + anchored stripe attention.

use anyhow::{Result, bail};
use burn::tensor::activation::{relu, sigmoid, softmax};
use burn::tensor::module::{avg_pool2d, conv2d};
use burn::tensor::ops::{AvgPoolOptions, ConvOptions};
use burn::tensor::{Int, Tensor, TensorData};

use super::util::{dim, pixelshuffle_params, scale_and_out, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

#[derive(Clone, Copy, PartialEq)]
enum Up {
    Ps,
    Direct,
    NearestConv,
    None,
}

#[derive(Clone, Copy, PartialEq)]
enum Anchor {
    Pool,
    PatchMerging,
    Conv,
    SepConv,
}

#[derive(Clone, Copy, PartialEq)]
enum LastConv {
    One,
    Three,
    OneByOne,
    Linear,
}

struct Grl {
    depths: Vec<usize>,
    heads_w: Vec<usize>,
    heads_s: Vec<usize>,
    ws: usize,
    stripe: [usize; 2],
    df: usize,
    anchor: Anchor,
    one_stage: bool,
    sep_qkv: bool,
    local: bool,
    last: LastConv,
    up: Up,
    scale: usize,
    in_ch: usize,
    out_ch: usize,
}

/// Region labels of `_fill_window` along one axis.
fn region(y: usize, n: usize, w: usize, s: usize) -> usize {
    if s == 0 || y + s >= n {
        2
    } else if y + w >= n {
        1
    } else {
        0
    }
}

/// `_fill_window`: per window, the region label of each position. (nW, wh*ww)
fn fill_window(h: usize, w: usize, wh: usize, ww: usize, sh: usize, sw: usize) -> Vec<Vec<f32>> {
    let mut out = vec![];
    for by in 0..h / wh {
        for bx in 0..w / ww {
            let mut v = vec![];
            for y in 0..wh {
                for x in 0..ww {
                    let (yy, xx) = (by * wh + y, bx * ww + x);
                    v.push((region(yy, h, wh, sh) * 3 + region(xx, w, ww, sw)) as f32);
                }
            }
            out.push(v);
        }
    }
    out
}

/// mask[n][i][j] = -100 where labels a[n][i] != b[n][j].
fn label_mask(a: &[Vec<f32>], b: &[Vec<f32>], like: &Tensor<3>) -> Tensor<3> {
    let (n, n1, n2) = (a.len(), a[0].len(), b[0].len());
    let mut v = vec![0f32; n * n1 * n2];
    for k in 0..n {
        for i in 0..n1 {
            for j in 0..n2 {
                if a[k][i] != b[k][j] {
                    v[(k * n1 + i) * n2 + j] = -100.0;
                }
            }
        }
    }
    swin::host(v, [n, n1, n2], like)
}

/// `get_relative_coords_table_all` flattened to (T, 2).
fn coords_table(ws: [usize; 2], df: usize, like: &Tensor<3>) -> Tensor<2> {
    let aws = [ws[0] / df, ws[1] / df];
    let tp = |i: usize| ws[i] as i64 - 1 - (ws[i] as i64 - aws[i] as i64) / 2;
    let tn = |i: usize| -(aws[i] as i64 - 1) - (ws[i] as i64 - aws[i] as i64) / 2;
    let f = |v: i64, i: usize| {
        let t = v as f64 / tp(i) as f64 * 8.0;
        (t.signum() * (t.abs() + 1.0).log2() / 8f64.log2()) as f32
    };
    let mut v = vec![];
    for a in tn(0)..=tp(0) {
        for b in tn(1)..=tp(1) {
            v.push(f(a, 0));
            v.push(f(b, 1));
        }
    }
    let n = v.len() / 2;
    swin::host(v, [n, 2], like)
}

/// `get_relative_position_index_simple`.
fn pos_index(ws: [usize; 2], df: usize, w2a: bool) -> (Vec<i64>, usize, usize) {
    let aws = [ws[0] / df, ws[1] / df];
    let coords = |s: [usize; 2]| (0..s[0]).flat_map(move |y| (0..s[1]).map(move |x| (y as i64, x as i64))).collect::<Vec<_>>();
    let (cw, ca) = (coords(ws), coords(aws));
    let mhd = (aws[1] + ws[1] - 1) as i64;
    let (c1, c2, off) = if w2a { (&cw, &ca, [aws[0] as i64 - 1, aws[1] as i64 - 1]) } else { (&ca, &cw, [ws[0] as i64 - 1, ws[1] as i64 - 1]) };
    let mut v = vec![];
    for a in c1 {
        for b in c2 {
            v.push((a.0 - b.0 + off[0]) * mhd + (a.1 - b.1 + off[1]));
        }
    }
    (v, c1.len(), c2.len())
}

/// AffineTransform on cosine attention logits (b, h, n1, n2).
fn affine(p: &Params, pre: &str, attn: Tensor<4>, table: &Tensor<2>, index: &(Vec<i64>, usize, usize), mask: Option<&Tensor<3>>) -> Result<Tensor<4>> {
    let [b, h, n1, n2] = attn.dims();
    let ls = p.get::<3>(&format!("{pre}.logit_scale"))?.clamp_max((1.0f64 / 0.01).ln()).exp().reshape([1, h, 1, 1]);
    let mut attn = attn * ls;
    let t = nn::linear(p, &format!("{pre}.cpb_mlp.2"), relu(nn::linear(p, &format!("{pre}.cpb_mlp.0"), table.clone())?))?;
    let idx = Tensor::<1, Int>::from_data(TensorData::new(index.0.clone(), [index.0.len()]), &attn.device());
    let bias = t.select(0, idx).reshape([n1, n2, h]).permute([2, 0, 1]);
    attn = attn + sigmoid(bias).unsqueeze_dim::<4>(0) * 16.0;
    if let Some(m) = mask {
        let nw = m.dims()[0];
        attn = (attn.reshape([b / nw, nw, h, n1, n2]) + m.clone().unsqueeze_dim::<4>(1).unsqueeze_dim::<5>(0)).reshape([b, h, n1, n2]);
    }
    Ok(attn)
}

fn cos_attn(p: &Params, pre: &str, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, table: &Tensor<2>, index: &(Vec<i64>, usize, usize), mask: Option<&Tensor<3>>) -> Result<Tensor<4>> {
    let a = nn::l2_normalize(q).matmul(nn::l2_normalize(k).swap_dims(2, 3));
    Ok(softmax(affine(p, pre, a, table, index, mask)?, 3).matmul(v))
}

fn heads_split(t: Tensor<3>, heads: usize) -> Tensor<4> {
    let [b, n, c] = t.dims();
    t.reshape([b, n, heads, c / heads]).swap_dims(1, 2)
}

fn heads_merge(t: Tensor<4>) -> Tensor<3> {
    let [b, h, n, d] = t.dims();
    t.swap_dims(1, 2).reshape([b, n, h * d])
}

/// Precomputed tables, indexes and masks for one input size.
struct Tim {
    table_w: Tensor<2>,
    index_w: (Vec<i64>, usize, usize),
    mask_w: Tensor<3>,
    /// [H stripes, V stripes]
    table_s: [Tensor<2>; 2],
    a2w: [(Vec<i64>, usize, usize); 2],
    w2a: [(Vec<i64>, usize, usize); 2],
    mask_a2w: [Tensor<3>; 2],
    mask_w2a: [Tensor<3>; 2],
}

impl Grl {
    fn tim(&self, h: usize, w: usize, like: &Tensor<3>) -> Tim {
        let ws = self.ws;
        let df = self.df;
        let ss = [self.stripe, [self.stripe[1], self.stripe[0]]];
        let mk = |s: [usize; 2], w2a: bool| {
            let sss = [s[0] / 2, s[1] / 2];
            let mw = fill_window(h, w, s[0], s[1], sss[0], sss[1]);
            let ma = fill_window(h / df, w / df, s[0] / df, s[1] / df, sss[0] / df, sss[1] / df);
            if w2a { label_mask(&mw, &ma, like) } else { label_mask(&ma, &mw, like) }
        };
        let mwin = fill_window(h, w, ws, ws, ws / 2, ws / 2);
        Tim {
            table_w: coords_table([ws, ws], 1, like),
            index_w: pos_index([ws, ws], 1, true),
            mask_w: label_mask(&mwin, &mwin, like),
            table_s: [coords_table(ss[0], df, like), coords_table(ss[1], df, like)],
            a2w: [pos_index(ss[0], df, false), pos_index(ss[1], df, false)],
            w2a: [pos_index(ss[0], df, true), pos_index(ss[1], df, true)],
            mask_a2w: [mk(ss[0], false), mk(ss[1], false)],
            mask_w2a: [mk(ss[0], true), mk(ss[1], true)],
        }
    }

    fn anchor(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize) -> Result<Tensor<4>> {
        let df = self.df;
        match self.anchor {
            Anchor::Pool => {
                let img = swin::from_tokens(x, h, w);
                let pooled = avg_pool2d(img, AvgPoolOptions::new([df, df]).with_stride([df, df]));
                let t = nn::linear(p, &format!("{pre}.body.0.reduction"), swin::to_tokens(pooled))?;
                let [b, _, c] = t.dims();
                Ok(t.reshape([b, h / df, w / df, c]))
            }
            Anchor::Conv | Anchor::SepConv => {
                let mut img = swin::from_tokens(x, h, w);
                let stages = if self.one_stage { 1 } else { (df as f64).log2() as usize };
                for i in 0..stages {
                    let (k, s) = if self.one_stage { (df + 1, df) } else { (3, 2) };
                    let pad = k / 2;
                    img = if self.anchor == Anchor::Conv {
                        nn::conv(p, &format!("{pre}.body.{i}"), img, s, pad)?
                    } else {
                        let c = img.dims()[1];
                        let wt = p.get::<4>(&format!("{pre}.body.{i}.0.weight"))?;
                        let bs = p.opt::<1>(&format!("{pre}.body.{i}.0.bias"))?;
                        let y = conv2d(img, wt, bs, ConvOptions::new([s, s], [pad, pad], [1, 1], c));
                        nn::conv(p, &format!("{pre}.body.{i}.1"), y, 1, 0)?
                    };
                }
                Ok(img.permute([0, 2, 3, 1]))
            }
            Anchor::PatchMerging => {
                let stages = if self.one_stage { 1 } else { (df as f64).log2() as usize };
                let mut t = x;
                for i in 0..stages {
                    let (hh, ww) = (h >> i, w >> i);
                    let [b, _, c] = t.dims();
                    let g = t.reshape([b, hh / 2, 2, ww / 2, 2, c]);
                    let part = |dy: usize, dx: usize| g.clone().slice([0..b, 0..hh / 2, dy..dy + 1, 0..ww / 2, dx..dx + 1, 0..c]).reshape([b, (hh / 2) * (ww / 2), c]);
                    let cat = Tensor::cat(vec![part(0, 0), part(1, 0), part(0, 1), part(1, 1)], 2);
                    t = nn::linear(p, &format!("{pre}.body.{i}.reduction"), cat)?;
                }
                let [b, _, c] = t.dims();
                Ok(t.reshape([b, h >> stages, w >> stages, c]))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mixed_attn(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize, hw_: usize, hs: usize, win_shift: bool, vertical: bool, stripe_shift: bool, tim: &Tim) -> Result<Tensor<3>> {
        let [b, l, c] = x.dims();
        let qkv = if self.sep_qkv {
            let img = swin::from_tokens(x.clone(), h, w);
            let y = nn::conv_auto(p, &format!("{pre}.qkv.body.0"), img)?;
            swin::to_tokens(nn::conv(p, &format!("{pre}.qkv.body.1"), y, 1, 0)?)
        } else {
            nn::linear(p, &format!("{pre}.qkv.body"), x.clone())?
        };
        let half = c * 3 / 2;
        let qw = qkv.clone().slice([0..b, 0..l, 0..half]);
        let qs = qkv.slice([0..b, 0..l, half..2 * half]);
        let anchor = self.anchor(p, &format!("{pre}.anchor"), x, h, w)?;
        // window attention
        let ws = self.ws;
        let sh = if win_shift { ws / 2 } else { 0 };
        let mut t = qw.reshape([b, h, w, half]);
        if sh > 0 {
            t = swin::roll_hw(t, -(sh as isize), -(sh as isize));
        }
        let win = swin::window_partition(t, ws);
        let [bw, n, _] = win.dims();
        let d = half / 3 / hw_;
        let g = win.reshape([bw, n, 3, hw_, d]).permute([2, 0, 3, 1, 4]);
        let part = |g: &Tensor<5>, i: usize, bb: usize, nn_: usize, hh: usize, dd: usize| g.clone().slice([i..i + 1, 0..bb, 0..hh, 0..nn_, 0..dd]).reshape([bb, hh, nn_, dd]);
        let xw = cos_attn(p, &format!("{pre}.window_attn.attn_transform"), part(&g, 0, bw, n, hw_, d), part(&g, 1, bw, n, hw_, d), part(&g, 2, bw, n, hw_, d), &tim.table_w, &tim.index_w, win_shift.then_some(&tim.mask_w))?;
        let mut xw = swin::window_reverse(heads_merge(xw), ws, h, w);
        if sh > 0 {
            xw = swin::roll_hw(xw, sh as isize, sh as isize);
        }
        let xw = xw.reshape([b, l, half / 3]);
        // anchored stripe attention
        let vi = vertical as usize;
        let ss = if vertical { [self.stripe[1], self.stripe[0]] } else { self.stripe };
        let shift = if stripe_shift { [ss[0] / 2, ss[1] / 2] } else { [0, 0] };
        let df = self.df;
        let ass = [ss[0] / df, ss[1] / df];
        let ash = [shift[0] / df, shift[1] / df];
        let mut t = qs.reshape([b, h, w, half]);
        let mut an = anchor;
        if stripe_shift {
            t = swin::roll_hw(t, -(shift[0] as isize), -(shift[1] as isize));
            an = swin::roll_hw(an, -(ash[0] as isize), -(ash[1] as isize));
        }
        let qkv_s = swin::partition_rect(t, ss[0], ss[1]);
        let an = swin::partition_rect(an, ass[0], ass[1]);
        let [bs, n1, _] = qkv_s.dims();
        let d = half / 3 / hs;
        let g = qkv_s.reshape([bs, n1, 3, hs, d]).permute([2, 0, 3, 1, 4]);
        let anh = heads_split(an, hs);
        let (ma, mw) = if stripe_shift { (Some(&tim.mask_a2w[vi]), Some(&tim.mask_w2a[vi])) } else { (None, None) };
        let y = cos_attn(p, &format!("{pre}.stripe_attn.attn_transform1"), anh.clone(), part(&g, 1, bs, n1, hs, d), part(&g, 2, bs, n1, hs, d), &tim.table_s[vi], &tim.a2w[vi], ma)?;
        let y = cos_attn(p, &format!("{pre}.stripe_attn.attn_transform2"), part(&g, 0, bs, n1, hs, d), anh, y, &tim.table_s[vi], &tim.w2a[vi], mw)?;
        let mut xs = swin::reverse_rect(heads_merge(y), ss[0], ss[1], h, w);
        if stripe_shift {
            xs = swin::roll_hw(xs, shift[0] as isize, shift[1] as isize);
        }
        let xs = xs.reshape([b, l, half / 3]);
        nn::linear(p, &format!("{pre}.proj"), Tensor::cat(vec![xw, xs], 2))
    }

    fn last_conv(&self, p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
        match self.last {
            LastConv::One => nn::conv(p, pre, x, 1, 1),
            LastConv::OneByOne => nn::conv(p, pre, x, 1, 0),
            LastConv::Three => super::swinir::resi_conv(p, pre, x, true),
            LastConv::Linear => {
                let [_, _, h, w] = x.dims();
                Ok(swin::from_tokens(nn::linear(p, pre, swin::to_tokens(x))?, h, w))
            }
        }
    }

    fn features(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let mut t = nn::layer_norm(p, "norm_start", swin::to_tokens(x), 1e-5)?;
        let tim = self.tim(h, w, &t);
        for (s, &depth) in self.depths.iter().enumerate() {
            let res = t.clone();
            for i in 0..depth {
                let pre = format!("layers.{s}.blocks.{i}");
                let a = self.mixed_attn(p, &format!("{pre}.attn"), t.clone(), h, w, self.heads_w[s], self.heads_s[s], i % 2 == 0, i % 2 == 1, i % 4 >= 2, &tim)?;
                let a = nn::layer_norm(p, &format!("{pre}.norm1"), a, 1e-5)?;
                let mut y = t.clone() + a;
                if self.local {
                    let img = swin::from_tokens(t.clone(), h, w);
                    let cab = nn::conv(p, &format!("{pre}.conv.cab.2"), nn::gelu(nn::conv(p, &format!("{pre}.conv.cab.0"), img, 1, 1)?), 1, 1)?;
                    let att = cab.clone().mean_dim(2).mean_dim(3);
                    let att = sigmoid(nn::conv(p, &format!("{pre}.conv.cab.3.attention.3"), relu(nn::conv(p, &format!("{pre}.conv.cab.3.attention.1"), att, 1, 0)?), 1, 0)?);
                    y = y + swin::to_tokens(cab * att);
                }
                let m = nn::linear(p, &format!("{pre}.mlp.fc2"), nn::gelu(nn::linear(p, &format!("{pre}.mlp.fc1"), y.clone())?))?;
                t = y.clone() + nn::layer_norm(p, &format!("{pre}.norm2"), m, 1e-5)?;
            }
            t = swin::to_tokens(self.last_conv(p, &format!("layers.{s}.conv"), swin::from_tokens(t, h, w))?) + res;
        }
        Ok(swin::from_tokens(nn::layer_norm(p, "norm_end", t, 1e-5)?, h, w))
    }
}

impl Network for Grl {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h0, w0] = x.dims();
        let m = self.ws.max(self.stripe[0]).max(self.stripe[1]);
        let (pw, ph) = ((m - w0 % m) % m, (m - h0 % m) % m);
        let x = if pw < w0 && ph < h0 { nn::pad_reflect(x, pw, ph) } else { nn::pad_zero(x, pw, ph) };
        let mean = (self.in_ch == 3).then(|| nn::floats(vec![0.4488, 0.4371, 0.4040], &x.device(), x.dtype()).reshape([1, 3, 1, 1]));
        let x = match &mean {
            Some(mm) => x - mm.clone(),
            None => x,
        };
        let s = self.scale;
        let body = |x: Tensor<4>| -> Result<Tensor<4>> {
            let f = nn::conv(p, "conv_first", x, 1, 1)?;
            Ok(self.last_conv(p, "conv_after_body", self.features(p, f.clone())?)? + f)
        };
        let y = match self.up {
            Up::Ps => {
                let y = nn::leaky(nn::conv(p, "conv_before_upsample.0", body(x)?, 1, 1)?, 0.01);
                nn::conv(p, "conv_last", swin::upsample(p, "upsample.up", y, s)?, 1, 1)?
            }
            Up::Direct => nn::pixel_shuffle(nn::conv(p, "upsample.up.0", body(x)?, 1, 1)?, s),
            Up::NearestConv => {
                let mut y = nn::leaky(nn::conv(p, "conv_before_upsample.0", body(x)?, 1, 1)?, 0.01);
                y = nn::leaky(nn::conv(p, "conv_up1", nn::upsample_nearest(y, 2), 1, 1)?, 0.2);
                y = nn::leaky(nn::conv(p, "conv_up2", nn::upsample_nearest(y, 2), 1, 1)?, 0.2);
                nn::conv(p, "conv_last", nn::leaky(nn::conv(p, "conv_hr", y, 1, 1)?, 0.2), 1, 1)?
            }
            Up::None => {
                let res = body(x.clone())?;
                let y = nn::conv(p, "conv_last", res, 1, 1)?;
                if self.in_ch == self.out_ch { x + y } else { y }
            }
        };
        let y = match mean {
            Some(mm) => y + mm,
            None => y,
        };
        let [n, c, _, _] = y.dims();
        Ok(y.slice([0..n, 0..c, 0..h0 * s, 0..w0 * s]))
    }
}

pub fn load(mut sd: StateDict) -> Result<ModelDescriptor> {
    if sd.keys.iter().all(|k| k.starts_with("model.")) {
        for k in sd.keys.clone() {
            sd.rename(&k, &k["model.".len()..]);
        }
    }
    if sd.contains("model_g.conv_first.weight") {
        for k in sd.keys.clone() {
            match k.strip_prefix("model_g.") {
                Some(n) => sd.rename(&k, n),
                None => {
                    sd.remove(&k);
                }
            }
        }
    }
    let in_ch = dim(&sd, "conv_first.weight", 1)?;
    let embed = dim(&sd, "conv_first.weight", 0)?;
    let (up, out_ch, scale) = if sd.contains("conv_before_upsample.0.weight") && sd.contains("upsample.up.0.weight") {
        (Up::Ps, dim(&sd, "conv_last.weight", 0)?, pixelshuffle_params(&sd, "upsample.up", 64).0)
    } else if sd.contains("upsample.up.0.weight") {
        let (s, o) = scale_and_out(dim(&sd, "upsample.up.0.weight", 0)?, in_ch)?;
        (Up::Direct, o, s)
    } else if sd.contains("conv_up1.weight") {
        (Up::NearestConv, dim(&sd, "conv_last.weight", 0)?, 4)
    } else {
        (Up::None, dim(&sd, "conv_last.weight", 0)?, 1)
    };
    let last = match sd.map.get("conv_after_body.weight").map(|t| t.shape.clone()) {
        Some(s) if s.len() == 2 => LastConv::Linear,
        Some(s) if s[2] == 1 => LastConv::OneByOne,
        Some(_) => LastConv::One,
        None => LastConv::Three,
    };
    let n = seq_len(&sd, "layers");
    let depths: Vec<usize> = (0..n).map(|i| seq_len(&sd, &format!("layers.{i}.blocks"))).collect();
    let heads_w = (0..n).map(|i| dim(&sd, &format!("layers.{i}.blocks.0.attn.window_attn.attn_transform.logit_scale"), 0)).collect::<Result<Vec<_>>>()?;
    let heads_s = (0..n).map(|i| dim(&sd, &format!("layers.{i}.blocks.0.attn.stripe_attn.attn_transform1.logit_scale"), 0)).collect::<Result<Vec<_>>>()?;
    let sep_qkv = !sd.contains("layers.0.blocks.0.attn.qkv.body.weight");
    let ab = "layers.0.blocks.0.attn.anchor.body";
    let body_len = seq_len(&sd, ab);
    let (one_stage, anchor, mut df) = if body_len == 1 {
        if sd.contains(&format!("{ab}.0.reduction.weight")) {
            (true, if sd.contains(&format!("{ab}.0.reduction.bias")) { Anchor::Pool } else { Anchor::PatchMerging }, 4)
        } else if sd.contains(&format!("{ab}.0.weight")) {
            (true, Anchor::Conv, dim(&sd, &format!("{ab}.0.weight"), 2)? - 1)
        } else {
            (true, Anchor::SepConv, dim(&sd, &format!("{ab}.0.0.weight"), 2)? - 1)
        }
    } else {
        let a = if sd.contains(&format!("{ab}.0.reduction.weight")) {
            Anchor::PatchMerging
        } else if sd.contains(&format!("{ab}.0.weight")) {
            Anchor::Conv
        } else {
            Anchor::SepConv
        };
        (false, a, 1 << body_len)
    };
    let local = sd.contains("layers.0.blocks.0.conv.cab.0.weight");
    let (mut ws, mut stripe) = (8, [8, 8]);
    if let (Some(tw), Some(tsh), Some(ia)) = (sd.map.get("table_w"), sd.map.get("table_sh"), sd.map.get("index_sh_a2w")) {
        ws = (tw.shape[1] + 1) / 2;
        let (mx, mn) = (ia.shape.iter().max().copied().unwrap_or(1), ia.shape.iter().min().copied().unwrap_or(1).max(1));
        df = ((mx / mn) as f64).sqrt() as usize;
        let inv = |a: usize| (a as f64 / (1.0 + 1.0 / df as f64)).round() as usize;
        stripe = [inv(tsh.shape[1] + 1), inv(tsh.shape[2] + 1)];
    } else if scale != 1 {
        if up == Up::NearestConv {
            ws = 16;
            stripe = [32, 64];
        } else {
            ws = 32;
            stripe = [64, 64];
        }
    }
    for k in [
        "table_w", "table_sh", "table_sv", "index_w", "index_sh_a2w", "index_sh_w2a", "index_sv_a2w", "index_sv_w2a", "mask_w", "mask_sh_a2w", "mask_sh_w2a", "mask_sv_a2w",
        "mask_sv_w2a",
    ] {
        sd.remove(k);
    }
    if df == 0 || ws == 0 {
        bail!("Invalid GRL configuration");
    }
    let size = if depths.len() < 6 { if embed >= 96 { "small" } else { "tiny" } } else { "base" };
    let tags = vec![size.to_string(), format!("{embed}dim"), format!("w{ws}df{df}"), format!("s{}x{}", stripe[0], stripe[1])];
    let mut d = Desc::sr(scale, in_ch, out_ch, tags);
    d.supports_half = false;
    let net = Grl { depths, heads_w, heads_s, ws, stripe, df, anchor, one_stage, sep_qkv, local, last, up, scale, in_ch, out_ch };
    Ok(ModelDescriptor::new("GRL", "GRL", d, Box::new(net), sd))
}
