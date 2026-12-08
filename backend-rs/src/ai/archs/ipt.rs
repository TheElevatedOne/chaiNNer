//! IPT (Image Processing Transformer), run through spandrel's `forward_chop`.

use anyhow::{Result, anyhow};
use burn::tensor::activation::{relu, softmax};
use burn::tensor::{Tensor, TensorData};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

const HEADS: usize = 12;

struct Ipt {
    patch_size: usize,
    patch_dim: usize,
    layers: usize,
    mlp: bool,
    no_pos: bool,
    no_norm: bool,
    rgb_range: f64,
    scale_idx: usize,
    scale: usize,
    up_convs: usize,
}

/// Host image (C, H, W).
#[derive(Clone)]
struct Img {
    c: usize,
    h: usize,
    w: usize,
    d: Vec<f32>,
}

impl Img {
    fn zeros(c: usize, h: usize, w: usize) -> Img {
        Img { c, h, w, d: vec![0.0; c * h * w] }
    }
    fn crop(&self, y0: usize, y1: usize, x0: usize, x1: usize) -> Img {
        let mut o = Img::zeros(self.c, y1 - y0, x1 - x0);
        for c in 0..self.c {
            for y in y0..y1 {
                let s = (c * self.h + y) * self.w;
                let t = (c * o.h + y - y0) * o.w;
                o.d[t..t + o.w].copy_from_slice(&self.d[s + x0..s + x1]);
            }
        }
        o
    }
    fn set(&mut self, y0: usize, x0: usize, src: &Img) {
        for c in 0..self.c {
            for y in 0..src.h {
                let t = (c * self.h + y0 + y) * self.w + x0;
                let s = (c * src.h + y) * src.w;
                self.d[t..t + src.w].copy_from_slice(&src.d[s..s + src.w]);
            }
        }
    }
    fn cat_h(&self, o: &Img) -> Img {
        let mut r = Img::zeros(self.c, self.h + o.h, self.w);
        r.set(0, 0, self);
        r.set(self.h, 0, o);
        r
    }
    fn cat_w(&self, o: &Img) -> Img {
        let mut r = Img::zeros(self.c, self.h, self.w + o.w);
        r.set(0, 0, self);
        r.set(0, self.w, o);
        r
    }
}

/// `F.fold` of row-major patches into (out_h, out_w); also returns the overlap counts.
fn fold(patches: &[Img], c: usize, out_h: usize, out_w: usize, kh: usize, kw: usize, s: usize) -> (Img, Img) {
    let cols = (out_w - kw) / s + 1;
    let mut o = Img::zeros(c, out_h, out_w);
    let mut n = Img::zeros(1, out_h, out_w);
    for (i, pt) in patches.iter().enumerate() {
        let (y0, x0) = ((i / cols) * s, (i % cols) * s);
        for ch in 0..c {
            for y in 0..kh {
                for x in 0..kw {
                    o.d[(ch * out_h + y0 + y) * out_w + x0 + x] += pt.d[(ch * kh + y) * kw + x];
                }
            }
        }
        for y in 0..kh {
            for x in 0..kw {
                n.d[(y0 + y) * out_w + x0 + x] += 1.0;
            }
        }
    }
    (o, n)
}

fn divide(a: &mut Img, n: &Img) {
    let hw = a.h * a.w;
    for c in 0..a.c {
        for i in 0..hw {
            a.d[c * hw + i] /= n.d[i];
        }
    }
}

/// `F.unfold` patches (kernel k, stride s), row-major.
fn unfold(x: &Img, k: usize, s: usize) -> Vec<Img> {
    let mut v = vec![];
    for y in (0..=x.h - k).step_by(s) {
        for xx in (0..=x.w - k).step_by(s) {
            v.push(x.crop(y, y + k, xx, xx + k));
        }
    }
    v
}

fn mha(p: &Params, pre: &str, q: Tensor<3>, k: Tensor<3>, v: Tensor<3>) -> Result<Tensor<3>> {
    let [b, lq, e] = q.dims();
    let lk = k.dims()[1];
    let w = p.get::<2>(&format!("{pre}.in_proj_weight"))?;
    let part = |i: usize, x: Tensor<3>, l: usize| {
        let wi = w.clone().slice([i * e..(i + 1) * e, 0..e]);
        x.reshape([b * l, e]).matmul(wi.transpose()).reshape([b, l, HEADS, e / HEADS]).swap_dims(1, 2)
    };
    let (q, k, v) = (part(0, q, lq), part(1, k, lk), part(2, v, lk));
    let a = softmax(q.matmul(k.swap_dims(2, 3)) * ((e / HEADS) as f64).powf(-0.5), 3);
    nn::linear(p, &format!("{pre}.out_proj"), a.matmul(v).swap_dims(1, 2).reshape([b, lq, e]))
}

impl Ipt {
    fn norm(&self, p: &Params, n: &str, x: Tensor<3>) -> Result<Tensor<3>> {
        if self.no_norm { Ok(x) } else { nn::layer_norm(p, n, x, 1e-5) }
    }

    fn ffn(&self, p: &Params, pre: &str, x: Tensor<3>) -> Result<Tensor<3>> {
        nn::linear(p, &format!("{pre}.linear2"), relu(nn::linear(p, &format!("{pre}.linear1"), x)?))
    }

    /// IPT.forward on a (n, 3, P, P) batch of patches (values already scaled by rgb_range).
    fn net(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let si = self.scale_idx;
        let x = nn::conv(p, "sub_mean", x, 1, 0)?;
        let x = nn::conv(p, &format!("head.{si}.0"), x, 1, 1)?;
        let mut x = x;
        for r in 1..=2 {
            let y = nn::conv(p, &format!("head.{si}.{r}.body.2"), relu(nn::conv(p, &format!("head.{si}.{r}.body.0"), x.clone(), 1, 2)?), 1, 2)?;
            x = y + x;
        }
        // VisionTransformer
        let [b, c, h, w] = x.dims();
        let pd = self.patch_dim;
        let (gh, gw) = (h / pd, w / pd);
        let l = gh * gw;
        let fd = c * pd * pd;
        let mut t = x.clone().reshape([b, c, gh, pd, gw, pd]).permute([0, 2, 4, 1, 3, 5]).reshape([b, l, fd]);
        if self.mlp {
            t = nn::linear(p, "body.linear_encoding", t.clone())? + t;
        }
        let e = t.dims()[2];
        let qpos = if self.mlp {
            let qe = p.get::<2>("body.query_embed.weight")?;
            let n = qe.dims()[1];
            Some(qe.slice([si..si + 1, 0..n]).reshape([1, l, e]))
        } else {
            None
        };
        if !self.no_pos {
            t = t + p.get::<2>("body.position_encoding.pe.weight")?.slice([0..l, 0..e]).reshape([1, l, e]);
        }
        for i in 0..self.layers {
            let pre = format!("body.encoder.layers.{i}");
            let n1 = self.norm(p, &format!("{pre}.norm1"), t.clone())?;
            t = t + mha(p, &format!("{pre}.self_attn"), n1.clone(), n1.clone(), n1)?;
            let n2 = self.norm(p, &format!("{pre}.norm2"), t.clone())?;
            t = t.clone() + self.ffn(p, &pre, n2)?;
        }
        let mem = t.clone();
        let add_q = |x: Tensor<3>| match &qpos {
            Some(q) => x + q.clone(),
            None => x,
        };
        for i in 0..self.layers {
            let pre = format!("body.decoder.layers.{i}");
            let n1 = self.norm(p, &format!("{pre}.norm1"), t.clone())?;
            let qk = add_q(n1.clone());
            t = t + mha(p, &format!("{pre}.self_attn"), qk.clone(), qk, n1)?;
            let n2 = self.norm(p, &format!("{pre}.norm2"), t.clone())?;
            t = t.clone() + mha(p, &format!("{pre}.multihead_attn"), add_q(n2), mem.clone(), mem.clone())?;
            let n3 = self.norm(p, &format!("{pre}.norm3"), t.clone())?;
            t = t.clone() + self.ffn(p, &pre, n3)?;
        }
        if self.mlp {
            t = nn::linear(p, "body.mlp_head.3", relu(nn::linear(p, "body.mlp_head.0", t.clone())?))? + t;
        }
        let res = t.reshape([b, gh, gw, c, pd, pd]).permute([0, 3, 1, 4, 2, 5]).reshape([b, c, h, w]) + x;
        // tail
        let mut y = res;
        let mut i = 0;
        for _ in 0..self.up_convs {
            let conv = nn::conv(p, &format!("tail.{si}.0.{i}"), y, 1, 1)?;
            let r = ((conv.dims()[1] / c) as f64).sqrt() as usize;
            y = nn::pixel_shuffle(conv, r);
            i += 2;
        }
        let y = nn::conv(p, &format!("tail.{si}.1"), y, 1, 1)?;
        nn::conv(p, "add_mean", y, 1, 0)
    }

    fn run(&self, p: &Params, patches: &[Img], like: &Tensor<4>) -> Result<Vec<Img>> {
        let mut out = vec![];
        for chunk in patches.chunks(64) {
            let (c, k) = (chunk[0].c, chunk[0].h);
            let data: Vec<f32> = chunk.iter().flat_map(|i| i.d.iter().copied()).collect();
            let t = Tensor::<4>::from_data(TensorData::new(data, [chunk.len(), c, k, k]), &like.device()).cast(like.dtype());
            let y = self.net(p, t)?;
            let [n, oc, oh, ow] = y.dims();
            let v = y.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow!("{e:?}"))?;
            for j in 0..n {
                out.push(Img { c: oc, h: oh, w: ow, d: v[j * oc * oh * ow..(j + 1) * oc * oh * ow].to_vec() });
            }
        }
        Ok(out)
    }

    /// `cut_h` (horizontal strip) or, with `vertical`, `cut_w`.
    #[allow(clippy::too_many_arguments)]
    fn cut(&self, p: &Params, x: &Img, like: &Tensor<4>, long: usize, long_cut: usize, shave: usize, s: usize, vertical: bool) -> Result<Img> {
        let (pz, sc) = (self.patch_size, self.scale);
        let a = (shave as f64 / 2.0 * sc as f64) as usize;
        let ys = self.run(p, &unfold(x, pz, s), like)?;
        let c = ys[0].c;
        let (lo, ps) = ((long - long_cut) * sc, pz * sc);
        let (oh, ow) = if vertical { (lo, ps) } else { (ps, lo) };
        let (mut y, _) = fold(&ys, c, oh, ow, ps, ps, a);
        let trimmed: Vec<Img> = ys.iter().map(|t| if vertical { t.crop(a, ps - a, 0, ps) } else { t.crop(0, ps, a, ps - a) }).collect();
        let inner = (long - long_cut - shave) * sc;
        let k = ps - shave * sc;
        let (ih, iw, kh, kw) = if vertical { (inner, ps, k, ps) } else { (ps, inner, ps, k) };
        let (mut inter, n) = fold(&trimmed, c, ih, iw, kh, kw, a);
        divide(&mut inter, &n);
        if vertical { y.set(a, 0, &inter) } else { y.set(0, a, &inter) }
        Ok(y)
    }
}

impl Network for Ipt {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, c, h, w] = x.dims();
        let like = x.clone();
        let v = (x * self.rgb_range).into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow!("{e:?}"))?;
        let x = Img { c, h, w, d: v };
        let (pz, sc) = (self.patch_size, self.scale);
        let shave = pz / 2;
        let s = shave / 2;
        let a = (shave as f64 / 2.0 * sc as f64) as usize;
        let (h_cut, w_cut) = ((h - pz) % s, (w - pz) % s);
        let y_hw_cut = self.run(p, &[x.crop(h - pz, h, w - pz, w)], &like)?.remove(0);
        let y_h_cut = self.cut(p, &x.crop(h - pz, h, 0, w), &like, w, w_cut, shave, s, false)?;
        let y_w_cut = self.cut(p, &x.crop(0, h, w - pz, w), &like, h, h_cut, shave, s, true)?;
        let y_h_top = self.cut(p, &x.crop(0, pz, 0, w), &like, w, w_cut, shave, s, false)?;
        let y_w_top = self.cut(p, &x.crop(0, h, 0, pz), &like, h, h_cut, shave, s, true)?;
        let ys = self.run(p, &unfold(&x, pz, s), &like)?;
        let oc = ys[0].c;
        let ps = pz * sc;
        let (mut y, _) = fold(&ys, oc, (h - h_cut) * sc, (w - w_cut) * sc, ps, ps, a);
        y.set(0, 0, &y_h_top.crop(0, ps, 0, y.w));
        y.set(0, 0, &y_w_top.crop(0, y.h, 0, ps));
        let trimmed: Vec<Img> = ys.iter().map(|t| t.crop(a, ps - a, a, ps - a)).collect();
        let k = ps - shave * sc;
        let (mut inter, n) = fold(&trimmed, oc, (h - h_cut - shave) * sc, (w - w_cut - shave) * sc, k, k, a);
        divide(&mut inter, &n);
        y.set(a, a, &inter);
        let fh = ((pz - h_cut) as f64 / 2.0 * sc as f64) as usize;
        let fh_r = ((pz - h_cut) as f64 / 2.0 * sc as f64 + 0.5) as usize;
        let fw = ((pz - w_cut) as f64 / 2.0 * sc as f64) as usize;
        let fw_r = ((pz - w_cut) as f64 / 2.0 * sc as f64 + 0.5) as usize;
        let y = y.crop(0, y.h - fh, 0, y.w).cat_h(&y_h_cut.crop(fh_r, y_h_cut.h, 0, y_h_cut.w));
        let y_w_cat = y_w_cut.crop(0, y_w_cut.h - fh, 0, y_w_cut.w).cat_h(&y_hw_cut.crop(fh_r, y_hw_cut.h, 0, y_hw_cut.w));
        let y = y.crop(0, y.h, 0, y.w - fw).cat_w(&y_w_cat.crop(0, y_w_cat.h, fw_r, y_w_cat.w));
        let t = Tensor::<4>::from_data(TensorData::new(y.d, [1, y.c, y.h, y.w]), &like.device()).cast(like.dtype());
        Ok(t / self.rgb_range)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let n_feats = dim(&sd, "head.0.0.weight", 0)?;
    let e = dim(&sd, "body.encoder.layers.0.self_attn.in_proj_weight", 1)?;
    let patch_dim = ((e / n_feats) as f64).sqrt() as usize;
    let layers = seq_len(&sd, "body.encoder.layers");
    let mlp = sd.contains("body.linear_encoding.weight");
    let no_pos = !sd.contains("body.position_encoding.position_ids");
    let no_norm = !sd.contains("body.encoder.layers.0.norm1.weight");
    let mut patch_size = 48;
    if mlp {
        let seq = dim(&sd, "body.query_embed.weight", 1)? / e;
        patch_size = (seq as f64).sqrt() as usize * patch_dim;
    }
    if !no_pos {
        let seq = dim(&sd, "body.position_encoding.position_ids", 1)?;
        patch_size = (seq as f64).sqrt() as usize * patch_dim;
    }
    let bias = sd.map.get("sub_mean.bias").ok_or_else(|| anyhow!("missing sub_mean.bias"))?.data.clone();
    let rgb = [0.4488, 0.4371, 0.4040];
    let rgb_range = ((0..3).map(|i| -(bias[i] as f64) / rgb[i]).sum::<f64>() / 3.0).round();
    let mut scales = vec![];
    for i in 0..seq_len(&sd, "tail") {
        let mut s = 1;
        for j in 0..5 {
            if let (Ok(o), Ok(ic)) = (dim(&sd, &format!("tail.{i}.0.{}.weight", j * 2), 0), dim(&sd, &format!("tail.{i}.0.{}.weight", j * 2), 1)) {
                s *= ((o / ic) as f64).sqrt() as usize;
            }
        }
        scales.push(s);
    }
    let scale = *scales.iter().max().unwrap_or(&1);
    let scale_idx = scales.iter().position(|&s| s == scale).unwrap_or(0);
    let up_convs = (0..5).filter(|j| sd.contains(&format!("tail.{scale_idx}.0.{}.weight", j * 2))).count();
    let tags = vec![format!("{n_feats}nf"), format!("{patch_dim}pd"), format!("{HEADS}nh"), format!("{layers}nl")];
    let mut d = Desc::sr(scale, 3, 3, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(patch_size, 1, false);
    let net = Ipt { patch_size, patch_dim, layers, mlp, no_pos, no_norm, rgb_range, scale_idx, scale, up_convs };
    Ok(ModelDescriptor::new("IPT", "IPT", d, Box::new(net), sd))
}
