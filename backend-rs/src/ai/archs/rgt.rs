//! RGT (Recursive Generalization Transformer).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::softmax;
use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;

use super::dat::spatial;
use super::swinir::resi_conv;
use super::util::{dim, pixelshuffle_params, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

struct Rgt {
    depths: Vec<usize>,
    heads: Vec<usize>,
    half_heads: Vec<usize>,
    split: [usize; 2],
    scale: usize,
    mean: bool,
    three_conv: bool,
}

impl Rgt {
    #[allow(clippy::too_many_arguments)]
    fn l_sa(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize, heads: usize, shifted: bool) -> Result<Tensor<3>> {
        let [b, l, c] = x.dims();
        let qkv = nn::linear(p, &format!("{pre}.qkv"), x)?.reshape([b, l, 3, c]);
        let part = |i: usize| qkv.clone().slice([0..b, 0..l, i..i + 1, 0..c]).reshape([b, l, c]);
        let (q, k, v) = (part(0), part(1), part(2));
        let v_img = swin::from_tokens(v.clone(), h, w);
        let ms = self.split[0].max(self.split[1]);
        let (pr, pb) = ((ms - w % ms) % ms, (ms - h % ms) % ms);
        let (ph, pw) = (h + pb, w + pr);
        let pad = |t: Tensor<3>| nn::pad_zero(swin::from_tokens(t, h, w), pr, pb).permute([0, 2, 3, 1]);
        let (q, k, v) = (pad(q), pad(k), pad(v));
        let half = |t: &Tensor<4>, lo: bool| if lo { t.clone().slice([0..b, 0..ph, 0..pw, 0..c / 2]) } else { t.clone().slice([0..b, 0..ph, 0..pw, c / 2..c]) };
        let [s0, s1] = self.split;
        let (sh0, sh1) = (s0 / 2, s1 / 2);
        let crop = |t: Tensor<4>| t.slice([0..b, 0..h, 0..w, 0..c / 2]).reshape([b, l, c / 2]);
        let (x1, x2) = if shifted {
            let r0 = |t: Tensor<4>| swin::roll_hw(t, -(sh0 as isize), -(sh1 as isize));
            let r1 = |t: Tensor<4>| swin::roll_hw(t, -(sh1 as isize), -(sh0 as isize));
            let probe = Tensor::<3>::zeros([1, 1, 1], &p.device).cast(q.dtype());
            let m0 = swin::shift_mask_rect(ph, pw, s0, s1, sh0, sh1, &probe);
            let m1 = swin::shift_mask_rect(ph, pw, s1, s0, sh1, sh0, &probe);
            let a0 = spatial(p, &format!("{pre}.attns.0"), r0(half(&q, true)), r0(half(&k, true)), r0(half(&v, true)), heads, s0, s1, Some(&m0))?;
            let a1 = spatial(p, &format!("{pre}.attns.1"), r1(half(&q, false)), r1(half(&k, false)), r1(half(&v, false)), heads, s1, s0, Some(&m1))?;
            (crop(swin::roll_hw(a0, sh0 as isize, sh1 as isize)), crop(swin::roll_hw(a1, sh1 as isize, sh0 as isize)))
        } else {
            let a0 = spatial(p, &format!("{pre}.attns.0"), half(&q, true), half(&k, true), half(&v, true), heads, s0, s1, None)?;
            let a1 = spatial(p, &format!("{pre}.attns.1"), half(&q, false), half(&k, false), half(&v, false), heads, s1, s0, None)?;
            (crop(a0), crop(a1))
        };
        let lcm = swin::to_tokens(nn::conv_auto(p, &format!("{pre}.get_v"), v_img)?);
        nn::linear(p, &format!("{pre}.proj"), Tensor::cat(vec![x1, x2], 2) + lcm)
    }

    fn rg_sa(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize, heads: usize) -> Result<Tensor<3>> {
        let [b, n, c] = x.dims();
        let cr = p.shape(&format!("{pre}.conv.weight")).map(|s| s[0]).unwrap_or(c / 2);
        let c_ratio = cr as f64 / c as f64;
        let log4 = |v: usize| ((v as f64).ln() / 4f64.ln()) as i64;
        let time = log4(h / 16).max(log4(w / 16)).max(2) as u32;
        let sc = 4usize.pow(time);
        let mut t = swin::from_tokens(x.clone(), h, w);
        let rw = p.get::<4>(&format!("{pre}.reduction1.weight"))?;
        let rb = p.opt::<1>(&format!("{pre}.reduction1.bias"))?;
        for _ in 0..time {
            t = conv2d(t, rw.clone(), rb.clone(), ConvOptions::new([4, 4], [0, 0], [1, 1], c));
        }
        let t = nn::conv(p, &format!("{pre}.conv"), nn::conv_auto(p, &format!("{pre}.dwconv"), t)?, 1, 0)?;
        let t = nn::gelu(nn::layer_norm(p, &format!("{pre}.norm_act.0"), swin::to_tokens(t), 1e-5)?);
        let np = t.dims()[1];
        let hd = c / heads;
        let q = nn::linear(p, &format!("{pre}.q"), x)?.reshape([b, n, heads, cr / heads]).swap_dims(1, 2);
        let k = nn::linear(p, &format!("{pre}.k"), t.clone())?.reshape([b, np, heads, cr / heads]).swap_dims(1, 2);
        let v = nn::linear(p, &format!("{pre}.v"), t)?.reshape([b, np, heads, hd]).swap_dims(1, 2);
        let scale = (hd as f64 * c_ratio).powf(-0.5);
        let attn = softmax(q.matmul(k.swap_dims(2, 3)) * scale, 3);
        let vimg = v.clone().swap_dims(1, 2).reshape([b, np, c]).swap_dims(1, 2).reshape([b, c, h / sc, w / sc]);
        let cpe = nn::conv_auto(p, &format!("{pre}.cpe"), vimg)?.reshape([b, heads, hd, np]).swap_dims(2, 3);
        let out = attn.matmul(v + cpe).swap_dims(1, 2).reshape([b, n, c]);
        nn::linear(p, &format!("{pre}.proj"), out)
    }

    fn mlp(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize) -> Result<Tensor<3>> {
        let x = nn::gelu(nn::linear(p, &format!("{pre}.fc1"), x)?);
        let [b, n, c] = x.dims();
        let x1 = x.clone().slice([0..b, 0..n, 0..c / 2]);
        let x2 = nn::layer_norm(p, &format!("{pre}.sg.norm"), x.slice([0..b, 0..n, c / 2..c]), 1e-5)?;
        let x2 = swin::to_tokens(nn::conv_auto(p, &format!("{pre}.sg.conv"), swin::from_tokens(x2, h, w))?);
        nn::linear(p, &format!("{pre}.fc2"), x1 * x2)
    }

    fn features(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let mut t = nn::layer_norm(p, "before_RG.1", swin::to_tokens(x), 1e-5)?;
        for (rg, &depth) in self.depths.iter().enumerate() {
            let res0 = t.clone();
            for bi in 0..depth {
                let pre = format!("layers.{rg}.blocks.{bi}");
                let res = t.clone();
                let n1 = nn::layer_norm(p, &format!("{pre}.norm1"), t.clone(), 1e-5)?;
                let a = if bi % 2 == 0 {
                    let shifted = (rg % 2 == 0 && bi > 0 && (bi - 2) % 4 == 0) || (rg % 2 != 0 && bi % 4 == 0);
                    self.l_sa(p, &format!("{pre}.attn"), n1, h, w, self.half_heads[rg], shifted)?
                } else {
                    self.rg_sa(p, &format!("{pre}.attn"), n1, h, w, self.heads[rg])?
                };
                t = t + a;
                let m = self.mlp(p, &format!("{pre}.mlp"), nn::layer_norm(p, &format!("{pre}.norm2"), t.clone(), 1e-5)?, h, w)?;
                t = t + m;
                let c = res.dims()[2];
                t = t + res * p.get::<1>(&format!("{pre}.gamma"))?.reshape([1, 1, c]);
            }
            let r = resi_conv(p, &format!("layers.{rg}.conv"), swin::from_tokens(t, h, w), self.three_conv)?;
            t = res0 + swin::to_tokens(r);
        }
        Ok(swin::from_tokens(nn::layer_norm(p, "norm", t, 1e-5)?, h, w))
    }
}

impl Network for Rgt {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let mean = self.mean.then(|| nn::floats(vec![0.4488, 0.4371, 0.4040], &x.device(), x.dtype()).reshape([1, 3, 1, 1]));
        let x = match &mean {
            Some(m) => x - m.clone(),
            None => x,
        };
        let f = nn::conv(p, "conv_first", x, 1, 1)?;
        let x = resi_conv(p, "conv_after_body", self.features(p, f.clone())?, self.three_conv)? + f;
        let x = nn::leaky(nn::conv(p, "conv_before_upsample.0", x, 1, 1)?, 0.01);
        let x = nn::conv(p, "conv_last", swin::upsample(p, "upsample", x, self.scale)?, 1, 1)?;
        Ok(match mean {
            Some(m) => x + m,
            None => x,
        })
    }
}

fn split_size(sd: &StateDict) -> Result<[usize; 2]> {
    let a = dim(sd, "layers.0.blocks.0.attn.attns.0.relative_position_index", 0)?;
    let b = dim(sd, "layers.0.blocks.0.attn.attns.0.rpe_biases", 0)?;
    let ok = |w: usize, h: usize| w * h == a && (2 * w - 1) * (2 * h - 1) == b;
    let sq = (a as f64).sqrt() as usize;
    if ok(sq, sq) {
        return Ok([sq, sq]);
    }
    for i in 1..10 {
        for j in i + 1..10 {
            if ok(1 << i, 1 << j) {
                return Ok([1 << i, 1 << j]);
            }
        }
    }
    anyhow::bail!("Could not determine RGT split size")
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "conv_first.weight", 1)?;
    let embed = dim(&sd, "conv_first.weight", 0)?;
    let n = seq_len(&sd, "layers");
    let depths: Vec<usize> = (0..n).map(|i| seq_len(&sd, &format!("layers.{i}.blocks"))).collect();
    let mut heads = vec![];
    let mut half_heads = vec![];
    for i in 0..n {
        let hh = dim(&sd, &format!("layers.{i}.blocks.0.attn.attns.0.pos.pos3.2.weight"), 0)?;
        heads.push(if embed % (hh * 2) == 0 { hh * 2 } else { hh * 2 + 1 });
        half_heads.push(hh);
    }
    let three_conv = !sd.contains("conv_after_body.weight");
    let (scale, _) = pixelshuffle_params(&sd, "upsample", 64);
    let split = split_size(&sd)?;
    let net = Rgt { depths, heads, half_heads, split, scale, mean: in_ch == 3, three_conv };
    let mut d = Desc::sr(scale, in_ch, in_ch, vec![]);
    d.supports_half = false;
    d.size_req = SizeReq::new(16, 1, false);
    Ok(ModelDescriptor::new("RGT", "RGT", d, Box::new(net), sd))
}
