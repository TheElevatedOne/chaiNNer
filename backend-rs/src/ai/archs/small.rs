//! Smaller CNN super-resolution networks: RCAN, SAFMN, Swift-SRGAN.

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::{relu, sigmoid, tanh};
use burn::tensor::module::max_pool2d;
use burn::tensor::ops::MaxPoolOptions;

use super::util::{dim, pixelshuffle_params, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

// ------------------------------------------------------------------ RCAN

struct Rcan {
    groups: usize,
    blocks: usize,
    scale: usize,
    model_scale: usize,
    down: usize,
    norm: bool,
}

impl Network for Rcan {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let d = self.down;
        let x = if d > 1 { nn::pad_reflect(x, (d - w % d) % d, (d - h % d) % d) } else { x };
        let range = if self.norm { 255.0 } else { 1.0 };
        let mut x = x * range;
        if self.norm {
            x = nn::conv(p, "sub_mean", x, 1, 0)?;
        }
        let head = if d > 1 { "head.1" } else { "head.0" };
        let x = nn::conv_same(p, head, nn::pixel_unshuffle(x, d))?;
        let mut res = x.clone();
        for g in 0..self.groups {
            let gin = res.clone();
            let mut r = res;
            for b in 0..self.blocks {
                let pre = format!("body.{g}.body.{b}.body");
                let y = relu(nn::conv_same(p, &format!("{pre}.0"), r.clone())?);
                let y = nn::conv_same(p, &format!("{pre}.2"), y)?;
                let a = y.clone().mean_dim(2).mean_dim(3);
                let a = relu(nn::conv(p, &format!("{pre}.3.conv_du.0"), a, 1, 0)?);
                let a = sigmoid(nn::conv(p, &format!("{pre}.3.conv_du.2"), a, 1, 0)?);
                r = y * a + r;
            }
            res = nn::conv_same(p, &format!("body.{g}.body.{}", self.blocks), r)? + gin;
        }
        let res = nn::conv_same(p, &format!("body.{}", self.groups), res)? + x;
        let mut t = res;
        let (mut i, mut s) = (0, self.model_scale);
        if s == 3 {
            t = nn::pixel_shuffle(nn::conv_same(p, "tail.0.0", t)?, 3);
        } else {
            while s > 1 {
                t = nn::pixel_shuffle(nn::conv_same(p, &format!("tail.0.{i}"), t)?, 2);
                i += 2;
                s /= 2;
            }
        }
        let mut t = nn::conv_same(p, "tail.1", t)?;
        if self.norm {
            t = nn::conv(p, "add_mean", t, 1, 0)?;
        }
        let t = t / range;
        let [n, c, _, _] = t.dims();
        Ok(t.slice([0..n, 0..c, 0..h * self.scale, 0..w * self.scale]))
    }
}

pub fn load_rcan(sd: StateDict) -> Result<ModelDescriptor> {
    let groups = seq_len(&sd, "body") - 1;
    let blocks = seq_len(&sd, "body.0.body") - 1;
    let (mut scale, nf) = pixelshuffle_params(&sd, "tail.0", 64);
    let model_scale = scale;
    let unshuffle = seq_len(&sd, "head") > 1;
    let colors = dim(&sd, "tail.1.weight", 0)?;
    let mut down = 1;
    if unshuffle {
        down = ((dim(&sd, "head.1.weight", 1)? as f64 / colors as f64).sqrt()) as usize;
        scale = 4 / down;
    }
    let norm = sd.contains("sub_mean.weight");
    let mut tags = vec![format!("{nf}nf"), format!("{groups}nrg"), format!("{blocks}nrb")];
    if unshuffle {
        tags.push("unshuffle".into());
    }
    let mut d = Desc::sr(scale, colors, colors, tags);
    d.supports_half = false;
    Ok(ModelDescriptor::new("RCAN", "RCAN", d, Box::new(Rcan { groups, blocks, scale, model_scale, down, norm }), sd))
}

// ------------------------------------------------------------------ SAFMN


/// SAFMN `AttBlock` at `pre`.
fn safmn_block(p: &Params, pre: &str, f: Tensor<4>) -> Result<Tensor<4>> {
    let mut f = f;
        let n = nn::layer_norm_c(p, &format!("{pre}.norm1"), f.clone(), 1e-6)?;
        let [_, c, h, w] = n.dims();
        let cd = c / 4;
        let mut outs = vec![];
        for i in 0..4 {
            let xc = nn::chans(n.clone(), i * cd, (i + 1) * cd);
            let k = format!("{pre}.safm.mfr.{i}");
            outs.push(if i == 0 {
                nn::dwconv(p, &k, xc)?
            } else {
                let s = 1 << i;
                let pooled = max_pool2d(xc, MaxPoolOptions::new([s, s]).with_stride([s, s]));
                let y = nn::dwconv(p, &k, pooled)?;
                let [_, _, yh, yw] = y.dims();
                debug_assert!(yh * s == h && yw * s == w);
                nn::upsample_nearest(y, s)
            });
        }
        let a = nn::conv(p, &format!("{pre}.safm.aggr"), Tensor::cat(outs, 1), 1, 0)?;
        f = nn::gelu(a) * n + f;
        let n2 = nn::layer_norm_c(p, &format!("{pre}.norm2"), f.clone(), 1e-6)?;
        let y = nn::gelu(nn::conv_same(p, &format!("{pre}.ccm.ccm.0"), n2)?);
        f = nn::conv(p, &format!("{pre}.ccm.ccm.2"), y, 1, 0)? + f;
    Ok(f)
}

struct Safmn {
    blocks: usize,
    scale: usize,
}

impl Network for Safmn {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let x = nn::conv_same(p, "to_feat", x)?;
        let mut f = x.clone();
        for b in 0..self.blocks {
            f = safmn_block(p, &format!("feats.{b}"), f)?;
        }
        let f = f + x;
        Ok(nn::pixel_shuffle(nn::conv_same(p, "to_img.0", f)?, self.scale))
    }
}

pub fn load_safmn(sd: StateDict) -> Result<ModelDescriptor> {
    let d0 = dim(&sd, "to_feat.weight", 0)?;
    let blocks = seq_len(&sd, "feats");
    let scale = ((dim(&sd, "to_img.0.weight", 0)? as f64 / 3.0).sqrt()) as usize;
    let mut d = Desc::sr(scale, 3, 3, vec![format!("{d0}dim"), format!("{blocks}nb")]);
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 8, false);
    Ok(ModelDescriptor::new("SAFMN", "SAFMN", d, Box::new(Safmn { blocks, scale }), sd))
}

// ------------------------------------------------------------------ Swift-SRGAN

struct Swift {
    blocks: usize,
    ups: usize,
}

fn sep_conv(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let x = nn::dwconv(p, &format!("{pre}.depthwise"), x)?;
    nn::conv(p, &format!("{pre}.pointwise"), x, 1, 0)
}

fn conv_block(p: &Params, pre: &str, x: Tensor<4>, act: bool) -> Result<Tensor<4>> {
    let mut x = sep_conv(p, &format!("{pre}.cnn"), x)?;
    if p.has(&format!("{pre}.bn.running_mean")) {
        x = nn::batch_norm(p, &format!("{pre}.bn"), x, 1e-5)?;
    }
    if act { nn::prelu(p, &format!("{pre}.act"), x) } else { Ok(x) }
}

impl Network for Swift {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let initial = conv_block(p, "initial", x, true)?;
        let mut x = initial.clone();
        for b in 0..self.blocks {
            let y = conv_block(p, &format!("residual.{b}.block1"), x.clone(), true)?;
            x = conv_block(p, &format!("residual.{b}.block2"), y, false)? + x;
        }
        let mut x = conv_block(p, "convblock", x, false)? + initial;
        for u in 0..self.ups {
            let pre = format!("upsampler.{u}");
            x = nn::prelu(p, &format!("{pre}.act"), nn::pixel_shuffle(sep_conv(p, &format!("{pre}.conv"), x)?, 2))?;
        }
        Ok((tanh(sep_conv(p, "final_conv", x)?) + 1.0) / 2.0)
    }
}

pub fn load_swift(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "initial.cnn.depthwise.weight", 0)?;
    let nc = dim(&sd, "initial.cnn.pointwise.weight", 0)?;
    let blocks = seq_len(&sd, "residual");
    let ups = seq_len(&sd, "upsampler");
    let d = Desc::sr(1 << ups, in_ch, in_ch, vec![format!("{nc}nf"), format!("{blocks}nb")]);
    Ok(ModelDescriptor::new("SwiftSRGAN", "Swift-SRGAN", d, Box::new(Swift { blocks, ups }), sd))
}

// ------------------------------------------------------------------ SAFMN-BCIE

struct SafmnBcie {
    blocks: usize,
    layers: usize,
    factor: usize,
}

impl Network for SafmnBcie {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let x = nn::conv_same(p, "to_feat.1", nn::pixel_unshuffle(x, self.factor))?;
        let mut f = x.clone();
        for b in 0..self.blocks {
            let mut g = f.clone();
            for l in 0..self.layers {
                g = safmn_block(p, &format!("feats.{b}.layers.{l}"), g)?;
            }
            f = nn::conv_same(p, &format!("feats.{b}.conv"), g)? + f;
        }
        let f = f + x;
        let f = nn::pixel_shuffle(nn::conv_same(p, "to_img.0", f)?, self.factor);
        nn::conv_same(p, "to_img.2", f)
    }
}

pub fn load_safmn_bcie(sd: StateDict) -> Result<ModelDescriptor> {
    let d0 = dim(&sd, "to_feat.1.weight", 0)?;
    let factor = ((dim(&sd, "to_feat.1.weight", 1)? / 3) as f64).sqrt() as usize;
    let blocks = seq_len(&sd, "feats");
    let layers = seq_len(&sd, "feats.0.layers");
    let tags = vec![format!("{d0}dim"), format!("{layers}nl"), format!("{blocks}nb"), format!("{factor}uf")];
    let mut d = Desc::sr(1, 3, 3, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 16, false);
    Ok(ModelDescriptor::new("SAFMNBCIE", "SAFMN BCIE", d, Box::new(SafmnBcie { blocks, layers, factor }), sd))
}
