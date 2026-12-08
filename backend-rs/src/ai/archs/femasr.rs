//! FeMaSR and AdaCode: VQ restoration with a multi-scale encoder (Swin stage
//! for LQ models), codebook quantization and an upsampling decoder.

use anyhow::{Result, anyhow, bail};
use burn::tensor::Tensor;
use burn::tensor::activation::silu;

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

#[derive(Clone, Copy, PartialEq)]
enum Norm {
    Batch,
    Group,
    Instance,
}

fn norm(p: &Params, name: &str, x: Tensor<4>, n: Norm) -> Result<Tensor<4>> {
    match n {
        Norm::Batch => nn::batch_norm(p, &format!("{name}.norm"), x, 1e-5),
        Norm::Group => nn::group_norm(p, &format!("{name}.norm"), x, 32, 1e-6),
        Norm::Instance => {
            let mean = x.clone().mean_dim(2).mean_dim(3);
            let d = x - mean;
            let var = d.clone().powi_scalar(2).mean_dim(2).mean_dim(3);
            Ok(d / (var + 1e-5).sqrt())
        }
    }
}

fn res_block(p: &Params, pre: &str, x: Tensor<4>, n: Norm) -> Result<Tensor<4>> {
    let c = format!("{pre}.conv");
    let h = silu(norm(p, &format!("{c}.0"), x.clone(), n)?);
    let h = nn::conv(p, &format!("{c}.2"), h, 1, 1)?;
    let h = silu(norm(p, &format!("{c}.3"), h, n)?);
    Ok(nn::conv(p, &format!("{c}.5"), h, 1, 1)? + x)
}

/// `SwinLayers`: four RSTBs (embed 256, depth 6, 8 heads, window 8, trained at 32x32).
fn swin_layers(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let [_, _, h, w] = x.dims();
    let mut t = swin::to_tokens(x);
    let mut k = 0;
    while p.has(&format!("{pre}.swin_blks.{k}.conv.weight")) {
        let r0 = t.clone();
        let mut r = t;
        let mut i = 0;
        while p.has(&format!("{pre}.swin_blks.{k}.residual_group.blocks.{i}.norm1.weight")) {
            let shift = if i % 2 == 0 { 0 } else { 4 };
            r = swin::swin_block(p, &format!("{pre}.swin_blks.{k}.residual_group.blocks.{i}"), r, h, w, 8, 8, shift)?;
            i += 1;
        }
        let r = nn::conv(p, &format!("{pre}.swin_blks.{k}.conv"), swin::from_tokens(r, h, w), 1, 1)?;
        t = swin::to_tokens(r) + r0;
        k += 1;
    }
    Ok(swin::from_tokens(t, h, w))
}

/// Nearest 2x upsample, conv, two ResBlocks (`DecoderBlock` / encoder upsampler).
fn up_block(p: &Params, pre: &str, x: Tensor<4>, n: Norm) -> Result<Tensor<4>> {
    let x = nn::conv(p, &format!("{pre}.1"), nn::upsample_nearest(x, 2), 1, 1)?;
    let x = res_block(p, &format!("{pre}.2"), x, n)?;
    res_block(p, &format!("{pre}.3"), x, n)
}

fn quantize(p: &Params, pre: &str, z: Tensor<4>) -> Result<Tensor<4>> {
    let [b, c, h, w] = z.dims();
    let emb = p.get::<2>(&format!("{pre}.embedding.weight"))?;
    let zf = z.clone().permute([0, 2, 3, 1]).reshape([b * h * w, c]);
    let n = emb.dims()[0];
    let d = zf.clone().powi_scalar(2).sum_dim(1) + emb.clone().powi_scalar(2).sum_dim(1).reshape([1, n]) - zf.matmul(emb.clone().transpose()) * 2.0;
    let idx = d.argmin(1).reshape([b * h * w]);
    let zq = emb.select(0, idx).reshape([b, h, w, c]).permute([0, 3, 1, 2]);
    Ok(z.clone() + (zq - z))
}

/// `F.interpolate(x, size)` (nearest).
fn nearest_to(x: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
    let [_, _, ih, iw] = x.dims();
    if (ih, iw) == (h, w) {
        return x;
    }
    if h == ih * 2 && w == iw * 2 {
        return nn::upsample_nearest(x, 2);
    }
    let dev = x.device();
    let ix = |o: usize, i: usize| -> Vec<i64> {
        let s = i as f32 / o as f32;
        (0..o).map(|d| ((d as f32 * s).floor() as i64).min(i as i64 - 1)).collect()
    };
    let t = |v: Vec<i64>| {
        let n = v.len();
        Tensor::<1, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(v, [n]), &dev)
    };
    x.select(2, t(ix(h, ih))).select(3, t(ix(w, iw)))
}

struct FeMaSR {
    adacode: bool,
    norm: Norm,
    lq: bool,
    enc_depth: usize,
    max_depth: usize,
    gt_res: usize,
    scales: Vec<usize>,
}

impl Network for FeMaSR {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let n = self.norm;
        let e = "multiscale_encoder";
        let mut h = nn::conv(p, &format!("{e}.in_conv"), x, 1, 1)?;
        let mut feats = vec![];
        for i in 0..self.enc_depth {
            h = nn::conv(p, &format!("{e}.blocks.{i}.0"), h, 2, 1)?;
            h = res_block(p, &format!("{e}.blocks.{i}.1"), h, n)?;
            h = res_block(p, &format!("{e}.blocks.{i}.2"), h, n)?;
            feats.push(h.clone());
        }
        if self.lq {
            h = swin_layers(p, &format!("{e}.blocks.{}", self.enc_depth), h)?;
            feats.push(h.clone());
            for k in 1..=2 {
                h = up_block(p, &format!("{e}.blocks.{}", self.enc_depth + k), h, n)?;
                feats.push(h.clone());
            }
            feats = feats.split_off(feats.len() - 3);
        } else {
            feats.reverse();
        }
        let feat = |i: usize| feats.get(i).cloned().ok_or_else(|| anyhow!("missing encoder feature {i}"));
        let mut x = feat(0)?;
        let mut qi = 0;
        let mut prev_dec: Option<Tensor<4>> = None;
        let mut prev_q: Option<Tensor<4>> = None;
        let mut group: Vec<Tensor<4>> = vec![];
        for i in 0..self.max_depth {
            let res = self.gt_res / (1 << self.max_depth) * (1 << i);
            if self.scales.contains(&res) {
                if self.adacode {
                    let before = feat(i)?;
                    for k in 0..self.scales.len() {
                        let f = nn::conv(p, &format!("before_quant_group.{k}"), before.clone(), 1, 0)?;
                        let z = quantize(p, &format!("quantize_group.{k}"), f)?;
                        group.push(nn::conv(p, &format!("after_quant_group.{k}"), z, 1, 1)?);
                    }
                    let wgt = nn::conv(p, "weight_predictor.blocks.1", swin_layers(p, "weight_predictor.blocks.0", before)?, 1, 0)?;
                    let mut acc: Option<Tensor<4>> = None;
                    for (k, g) in group.iter().enumerate() {
                        let [b, _, hh, ww] = wgt.dims();
                        let wk = wgt.clone().slice([0..b, k..k + 1, 0..hh, 0..ww]);
                        let t = g.clone() * wk;
                        acc = Some(match acc {
                            Some(a) => a + t,
                            None => t,
                        });
                    }
                    x = acc.ok_or_else(|| anyhow!("no codebooks"))?;
                } else {
                    let before = match &prev_dec {
                        Some(d) => Tensor::cat(vec![feat(i)?, d.clone()], 1),
                        None => feat(i)?,
                    };
                    let f = nn::conv(p, &format!("before_quant_group.{qi}"), before, 1, 0)?;
                    let z = quantize(p, &format!("quantize_group.{qi}"), f)?;
                    let inp = match &prev_q {
                        Some(pq) => {
                            let [_, _, zh, zw] = z.dims();
                            Tensor::cat(vec![z.clone(), nearest_to(pq.clone(), zh, zw)], 1)
                        }
                        None => z.clone(),
                    };
                    x = nn::conv(p, &format!("after_quant_group.{qi}.conv"), inp, 1, 1)?;
                    qi += 1;
                    prev_q = Some(z);
                }
            } else if self.lq {
                x = x + feat(i)?;
            }
            x = up_block(p, &format!("decoder_group.{i}.block"), x, n)?;
            prev_dec = Some(x.clone());
        }
        nn::conv(p, "out_conv", x, 1, 1)
    }
}

fn inv_channel(c: usize) -> Result<&'static [usize]> {
    Ok(match c {
        256 => &[8, 16, 32, 64],
        128 => &[128],
        64 => &[256],
        32 => &[512],
        _ => bail!("unexpected channel count {c}"),
    })
}

fn load_any(mut sd: StateDict, adacode: bool) -> Result<ModelDescriptor> {
    let mut drop = vec!["sft_fusion_group.", "multiscale_encoder.upsampler.", "conv_semantic.", "vgg_feat_extractor."];
    if adacode {
        drop.extend(["weight_cri.", "contrast_cri."]);
    }
    for k in sd.keys.clone() {
        if drop.iter().any(|d| k.starts_with(d)) {
            sd.remove(&k);
        }
    }
    let in_nc = dim(&sd, "multiscale_encoder.in_conv.weight", 1)?;
    let max_depth = seq_len(&sd, "decoder_group");
    let out_ch = dim(&sd, &format!("decoder_group.{}.block.1.weight", max_depth - 1), 0)?;
    let gt_res = *inv_channel(out_ch)?.last().unwrap();
    let cb = seq_len(&sd, "quantize_group");
    let mut scales = vec![];
    for i in 0..cb {
        let k = if adacode { format!("after_quant_group.{i}.weight") } else { format!("after_quant_group.{i}.conv.weight") };
        scales.push(inv_channel(dim(&sd, &k, 0)?)?[0]);
    }
    let scale0 = gt_res / (1 << max_depth);
    if let Some(s) = scales.first_mut() {
        *s = scale0;
    }
    let swin_idx = (0..16).find(|i| sd.contains(&format!("multiscale_encoder.blocks.{i}.swin_blks.0.residual_group.blocks.0.attn.relative_position_bias_table")));
    let (lq, scale, enc_depth) = match swin_idx {
        Some(i) => (true, gt_res / ((1 << i) * scale0), i),
        None => (false, 1, max_depth),
    };
    let norm = if sd.contains("decoder_group.0.block.2.conv.0.norm.running_mean") {
        Norm::Batch
    } else if sd.contains("decoder_group.0.block.2.conv.0.norm.weight") {
        Norm::Group
    } else {
        Norm::Instance
    };
    let multiple_of = match (adacode, scale) {
        (true, 1) => 64,
        (_, 2) => 32,
        (_, 4) => 16,
        _ => 8,
    };
    let mut d = Desc::sr(scale, in_nc, in_nc, vec![]);
    d.size_req = SizeReq::new(0, multiple_of, false);
    let net = FeMaSR { adacode, norm, lq, enc_depth, max_depth, gt_res, scales };
    let (id, name) = if adacode { ("AdaCode", "AdaCode") } else { ("FeMaSR", "FeMaSR") };
    Ok(ModelDescriptor::new(id, name, d, Box::new(net), sd))
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    load_any(sd, false)
}

pub fn load_adacode(sd: StateDict) -> Result<ModelDescriptor> {
    load_any(sd, true)
}
