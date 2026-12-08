//! SwinIR.

use anyhow::Result;
use burn::tensor::Tensor;

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

#[derive(PartialEq, Clone, Copy)]
enum Up {
    PixelShuffle,
    Direct,
    NearestConv,
    None,
}

struct SwinIr {
    depths: Vec<usize>,
    heads: Vec<usize>,
    ws: usize,
    img_size: usize,
    up: Up,
    scale: usize,
    img_range: f64,
    mean: bool,
    three_conv: bool,
    unshuffle: usize,
}

/// `conv_after_body` / RSTB conv: 1conv or 3conv.
pub fn resi_conv(p: &Params, pre: &str, x: Tensor<4>, three: bool) -> Result<Tensor<4>> {
    if !three {
        return nn::conv(p, pre, x, 1, 1);
    }
    let x = nn::leaky(nn::conv(p, &format!("{pre}.0"), x, 1, 1)?, 0.2);
    let x = nn::leaky(nn::conv(p, &format!("{pre}.2"), x, 1, 0)?, 0.2);
    nn::conv(p, &format!("{pre}.4"), x, 1, 1)
}

impl SwinIr {
    fn features(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let mut t = nn::layer_norm(p, "patch_embed.norm", swin::to_tokens(x), 1e-5)?;
        // a window as big as the training image disables shifting
        let (ws, shift) = if self.img_size <= self.ws { (self.img_size, 0) } else { (self.ws, self.ws / 2) };
        for (l, (&depth, &heads)) in self.depths.iter().zip(&self.heads).enumerate() {
            let skip = t.clone();
            let mut r = t;
            for i in 0..depth {
                let s = if i % 2 == 0 { 0 } else { shift };
                r = swin::swin_block(p, &format!("layers.{l}.residual_group.blocks.{i}"), r, h, w, heads, ws, s)?;
            }
            let r = resi_conv(p, &format!("layers.{l}.conv"), swin::from_tokens(r, h, w), self.three_conv)?;
            t = swin::to_tokens(r) + skip;
        }
        let t = nn::layer_norm(p, "norm", t, 1e-5)?;
        Ok(swin::from_tokens(t, h, w))
    }
}

impl Network for SwinIr {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let ws = self.ws;
        let x = nn::pad_reflect(x, (ws - w % ws) % ws, (ws - h % ws) % ws);
        let mean = if self.mean { Some(nn::floats(vec![0.4488, 0.4371, 0.4040], &x.device(), x.dtype()).reshape([1, 3, 1, 1])) } else { None };
        let mut x = match &mean {
            Some(m) => (x - m.clone()) * self.img_range,
            None => x * self.img_range,
        };
        if self.unshuffle > 1 {
            let [_, _, h2, w2] = x.dims();
            let s = self.unshuffle;
            x = burn::tensor::module::interpolate(
                x,
                burn::tensor::ops::InterpolateOptions::new(burn::tensor::ops::InterpolateMode::Bicubic)
                    .with_align_corners(false)
                    .with_output_size([h2 * s, w2 * s]),
            );
            x = nn::pixel_unshuffle(x, s);
        }
        let x = match self.up {
            Up::PixelShuffle => {
                let f = nn::conv(p, "conv_first", x, 1, 1)?;
                let x = resi_conv(p, "conv_after_body", self.features(p, f.clone())?, self.three_conv)? + f;
                let x = nn::leaky(nn::conv(p, "conv_before_upsample.0", x, 1, 1)?, 0.01);
                nn::conv(p, "conv_last", swin::upsample(p, "upsample", x, self.scale)?, 1, 1)?
            }
            Up::Direct => {
                let f = nn::conv(p, "conv_first", x, 1, 1)?;
                let x = resi_conv(p, "conv_after_body", self.features(p, f.clone())?, self.three_conv)? + f;
                nn::pixel_shuffle(nn::conv(p, "upsample.0", x, 1, 1)?, self.scale)
            }
            Up::NearestConv => {
                let f = nn::conv(p, "conv_first", x, 1, 1)?;
                let x = resi_conv(p, "conv_after_body", self.features(p, f.clone())?, self.three_conv)? + f;
                let mut x = nn::leaky(nn::conv(p, "conv_before_upsample.0", x, 1, 1)?, 0.01);
                x = nn::leaky(nn::conv(p, "conv_up1", nn::upsample_nearest(x, 2), 1, 1)?, 0.2);
                if self.scale >= 4 {
                    x = nn::leaky(nn::conv(p, "conv_up2", nn::upsample_nearest(x, 2), 1, 1)?, 0.2);
                }
                if self.scale == 8 {
                    x = nn::leaky(nn::conv(p, "conv_up3", nn::upsample_nearest(x, 2), 1, 1)?, 0.2);
                }
                nn::conv(p, "conv_last", nn::leaky(nn::conv(p, "conv_hr", x, 1, 1)?, 0.2), 1, 1)?
            }
            Up::None => {
                let f = nn::conv(p, "conv_first", x.clone(), 1, 1)?;
                let res = resi_conv(p, "conv_after_body", self.features(p, f.clone())?, self.three_conv)? + f;
                x + nn::conv(p, "conv_last", res, 1, 1)?
            }
        };
        let x = x / self.img_range;
        let x = match mean {
            Some(m) => x + m,
            None => x,
        };
        let [n, c, _, _] = x.dims();
        Ok(x.slice([0..n, 0..c, 0..h * self.scale, 0..w * self.scale]))
    }
}

pub fn load(mut sd: StateDict) -> Result<ModelDescriptor> {
    let up = if sd.contains("conv_before_upsample.0.weight") {
        if sd.contains("conv_up1.weight") { Up::NearestConv } else { Up::PixelShuffle }
    } else if sd.contains("upsample.0.weight") {
        Up::Direct
    } else {
        Up::None
    };
    let mut unshuffle = 1;
    if sd.contains("conv_first.1.weight") {
        sd.rename("conv_first.1.weight", "conv_first.weight");
        sd.rename("conv_first.1.bias", "conv_first.bias");
        unshuffle = ((dim(&sd, "conv_first.weight", 1)? / 3) as f64).sqrt().round() as usize;
    }
    let num_in = dim(&sd, "conv_first.weight", 1)?;
    let num_out = if sd.contains("conv_last.weight") { dim(&sd, "conv_last.weight", 0)? } else { num_in };
    let mut num_feat = 64;
    let scale = match up {
        Up::NearestConv => 1 << sd.keys.iter().filter(|k| k.contains("conv_up") && !k.contains("bias")).count(),
        Up::PixelShuffle => {
            let (s, nf) = super::util::pixelshuffle_params(&sd, "upsample", 64);
            num_feat = nf;
            s
        }
        Up::Direct => ((dim(&sd, "upsample.0.bias", 0)? / num_out) as f64).sqrt() as usize,
        Up::None => 1,
    };
    let embed = dim(&sd, "conv_first.weight", 0)?;
    let ws = (dim(&sd, "layers.0.residual_group.blocks.0.attn.relative_position_index", 0)? as f64).sqrt() as usize;
    let mut img_size = 64;
    if sd.contains("layers.0.residual_group.blocks.1.attn_mask") {
        img_size = ((dim(&sd, "layers.0.residual_group.blocks.1.attn_mask", 0)? as f64).sqrt() * ws as f64) as usize;
    }
    let n_layers = seq_len(&sd, "layers");
    let mut depths = vec![];
    let mut heads = vec![];
    for i in 0..n_layers {
        depths.push(seq_len(&sd, &format!("layers.{i}.residual_group.blocks")));
        heads.push(dim(&sd, &format!("layers.{i}.residual_group.blocks.0.attn.relative_position_bias_table"), 1)?);
    }
    let three_conv = !sd.contains("conv_after_body.weight");
    let img_range = if ws == 7 { 255.0 } else { 1.0 };
    let in_nc = num_in / (unshuffle * unshuffle);
    let size_tag = if depths.len() <= 4 { "small" } else if depths.len() < 9 { "medium" } else { "large" };
    let tags = vec![
        size_tag.to_string(),
        format!("s{img_size}w{ws}"),
        format!("{num_feat}nf"),
        format!("{embed}dim"),
        if three_conv { "3conv".into() } else { "1conv".into() },
    ];
    let net = SwinIr { depths, heads, ws, img_size, up, scale, img_range, mean: in_nc == 3, three_conv, unshuffle };
    let mut d = Desc::sr(scale, in_nc, num_out, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(16, 1, false);
    Ok(ModelDescriptor::new("SwinIR", "SwinIR", d, Box::new(net), sd))
}
