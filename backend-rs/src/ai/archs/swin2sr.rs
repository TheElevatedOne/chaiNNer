//! Swin2SR (SwinV2 blocks: cosine attention, continuous position bias, post-norm).

use anyhow::{Result, bail};
use burn::tensor::Tensor;
use burn::tensor::activation::{relu, sigmoid, softmax};

use super::swinir::resi_conv;
use super::util::{dim, pixelshuffle_params, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

#[derive(Clone, Copy, PartialEq)]
enum Up {
    Ps,
    Aux,
    Direct,
    NearestConv,
    None,
}

struct Swin2Sr {
    depths: Vec<usize>,
    heads: Vec<usize>,
    ws: usize,
    img_size: usize,
    up: Up,
    scale: usize,
    img_range: f64,
    mean: bool,
    three_conv: bool,
    ape: bool,
    patch_norm: bool,
}

/// `log-spaced relative_coords_table` for a window, (N_rel, 2).
fn coords_table(ws: usize, like: &Tensor<3>) -> Tensor<2> {
    let mut v = vec![];
    let n = ws as f32 - 1.0;
    for y in -(ws as i64 - 1)..ws as i64 {
        for x in -(ws as i64 - 1)..ws as i64 {
            for c in [y as f32, x as f32] {
                let t = c / n * 8.0;
                v.push(t.signum() * (t.abs() + 1.0).log2() / 8f32.log2());
            }
        }
    }
    let len = v.len() / 2;
    swin::host(v, [len, 2], like)
}

fn attention_v2(p: &Params, pre: &str, x: Tensor<3>, heads: usize, ws: usize, mask: Option<&Tensor<3>>) -> Result<Tensor<3>> {
    let [b, n, c] = x.dims();
    let w = p.get::<2>(&format!("{pre}.qkv.weight"))?;
    let mut qkv = x.clone().reshape([b * n, c]).matmul(w.transpose()).reshape([b, n, 3 * c]);
    if let (Some(qb), Some(vb)) = (p.opt::<1>(&format!("{pre}.q_bias"))?, p.opt::<1>(&format!("{pre}.v_bias"))?) {
        let bias = { let z = qb.clone().zeros_like(); Tensor::cat(vec![qb, z, vb], 0) };
        qkv = qkv + bias.reshape([1, 1, 3 * c]);
    }
    let t = qkv.reshape([b, n, 3, heads, c / heads]).permute([2, 0, 3, 1, 4]);
    let get = |i: usize| t.clone().slice([i..i + 1, 0..b, 0..heads, 0..n, 0..c / heads]).reshape([b, heads, n, c / heads]);
    let (q, k, v) = (nn::l2_normalize(get(0)), nn::l2_normalize(get(1)), get(2));
    let scale = p.get::<3>(&format!("{pre}.logit_scale"))?.clamp_max((1.0f64 / 0.01).ln()).exp().unsqueeze_dim::<4>(0);
    let mut attn = q.matmul(k.swap_dims(2, 3)) * scale;
    let table = coords_table(ws, &x);
    let h1 = relu(nn::linear(p, &format!("{pre}.cpb_mlp.0"), table)?);
    let bias_table = nn::linear(p, &format!("{pre}.cpb_mlp.2"), h1)?;
    let bias = sigmoid(swin::rel_bias(bias_table, &swin::rel_index(ws, ws), n)) * 16.0;
    attn = attn + bias.unsqueeze_dim(0);
    if let Some(mask) = mask {
        let nw = mask.dims()[0];
        attn = (attn.reshape([b / nw, nw, heads, n, n]) + mask.clone().unsqueeze_dim::<4>(1).unsqueeze_dim(0)).reshape([b, heads, n, n]);
    }
    let out = softmax(attn, 3).matmul(v).swap_dims(1, 2).reshape([b, n, c]);
    nn::linear(p, &format!("{pre}.proj"), out)
}

impl Swin2Sr {
    fn block(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize, heads: usize, shifted: bool) -> Result<Tensor<3>> {
        let [b, _, c] = x.dims();
        let (ws, shift) = if self.img_size <= self.ws { (self.img_size, 0) } else { (self.ws, if shifted { self.ws / 2 } else { 0 }) };
        let mut t = x.clone().reshape([b, h, w, c]);
        if shift > 0 {
            t = swin::roll_hw(t, -(shift as isize), -(shift as isize));
        }
        let win = swin::window_partition(t, ws);
        let mask = (shift > 0).then(|| swin::shift_mask(h, w, ws, shift, &win));
        let a = attention_v2(p, &format!("{pre}.attn"), win, heads, ws, mask.as_ref())?;
        let mut t = swin::window_reverse(a, ws, h, w);
        if shift > 0 {
            t = swin::roll_hw(t, shift as isize, shift as isize);
        }
        let x = x + nn::layer_norm(p, &format!("{pre}.norm1"), t.reshape([b, h * w, c]), 1e-5)?;
        let m = nn::layer_norm(p, &format!("{pre}.norm2"), swin::mlp(p, &format!("{pre}.mlp"), x.clone())?, 1e-5)?;
        Ok(x + m)
    }

    fn features(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let mut t = swin::to_tokens(nn::conv(p, "patch_embed.proj", x, 1, 0)?);
        if self.patch_norm {
            t = nn::layer_norm(p, "patch_embed.norm", t, 1e-5)?;
        }
        if self.ape {
            t = t + p.get::<3>("absolute_pos_embed")?;
        }
        for (l, (&depth, &heads)) in self.depths.iter().zip(&self.heads).enumerate() {
            let skip = t.clone();
            let mut r = t;
            for i in 0..depth {
                r = self.block(p, &format!("layers.{l}.residual_group.blocks.{i}"), r, h, w, heads, i % 2 == 1)?;
            }
            let r = resi_conv(p, &format!("layers.{l}.conv"), swin::from_tokens(r, h, w), self.three_conv)?;
            t = swin::to_tokens(nn::conv(p, &format!("layers.{l}.patch_embed.proj"), r, 1, 0)?) + skip;
        }
        Ok(swin::from_tokens(nn::layer_norm(p, "norm", t, 1e-5)?, h, w))
    }

    fn body(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let f = nn::conv(p, "conv_first", x, 1, 1)?;
        Ok(resi_conv(p, "conv_after_body", self.features(p, f.clone())?, self.three_conv)? + f)
    }
}

impl Network for Swin2Sr {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let ws = self.ws;
        let x = nn::pad_reflect(x, (ws - w % ws) % ws, (ws - h % ws) % ws);
        let mean = self.mean.then(|| nn::floats(vec![0.4488, 0.4371, 0.4040], &x.device(), x.dtype()).reshape([1, 3, 1, 1]));
        let x = match &mean {
            Some(m) => (x - m.clone()) * self.img_range,
            None => x * self.img_range,
        };
        let s = self.scale;
        let crop = |t: Tensor<4>| {
            let [n, c, _, _] = t.dims();
            t.slice([0..n, 0..c, 0..h * s, 0..w * s])
        };
        let x = match self.up {
            Up::Ps => {
                let x = nn::leaky(nn::conv(p, "conv_before_upsample.0", self.body(p, x)?, 1, 1)?, 0.01);
                nn::conv(p, "conv_last", swin::upsample(p, "upsample", x, s)?, 1, 1)?
            }
            Up::Aux => {
                let bic = burn::tensor::module::interpolate(
                    x.clone(),
                    burn::tensor::ops::InterpolateOptions::new(burn::tensor::ops::InterpolateMode::Bicubic)
                        .with_align_corners(false)
                        .with_output_size([h * s, w * s]),
                );
                let bic = nn::conv(p, "conv_bicubic", bic, 1, 1)?;
                let x = nn::leaky(nn::conv(p, "conv_before_upsample.0", self.body(p, x)?, 1, 1)?, 0.01);
                let aux = nn::conv(p, "conv_aux", x, 1, 1)?;
                let x = nn::leaky(nn::conv(p, "conv_after_aux.0", aux, 1, 1)?, 0.01);
                let x = crop(swin::upsample(p, "upsample", x, s)?) + crop(bic);
                nn::conv(p, "conv_last", x, 1, 1)?
            }
            Up::Direct => nn::pixel_shuffle(nn::conv(p, "upsample.0", self.body(p, x)?, 1, 1)?, s),
            Up::NearestConv => {
                let mut x = nn::leaky(nn::conv(p, "conv_before_upsample.0", self.body(p, x)?, 1, 1)?, 0.01);
                x = nn::leaky(nn::conv(p, "conv_up1", nn::upsample_nearest(x, 2), 1, 1)?, 0.2);
                x = nn::leaky(nn::conv(p, "conv_up2", nn::upsample_nearest(x, 2), 1, 1)?, 0.2);
                nn::conv(p, "conv_last", nn::leaky(nn::conv(p, "conv_hr", x, 1, 1)?, 0.2), 1, 1)?
            }
            Up::None => {
                let res = self.body(p, x.clone())?;
                x + nn::conv(p, "conv_last", res, 1, 1)?
            }
        };
        let x = x / self.img_range;
        let x = match mean {
            Some(m) => x + m,
            None => x,
        };
        Ok(crop(x))
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "conv_first.weight", 1)?;
    let embed = dim(&sd, "conv_first.weight", 0)?;
    let patch = dim(&sd, "patch_embed.proj.weight", 2)?;
    let ape = sd.contains("absolute_pos_embed");
    let n = seq_len(&sd, "layers");
    let depths: Vec<usize> = (0..n).map(|i| seq_len(&sd, &format!("layers.{i}.residual_group.blocks"))).collect();
    let heads = (0..n).map(|i| dim(&sd, &format!("layers.{i}.residual_group.blocks.0.attn.logit_scale"), 0)).collect::<Result<Vec<_>>>()?;
    let three_conv = if sd.contains("conv_after_body.0.weight") {
        true
    } else if sd.contains("conv_after_body.weight") {
        false
    } else {
        bail!("Unknown residual connection type")
    };
    let up = if sd.contains("conv_bicubic.weight") {
        Up::Aux
    } else if sd.contains("conv_hr.weight") {
        Up::NearestConv
    } else if sd.contains("conv_after_body_hf.weight") {
        bail!("Swin2SR pixelshuffle_hf models return several images and are not supported")
    } else if sd.contains("conv_before_upsample.0.weight") {
        Up::Ps
    } else if sd.contains("upsample.0.weight") {
        Up::Direct
    } else {
        Up::None
    };
    let scale = match up {
        Up::None => 1,
        Up::NearestConv => 4,
        Up::Direct => ((dim(&sd, "upsample.0.weight", 0)? / in_ch) as f64).sqrt() as usize,
        _ => pixelshuffle_params(&sd, "upsample", 64).0,
    };
    let ws = (dim(&sd, "layers.0.residual_group.blocks.0.attn.relative_position_index", 0)? as f64).sqrt() as usize;
    let img_size = match sd.shape("layers.0.residual_group.blocks.1.attn_mask") {
        Some(s) => ((s[0] * ws * ws) as f64).sqrt() as usize * patch,
        None if ape => ((dim(&sd, "absolute_pos_embed", 1)? as f64).sqrt() as usize) * patch,
        None => patch * ws,
    };
    let img_range = if ws == 7 { 255.0 } else { 1.0 };
    let size_tag = if depths.len() <= 4 { "small" } else if depths.len() < 9 { "medium" } else { "large" };
    let tags = vec![
        size_tag.to_string(),
        format!("s{img_size}w{ws}"),
        format!("{embed}dim"),
        if three_conv { "3conv".into() } else { "1conv".into() },
    ];
    let net = Swin2Sr { depths, heads, ws, img_size: img_size / patch, up, scale, img_range, mean: in_ch == 3, three_conv, ape, patch_norm: sd.contains("patch_embed.norm.weight") };
    let mut d = Desc::sr(scale, in_ch, in_ch, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(16, 1, false);
    Ok(ModelDescriptor::new("Swin2SR", "Swin2SR", d, Box::new(net), sd))
}
