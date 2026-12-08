//! HAT (Hybrid Attention Transformer).

use anyhow::{Result, bail};
use burn::tensor::Tensor;
use burn::tensor::activation::{relu, sigmoid};

use super::util::{dim, pixelshuffle_params, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

struct Hat {
    depths: Vec<usize>,
    heads: Vec<usize>,
    ws: usize,
    img_size: usize,
    overlap_ratio: f64,
    scale: usize,
    mean: bool,
    resi: bool,
    ape: bool,
    patch_norm: bool,
}

/// `ChannelAttention` (squeeze-excite) at `pre`.
pub fn channel_attention(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let y = x.clone().mean_dim(2).mean_dim(3);
    let y = relu(nn::conv(p, &format!("{pre}.1"), y, 1, 0)?);
    let y = sigmoid(nn::conv(p, &format!("{pre}.3"), y, 1, 0)?);
    Ok(x * y)
}

impl Hat {
    #[allow(clippy::too_many_arguments)]
    fn hab(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize, heads: usize, shift: usize, mask: Option<&Tensor<3>>) -> Result<Tensor<3>> {
        let [b, _, c] = x.dims();
        let ws = self.ws.min(self.img_size);
        let shortcut = x.clone();
        let t = nn::layer_norm(p, &format!("{pre}.norm1"), x, 1e-5)?.reshape([b, h, w, c]);
        let cx = t.clone().permute([0, 3, 1, 2]);
        let cx = nn::gelu(nn::conv(p, &format!("{pre}.conv_block.cab.0"), cx, 1, 1)?);
        let cx = nn::conv(p, &format!("{pre}.conv_block.cab.2"), cx, 1, 1)?;
        let cx = channel_attention(p, &format!("{pre}.conv_block.cab.3.attention"), cx)?;
        let conv_x = cx.permute([0, 2, 3, 1]).reshape([b, h * w, c]);
        let shifted = if shift > 0 { swin::roll_hw(t, -(shift as isize), -(shift as isize)) } else { t };
        let win = swin::window_partition(shifted, ws);
        let a = swin::window_attention(p, &format!("{pre}.attn"), win, heads, ws, if shift > 0 { mask } else { None })?;
        let mut a = swin::window_reverse(a, ws, h, w);
        if shift > 0 {
            a = swin::roll_hw(a, shift as isize, shift as isize);
        }
        let x = shortcut + a.reshape([b, h * w, c]) + conv_x * 0.01;
        let m = swin::mlp(p, &format!("{pre}.mlp"), nn::layer_norm(p, &format!("{pre}.norm2"), x.clone(), 1e-5)?)?;
        Ok(x + m)
    }

    fn ocab(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize, heads: usize) -> Result<Tensor<3>> {
        let [b, _, c] = x.dims();
        let ws = self.ws;
        let ows = (ws as f64 * self.overlap_ratio) as usize + ws;
        let shortcut = x.clone();
        let t = nn::layer_norm(p, &format!("{pre}.norm1"), x, 1e-5)?.reshape([b, h, w, c]);
        let qkv = nn::linear(p, &format!("{pre}.qkv"), t)?.reshape([b, h, w, 3, c]).permute([3, 0, 4, 1, 2]); // 3 b c h w
        let part = |i: usize| qkv.clone().slice([i..i + 1, 0..b, 0..c, 0..h, 0..w]).reshape([b, c, h, w]);
        let q = part(0).permute([0, 2, 3, 1]);
        let kv = Tensor::cat(vec![part(1), part(2)], 1);
        let qw = swin::window_partition(q, ws);
        let mut kvw = swin::unfold_windows(kv, ows, ws, (ows - ws) / 2, 2);
        let vw = kvw.pop().unwrap();
        let kw = kvw.pop().unwrap();
        let [bn, nq, _] = qw.dims();
        let n = kw.dims()[1];
        let d = c / heads;
        let q = qw.reshape([bn, nq, heads, d]).swap_dims(1, 2);
        let k = kw.reshape([bn, n, heads, d]).swap_dims(1, 2);
        let v = vw.reshape([bn, n, heads, d]).swap_dims(1, 2);
        let table = p.get::<2>(&format!("{pre}.relative_position_bias_table"))?;
        let idx = swin::rel_index_oca(ws, ows);
        let hh = table.dims()[1];
        let bias = table.select(0, burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(idx.clone(), [idx.len()]), &p.device)).reshape([nq, n, hh]).permute([2, 0, 1]);
        let a = swin::attend(q, k, v, (d as f64).powf(-0.5), Some(bias), None);
        let a = swin::window_reverse(a, ws, h, w).reshape([b, h * w, c]);
        let x = nn::linear(p, &format!("{pre}.proj"), a)? + shortcut;
        let m = swin::mlp(p, &format!("{pre}.mlp"), nn::layer_norm(p, &format!("{pre}.norm2"), x.clone(), 1e-5)?)?;
        Ok(x + m)
    }

    fn features(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let mut t = swin::to_tokens(x);
        if self.patch_norm {
            t = nn::layer_norm(p, "patch_embed.norm", t, 1e-5)?;
        }
        if self.ape {
            t = t + p.get::<3>("absolute_pos_embed")?;
        }
        let shift = if self.img_size <= self.ws { 0 } else { self.ws / 2 };
        let probe = t.clone();
        let mask = swin::shift_mask(h, w, self.ws, self.ws / 2, &probe);
        for (l, (&depth, &heads)) in self.depths.iter().zip(&self.heads).enumerate() {
            let skip = t.clone();
            let mut r = t;
            for i in 0..depth {
                let s = if i % 2 == 0 { 0 } else { shift };
                r = self.hab(p, &format!("layers.{l}.residual_group.blocks.{i}"), r, h, w, heads, s, Some(&mask))?;
            }
            r = self.ocab(p, &format!("layers.{l}.residual_group.overlap_attn"), r, h, w, heads)?;
            let r = swin::from_tokens(r, h, w);
            let r = if self.resi { nn::conv(p, &format!("layers.{l}.conv"), r, 1, 1)? } else { r };
            t = swin::to_tokens(r) + skip;
        }
        let t = nn::layer_norm(p, "norm", t, 1e-5)?;
        Ok(swin::from_tokens(t, h, w))
    }
}

impl Network for Hat {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let mean = self.mean.then(|| nn::floats(vec![0.4488, 0.4371, 0.4040], &x.device(), x.dtype()).reshape([1, 3, 1, 1]));
        let x = match &mean {
            Some(m) => x - m.clone(),
            None => x,
        };
        let ws = self.ws;
        let x = nn::pad_reflect(x, (ws - w % ws) % ws, (ws - h % ws) % ws);
        let f = nn::conv(p, "conv_first", x, 1, 1)?;
        let body = self.features(p, f.clone())?;
        let body = if self.resi { nn::conv(p, "conv_after_body", body, 1, 1)? } else { body };
        let x = nn::leaky(nn::conv(p, "conv_before_upsample.0", body + f, 1, 1)?, 0.01);
        let x = nn::conv(p, "conv_last", swin::upsample(p, "upsample", x, self.scale)?, 1, 1)?;
        let x = match mean {
            Some(m) => x + m,
            None => x,
        };
        let [n, c, _, _] = x.dims();
        Ok(x.slice([0..n, 0..c, 0..h * self.scale, 0..w * self.scale]))
    }
}

fn overlap_ratio(ws: usize, with_overlap: usize) -> f64 {
    for r in [0.0, 1.0, 0.5, 0.25, 0.75, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9] {
        if (ws as f64 + ws as f64 * r) as usize == with_overlap {
            return r;
        }
    }
    (with_overlap as f64 - ws as f64) / ws as f64 + 0.01
}

/// `_inv_int_div(a, c)`: b such that a // b == c.
fn inv_int_div(a: usize, c: usize) -> Result<f64> {
    let b = a as f64 / c as f64;
    if b.fract() == 0.0 {
        return Ok(b);
    }
    for cand in [b.ceil(), b.floor(), b, b - 0.01, b + 0.01] {
        if c as f64 == (a as f64 / cand).floor() {
            return Ok(cand);
        }
    }
    bail!("Could not find a number b such that a // b == c. a={a}, c={c}")
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "conv_first.weight", 1)?;
    let embed = dim(&sd, "conv_first.weight", 0)?;
    let num_feat = dim(&sd, "conv_last.weight", 1)?;
    let (scale, _) = pixelshuffle_params(&sd, "upsample", num_feat);
    let ws = (dim(&sd, "relative_position_index_SA", 0)? as f64).sqrt() as usize;
    let ratio = overlap_ratio(ws, (dim(&sd, "relative_position_index_OCA", 1)? as f64).sqrt() as usize);
    let n = seq_len(&sd, "layers");
    let depths: Vec<usize> = (0..n).map(|i| seq_len(&sd, &format!("layers.{i}.residual_group.blocks"))).collect();
    let heads = (0..n).map(|i| dim(&sd, &format!("layers.{i}.residual_group.overlap_attn.relative_position_bias_table"), 1)).collect::<Result<Vec<_>>>()?;
    let resi = sd.contains("conv_after_body.weight");
    let compress = inv_int_div(embed, dim(&sd, "layers.0.residual_group.blocks.0.conv_block.cab.0.weight", 0)?)?;
    let ape = sd.contains("absolute_pos_embed");
    let img_size = if ape { (dim(&sd, "absolute_pos_embed", 1)? as f64).sqrt() as usize } else { 64 };
    let size_tag = if depths.len() < 9 { if compress > 4.0 { "small" } else { "medium" } } else { "large" };
    let tags = vec![
        size_tag.to_string(),
        format!("s{img_size}w{ws}"),
        format!("{num_feat}nf"),
        format!("{embed}dim"),
        if resi { "1conv".into() } else { "identity".into() },
    ];
    let net = Hat { depths, heads, ws, img_size, overlap_ratio: ratio, scale, mean: in_ch == 3, resi, ape, patch_norm: sd.contains("patch_embed.norm.weight") };
    let mut d = Desc::sr(scale, in_ch, in_ch, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(16, 1, false);
    Ok(ModelDescriptor::new("HAT", "HAT", d, Box::new(net), sd))
}
