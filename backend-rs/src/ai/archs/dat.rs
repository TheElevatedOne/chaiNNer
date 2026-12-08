//! DAT (Dual Aggregation Transformer).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::{relu, sigmoid, softmax};

use super::swinir::resi_conv;
use super::util::{dim, pixelshuffle_params, pyfloat, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

struct Dat {
    depths: Vec<usize>,
    heads: Vec<usize>,
    split: [usize; 2],
    direct: bool,
    three_conv: bool,
    scale: usize,
    mean: bool,
}

/// `DynamicPosBias(residual=False)` over the relative offsets -> (N, heads).
pub(super) fn dyn_pos_bias(p: &Params, pre: &str, hs: usize, ws: usize, like: &Tensor<3>) -> Result<Tensor<2>> {
    let mut b = vec![];
    for y in 1 - hs as i64..hs as i64 {
        for x in 1 - ws as i64..ws as i64 {
            b.push(y as f32);
            b.push(x as f32);
        }
    }
    let n = b.len() / 2;
    let biases: Tensor<2> = swin::host(b, [n, 2], like);
    let mut pos = nn::linear(p, &format!("{pre}.pos_proj"), biases)?;
    for k in ["pos1", "pos2", "pos3"] {
        pos = nn::linear(p, &format!("{pre}.{k}.2"), relu(nn::layer_norm(p, &format!("{pre}.{k}.0"), pos, 1e-5)?))?;
    }
    Ok(pos)
}

/// `Spatial_Attention` on (B, H, W, C') q/k/v; returns (B, H, W, C').
#[allow(clippy::too_many_arguments)]
pub(super) fn spatial(p: &Params, pre: &str, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, heads: usize, hs: usize, ws: usize, mask: Option<&Tensor<3>>) -> Result<Tensor<4>> {
    let [_, h, w, c] = q.dims();
    let d = c / heads;
    let win = |t: Tensor<4>| {
        let t = swin::partition_rect(t, hs, ws);
        let [bn, n, _] = t.dims();
        t.reshape([bn, n, heads, d]).swap_dims(1, 2)
    };
    let (q, k, v) = (win(q), win(k), win(v));
    let probe = Tensor::<3>::zeros([1, 1, 1], &p.device).cast(q.dtype());
    let pos = dyn_pos_bias(p, &format!("{pre}.pos"), hs, ws, &probe)?;
    let bias = swin::gather_bias(pos, &swin::rel_index(hs, ws), hs * ws);
    let out = swin::attend(q, k, v, (d as f64).powf(-0.5), Some(bias), mask);
    Ok(swin::reverse_rect(out, hs, ws, h, w))
}

/// `nn.Sequential(Conv, BatchNorm, GELU, Conv)` interaction branches.
fn interaction(p: &Params, pre: &str, x: Tensor<4>, pool: bool) -> Result<Tensor<4>> {
    let (a, b, c) = if pool { (1, 2, 4) } else { (0, 1, 3) };
    let x = if pool { x.mean_dim(2).mean_dim(3) } else { x };
    let x = nn::conv(p, &format!("{pre}.{a}"), x, 1, 0)?;
    let x = nn::gelu(nn::batch_norm(p, &format!("{pre}.{b}"), x, 1e-5)?);
    nn::conv(p, &format!("{pre}.{c}"), x, 1, 0)
}

fn dwconv_bn_gelu(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    Ok(nn::gelu(nn::batch_norm(p, &format!("{pre}.1"), nn::dwconv(p, &format!("{pre}.0"), x)?, 1e-5)?))
}

impl Dat {
    #[allow(clippy::too_many_arguments)]
    fn spatial_block(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize, heads: usize, shifted: bool) -> Result<Tensor<3>> {
        let [b, l, c] = x.dims();
        let qkv = nn::linear(p, &format!("{pre}.qkv"), x)?.reshape([b, l, 3, c]);
        let part = |i: usize| qkv.clone().slice([0..b, 0..l, i..i + 1, 0..c]).reshape([b, l, c]);
        let (q, k, v) = (part(0), part(1), part(2));
        let v_img = swin::from_tokens(v.clone(), h, w);
        let ms = self.split[0].max(self.split[1]);
        let (pr, pb) = ((ms - w % ms) % ms, (ms - h % ms) % ms);
        let (ph, pw) = (h + pb, w + pr);
        let pad = |t: Tensor<3>| nn::pad_zero(swin::from_tokens(t, h, w), pr, pb).permute([0, 2, 3, 1]); // B, _H, _W, C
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
            let a0 = spatial(p, &format!("{pre}.attns.0"), r0(half(&q, true)), r0(half(&k, true)), r0(half(&v, true)), heads / 2, s0, s1, Some(&m0))?;
            let a1 = spatial(p, &format!("{pre}.attns.1"), r1(half(&q, false)), r1(half(&k, false)), r1(half(&v, false)), heads / 2, s1, s0, Some(&m1))?;
            (crop(swin::roll_hw(a0, sh0 as isize, sh1 as isize)), crop(swin::roll_hw(a1, sh1 as isize, sh0 as isize)))
        } else {
            let a0 = spatial(p, &format!("{pre}.attns.0"), half(&q, true), half(&k, true), half(&v, true), heads / 2, s0, s1, None)?;
            let a1 = spatial(p, &format!("{pre}.attns.1"), half(&q, false), half(&k, false), half(&v, false), heads / 2, s1, s0, None)?;
            (crop(a0), crop(a1))
        };
        let att = Tensor::cat(vec![x1, x2], 2);
        let conv_x = dwconv_bn_gelu(p, &format!("{pre}.dwconv"), v_img)?;
        let channel_map = interaction(p, &format!("{pre}.channel_interaction"), conv_x.clone(), true)?.reshape([b, 1, c]);
        let spatial_map = interaction(p, &format!("{pre}.spatial_interaction"), swin::from_tokens(att.clone(), h, w), false)?;
        let att = att * sigmoid(channel_map);
        let conv_x = swin::to_tokens(sigmoid(spatial_map) * conv_x);
        nn::linear(p, &format!("{pre}.proj"), att + conv_x)
    }

    fn channel_block(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize, heads: usize) -> Result<Tensor<3>> {
        let [b, n, c] = x.dims();
        let [q, k, v] = swin::qkv(p, &format!("{pre}.qkv"), x, heads)?; // B, heads, N, d
        let (q, k, v) = (q.swap_dims(2, 3), k.swap_dims(2, 3), v.swap_dims(2, 3)); // B, heads, d, N
        let v_img = v.clone().reshape([b, c, h, w]);
        let (q, k) = (nn::l2_normalize(q), nn::l2_normalize(k));
        let temp = p.get::<3>(&format!("{pre}.temperature"))?.unsqueeze_dim::<4>(0);
        let attn = softmax(q.matmul(k.swap_dims(2, 3)) * temp, 3);
        let att = attn.matmul(v).permute([0, 3, 1, 2]).reshape([b, n, c]);
        let conv_x = dwconv_bn_gelu(p, &format!("{pre}.dwconv"), v_img)?;
        let channel_map = interaction(p, &format!("{pre}.channel_interaction"), swin::from_tokens(att.clone(), h, w), true)?;
        let spatial_map = swin::to_tokens(interaction(p, &format!("{pre}.spatial_interaction"), conv_x.clone(), false)?);
        let att = att * sigmoid(spatial_map);
        let conv_x = swin::to_tokens(conv_x * sigmoid(channel_map));
        nn::linear(p, &format!("{pre}.proj"), att + conv_x)
    }

    fn sgfn(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize) -> Result<Tensor<3>> {
        let x = nn::gelu(nn::linear(p, &format!("{pre}.fc1"), x)?);
        let [b, n, c] = x.dims();
        let x1 = x.clone().slice([0..b, 0..n, 0..c / 2]);
        let x2 = x.slice([0..b, 0..n, c / 2..c]);
        let x2 = nn::layer_norm(p, &format!("{pre}.sg.norm"), x2, 1e-5)?;
        let x2 = swin::to_tokens(nn::dwconv(p, &format!("{pre}.sg.conv"), swin::from_tokens(x2, h, w))?);
        nn::linear(p, &format!("{pre}.fc2"), x1 * x2)
    }

    fn features(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let mut t = nn::layer_norm(p, "before_RG.1", swin::to_tokens(x), 1e-5)?;
        for (rg, (&depth, &heads)) in self.depths.iter().zip(&self.heads).enumerate() {
            let res = t.clone();
            for bi in 0..depth {
                let pre = format!("layers.{rg}.blocks.{bi}");
                let n1 = nn::layer_norm(p, &format!("{pre}.norm1"), t.clone(), 1e-5)?;
                let a = if bi % 2 == 0 {
                    let shifted = (rg % 2 == 0 && bi > 0 && (bi - 2) % 4 == 0) || (rg % 2 != 0 && bi % 4 == 0);
                    self.spatial_block(p, &format!("{pre}.attn"), n1, h, w, heads, shifted)?
                } else {
                    self.channel_block(p, &format!("{pre}.attn"), n1, h, w, heads)?
                };
                t = t + a;
                let f = self.sgfn(p, &format!("{pre}.ffn"), nn::layer_norm(p, &format!("{pre}.norm2"), t.clone(), 1e-5)?, h, w)?;
                t = t + f;
            }
            let r = resi_conv(p, &format!("layers.{rg}.conv"), swin::from_tokens(t, h, w), self.three_conv)?;
            t = res + swin::to_tokens(r);
        }
        let t = nn::layer_norm(p, "norm", t, 1e-5)?;
        Ok(swin::from_tokens(t, h, w))
    }
}

impl Network for Dat {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let mean = self.mean.then(|| nn::floats(vec![0.4488, 0.4371, 0.4040], &x.device(), x.dtype()).reshape([1, 3, 1, 1]));
        let x = match &mean {
            Some(m) => x - m.clone(),
            None => x,
        };
        let f = nn::conv(p, "conv_first", x, 1, 1)?;
        let x = resi_conv(p, "conv_after_body", self.features(p, f.clone())?, self.three_conv)? + f;
        let x = if self.direct {
            nn::pixel_shuffle(nn::conv(p, "upsample.0", x, 1, 1)?, self.scale)
        } else {
            let x = nn::leaky(nn::conv(p, "conv_before_upsample.0", x, 1, 1)?, 0.01);
            nn::conv(p, "conv_last", swin::upsample(p, "upsample", x, self.scale)?, 1, 1)?
        };
        Ok(match mean {
            Some(m) => x + m,
            None => x,
        })
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "conv_first.weight", 1)?;
    let embed = dim(&sd, "conv_first.weight", 0)?;
    let n = seq_len(&sd, "layers");
    let depths: Vec<usize> = (0..n).map(|i| seq_len(&sd, &format!("layers.{i}.blocks"))).collect();
    let mut heads = vec![2; n];
    for i in 0..n {
        heads[i] = if depths[i] >= 2 {
            dim(&sd, &format!("layers.{i}.blocks.1.attn.temperature"), 0)?
        } else {
            dim(&sd, &format!("layers.{i}.blocks.0.attn.attns.0.pos.pos3.2.weight"), 0)? * 2
        };
    }
    let direct = !sd.contains("conv_last.weight");
    let three_conv = !sd.contains("conv_after_body.weight");
    let (scale, num_feat) = if direct {
        let s = dim(&sd, "upsample.0.weight", 0)?;
        (((s / in_ch) as f64).sqrt() as usize, dim(&sd, "upsample.0.weight", 1)?)
    } else {
        pixelshuffle_params(&sd, "upsample", 64)
    };
    let ef = dim(&sd, "layers.0.blocks.0.ffn.fc1.weight", 0)? as f64 / embed as f64;
    let mut img_size = 64;
    if let Some(s) = sd.shape("layers.0.blocks.2.attn.attn_mask_0") {
        img_size = ((s[0] * s[1]) as f64).sqrt() as usize;
    }
    let mut split = [2usize, 4];
    if let Some(t) = sd.map.get("layers.0.blocks.0.attn.attns.0.rpe_biases") {
        let last = &t.data[t.data.len() - 2..];
        split = [(last[0] + 1.0) as usize, (last[1] + 1.0) as usize];
    }
    let size_tag = if depths.len() < 4 { "light" } else if split == [8, 16] { "small" } else { "medium" };
    let tags = vec![
        size_tag.to_string(),
        format!("s{img_size}|{}x{}", split[0], split[1]),
        format!("{num_feat}nf"),
        format!("{embed}dim"),
        format!("{}ef", pyfloat(ef)),
        if three_conv { "3conv".into() } else { "1conv".into() },
    ];
    let net = Dat { depths, heads, split, direct, three_conv, scale, mean: in_ch == 3 };
    let mut d = Desc::sr(scale, in_ch, in_ch, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(16, 1, false);
    Ok(ModelDescriptor::new("DAT", "DAT", d, Box::new(net), sd))
}
