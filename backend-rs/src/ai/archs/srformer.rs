//! SRFormer (permuted self-attention).

use anyhow::Result;
use burn::tensor::Tensor;

use super::swinir::resi_conv;
use super::util::{dim, pixelshuffle_params, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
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

struct SrFormer {
    depths: Vec<usize>,
    heads: Vec<usize>,
    ws: usize,
    patches: usize,
    up: Up,
    scale: usize,
    mean: bool,
    three_conv: bool,
    ape: bool,
    patch_norm: bool,
}

/// Region ids of the shifted-window mask, per window: (nW, ws*ws).
fn window_ids(h: usize, w: usize, ws: usize, shift: usize) -> Vec<Vec<f32>> {
    let band = |i: usize, n: usize| if i + ws < n { 0 } else if i + shift < n { 1 } else { 2 };
    let mut out = vec![];
    for wy in 0..h / ws {
        for wx in 0..w / ws {
            out.push((0..ws * ws).map(|i| (band(wy * ws + i / ws, h) * 3 + band(wx * ws + i % ws, w)) as f32).collect());
        }
    }
    out
}

fn psa_mask(h: usize, w: usize, ws: usize, shift: usize, like: &Tensor<3>) -> Tensor<3> {
    let full = window_ids(h, w, ws, shift);
    let perm = window_ids(h / 2, w / 2, ws / 2, shift / 2);
    let (n, m) = (ws * ws, ws * ws / 4);
    let mut v = Vec::with_capacity(full.len() * n * m);
    for (f, pm) in full.iter().zip(&perm) {
        for i in 0..n {
            for j in 0..m {
                v.push(if f[i] - pm[j] != 0.0 { -100.0 } else { 0.0 });
            }
        }
    }
    swin::host(v, [full.len(), n, m], like)
}

fn psa(p: &Params, pre: &str, x: Tensor<3>, heads: usize, ws: usize, mask: Option<&Tensor<3>>) -> Result<Tensor<3>> {
    let [b, n, c] = x.dims();
    let pws = ws / 2;
    let d = c / heads;
    let kv = nn::linear(p, &format!("{pre}.kv"), x.clone())?
        .reshape([b, pws, 2, pws, 2, 2, c / 4])
        .permute([0, 1, 3, 5, 2, 4, 6])
        .reshape([b, n / 4, 2, heads, d])
        .permute([2, 0, 3, 1, 4]);
    let k = kv.clone().slice([0..1, 0..b, 0..heads, 0..n / 4, 0..d]).reshape([b, heads, n / 4, d]);
    let v = kv.slice([1..2, 0..b, 0..heads, 0..n / 4, 0..d]).reshape([b, heads, n / 4, d]);
    let q = nn::linear(p, &format!("{pre}.q"), x)?.reshape([b, n, heads, d]).swap_dims(1, 2);
    let base = swin::rel_index(pws, pws);
    let pn = pws * pws;
    let mut idx = Vec::with_capacity(n * pn);
    for y in 0..ws {
        for xx in 0..ws {
            let r = (y / 2) * pws + xx / 2;
            idx.extend_from_slice(&base[r * pn..(r + 1) * pn]);
        }
    }
    let table = p.get::<2>(&format!("{pre}.relative_position_bias_table"))?;
    let hh = table.dims()[1];
    let it = burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(idx.clone(), [idx.len()]), &p.device);
    let bias = table.select(0, it).reshape([n, pn, hh]).permute([2, 0, 1]);
    let out = swin::attend(q, k, v, (d as f64).powf(-0.5), Some(bias), mask);
    nn::linear(p, &format!("{pre}.proj"), out)
}

impl SrFormer {
    #[allow(clippy::too_many_arguments)]
    fn block(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize, heads: usize, shifted: bool) -> Result<Tensor<3>> {
        let [b, _, c] = x.dims();
        let (ws, shift) = if self.patches <= self.ws { (self.patches, 0) } else { (self.ws, if shifted { self.ws / 2 } else { 0 }) };
        let shortcut = x.clone();
        let mut t = nn::layer_norm(p, &format!("{pre}.norm1"), x, 1e-5)?.reshape([b, h, w, c]);
        if shift > 0 {
            t = swin::roll_hw(t, -(shift as isize), -(shift as isize));
        }
        let win = swin::window_partition(t, ws);
        let mask = (shift > 0).then(|| psa_mask(h, w, ws, shift, &win));
        let a = psa(p, &format!("{pre}.attn"), win, heads, ws, mask.as_ref())?;
        let mut t = swin::window_reverse(a, ws, h, w);
        if shift > 0 {
            t = swin::roll_hw(t, shift as isize, shift as isize);
        }
        let x = shortcut + t.reshape([b, h * w, c]);
        // ConvFFN
        let n = nn::layer_norm(p, &format!("{pre}.norm2"), x.clone(), 1e-5)?;
        let f = nn::gelu(nn::linear(p, &format!("{pre}.mlp.fc1"), n)?);
        let dw = nn::gelu(nn::conv_auto(p, &format!("{pre}.mlp.dwconv.depthwise_conv.0"), swin::from_tokens(f.clone(), h, w))?);
        let f = f + swin::to_tokens(dw);
        Ok(x + nn::linear(p, &format!("{pre}.mlp.fc2"), f)?)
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
        for (l, (&depth, &heads)) in self.depths.iter().zip(&self.heads).enumerate() {
            let skip = t.clone();
            let mut r = t;
            for i in 0..depth {
                r = self.block(p, &format!("layers.{l}.residual_group.blocks.{i}"), r, h, w, heads, i % 2 == 1)?;
            }
            let r = resi_conv(p, &format!("layers.{l}.conv"), swin::from_tokens(r, h, w), self.three_conv)?;
            t = swin::to_tokens(r) + skip;
        }
        Ok(swin::from_tokens(nn::layer_norm(p, "norm", t, 1e-5)?, h, w))
    }

    fn body(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let f = nn::conv(p, "conv_first", x, 1, 1)?;
        Ok(resi_conv(p, "conv_after_body", self.features(p, f.clone())?, self.three_conv)? + f)
    }
}

impl Network for SrFormer {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let ws = self.ws;
        let x = nn::pad_reflect(x, (ws - w % ws) % ws, (ws - h % ws) % ws);
        let mean = self.mean.then(|| nn::floats(vec![0.4488, 0.4371, 0.4040], &x.device(), x.dtype()).reshape([1, 3, 1, 1]));
        let x = match &mean {
            Some(m) => x - m.clone(),
            None => x,
        };
        let s = self.scale;
        let x = match self.up {
            Up::Ps => {
                let x = nn::leaky(nn::conv(p, "conv_before_upsample.0", self.body(p, x)?, 1, 1)?, 0.01);
                nn::conv(p, "conv_last", swin::upsample(p, "upsample", x, s)?, 1, 1)?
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
        let x = match mean {
            Some(m) => x + m,
            None => x,
        };
        let [n, c, _, _] = x.dims();
        Ok(x.slice([0..n, 0..c, 0..h * s, 0..w * s]))
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "conv_first.weight", 1)?;
    let embed = dim(&sd, "conv_first.weight", 0)?;
    let ape = sd.contains("absolute_pos_embed");
    let n = seq_len(&sd, "layers");
    let depths: Vec<usize> = (0..n).map(|i| seq_len(&sd, &format!("layers.{i}.residual_group.blocks"))).collect();
    let heads = (0..n).map(|i| dim(&sd, &format!("layers.{i}.residual_group.blocks.0.attn.relative_position_bias_table"), 1)).collect::<Result<Vec<_>>>()?;
    let (up, scale) = if sd.contains("conv_hr.weight") {
        (Up::NearestConv, 4)
    } else if sd.contains("conv_before_upsample.0.weight") {
        (Up::Ps, pixelshuffle_params(&sd, "upsample", 64).0)
    } else if sd.contains("upsample.0.weight") {
        (Up::Direct, ((dim(&sd, "upsample.0.weight", 0)? / in_ch) as f64).sqrt() as usize)
    } else {
        (Up::None, 1)
    };
    let three_conv = !sd.contains("conv_after_body.weight");
    let ws = (dim(&sd, "layers.0.residual_group.blocks.0.attn.relative_position_bias_table", 0)? as f64).sqrt() as usize + 1;
    let patches = match sd.shape("layers.0.residual_group.blocks.1.attn_mask") {
        Some(s) => ((s[0] * ws * ws) as f64).sqrt() as usize,
        None if ape => (dim(&sd, "absolute_pos_embed", 1)? as f64).sqrt() as usize,
        None => ws,
    };
    let mut img_size = patches;
    for nice in [512, 256, 128, 96, 64, 48, 32, 24, 16] {
        let r = if nice % ws != 0 { nice + (ws - nice % ws) } else { nice };
        if r == patches {
            img_size = nice;
            break;
        }
    }
    let size_tag = if depths.len() <= 4 { "small" } else if depths.len() < 9 { "medium" } else { "large" };
    let tags = vec![
        size_tag.to_string(),
        format!("s{img_size}w{ws}"),
        format!("{embed}dim"),
        if three_conv { "3conv".into() } else { "1conv".into() },
    ];
    // the blocks see input_resolution = img_size rounded up to the window
    let res = if img_size % ws != 0 { img_size + ws - img_size % ws } else { img_size };
    let net = SrFormer { depths, heads, ws, patches: res, up, scale, mean: in_ch == 3, three_conv, ape, patch_norm: sd.contains("patch_embed.norm.weight") };
    let mut d = Desc::sr(scale, in_ch, in_ch, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(16, 1, false);
    Ok(ModelDescriptor::new("SRFormer", "SRFormer", d, Box::new(net), sd))
}
