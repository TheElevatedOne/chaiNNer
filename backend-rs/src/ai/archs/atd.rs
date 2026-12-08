//! ATD (Adaptive Token Dictionary transformer).

use anyhow::{Result, anyhow};
use burn::tensor::activation::{sigmoid, softmax};
use burn::tensor::{Int, Tensor, TensorData};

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

struct Atd {
    depths: Vec<usize>,
    heads: Vec<usize>,
    ws: usize,
    category: usize,
    up: Up,
    scale: usize,
    mean: bool,
    norm: bool,
    three_conv: bool,
    ape: bool,
    patch_norm: bool,
}

/// `torch.cat([x, x.flip(dim)], dim)[:size]` on H then W.
pub(super) fn pad_flip(x: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
    let [b, c, h0, w0] = x.dims();
    let x = if h > h0 { Tensor::cat(vec![x.clone(), x.flip([2])], 2).slice([0..b, 0..c, 0..h, 0..w0]) } else { x };
    if w > w0 { Tensor::cat(vec![x.clone(), x.flip([3])], 3).slice([0..b, 0..c, 0..h, 0..w]) } else { x }
}

fn index_tensor(v: Vec<i64>, like: &Tensor<3>) -> Tensor<1, Int> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), &like.device())
}

impl Atd {
    /// AC_MSA: attention within groups of tokens sorted by their dictionary category.
    fn ac_msa(&self, p: &Params, pre: &str, qkv: Tensor<3>, sim: Tensor<3>, heads: usize) -> Result<Tensor<3>> {
        let [b, n, c3] = qkv.dims();
        let c = c3 / 3;
        let gs = n.min(self.category);
        let ng = n.div_ceil(gs);
        let pad = ng * gs - n;
        let ids: Vec<i64> = sim.argmax(2).into_data().convert::<i64>().try_into_vec::<i64>().map_err(|e| anyhow!("{e:?}"))?;
        let ls = p.get::<2>(&format!("{pre}.logit_scale"))?.clamp_max((1.0f64 / 0.01).ln()).exp().reshape([1, 1, 1, 1]);
        let mut outs = vec![];
        for bi in 0..b {
            let row = &ids[bi * n..(bi + 1) * n];
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by_key(|&i| row[i]);
            let mut rev = vec![0i64; n];
            for (pos, &i) in order.iter().enumerate() {
                rev[i] = pos as i64;
            }
            let q1 = qkv.clone().slice([bi..bi + 1, 0..n, 0..c3]);
            let shuffled = q1.select(1, index_tensor(order.iter().map(|&i| i as i64).collect(), &qkv));
            let padded = if pad > 0 { Tensor::cat(vec![shuffled.clone(), shuffled.slice([0..1, n - pad..n, 0..c3]).flip([1])], 1) } else { shuffled };
            let t = padded.reshape([ng, gs, 3, heads, c / heads]).permute([2, 0, 3, 1, 4]); // 3, ng, nh, gs, d
            let part = |i: usize| t.clone().slice([i..i + 1, 0..ng, 0..heads, 0..gs, 0..c / heads]).reshape([ng, heads, gs, c / heads]);
            let attn = softmax(part(0).matmul(part(1).swap_dims(2, 3)) * ls.clone(), 3);
            let y = attn.matmul(part(2)).swap_dims(1, 2).reshape([1, ng * gs, c]).slice([0..1, 0..n, 0..c]);
            outs.push(y.select(1, index_tensor(rev, &qkv)));
        }
        nn::linear(p, &format!("{pre}.proj"), Tensor::cat(outs, 0))
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(&self, p: &Params, pre: &str, x: Tensor<3>, td: Tensor<3>, h: usize, w: usize, heads: usize, shift: usize, last: bool, mask: &Tensor<3>) -> Result<(Tensor<3>, Tensor<3>)> {
        let [b, n, c] = x.dims();
        let m = td.dims()[1];
        let shortcut = x.clone();
        let xn = nn::layer_norm(p, &format!("{pre}.norm1"), x, 1e-5)?;
        let qkv = nn::linear(p, &format!("{pre}.wqkv"), xn.clone())?;
        // ATD_CA: cross attention to the token dictionary
        let q = nn::l2_normalize(nn::linear(p, &format!("{pre}.attn_atd.wq"), xn)?);
        let k = nn::l2_normalize(nn::linear(p, &format!("{pre}.attn_atd.wk"), td.clone())?);
        let v = nn::linear(p, &format!("{pre}.attn_atd.wv"), td.clone())?;
        let scale = p.get::<1>(&format!("{pre}.attn_atd.scale"))?.clamp(0.0, 1.0) * (m as f64).ln() + 1.0;
        let sim = softmax(q.matmul(k.swap_dims(1, 2)) * scale.reshape([1, 1, m]), 2); // b, n, m
        let x_atd = sim.clone().matmul(v);
        let x_aca = self.ac_msa(p, &format!("{pre}.attn_aca"), qkv.clone(), sim.clone(), heads)?;
        // window attention on the shared qkv
        let mut t = qkv.reshape([b, h, w, 3 * c]);
        if shift > 0 {
            t = swin::roll_hw(t, -(shift as isize), -(shift as isize));
        }
        let win = swin::window_partition(t, self.ws);
        let [bw, nw, _] = win.dims();
        let tt = win.reshape([bw, nw, 3, heads, c / heads]).permute([2, 0, 3, 1, 4]);
        let part = |i: usize| tt.clone().slice([i..i + 1, 0..bw, 0..heads, 0..nw, 0..c / heads]).reshape([bw, heads, nw, c / heads]);
        let table = p.get::<2>(&format!("{pre}.attn_win.relative_position_bias_table"))?;
        let bias = swin::rel_bias(table, &swin::rel_index(self.ws, self.ws), nw);
        let a = swin::attend(part(0), part(1), part(2), ((c / heads) as f64).powf(-0.5), Some(bias), (shift > 0).then_some(mask));
        let a = nn::linear(p, &format!("{pre}.attn_win.proj"), a)?;
        let mut a = swin::window_reverse(a, self.ws, h, w);
        if shift > 0 {
            a = swin::roll_hw(a, shift as isize, shift as isize);
        }
        let x = shortcut + a.reshape([b, n, c]) + x_atd + x_aca;
        // ConvFFN
        let f = nn::gelu(nn::linear(p, &format!("{pre}.convffn.fc1"), nn::layer_norm(p, &format!("{pre}.norm2"), x.clone(), 1e-5)?)?);
        let dw = nn::gelu(nn::conv_auto(p, &format!("{pre}.convffn.dwconv.depthwise_conv.0"), swin::from_tokens(f.clone(), h, w))?);
        let x = x.clone() + nn::linear(p, &format!("{pre}.convffn.fc2"), f + swin::to_tokens(dw))?;
        if last {
            return Ok((x, td));
        }
        // InstanceNorm1d over the token similarities, then update the dictionary
        let st = sim.swap_dims(1, 2); // b, m, n
        let u = st.clone().mean_dim(2);
        let d = st - u;
        let var = d.clone().powi_scalar(2).mean_dim(2);
        let st = d / (var + 1e-5).sqrt() * p.get::<1>(&format!("{pre}.norm3.weight"))?.reshape([1, m, 1]) + p.get::<1>(&format!("{pre}.norm3.bias"))?.reshape([1, m, 1]);
        let mask_soft = softmax(st, 2);
        let s = sigmoid(p.get::<2>(&format!("{pre}.sigma"))?).unsqueeze_dim::<3>(0); // 1, m, 1
        let td = s.clone() * td + (s.neg() + 1.0) * mask_soft.matmul(x.clone());
        Ok((x, td))
    }

    fn features(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [b, _, h, w] = x.dims();
        let mut t = swin::to_tokens(x);
        if self.patch_norm {
            t = nn::layer_norm(p, "patch_embed.norm", t, 1e-5)?;
        }
        if self.ape {
            t = t + p.get::<3>("absolute_pos_embed")?;
        }
        let mask = swin::shift_mask(h, w, self.ws, self.ws / 2, &t);
        for (l, (&depth, &heads)) in self.depths.iter().zip(&self.heads).enumerate() {
            let skip = t.clone();
            let td0 = p.get::<2>(&format!("layers.{l}.residual_group.td"))?;
            let [m, c] = td0.dims();
            let mut td = td0.unsqueeze_dim::<3>(0).expand([b, m, c]);
            let mut r = t;
            for i in 0..depth {
                let shift = if i % 2 == 0 { 0 } else { self.ws / 2 };
                (r, td) = self.layer(p, &format!("layers.{l}.residual_group.layers.{i}"), r, td, h, w, heads, shift, i == depth - 1, &mask)?;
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

impl Network for Atd {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h0, w0] = x.dims();
        let m = self.ws;
        let x = pad_flip(x, h0.div_ceil(m) * m, w0.div_ceil(m) * m);
        let mean = (self.norm && self.mean).then(|| nn::floats(vec![0.4488, 0.4371, 0.4040], &x.device(), x.dtype()).reshape([1, 3, 1, 1]));
        let x = match &mean {
            Some(mm) => x - mm.clone(),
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
            Some(mm) => x + mm,
            None => x,
        };
        let [n, c, _, _] = x.dims();
        Ok(x.slice([0..n, 0..c, 0..h0 * s, 0..w0 * s]))
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "conv_first.weight", 1)?;
    let embed = dim(&sd, "conv_first.weight", 0)?;
    let ws = (dim(&sd, "relative_position_index_SA", 0)? as f64).sqrt() as usize;
    let n = seq_len(&sd, "layers");
    let depths: Vec<usize> = (0..n).map(|i| seq_len(&sd, &format!("layers.{i}.residual_group.layers"))).collect();
    let heads = (0..n).map(|i| dim(&sd, &format!("layers.{i}.residual_group.layers.0.attn_win.relative_position_bias_table"), 1)).collect::<Result<Vec<_>>>()?;
    let three_conv = !sd.contains("layers.0.conv.weight");
    let (up, scale) = if sd.contains("conv_up1.weight") {
        (Up::NearestConv, 4)
    } else if sd.contains("conv_before_upsample.0.weight") {
        (Up::Ps, pixelshuffle_params(&sd, "upsample", 64).0)
    } else if sd.contains("conv_last.weight") {
        (Up::None, 1)
    } else {
        (Up::Direct, ((dim(&sd, "upsample.0.weight", 0)? / in_ch) as f64).sqrt() as usize)
    };
    let light = up == Up::Direct && embed == 48;
    let category = if light { 128 } else { 256 };
    let mut tags = vec![format!("{embed}dim"), format!("{ws}w"), format!("{category}cat")];
    if light {
        tags.insert(0, "light".into());
    }
    let net = Atd {
        depths,
        heads,
        ws,
        category,
        up,
        scale,
        mean: in_ch == 3,
        norm: !sd.contains("no_norm"),
        three_conv,
        ape: sd.contains("absolute_pos_embed"),
        patch_norm: sd.contains("patch_embed.norm.weight"),
    };
    let mut d = Desc::sr(scale, in_ch, in_ch, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(8, 1, false);
    Ok(ModelDescriptor::new("ATD", "ATD", d, Box::new(net), sd))
}
