//! Uformer (U-shaped LeWin transformer).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::{relu, softmax};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

const IMG_SIZE: usize = 256; // spandrel's default; decides where windows shrink

#[derive(Clone, Copy, PartialEq)]
enum Mlp {
    Mlp,
    LeFF,
    FastLeFF,
}

struct Uformer {
    depths: [usize; 9],
    heads: [usize; 9],
    win: usize,
    conv_proj: bool,
    mlp: Mlp,
    dd_in: usize,
}

fn sqrt_hw(l: usize) -> usize {
    (l as f64).sqrt() as usize
}

fn sep_conv(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    nn::conv(p, &format!("{pre}.pointwise"), relu(nn::conv_auto(p, &format!("{pre}.depthwise"), x)?), 1, 0)
}

impl Uformer {
    /// q, k, v (b, heads, n, d) from the window tokens.
    fn qkv(&self, p: &Params, pre: &str, x: Tensor<3>, kv: Option<Tensor<2>>, heads: usize) -> Result<[Tensor<4>; 3]> {
        let [b, n, c] = x.dims();
        let d = c / heads;
        if self.conv_proj && kv.is_none() {
            let s = sqrt_hw(n);
            let img = swin::from_tokens(x, s, s);
            let f = |k: &str| -> Result<Tensor<4>> {
                let y = sep_conv(p, &format!("{pre}.{k}"), img.clone())?;
                Ok(y.reshape([b, heads, d, n]).swap_dims(2, 3))
            };
            return Ok([f("to_q")?, f("to_k")?, f("to_v")?]);
        }
        let q = nn::linear(p, &format!("{pre}.to_q"), x.clone())?.reshape([b, n, heads, d]).swap_dims(1, 2);
        let src = match kv {
            Some(w) => {
                let [m, cc] = w.dims();
                w.unsqueeze_dim::<3>(0).expand([b, m, cc])
            }
            None => x,
        };
        let m = src.dims()[1];
        let kvp = nn::linear(p, &format!("{pre}.to_kv"), src)?.reshape([b, m, 2, heads, d]);
        let k = kvp.clone().slice([0..b, 0..m, 0..1, 0..heads, 0..d]).reshape([b, m, heads, d]).swap_dims(1, 2);
        let v = kvp.slice([0..b, 0..m, 1..2, 0..heads, 0..d]).reshape([b, m, heads, d]).swap_dims(1, 2);
        Ok([q, k, v])
    }

    #[allow(clippy::too_many_arguments)]
    fn block(&self, p: &Params, pre: &str, x: Tensor<3>, heads: usize, win: usize, shift: usize) -> Result<Tensor<3>> {
        let [b, l, c] = x.dims();
        let hw = sqrt_hw(l);
        let mut x = x;
        if p.has(&format!("{pre}.cross_modulator.weight")) {
            let w = p.get::<2>(&format!("{pre}.cross_modulator.weight"))?;
            let [q, k, v] = self.qkv(p, &format!("{pre}.cross_attn.qkv"), x.clone(), Some(w), heads)?;
            let d = c / heads;
            let a = softmax(q.matmul(k.swap_dims(2, 3)) * (d as f64).powf(-0.5), 3).matmul(v).swap_dims(1, 2).reshape([b, l, c]);
            x = x.clone() + nn::linear(p, &format!("{pre}.cross_attn.proj"), a)?;
        }
        let shortcut = x.clone();
        let mut s = nn::layer_norm(p, &format!("{pre}.norm1"), x, 1e-5)?.reshape([b, hw, hw, c]);
        if shift > 0 {
            s = swin::roll_hw(s, -(shift as isize), -(shift as isize));
        }
        let mut win_t = swin::window_partition(s, win);
        if p.has(&format!("{pre}.modulator.weight")) {
            let m = p.get::<2>(&format!("{pre}.modulator.weight"))?;
            win_t = win_t + m.unsqueeze_dim::<3>(0);
        }
        let [q, k, v] = self.qkv(p, &format!("{pre}.attn.qkv"), win_t, None, heads)?;
        let table = p.get::<2>(&format!("{pre}.attn.relative_position_bias_table"))?;
        let bias = swin::rel_bias(table, &swin::rel_index(win, win), win * win);
        let mask = (shift > 0).then(|| swin::shift_mask(hw, hw, win, shift, &shortcut));
        let a = swin::attend(q, k, v, ((c / heads) as f64).powf(-0.5), Some(bias), mask.as_ref());
        let a = nn::linear(p, &format!("{pre}.attn.proj"), a)?;
        let mut a = swin::window_reverse(a, win, hw, hw);
        if shift > 0 {
            a = swin::roll_hw(a, shift as isize, shift as isize);
        }
        let x = shortcut + a.reshape([b, l, c]);
        let n2 = nn::layer_norm(p, &format!("{pre}.norm2"), x.clone(), 1e-5)?;
        let m = match self.mlp {
            Mlp::Mlp => nn::linear(p, &format!("{pre}.mlp.fc2"), nn::gelu(nn::linear(p, &format!("{pre}.mlp.fc1"), n2)?))?,
            Mlp::LeFF | Mlp::FastLeFF => {
                let y = nn::gelu(nn::linear(p, &format!("{pre}.mlp.linear1.0"), n2)?);
                let y = nn::gelu(nn::conv_auto(p, &format!("{pre}.mlp.dwconv.0"), swin::from_tokens(y, hw, hw))?);
                nn::linear(p, &format!("{pre}.mlp.linear2.0"), swin::to_tokens(y))?
            }
        };
        Ok(x + m)
    }

    fn layer(&self, p: &Params, name: &str, idx: usize, level: usize, x: Tensor<3>) -> Result<Tensor<3>> {
        let res = IMG_SIZE >> level;
        let (win, can_shift) = if res <= self.win { (res, false) } else { (self.win, true) };
        let mut x = x;
        for i in 0..self.depths[idx] {
            let shift = if can_shift && i % 2 == 1 { self.win / 2 } else { 0 };
            x = self.block(p, &format!("{name}.blocks.{i}"), x, self.heads[idx], win, shift)?;
        }
        Ok(x)
    }
}

fn down(p: &Params, name: &str, x: Tensor<3>) -> Result<Tensor<3>> {
    let s = sqrt_hw(x.dims()[1]);
    Ok(swin::to_tokens(nn::conv(p, &format!("{name}.conv.0"), swin::from_tokens(x, s, s), 2, 1)?))
}

fn up(p: &Params, name: &str, x: Tensor<3>) -> Result<Tensor<3>> {
    let s = sqrt_hw(x.dims()[1]);
    Ok(swin::to_tokens(nn::conv_t(p, &format!("{name}.deconv.0"), swin::from_tokens(x, s, s), 2, 0)?))
}

impl Network for Uformer {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let y = swin::to_tokens(nn::leaky(nn::conv(p, "input_proj.proj.0", x.clone(), 1, 1)?, 0.01));
        let c0 = self.layer(p, "encoderlayer_0", 0, 0, y)?;
        let c1 = self.layer(p, "encoderlayer_1", 1, 1, down(p, "dowsample_0", c0.clone())?)?;
        let c2 = self.layer(p, "encoderlayer_2", 2, 2, down(p, "dowsample_1", c1.clone())?)?;
        let c3 = self.layer(p, "encoderlayer_3", 3, 3, down(p, "dowsample_2", c2.clone())?)?;
        let c4 = self.layer(p, "conv", 4, 4, down(p, "dowsample_3", c3.clone())?)?;
        let d0 = self.layer(p, "decoderlayer_0", 5, 3, Tensor::cat(vec![up(p, "upsample_0", c4)?, c3], 2))?;
        let d1 = self.layer(p, "decoderlayer_1", 6, 2, Tensor::cat(vec![up(p, "upsample_1", d0)?, c2], 2))?;
        let d2 = self.layer(p, "decoderlayer_2", 7, 1, Tensor::cat(vec![up(p, "upsample_2", d1)?, c1], 2))?;
        let d3 = self.layer(p, "decoderlayer_3", 8, 0, Tensor::cat(vec![up(p, "upsample_3", d2)?, c0], 2))?;
        let y = nn::conv(p, "output_proj.proj.0", swin::from_tokens(d3, h, w), 1, 1)?;
        Ok(if self.dd_in == 3 { x + y } else { y })
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let dd_in = dim(&sd, "input_proj.proj.0.weight", 1)?;
    let in_chans = dim(&sd, "output_proj.proj.0.weight", 0)?;
    let names = ["encoderlayer_0", "encoderlayer_1", "encoderlayer_2", "encoderlayer_3", "conv", "decoderlayer_0", "decoderlayer_1", "decoderlayer_2", "decoderlayer_3"];
    let depths = names.map(|n| seq_len(&sd, &format!("{n}.blocks")));
    let mut heads = [0; 9];
    for (i, n) in names.iter().enumerate() {
        heads[i] = dim(&sd, &format!("{n}.blocks.0.attn.relative_position_bias_table"), 1)?;
    }
    let conv_proj = sd.contains("encoderlayer_0.blocks.0.attn.qkv.to_q.depthwise.weight");
    let size_temp = dim(&sd, "encoderlayer_0.blocks.0.attn.relative_position_bias_table", 0)?;
    let win = ((size_temp as f64).sqrt() as usize + 1) / 2;
    let mlp = if sd.contains("encoderlayer_0.blocks.0.mlp.fc1.weight") {
        Mlp::Mlp
    } else if dim(&sd, "encoderlayer_0.blocks.0.mlp.dwconv.0.weight", 1)? == 1 {
        Mlp::LeFF
    } else {
        Mlp::FastLeFF
    };
    let mut d = Desc::sr(1, in_chans, in_chans, vec![]);
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 128, true);
    Ok(ModelDescriptor::new("Uformer", "Uformer", d, Box::new(Uformer { depths, heads, win, conv_proj, mlp, dd_in }), sd))
}
