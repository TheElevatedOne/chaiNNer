//! DCTLSA (Densely Connected Transformer with Linear Self-Attention).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::softmax;

use super::util::{dim, scale_and_out};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

const WS: usize = 16;
const HEADS: usize = 5;

struct Dctlsa {
    modules: usize,
    scale: usize,
}

/// WindowAttention with the local conv branch and linear (softmax-k) attention; x is b h w c.
fn attention(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let [_, h, w, c] = x.dims();
    let temp = x.permute([0, 3, 1, 2]);
    let mut l = nn::batch_norm(p, &format!("{pre}.local.pointwise_prenorm_0"), temp.clone(), 1e-5)?;
    l = nn::conv(p, &format!("{pre}.local.pointwise_conv_0"), l, 1, 0)?;
    l = nn::conv_auto(p, &format!("{pre}.local.depthwise_conv"), l)?;
    l = nn::batch_norm(p, &format!("{pre}.local.pointwise_prenorm_1"), l, 1e-5)?;
    l = nn::conv(p, &format!("{pre}.local.pointwise_conv_1"), l, 1, 0)?;
    let local = (l + temp).permute([0, 2, 3, 1]);
    let qkv = nn::linear(p, &format!("{pre}.qkv"), local.clone())?;
    let win = swin::window_partition(qkv, WS);
    let [bw, n, _] = win.dims();
    let d = c / HEADS;
    let t = win.reshape([bw, n, 3, HEADS, d]).permute([2, 0, 3, 1, 4]);
    let part = |i: usize| t.clone().slice([i..i + 1, 0..bw, 0..HEADS, 0..n, 0..d]).reshape([bw, HEADS, n, d]);
    let k = softmax(part(1), 2);
    let q = part(0) * (d as f64).powf(-0.5);
    let attn = k.swap_dims(2, 3).matmul(part(2));
    let y = q.matmul(attn).swap_dims(1, 2).reshape([bw, n, c]);
    let y = nn::linear(p, &format!("{pre}.proj"), y)?;
    Ok(swin::window_reverse(y, WS, h, w) + local)
}

fn swin_t(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let [b, c, h0, w0] = x.dims();
    let x = nn::pad_reflect(x, (WS - w0 % WS) % WS, (WS - h0 % WS) % WS);
    let [_, _, h, w] = x.dims();
    let pre = format!("{pre}.transformer_body.0");
    let mut t = nn::layer_norm(p, &format!("{pre}.patch_embed.norm"), swin::to_tokens(x), 1e-5)?;
    for i in 0..2 {
        let bp = format!("{pre}.blocks.{i}");
        let shift = if i % 2 == 0 { 0 } else { WS / 2 };
        let mut s = t.reshape([b, h, w, c]);
        if shift > 0 {
            s = swin::roll_hw(s, -(shift as isize), -(shift as isize));
        }
        let mut s = attention(p, &format!("{bp}.attn"), s)?;
        if shift > 0 {
            s = swin::roll_hw(s, shift as isize, shift as isize);
        }
        let x = s.reshape([b, h * w, c]);
        let m = nn::linear(p, &format!("{bp}.mlp.fc2"), nn::gelu(nn::linear(p, &format!("{bp}.mlp.fc1"), x.clone())?))?;
        t = x + m;
    }
    Ok(swin::from_tokens(t, h, w).slice([0..b, 0..c, 0..h0, 0..w0]))
}

fn lsab(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let x = swin_t(p, &format!("{pre}.body.0"), x)?;
    swin_t(p, &format!("{pre}.body.1"), x)
}

fn cblock(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    Ok(nn::leaky(nn::conv(p, &format!("{name}.0"), x, 1, 0)?, 0.05))
}

impl Network for Dctlsa {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let fea = nn::conv(p, "fea_conv", x, 1, 1)?;
        let mut cat = vec![fea.clone()];
        let mut outs = vec![];
        let mut cur = fea.clone();
        for i in 1..=self.modules {
            let o = lsab(p, &format!("B{i}"), cur.clone())?;
            outs.push(o.clone());
            cat.push(o);
            if i < self.modules {
                cur = cblock(p, &format!("c{i}"), Tensor::cat(cat.clone(), 1))?;
            }
        }
        let b = cblock(p, "c", Tensor::cat(outs, 1))?;
        let lr = nn::conv(p, "LR_conv", b, 1, 1)? + fea;
        Ok(nn::pixel_shuffle(nn::conv(p, "upsampler.0", lr, 1, 1)?, self.scale))
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_nc = dim(&sd, "fea_conv.weight", 1)?;
    let nf = dim(&sd, "fea_conv.weight", 0)?;
    let modules = dim(&sd, "c.0.weight", 1)? / nf;
    let (scale, out_nc) = scale_and_out(dim(&sd, "upsampler.0.weight", 0)?, in_nc)?;
    let tags = vec![format!("{nf}nf"), format!("{modules}nm"), format!("{HEADS}nh")];
    let mut d = Desc::sr(scale, in_nc, out_nc, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(16, 1, false);
    Ok(ModelDescriptor::new("DCTLSA", "DCTLSA", d, Box::new(Dctlsa { modules, scale }), sd))
}
