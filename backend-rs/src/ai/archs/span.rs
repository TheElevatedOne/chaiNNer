//! SPAN (Swift Parameter-free Attention Network).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;

use super::util::{dim, scale_and_out};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

/// Conv3XC in eval mode: 1x1 -> 3x3 -> 1x1 (+ 1x1 skip) fused into one 3x3
/// conv (`update_params`), then applied with padding 1.
pub fn conv3xc(p: &Params, pre: &str, x: Tensor<4>, relu: bool) -> Result<Tensor<4>> {
    let w1 = p.get::<4>(&format!("{pre}.conv.0.weight"))?;
    let b1 = p.get::<1>(&format!("{pre}.conv.0.bias"))?;
    let w2 = p.get::<4>(&format!("{pre}.conv.1.weight"))?;
    let b2 = p.get::<1>(&format!("{pre}.conv.1.bias"))?;
    let w3 = p.get::<4>(&format!("{pre}.conv.2.weight"))?;
    let b3 = p.get::<1>(&format!("{pre}.conv.2.bias"))?;
    let skw = p.get::<4>(&format!("{pre}.sk.weight"))?;
    let skb = p.get::<1>(&format!("{pre}.sk.bias"))?;
    let [g1, cin, _, _] = w1.dims();
    let [g2, _, _, _] = w2.dims();
    let [cout, _, _, _] = w3.dims();
    // W[o, i, ky, kx] = sum_m sum_g w3[o, m] w2[m, g, ky, kx] w1[g, i]
    let w2m = w2.clone().permute([0, 2, 3, 1]).reshape([g2 * 9, g1]);
    let a = w2m.matmul(w1.reshape([g1, cin])).reshape([g2, 9 * cin]);
    let w = w3.clone().reshape([cout, g2]).matmul(a).reshape([cout, 3, 3, cin]).permute([0, 3, 1, 2]);
    // b = sum(w2 * b1) + b2 ; bias = sum(w3 * b) + b3
    let b = (w2.sum_dim(2).sum_dim(3).reshape([g2, g1]).matmul(b1.reshape([g1, 1]))).reshape([g2]) + b2;
    let bias = w3.reshape([cout, g2]).matmul(b.reshape([g2, 1])).reshape([cout]) + b3 + skb;
    let sk = skw.pad((1, 1, 1, 1), burn::tensor::ops::PadMode::Constant(0.0));
    let w = w + sk;
    let out = conv2d(x, w, Some(bias), ConvOptions::new([1, 1], [1, 1], [1, 1], 1));
    Ok(if relu { nn::leaky(out, 0.05) } else { out })
}

struct Span {
    norm: bool,
    scale: usize,
}

fn spab(p: &Params, pre: &str, x: Tensor<4>) -> Result<(Tensor<4>, Tensor<4>)> {
    let out1 = conv3xc(p, &format!("{pre}.c1_r"), x.clone(), false)?;
    let out2 = conv3xc(p, &format!("{pre}.c2_r"), silu(out1.clone()), false)?;
    let out3 = conv3xc(p, &format!("{pre}.c3_r"), silu(out2), false)?;
    let att = sigmoid(out3.clone()) - 0.5;
    Ok(((out3 + x) * att, out1))
}

impl Network for Span {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let x = if self.norm {
            let mean = nn::floats(vec![0.4488, 0.4371, 0.4040], &x.device(), x.dtype()).reshape([1, 3, 1, 1]);
            (x - mean) * 255.0
        } else {
            x
        };
        let feat = conv3xc(p, "conv_1", x, false)?;
        let (b1, _) = spab(p, "block_1", feat.clone())?;
        let (b2, _) = spab(p, "block_2", b1.clone())?;
        let (b3, _) = spab(p, "block_3", b2)?;
        let (b4, _) = spab(p, "block_4", b3)?;
        let (b5, _) = spab(p, "block_5", b4)?;
        let (b6, b5_2) = spab(p, "block_6", b5)?;
        let b6 = conv3xc(p, "conv_2", b6, false)?;
        let out = nn::conv(p, "conv_cat", Tensor::cat(vec![feat, b6, b1, b5_2], 1), 1, 0)?;
        let out = nn::conv(p, "upsampler.0", out, 1, 1)?;
        Ok(nn::pixel_shuffle(out, self.scale))
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_nc = dim(&sd, "conv_1.sk.weight", 1)?;
    let nf = dim(&sd, "conv_1.sk.weight", 0)?;
    let (scale, out_nc) = scale_and_out(dim(&sd, "upsampler.0.weight", 0)?, in_nc)?;
    let norm = !sd.contains("no_norm");
    let d = Desc::sr(scale, in_nc, out_nc, vec![format!("{nf}nf")]);
    Ok(ModelDescriptor::new("SPAN", "SPAN", d, Box::new(Span { norm, scale }), sd))
}
