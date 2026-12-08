//! SPAN (Swift Parameter-free Attention Network).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::{sigmoid, silu};

use super::util::{dim, scale_and_out};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params};
use crate::ai::nn;
use crate::ai::statedict::{RawTensor, StateDict};

/// Conv3XC's `update_params`: 1x1 -> 3x3 -> 1x1 (+ 1x1 skip) fused into one
/// 3x3 conv, stored as `{pre}.fused.weight` / `.bias` in `extra`.
pub fn fuse_conv3xc(sd: &StateDict, pre: &str, extra: &mut StateDict) -> Result<()> {
    let g = |k: &str| sd.map.get(&format!("{pre}.{k}")).ok_or_else(|| anyhow::anyhow!("missing weight {pre}.{k}"));
    let (w1, b1, w2, b2, w3, b3, skw, skb) =
        (g("conv.0.weight")?, g("conv.0.bias")?, g("conv.1.weight")?, g("conv.1.bias")?, g("conv.2.weight")?, g("conv.2.bias")?, g("sk.weight")?, g("sk.bias")?);
    let (g1, cin, g2, cout) = (w1.shape[0], w1.shape[1], w2.shape[0], w3.shape[0]);
    // a[m][c][k] = sum_g w2[m][g][k] * w1[g][c]
    let mut a = vec![0f64; g2 * cin * 9];
    for m in 0..g2 {
        for gg in 0..g1 {
            for k in 0..9 {
                let v2 = w2.data[(m * g1 + gg) * 9 + k] as f64;
                for c in 0..cin {
                    a[(m * cin + c) * 9 + k] += v2 * w1.data[gg * cin + c] as f64;
                }
            }
        }
    }
    let mut w = vec![0f32; cout * cin * 9];
    for o in 0..cout {
        for c in 0..cin {
            for k in 0..9 {
                let mut s = 0f64;
                for m in 0..g2 {
                    s += w3.data[o * g2 + m] as f64 * a[(m * cin + c) * 9 + k];
                }
                if k == 4 {
                    s += skw.data[o * cin + c] as f64;
                }
                w[(o * cin + c) * 9 + k] = s as f32;
            }
        }
    }
    let b: Vec<f64> = (0..g2)
        .map(|m| (0..g1).map(|gg| (0..9).map(|k| w2.data[(m * g1 + gg) * 9 + k] as f64).sum::<f64>() * b1.data[gg] as f64).sum::<f64>() + b2.data[m] as f64)
        .collect();
    let bias: Vec<f32> = (0..cout).map(|o| ((0..g2).map(|m| w3.data[o * g2 + m] as f64 * b[m]).sum::<f64>() + b3.data[o] as f64 + skb.data[o] as f64) as f32).collect();
    extra.insert(format!("{pre}.fused.weight"), RawTensor { shape: vec![cout, cin, 3, 3], data: w });
    extra.insert(format!("{pre}.fused.bias"), RawTensor { shape: vec![cout], data: bias });
    Ok(())
}

pub fn conv3xc(p: &Params, pre: &str, x: Tensor<4>, relu: bool) -> Result<Tensor<4>> {
    let out = nn::conv(p, &format!("{pre}.fused"), x, 1, 1)?;
    Ok(if relu { nn::leaky(out, 0.05) } else { out })
}

struct Span {
    norm: bool,
    scale: usize,
}

fn spab(p: &Params, pre: &str, x: Tensor<4>) -> Result<(Tensor<4>, Tensor<4>)> {
    // SiLU(inplace=True): the returned out1 is the activated one
    let out1 = silu(conv3xc(p, &format!("{pre}.c1_r"), x.clone(), false)?);
    let out2 = conv3xc(p, &format!("{pre}.c2_r"), out1.clone(), false)?;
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
    let mut extra = StateDict::default();
    let mut convs = vec!["conv_1".to_string(), "conv_2".to_string()];
    for b in 1..=6 {
        for c in 1..=3 {
            convs.push(format!("block_{b}.c{c}_r"));
        }
    }
    for c in &convs {
        fuse_conv3xc(&sd, c, &mut extra)?;
    }
    let mut m = ModelDescriptor::new("SPAN", "SPAN", d, Box::new(Span { norm, scale }), sd);
    m.extra = extra;
    Ok(m)
}
