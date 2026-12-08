//! SeemoRe (mixture of low-rank experts).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::softmax;
use burn::tensor::module::{conv2d, interpolate};
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

struct SeemoRe {
    layers: usize,
    experts: usize,
    scale: usize,
    shuffle: bool,
    recursive: usize,
}

fn striped(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let x = nn::conv_auto(p, &format!("{pre}.conv.0"), x)?;
    nn::conv_auto(p, &format!("{pre}.conv.1"), x)
}

fn gated_ffn(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let x = nn::gelu(nn::conv(p, &format!("{pre}.fn_1.0"), x, 1, 0)?);
    let c = x.dims()[1] / 2;
    let g = nn::conv_auto(p, &format!("{pre}.gate"), nn::chans(x.clone(), c, 2 * c))?;
    Ok(nn::gelu(nn::conv(p, &format!("{pre}.fn_2.0"), nn::chans(x, 0, c) * g, 1, 0)?))
}

impl SeemoRe {
    fn moe_block(&self, p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
        let x = nn::conv(p, &format!("{pre}.conv_1.0"), x, 1, 1)?;
        let mut x = nn::conv(p, &format!("{pre}.conv_1.2"), nn::gelu(x), 1, 0)?;
        let [b, c2, h, w] = x.dims();
        let c = c2 / 2;
        if self.shuffle {
            x = x.reshape([b, 2, c, h * w]).swap_dims(1, 2).reshape([b, c2, h, w]);
        }
        let k = nn::chans(x.clone(), c, c2);
        let x = nn::gelu(striped(p, &format!("{pre}.conv_2.0"), nn::chans(x, 0, c))?);
        // calibrate
        let mut a = k.clone();
        let aw = p.get::<4>(&format!("{pre}.agg_conv.0.weight"))?;
        let ab = p.opt::<1>(&format!("{pre}.agg_conv.0.bias"))?;
        for _ in 0..self.recursive {
            a = nn::gelu(conv2d(a, aw.clone(), ab.clone(), ConvOptions::new([4, 4], [0, 0], [1, 1], c)));
        }
        let a = nn::conv(p, &format!("{pre}.conv.1"), nn::conv_auto(p, &format!("{pre}.conv.0"), a)?, 1, 0)?;
        let a = interpolate(a, InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false).with_output_size([h, w]));
        let k = k + a;
        // MoE layer: router picks the top expert per image
        let logits = nn::linear(p, &format!("{pre}.moe_layer.gate.body.2"), x.clone().mean_dim(2).mean_dim(3).reshape([b, c]))?;
        let wts = softmax(logits, 1);
        let wv: Vec<f32> = wts.clone().into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let mut outs = vec![];
        for bi in 0..b {
            let row = &wv[bi * self.experts..(bi + 1) * self.experts];
            let (e, _) = row.iter().enumerate().fold((0, f32::MIN), |m, (i, &v)| if v > m.1 { (i, v) } else { m });
            let xi = x.clone().slice([bi..bi + 1, 0..c, 0..h, 0..w]);
            let ki = k.clone().slice([bi..bi + 1, 0..c, 0..h, 0..w]);
            let ep = format!("{pre}.moe_layer.experts.{e}");
            let y = nn::conv(p, &format!("{ep}.conv_1"), xi.clone(), 1, 0)?;
            let y = nn::conv(p, &format!("{ep}.conv_2"), ki, 1, 0)? * y;
            let y = nn::conv(p, &format!("{ep}.conv_3"), y, 1, 0)?;
            outs.push(xi + y * wts.clone().slice([bi..bi + 1, e..e + 1]).reshape([1, 1, 1, 1]));
        }
        nn::conv(p, &format!("{pre}.proj"), Tensor::cat(outs, 0), 1, 0)
    }
}

impl Network for SeemoRe {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let mean = nn::floats(vec![0.4488, 0.4371, 0.4040], &x.device(), x.dtype()).reshape([1, 3, 1, 1]);
        let x = nn::conv(p, "conv_1", x - mean.clone(), 1, 1)?;
        let res = x.clone();
        let mut x = x;
        for l in 0..self.layers {
            let pre = format!("body.{l}.local_block");
            x = self.moe_block(p, &format!("{pre}.block"), nn::layer_norm_c(p, &format!("{pre}.norm_1"), x.clone(), 1e-6)?)? + x;
            x = gated_ffn(p, &format!("{pre}.ffn"), nn::layer_norm_c(p, &format!("{pre}.norm_2"), x.clone(), 1e-6)?)? + x;
            let pre = format!("body.{l}.global_block");
            let n = nn::layer_norm_c(p, &format!("{pre}.norm_1"), x.clone(), 1e-6)?;
            let qv = nn::gelu(nn::conv(p, &format!("{pre}.block.to_qv.0"), n, 1, 0)?);
            let c = qv.dims()[1] / 2;
            let q = striped(p, &format!("{pre}.block.attn"), nn::chans(qv.clone(), 0, c))?;
            x = nn::conv(p, &format!("{pre}.block.proj"), q * nn::chans(qv, c, 2 * c), 1, 0)? + x;
            x = gated_ffn(p, &format!("{pre}.ffn"), nn::layer_norm_c(p, &format!("{pre}.norm_2"), x.clone(), 1e-6)?)? + x;
        }
        let x = nn::conv(p, "conv_2", nn::layer_norm_c(p, "norm", x, 1e-6)?, 1, 1)? + res;
        let x = nn::pixel_shuffle(nn::conv_same(p, "upsampler.0", x)?, self.scale);
        Ok(x + mean)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "conv_1.weight", 1)?;
    let emb = dim(&sd, "conv_1.weight", 0)?;
    let layers = seq_len(&sd, "body");
    let experts = seq_len(&sd, "body.0.local_block.block.moe_layer.experts");
    if let Ok(d2) = dim(&sd, "body.0.local_block.block.moe_layer.experts.2.conv_1.weight", 0)
        && ![4, 6, 8].contains(&d2)
    {
        anyhow::bail!("Unknown low_dim_2: {d2}");
    }
    let scale = ((dim(&sd, "upsampler.0.weight", 0)? / in_ch) as f64).sqrt() as usize;
    let (mut shuffle, mut recursive) = (true, 2);
    let mut tags = vec![];
    match (layers, emb) {
        (6, 36) => tags.push("Tiny".to_string()),
        (8, 48) => tags.push("Big".to_string()),
        (16, 48) => {
            tags.push("Large".to_string());
            shuffle = false;
            recursive = 1;
        }
        _ => {}
    }
    tags.extend([format!("{emb}dim"), format!("{experts}ne"), format!("{layers}nl")]);
    let mut d = Desc::sr(scale, in_ch, in_ch, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(16, 1, false);
    Ok(ModelDescriptor::new("SeemoRe", "SeemoRe", d, Box::new(SeemoRe { layers, experts, scale, shuffle, recursive }), sd))
}
