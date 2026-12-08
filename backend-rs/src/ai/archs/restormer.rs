//! Restormer (multi-Dconv head transposed attention U-Net).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::softmax;

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

struct Restormer {
    blocks: [usize; 4],
    refine: usize,
    heads: [usize; 4],
    dual_pixel: bool,
}

/// Restormer's channel LayerNorm: WithBias (`.body.bias` present) or BiasFree.
pub fn restormer_norm(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    if p.has(&format!("{pre}.body.bias")) {
        return nn::layer_norm_c(p, &format!("{pre}.body"), x, 1e-5);
    }
    let c = x.dims()[1];
    let var = (x.clone() - x.clone().mean_dim(1)).powi_scalar(2).mean_dim(1);
    Ok(x / (var + 1e-5).sqrt() * p.get::<1>(&format!("{pre}.body.weight"))?.reshape([1, c, 1, 1]))
}

/// MDTA: transposed (channel) attention with a depthwise-conv qkv.
pub fn mdta(p: &Params, pre: &str, x: Tensor<4>, heads: usize) -> Result<Tensor<4>> {
    let [b, c, h, w] = x.dims();
    let qkv = nn::conv_auto(p, &format!("{pre}.qkv_dwconv"), nn::conv(p, &format!("{pre}.qkv"), x, 1, 0)?)?;
    let r = |t: Tensor<4>| t.reshape([b, heads, c / heads, h * w]);
    let q = nn::l2_normalize(r(nn::chans(qkv.clone(), 0, c)));
    let k = nn::l2_normalize(r(nn::chans(qkv.clone(), c, 2 * c)));
    let v = r(nn::chans(qkv, 2 * c, 3 * c));
    let t = p.get::<3>(&format!("{pre}.temperature"))?.reshape([1, heads, 1, 1]);
    let a = softmax(q.matmul(k.swap_dims(2, 3)) * t, 3).matmul(v).reshape([b, c, h, w]);
    nn::conv(p, &format!("{pre}.project_out"), a, 1, 0)
}

/// GDFN: gated depthwise-conv feed-forward.
pub fn gdfn(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let x = nn::conv_auto(p, &format!("{pre}.dwconv"), nn::conv(p, &format!("{pre}.project_in"), x, 1, 0)?)?;
    let c = x.dims()[1] / 2;
    nn::conv(p, &format!("{pre}.project_out"), nn::gelu(nn::chans(x.clone(), 0, c)) * nn::chans(x, c, 2 * c), 1, 0)
}

pub fn transformer_block(p: &Params, pre: &str, x: Tensor<4>, heads: usize) -> Result<Tensor<4>> {
    let x = x.clone() + mdta(p, &format!("{pre}.attn"), restormer_norm(p, &format!("{pre}.norm1"), x)?, heads)?;
    Ok(x.clone() + gdfn(p, &format!("{pre}.ffn"), restormer_norm(p, &format!("{pre}.norm2"), x)?)?)
}

fn seq(p: &Params, pre: &str, x: Tensor<4>, n: usize, heads: usize) -> Result<Tensor<4>> {
    let mut x = x;
    for i in 0..n {
        x = transformer_block(p, &format!("{pre}.{i}"), x, heads)?;
    }
    Ok(x)
}

impl Network for Restormer {
    fn forward(&self, p: &Params, inp: Tensor<4>) -> Result<Tensor<4>> {
        let [n1, n2, n3, n4] = self.blocks;
        let [h1, h2, h3, h4] = self.heads;
        let down = |n: &str, x: Tensor<4>| -> Result<Tensor<4>> { Ok(nn::pixel_unshuffle(nn::conv(p, &format!("{n}.body.0"), x, 1, 1)?, 2)) };
        let up = |n: &str, x: Tensor<4>| -> Result<Tensor<4>> { Ok(nn::pixel_shuffle(nn::conv(p, &format!("{n}.body.0"), x, 1, 1)?, 2)) };
        let emb = nn::conv(p, "patch_embed.proj", inp.clone(), 1, 1)?;
        let e1 = seq(p, "encoder_level1", emb.clone(), n1, h1)?;
        let e2 = seq(p, "encoder_level2", down("down1_2", e1.clone())?, n2, h2)?;
        let e3 = seq(p, "encoder_level3", down("down2_3", e2.clone())?, n3, h3)?;
        let lat = seq(p, "latent", down("down3_4", e3.clone())?, n4, h4)?;
        let d3 = nn::conv(p, "reduce_chan_level3", Tensor::cat(vec![up("up4_3", lat)?, e3], 1), 1, 0)?;
        let d3 = seq(p, "decoder_level3", d3, n3, h3)?;
        let d2 = nn::conv(p, "reduce_chan_level2", Tensor::cat(vec![up("up3_2", d3)?, e2], 1), 1, 0)?;
        let d2 = seq(p, "decoder_level2", d2, n2, h2)?;
        let d1 = seq(p, "decoder_level1", Tensor::cat(vec![up("up2_1", d2)?, e1], 1), n1, h1)?;
        let d1 = seq(p, "refinement", d1, self.refine, h1)?;
        if self.dual_pixel {
            let d1 = d1 + nn::conv(p, "skip_conv", emb, 1, 0)?;
            return nn::conv(p, "output", d1, 1, 1);
        }
        Ok(nn::conv(p, "output", d1, 1, 1)? + inp)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "patch_embed.proj.weight", 1)?;
    let out_ch = dim(&sd, "output.weight", 0)?;
    let d0 = dim(&sd, "patch_embed.proj.weight", 0)?;
    let blocks = ["encoder_level1", "encoder_level2", "encoder_level3", "latent"].map(|k| seq_len(&sd, k));
    let refine = seq_len(&sd, "refinement");
    let heads = [
        dim(&sd, "encoder_level1.0.attn.temperature", 0)?,
        dim(&sd, "encoder_level2.0.attn.temperature", 0)?,
        dim(&sd, "encoder_level3.0.attn.temperature", 0)?,
        dim(&sd, "latent.0.attn.temperature", 0)?,
    ];
    let dual_pixel = sd.contains("skip_conv.weight");
    let mut d = Desc::sr(1, in_ch, out_ch, vec![format!("{d0}dim")]);
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 8, false);
    Ok(ModelDescriptor::new("Restormer", "Restormer", d, Box::new(Restormer { blocks, refine, heads, dual_pixel }), sd))
}
