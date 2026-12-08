//! KBNet (kernel basis attention), S and L variants.

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::softmax;
use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

/// KBA: per pixel, a kernel mixed from `nset` bases by `att`, applied as a grouped kxk conv.
/// Rewritten as sum_n att_n * conv_g(x, W_n) + att @ b (one grouped conv over all bases).
fn kba(p: &Params, pre: &str, x: Tensor<4>, att: Tensor<4>, k: usize, gc: usize) -> Result<Tensor<4>> {
    let [b, c, h, w] = x.dims();
    let nset = att.dims()[1];
    let g = c / gc;
    let wt = p.get::<3>(&format!("{pre}.w"))?.reshape([nset, g, gc, gc, k, k]).swap_dims(0, 1).reshape([g * nset * gc, gc, k, k]);
    let y = conv2d(x, wt, None, ConvOptions::new([1, 1], [k / 2, k / 2], [1, 1], g)).reshape([b, g, nset, gc, h, w]);
    let a = att.clone().reshape([b, 1, nset, 1, h, w]);
    let y = (y * a).sum_dim(2).reshape([b, c, h, w]);
    let bias = att.reshape([b, nset, h * w]).swap_dims(1, 2).matmul(p.get::<3>(&format!("{pre}.b"))?.reshape([1, nset, c]));
    Ok(y + bias.swap_dims(1, 2).reshape([b, c, h, w]))
}

fn gap(x: Tensor<4>) -> Tensor<4> {
    x.mean_dim(2).mean_dim(3)
}

fn simple_gate(x: Tensor<4>) -> Tensor<4> {
    let c = x.dims()[1] / 2;
    nn::chans(x.clone(), 0, c) * nn::chans(x, c, 2 * c)
}

fn param4(p: &Params, n: &str, c: usize) -> Result<Tensor<4>> {
    Ok(p.get::<4>(n)?.reshape([1, c, 1, 1]))
}

/// Attention weights over the kernel bases (`conv2`/`conv211`/`attgamma`).
fn bases_att(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let a = nn::conv_auto(p, &format!("{pre}.conv2.0"), x.clone())?;
    let a = nn::conv(p, &format!("{pre}.conv2.2"), simple_gate(a), 1, 0)?;
    let nset = a.dims()[1];
    Ok(a * param4(p, &format!("{pre}.attgamma"), nset)? + nn::conv(p, &format!("{pre}.conv211"), x, 1, 0)?)
}

// ------------------------------------------------------------------ KBNet_s

struct KbS {
    enc: Vec<usize>,
    middle: usize,
    dec: Vec<usize>,
}

fn block_s(p: &Params, pre: &str, inp: Tensor<4>) -> Result<Tensor<4>> {
    let c = inp.dims()[1];
    let f = |n: &str| format!("{pre}.{n}");
    let x = nn::layer_norm_c(p, &f("norm1"), inp.clone(), 1e-6)?;
    let sca = nn::conv(p, &f("sca.1"), gap(x.clone()), 1, 0)?;
    let x1 = nn::conv_auto(p, &f("conv11.1"), nn::conv(p, &f("conv11.0"), x.clone(), 1, 0)?)?;
    let att = bases_att(p, pre, x.clone())?;
    let uf = nn::conv_auto(p, &f("conv21"), nn::conv(p, &f("conv1"), x, 1, 0)?)?;
    let x = kba(p, pre, uf.clone(), att, 3, 4)? * param4(p, &f("ga1"), c)? + uf;
    let x = nn::conv(p, &f("conv3"), x * x1 * sca, 1, 0)?;
    let y = inp + x * param4(p, &f("beta"), c)?;
    let x = nn::conv(p, &f("conv4"), nn::layer_norm_c(p, &f("norm2"), y.clone(), 1e-6)?, 1, 0)?;
    let x = nn::conv(p, &f("conv5"), simple_gate(x), 1, 0)?;
    Ok(y + x * param4(p, &f("gamma"), c)?)
}

fn blocks_s(p: &Params, pre: &str, x: Tensor<4>, n: usize) -> Result<Tensor<4>> {
    let mut x = x;
    for i in 0..n {
        x = block_s(p, &format!("{pre}.{i}"), x)?;
    }
    Ok(x)
}

impl Network for KbS {
    fn forward(&self, p: &Params, inp: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = inp.dims();
        let m = 1 << self.enc.len();
        let inp = nn::pad_zero(inp, (m - w % m) % m, (m - h % m) % m);
        let mut x = nn::conv(p, "intro", inp.clone(), 1, 1)?;
        let mut encs = vec![];
        for (i, &n) in self.enc.iter().enumerate() {
            x = blocks_s(p, &format!("encoders.{i}"), x, n)?;
            encs.push(x.clone());
            x = nn::conv(p, &format!("downs.{i}"), x, 2, 0)?;
        }
        x = blocks_s(p, "middle_blks", x, self.middle)?;
        for (i, &n) in self.dec.iter().enumerate() {
            x = nn::pixel_shuffle(nn::conv(p, &format!("ups.{i}.0"), x, 1, 0)?, 2) + encs[encs.len() - 1 - i].clone();
            x = blocks_s(p, &format!("decoders.{i}"), x, n)?;
        }
        let x = nn::conv(p, "ending", x, 1, 1)? + inp;
        let [b, c, _, _] = x.dims();
        Ok(x.slice([0..b, 0..c, 0..h, 0..w]))
    }
}

// ------------------------------------------------------------------ KBNet_l

struct KbL {
    blocks: [usize; 4],
    refine: usize,
    heads: [usize; 4],
}

fn block_l(p: &Params, pre: &str, x: Tensor<4>, heads: usize) -> Result<Tensor<4>> {
    let f = |n: &str| format!("{pre}.{n}");
    // MFF
    let n1 = nn::layer_norm_c(p, &f("norm1"), x.clone(), 1e-6)?;
    let sca = nn::conv(p, &f("attn.sca.1"), gap(n1.clone()), 1, 0)?;
    let x1 = nn::conv_auto(p, &f("attn.dwconv.1"), nn::conv(p, &f("attn.dwconv.0"), n1.clone(), 1, 0)?)?;
    let att = bases_att(p, &f("attn"), n1.clone())?;
    let uf = nn::conv_auto(p, &f("attn.conv1.1"), nn::conv(p, &f("attn.conv1.0"), n1, 1, 0)?)?;
    let hc = uf.dims()[1];
    let x2 = kba(p, &f("attn"), uf.clone(), att, 3, 2)? * param4(p, &f("attn.ga1"), hc)? + uf;
    let m = nn::conv(p, &f("attn.project_out"), nn::gelu(x1) * x2 * sca, 1, 0)?;
    let x = x + m;
    // TransAttention
    let [b, c, h, w] = x.dims();
    let qkv = nn::conv_auto(p, &f("ffn.qkv_dwconv"), nn::conv(p, &f("ffn.qkv"), nn::layer_norm_c(p, &f("norm2"), x.clone(), 1e-6)?, 1, 0)?)?;
    let r = |t: Tensor<4>| t.reshape([b, heads, c / heads, h * w]);
    let q = nn::l2_normalize(r(nn::chans(qkv.clone(), 0, c)));
    let k = nn::l2_normalize(r(nn::chans(qkv.clone(), c, 2 * c)));
    let v = r(nn::chans(qkv, 2 * c, 3 * c));
    let temp = p.get::<3>(&f("ffn.temperature"))?.reshape([1, heads, 1, 1]);
    let a = softmax(q.matmul(k.swap_dims(2, 3)) * temp, 3).matmul(v).reshape([b, c, h, w]);
    Ok(x + nn::conv(p, &f("ffn.project_out"), a, 1, 0)?)
}

fn blocks_l(p: &Params, pre: &str, x: Tensor<4>, n: usize, heads: usize) -> Result<Tensor<4>> {
    let mut x = x;
    for i in 0..n {
        x = block_l(p, &format!("{pre}.{i}"), x, heads)?;
    }
    Ok(x)
}

impl Network for KbL {
    fn forward(&self, p: &Params, inp: Tensor<4>) -> Result<Tensor<4>> {
        let [n1, n2, n3, n4] = self.blocks;
        let [h1, h2, h3, h4] = self.heads;
        let down = |n: &str, x: Tensor<4>| -> Result<Tensor<4>> { Ok(nn::pixel_unshuffle(nn::conv(p, &format!("{n}.body.0"), x, 1, 1)?, 2)) };
        let up = |n: &str, x: Tensor<4>| -> Result<Tensor<4>> { Ok(nn::pixel_shuffle(nn::conv(p, &format!("{n}.body.0"), x, 1, 1)?, 2)) };
        let e1 = blocks_l(p, "encoder_level1", nn::conv(p, "patch_embed.proj", inp.clone(), 1, 1)?, n1, h1)?;
        let e2 = blocks_l(p, "encoder_level2", down("down1_2", e1.clone())?, n2, h2)?;
        let e3 = blocks_l(p, "encoder_level3", down("down2_3", e2.clone())?, n3, h3)?;
        let lat = blocks_l(p, "latent", down("down3_4", e3.clone())?, n4, h4)?;
        let d3 = nn::conv(p, "reduce_chan_level3", Tensor::cat(vec![up("up4_3", lat)?, e3], 1), 1, 0)?;
        let d3 = blocks_l(p, "decoder_level3", d3, n3, h3)?;
        let d2 = nn::conv(p, "reduce_chan_level2", Tensor::cat(vec![up("up3_2", d3)?, e2], 1), 1, 0)?;
        let d2 = blocks_l(p, "decoder_level2", d2, n2, h2)?;
        let d1 = Tensor::cat(vec![up("up2_1", d2)?, e1], 1);
        let d1 = blocks_l(p, "decoder_level1", d1, n1, h1)?;
        let d1 = blocks_l(p, "refinement", d1, self.refine, h1)?;
        Ok(nn::conv(p, "output", d1, 1, 1)? + inp)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    if sd.contains("patch_embed.proj.weight") {
        let in_nc = dim(&sd, "patch_embed.proj.weight", 1)?;
        let out_nc = dim(&sd, "output.weight", 0)?;
        let d0 = dim(&sd, "patch_embed.proj.weight", 0)?;
        let blocks = ["encoder_level1", "encoder_level2", "encoder_level3", "latent"].map(|k| seq_len(&sd, k));
        let refine = seq_len(&sd, "refinement");
        let heads = [
            dim(&sd, "encoder_level1.0.ffn.temperature", 0)?,
            dim(&sd, "encoder_level2.0.ffn.temperature", 0)?,
            dim(&sd, "encoder_level3.0.ffn.temperature", 0)?,
            dim(&sd, "latent.0.ffn.temperature", 0)?,
        ];
        let mut d = Desc::sr(1, in_nc, out_nc, vec!["L".into(), format!("{d0}dim")]);
        d.supports_half = false;
        d.size_req = SizeReq::new(0, 16, false);
        return Ok(ModelDescriptor::new("KBNet", "KBNet", d, Box::new(KbL { blocks, refine, heads }), sd));
    }
    let img_ch = dim(&sd, "intro.weight", 1)?;
    let width = dim(&sd, "intro.weight", 0)?;
    let middle = seq_len(&sd, "middle_blks");
    let enc = (0..seq_len(&sd, "encoders")).map(|i| seq_len(&sd, &format!("encoders.{i}"))).collect();
    let dec = (0..seq_len(&sd, "decoders")).map(|i| seq_len(&sd, &format!("decoders.{i}"))).collect();
    let light = dim(&sd, "encoders.0.0.conv11.1.weight", 2)? == 3;
    let mut tags = vec!["S".to_string(), format!("{width}w")];
    if light {
        tags.push("lightweight".into());
    }
    let mut d = Desc::sr(1, img_ch, img_ch, tags);
    d.supports_half = false;
    Ok(ModelDescriptor::new("KBNet", "KBNet", d, Box::new(KbS { enc, middle, dec }), sd))
}
