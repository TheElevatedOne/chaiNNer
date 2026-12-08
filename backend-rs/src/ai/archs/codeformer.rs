//! CodeFormer: VQGAN encoder, transformer code prediction, controllable
//! feature fusion (fidelity `weight`) into the fixed generator.

use anyhow::{Result, bail};
use burn::tensor::Tensor;
use burn::tensor::activation::{sigmoid, softmax};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

fn swish(x: Tensor<4>) -> Tensor<4> {
    x.clone() * sigmoid(x)
}

fn gn(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    nn::group_norm(p, name, x, 32, 1e-6)
}

fn res_block(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let h = nn::conv(p, &format!("{pre}.conv1"), swish(gn(p, &format!("{pre}.norm1"), x.clone())?), 1, 1)?;
    let h = nn::conv(p, &format!("{pre}.conv2"), swish(gn(p, &format!("{pre}.norm2"), h)?), 1, 1)?;
    let x = if p.has(&format!("{pre}.conv_out.weight")) { nn::conv(p, &format!("{pre}.conv_out"), x, 1, 0)? } else { x };
    Ok(h + x)
}

fn attn_block(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let h_ = gn(p, &format!("{pre}.norm"), x.clone())?;
    let [b, c, h, w] = x.dims();
    let q = nn::conv(p, &format!("{pre}.q"), h_.clone(), 1, 0)?.reshape([b, c, h * w]).swap_dims(1, 2);
    let k = nn::conv(p, &format!("{pre}.k"), h_.clone(), 1, 0)?.reshape([b, c, h * w]);
    let v = nn::conv(p, &format!("{pre}.v"), h_, 1, 0)?.reshape([b, c, h * w]);
    let a = softmax(q.matmul(k) * (c as f64).powf(-0.5), 2);
    let o = v.matmul(a.swap_dims(1, 2)).reshape([b, c, h, w]);
    Ok(x + nn::conv(p, &format!("{pre}.proj_out"), o, 1, 0)?)
}

/// One block of the flat `encoder.blocks` / `generator.blocks` lists, told apart by its keys.
fn block(p: &Params, pre: &str, x: Tensor<4>, generator: bool) -> Result<Tensor<4>> {
    if p.has(&format!("{pre}.conv1.weight")) {
        res_block(p, pre, x)
    } else if p.has(&format!("{pre}.q.weight")) {
        attn_block(p, pre, x)
    } else if p.has(&format!("{pre}.conv.weight")) {
        if generator {
            nn::conv(p, &format!("{pre}.conv"), nn::upsample_nearest(x, 2), 1, 1)
        } else {
            nn::conv(p, &format!("{pre}.conv"), nn::pad_zero(x, 1, 1), 2, 0)
        }
    } else {
        match p.shape(&format!("{pre}.weight")).map(|s| s.len()) {
            Some(1) => gn(p, pre, x),
            Some(4) => nn::conv(p, pre, x, 1, 1),
            _ => bail!("unknown CodeFormer block {pre}"),
        }
    }
}

/// `calc_mean_std` (unbiased variance + 1e-5).
fn mean_std(x: &Tensor<4>) -> (Tensor<4>, Tensor<4>) {
    let [b, c, h, w] = x.dims();
    let n = (h * w) as f64;
    let f = x.clone().reshape([b, c, h * w]);
    let mean = f.clone().mean_dim(2);
    let var = (f - mean.clone()).powi_scalar(2).sum_dim(2) / (n - 1.0) + 1e-5;
    (mean.reshape([b, c, 1, 1]), var.sqrt().reshape([b, c, 1, 1]))
}

fn mha(p: &Params, pre: &str, qk: Tensor<3>, v: Tensor<3>, heads: usize) -> Result<Tensor<3>> {
    let [b, n, d] = v.dims();
    let w = p.get::<2>(&format!("{pre}.in_proj_weight"))?;
    let bias = p.get::<1>(&format!("{pre}.in_proj_bias"))?;
    let proj = |x: Tensor<3>, i: usize| {
        let wi = w.clone().slice([i * d..(i + 1) * d, 0..d]);
        let bi = bias.clone().slice([i * d..(i + 1) * d]).reshape([1, d]);
        (x.reshape([b * n, d]).matmul(wi.transpose()) + bi).reshape([b, n, heads, d / heads]).swap_dims(1, 2)
    };
    let hd = d / heads;
    let q = proj(qk.clone(), 0) * (hd as f64).powf(-0.5);
    let k = proj(qk, 1);
    let vv = proj(v, 2);
    let o = softmax(q.matmul(k.swap_dims(2, 3)), 3).matmul(vv).swap_dims(1, 2).reshape([b, n, d]);
    nn::linear(p, &format!("{pre}.out_proj"), o)
}

const FUSE_ENC: [(&str, usize); 6] = [("512", 2), ("256", 5), ("128", 8), ("64", 11), ("32", 14), ("16", 18)];
const FUSE_GEN: [(&str, usize); 6] = [("16", 6), ("32", 9), ("64", 12), ("128", 15), ("256", 18), ("512", 21)];

struct CodeFormer {
    connect: Vec<String>,
    enc_blocks: usize,
    gen_blocks: usize,
    layers: usize,
    heads: usize,
}

impl CodeFormer {
    fn run(&self, p: &Params, x: Tensor<4>, weight: f64) -> Result<Tensor<4>> {
        let enc_out: Vec<usize> = FUSE_ENC.iter().filter(|(k, _)| self.connect.iter().any(|c| c == k)).map(|(_, i)| *i).collect();
        let mut feats: Vec<(usize, Tensor<4>)> = vec![];
        let mut x = x;
        for i in 0..self.enc_blocks {
            x = block(p, &format!("encoder.blocks.{i}"), x, false)?;
            if enc_out.contains(&i) {
                feats.push((x.dims()[3], x.clone()));
            }
        }
        let lq = x;
        let [b, c, h, w] = lq.dims();
        let pos = p.get::<2>("position_emb")?;
        let d = pos.dims()[1];
        let pos = pos.reshape([1, h * w, d]);
        let mut q = nn::linear(p, "feat_emb", lq.clone().reshape([b, c, h * w]).swap_dims(1, 2))?;
        for i in 0..self.layers {
            let pre = format!("ft_layers.{i}");
            let t2 = nn::layer_norm(p, &format!("{pre}.norm1"), q.clone(), 1e-5)?;
            q = q + mha(p, &format!("{pre}.self_attn"), t2.clone() + pos.clone(), t2, self.heads)?;
            let t2 = nn::layer_norm(p, &format!("{pre}.norm2"), q.clone(), 1e-5)?;
            q = q + nn::linear(p, &format!("{pre}.linear2"), nn::gelu(nn::linear(p, &format!("{pre}.linear1"), t2)?))?;
        }
        let logits = nn::linear(p, "idx_pred_layer.1", nn::layer_norm(p, "idx_pred_layer.0", q, 1e-5)?)?;
        let n = logits.dims()[2];
        let idx = logits.reshape([b * h * w, n]).argmax(1).reshape([b * h * w]);
        let emb = p.get::<2>("quantize.embedding.weight")?;
        let ed = emb.dims()[1];
        let quant = emb.select(0, idx).reshape([b, h, w, ed]).permute([0, 3, 1, 2]);
        // adaptive instance normalization to the low-quality features
        let (cm, cs) = mean_std(&quant);
        let (sm, ss) = mean_std(&lq);
        let mut x = (quant - cm) / cs * ss + sm;
        let gen_fuse: Vec<usize> = FUSE_GEN.iter().filter(|(k, _)| self.connect.iter().any(|c| c == k)).map(|(_, i)| *i).collect();
        for i in 0..self.gen_blocks {
            x = block(p, &format!("generator.blocks.{i}"), x, true)?;
            if gen_fuse.contains(&i) && weight > 0.0 {
                let size = x.dims()[3];
                let enc = feats.iter().find(|(s, _)| *s == size).map(|(_, f)| f.clone());
                let Some(enc) = enc else { bail!("no encoder feature of size {size}") };
                let pre = format!("fuse_convs_dict.{size}");
                let e = res_block(p, &format!("{pre}.encode_enc"), Tensor::cat(vec![enc, x.clone()], 1))?;
                let sc = nn::conv(p, &format!("{pre}.scale.2"), nn::leaky(nn::conv(p, &format!("{pre}.scale.0"), e.clone(), 1, 1)?, 0.2), 1, 1)?;
                let sh = nn::conv(p, &format!("{pre}.shift.2"), nn::leaky(nn::conv(p, &format!("{pre}.shift.0"), e, 1, 1)?, 0.2), 1, 1)?;
                x = x.clone() + (x * sc + sh) * weight;
            }
        }
        Ok(x)
    }
}

impl Network for CodeFormer {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        self.run(p, x, 0.5)
    }

    fn forward_face(&self, p: &Params, x: Tensor<4>, weight: f64) -> Result<Tensor<4>> {
        self.run(p, x, weight)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_nc = dim(&sd, "encoder.blocks.0.weight", 1)?;
    let connect = ["16", "32", "64", "128", "256", "512"]
        .iter()
        .filter(|k| sd.contains(&format!("fuse_convs_dict.{k}.scale.0.weight")))
        .map(|s| s.to_string())
        .collect();
    let net = CodeFormer {
        connect,
        enc_blocks: seq_len(&sd, "encoder.blocks"),
        gen_blocks: seq_len(&sd, "generator.blocks"),
        layers: seq_len(&sd, "ft_layers"),
        heads: 8,
    };
    let mut d = Desc::sr(1, in_nc, in_nc, vec![]);
    d.purpose = "FaceSR";
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 512, true);
    Ok(ModelDescriptor::new("CodeFormer", "CodeFormer", d, Box::new(net), sd))
}
