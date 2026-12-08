//! RestoreFormer: VQ autoencoder whose decoder attends to encoder features.

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::{sigmoid, softmax};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

pub(super) fn swish(x: Tensor<4>) -> Tensor<4> {
    x.clone() * sigmoid(x)
}

fn gn(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    nn::group_norm(p, name, x, 32, 1e-6)
}

/// taming-transformers `ResnetBlock` without time embedding.
pub(super) fn resnet_block(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let h = nn::conv(p, &format!("{pre}.conv1"), swish(gn(p, &format!("{pre}.norm1"), x.clone())?), 1, 1)?;
    let h = nn::conv(p, &format!("{pre}.conv2"), swish(gn(p, &format!("{pre}.norm2"), h)?), 1, 1)?;
    let x = if p.has(&format!("{pre}.nin_shortcut.weight")) {
        nn::conv(p, &format!("{pre}.nin_shortcut"), x, 1, 0)?
    } else if p.has(&format!("{pre}.conv_shortcut.weight")) {
        nn::conv(p, &format!("{pre}.conv_shortcut"), x, 1, 1)?
    } else {
        x
    };
    Ok(x + h)
}

/// `MultiHeadAttnBlock`; `y` (normed with norm2) gives the queries.
fn mh_attn(p: &Params, pre: &str, x: Tensor<4>, y: Option<Tensor<4>>, heads: usize) -> Result<Tensor<4>> {
    let h_ = gn(p, &format!("{pre}.norm1"), x.clone())?;
    let y = match y {
        Some(y) => gn(p, &format!("{pre}.norm2"), y)?,
        None => h_.clone(),
    };
    let [b, c, h, w] = x.dims();
    let att = c / heads;
    let q = nn::conv(p, &format!("{pre}.q"), y, 1, 0)?.reshape([b, heads, att, h * w]).swap_dims(2, 3);
    let k = nn::conv(p, &format!("{pre}.k"), h_.clone(), 1, 0)?.reshape([b, heads, att, h * w]);
    let v = nn::conv(p, &format!("{pre}.v"), h_, 1, 0)?.reshape([b, heads, att, h * w]).swap_dims(2, 3);
    let q = q * (att as f64).powf(-0.5);
    let o = softmax(q.matmul(k), 3).matmul(v); // b, heads, hw, att
    let o = o.swap_dims(2, 3).reshape([b, c, h, w]);
    Ok(x + nn::conv(p, &format!("{pre}.proj_out"), o, 1, 0)?)
}

struct RestoreFormer {
    levels: usize,
    blocks: usize,
    heads: usize,
}

impl RestoreFormer {
    fn core(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let e = "encoder";
        let mut h = nn::conv(p, &format!("{e}.conv_in"), x, 1, 1)?;
        let mut mid_in = None;
        let mut mid_att = None;
        for l in 0..self.levels {
            for i in 0..self.blocks {
                h = resnet_block(p, &format!("{e}.down.{l}.block.{i}"), h)?;
                if p.has(&format!("{e}.down.{l}.attn.{i}.q.weight")) {
                    h = mh_attn(p, &format!("{e}.down.{l}.attn.{i}"), h, None, self.heads)?;
                }
            }
            if l != self.levels - 1 {
                h = nn::conv(p, &format!("{e}.down.{l}.downsample.conv"), nn::pad_zero(h, 1, 1), 2, 0)?;
            }
        }
        let has_mid = p.has(&format!("{e}.mid.block_1.norm1.weight"));
        if has_mid {
            h = resnet_block(p, &format!("{e}.mid.block_1"), h)?;
            mid_in = Some(h.clone());
            h = mh_attn(p, &format!("{e}.mid.attn_1"), h, None, self.heads)?;
            h = resnet_block(p, &format!("{e}.mid.block_2"), h)?;
            mid_att = Some(h.clone());
        }
        let h = nn::conv(p, &format!("{e}.conv_out"), swish(gn(p, &format!("{e}.norm_out"), h)?), 1, 1)?;
        // vector quantization
        let z = nn::conv(p, "quant_conv", h, 1, 0)?;
        let [b, c, zh, zw] = z.dims();
        let emb = p.get::<2>("quantize.embedding.weight")?;
        let zf = z.clone().permute([0, 2, 3, 1]).reshape([b * zh * zw, c]);
        let d = zf.clone().powi_scalar(2).sum_dim(1) + emb.clone().powi_scalar(2).sum_dim(1).reshape([1, emb.dims()[0]])
            - zf.matmul(emb.clone().transpose()) * 2.0;
        let idx = d.argmin(1).reshape([b * zh * zw]);
        let zq = emb.select(0, idx).reshape([b, zh, zw, c]).permute([0, 3, 1, 2]);
        let zq = z.clone() + (zq - z);
        // decoder
        let dd = "decoder";
        let mut h = nn::conv(p, &format!("{dd}.conv_in"), nn::conv(p, "post_quant_conv", zq, 1, 0)?, 1, 1)?;
        if has_mid {
            h = resnet_block(p, &format!("{dd}.mid.block_1"), h)?;
            h = mh_attn(p, &format!("{dd}.mid.attn_1"), h, mid_att, self.heads)?;
            h = resnet_block(p, &format!("{dd}.mid.block_2"), h)?;
        }
        for l in (0..self.levels).rev() {
            for i in 0..=self.blocks {
                h = resnet_block(p, &format!("{dd}.up.{l}.block.{i}"), h)?;
                if p.has(&format!("{dd}.up.{l}.attn.{i}.q.weight")) {
                    // hs["block_{l}_atten"] only exists for the last level (set in the encoder's mid)
                    h = mh_attn(p, &format!("{dd}.up.{l}.attn.{i}"), h, mid_in.clone(), self.heads)?;
                }
            }
            if l != 0 {
                h = nn::conv(p, &format!("{dd}.up.{l}.upsample.conv"), nn::upsample_nearest(h, 2), 1, 1)?;
            }
        }
        nn::conv(p, &format!("{dd}.conv_out"), swish(gn(p, &format!("{dd}.norm_out"), h)?), 1, 1)
    }
}

impl Network for RestoreFormer {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let y = self.core(p, (x - 0.5) / 0.5)?;
        Ok((y + 1.0) / 2.0)
    }

    fn forward_face(&self, p: &Params, x: Tensor<4>, _weight: f64) -> Result<Tensor<4>> {
        self.core(p, x)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let levels = seq_len(&sd, "encoder.down");
    let blocks = seq_len(&sd, "encoder.down.0.block");
    let in_nc = dim(&sd, "encoder.conv_in.weight", 1)?;
    let out_nc = dim(&sd, "decoder.conv_out.weight", 0)?;
    let mut d = Desc::sr(1, in_nc, out_nc, vec![]);
    d.purpose = "FaceSR";
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 32, false);
    Ok(ModelDescriptor::new("RestoreFormer", "RestoreFormer", d, Box::new(RestoreFormer { levels, blocks, heads: 8 }), sd))
}
