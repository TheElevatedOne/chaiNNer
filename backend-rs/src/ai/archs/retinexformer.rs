//! RetinexFormer (illumination-guided transformer for low-light enhancement).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::softmax;

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq, Tiling};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

struct Retinex {
    stages: usize,
    blocks: [usize; 3],
    n_feat: usize,
}

/// IG_MSA on x (b h w c) guided by illumination features (b h w c).
fn ig_msa(p: &Params, pre: &str, x: Tensor<4>, illu: Tensor<4>, heads: usize) -> Result<Tensor<4>> {
    let [b, h, w, c] = x.dims();
    let n = h * w;
    let d = c / heads;
    let t = x.reshape([b, n, c]);
    let split = |t: Tensor<3>| t.reshape([b, n, heads, d]).swap_dims(1, 2); // b h n d
    let q = split(nn::linear(p, &format!("{pre}.to_q"), t.clone())?);
    let k = split(nn::linear(p, &format!("{pre}.to_k"), t.clone())?);
    let v_inp = nn::linear(p, &format!("{pre}.to_v"), t)?;
    let v = split(v_inp.clone()) * split(illu.reshape([b, n, c]));
    let q = nn::l2_normalize(q.swap_dims(2, 3));
    let k = nn::l2_normalize(k.swap_dims(2, 3));
    let v = v.swap_dims(2, 3); // b h d n
    let rescale = p.get::<3>(&format!("{pre}.rescale"))?.reshape([1, heads, 1, 1]);
    let attn = softmax(k.matmul(q.swap_dims(2, 3)) * rescale, 3);
    let y = attn.matmul(v).permute([0, 3, 1, 2]).reshape([b, n, c]);
    let out_c = nn::linear(p, &format!("{pre}.proj"), y)?.reshape([b, h, w, c]);
    let vi = swin::from_tokens(v_inp, h, w);
    let pe = nn::conv_auto(p, &format!("{pre}.pos_emb.0"), vi)?;
    let pe = nn::conv_auto(p, &format!("{pre}.pos_emb.2"), nn::gelu(pe))?;
    Ok(out_c + pe.permute([0, 2, 3, 1]))
}

fn igab(p: &Params, pre: &str, x: Tensor<4>, illu: Tensor<4>, heads: usize, n: usize) -> Result<Tensor<4>> {
    let mut x = x.permute([0, 2, 3, 1]);
    let il = illu.permute([0, 2, 3, 1]);
    for i in 0..n {
        let bp = format!("{pre}.blocks.{i}");
        x = ig_msa(p, &format!("{bp}.0"), x.clone(), il.clone(), heads)? + x;
        let y = nn::layer_norm(p, &format!("{bp}.1.norm"), x.clone(), 1e-5)?.permute([0, 3, 1, 2]);
        let y = nn::gelu(nn::conv(p, &format!("{bp}.1.fn.net.0"), y, 1, 0)?);
        let y = nn::gelu(nn::conv_auto(p, &format!("{bp}.1.fn.net.2"), y)?);
        let y = nn::conv(p, &format!("{bp}.1.fn.net.4"), y, 1, 0)?;
        x = y.permute([0, 2, 3, 1]) + x;
    }
    Ok(x.permute([0, 3, 1, 2]))
}

impl Retinex {
    fn stage(&self, p: &Params, pre: &str, img: Tensor<4>) -> Result<Tensor<4>> {
        // Illumination estimator
        let mean_c = img.clone().mean_dim(1);
        let x1 = nn::conv(p, &format!("{pre}.estimator.conv1"), Tensor::cat(vec![img.clone(), mean_c], 1), 1, 0)?;
        let illu_fea = nn::conv_auto(p, &format!("{pre}.estimator.depth_conv"), x1)?;
        let illu_map = nn::conv(p, &format!("{pre}.estimator.conv2"), illu_fea.clone(), 1, 0)?;
        let x = img.clone() * illu_map + img;
        // Denoiser
        let dp = format!("{pre}.denoiser");
        let mut fea = nn::conv(p, &format!("{dp}.embedding"), x.clone(), 1, 1)?;
        let mut illu = illu_fea;
        let mut encs = vec![];
        let mut illus = vec![];
        let mut dl = self.n_feat;
        for i in 0..2 {
            fea = igab(p, &format!("{dp}.encoder_layers.{i}.0"), fea, illu.clone(), dl / self.n_feat, self.blocks[i])?;
            illus.push(illu.clone());
            encs.push(fea.clone());
            fea = nn::conv(p, &format!("{dp}.encoder_layers.{i}.1"), fea, 2, 1)?;
            illu = nn::conv(p, &format!("{dp}.encoder_layers.{i}.2"), illu, 2, 1)?;
            dl *= 2;
        }
        fea = igab(p, &format!("{dp}.bottleneck"), fea, illu, dl / self.n_feat, self.blocks[2])?;
        for i in 0..2 {
            fea = nn::conv_t(p, &format!("{dp}.decoder_layers.{i}.0"), fea, 2, 0)?;
            fea = nn::conv(p, &format!("{dp}.decoder_layers.{i}.1"), Tensor::cat(vec![fea, encs[1 - i].clone()], 1), 1, 0)?;
            dl /= 2;
            fea = igab(p, &format!("{dp}.decoder_layers.{i}.2"), fea, illus[1 - i].clone(), dl / self.n_feat, self.blocks[1 - i])?;
        }
        Ok(nn::conv(p, &format!("{dp}.mapping"), fea, 1, 1)? + x)
    }
}

impl Network for Retinex {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let mut x = x;
        for s in 0..self.stages {
            x = self.stage(p, &format!("body.{s}"), x)?;
        }
        Ok(x)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let stages = seq_len(&sd, "body");
    let n_feat = dim(&sd, "body.0.denoiser.embedding.weight", 0)?;
    let in_ch = dim(&sd, "body.0.denoiser.embedding.weight", 1)?;
    let out_ch = dim(&sd, "body.0.denoiser.mapping.weight", 0)?;
    let blocks = [
        seq_len(&sd, "body.0.denoiser.encoder_layers.0.0.blocks"),
        seq_len(&sd, "body.0.denoiser.encoder_layers.1.0.blocks"),
        seq_len(&sd, "body.0.denoiser.bottleneck.blocks"),
    ];
    let tags = vec![format!("{n_feat}nf"), format!("{stages}s"), format!("{}x{}x{}b", blocks[0], blocks[1], blocks[2])];
    let mut d = Desc::sr(1, in_ch, out_ch, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 8, false);
    d.tiling = Tiling::Discouraged;
    Ok(ModelDescriptor::new("RetinexFormer", "RetinexFormer", d, Box::new(Retinex { stages, blocks, n_feat }), sd))
}
