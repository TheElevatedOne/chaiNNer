//! DRCT (Dense-residual-connected Transformer).

use anyhow::Result;
use burn::tensor::Tensor;

use super::util::{dim, pixelshuffle_params, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

struct Drct {
    layers: usize,
    ws: usize,
    img_size: usize,
    scale: Option<usize>,
    resi: bool,
    mean: bool,
    ape: bool,
    patch_norm: bool,
}

impl Drct {
    fn block(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize, shifted: bool) -> Result<Tensor<3>> {
        let heads = p.shape(&format!("{pre}.attn.relative_position_bias_table")).map(|s| s[1]).unwrap_or(1);
        let (ws, shift) = if self.img_size <= self.ws { (self.img_size, 0) } else { (self.ws, if shifted { self.ws / 2 } else { 0 }) };
        swin::swin_block(p, pre, x, h, w, heads, ws, shift)
    }

    fn rdg(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize) -> Result<Tensor<3>> {
        let mut feats = vec![x.clone()];
        for i in 1..=5 {
            let inp = Tensor::cat(feats.clone(), 2);
            let s = self.block(p, &format!("{pre}.swin{i}"), inp, h, w, i % 2 == 0)?;
            let a = nn::conv(p, &format!("{pre}.adjust{i}"), swin::from_tokens(s, h, w), 1, 0)?;
            let a = if i < 5 { nn::leaky(a, 0.2) } else { a };
            feats.push(swin::to_tokens(a));
        }
        Ok(feats.pop().unwrap() * 0.2 + x)
    }
}

impl Network for Drct {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let mean = self.mean.then(|| nn::floats(vec![0.4488, 0.4371, 0.4040], &x.device(), x.dtype()).reshape([1, 3, 1, 1]));
        let x = match &mean {
            Some(m) => x - m.clone(),
            None => x,
        };
        let Some(scale) = self.scale else {
            // no upsampler: DRCT returns its (normalised) input unchanged
            return Ok(match mean {
                Some(m) => x + m,
                None => x,
            });
        };
        let f = nn::conv(p, "conv_first", x, 1, 1)?;
        let [_, _, h, w] = f.dims();
        let mut t = swin::to_tokens(f.clone());
        if self.patch_norm {
            t = nn::layer_norm(p, "patch_embed.norm", t, 1e-5)?;
        }
        if self.ape {
            t = t + p.get::<3>("absolute_pos_embed")?;
        }
        for l in 0..self.layers {
            t = self.rdg(p, &format!("layers.{l}"), t, h, w)?;
        }
        let body = swin::from_tokens(nn::layer_norm(p, "norm", t, 1e-5)?, h, w);
        let body = if self.resi { nn::conv(p, "conv_after_body", body, 1, 1)? } else { body };
        let x = nn::leaky(nn::conv(p, "conv_before_upsample.0", body + f, 1, 1)?, 0.01);
        let x = nn::conv(p, "conv_last", swin::upsample(p, "upsample", x, scale)?, 1, 1)?;
        Ok(match mean {
            Some(m) => x + m,
            None => x,
        })
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "conv_first.weight", 1)?;
    let embed = dim(&sd, "conv_first.weight", 0)?;
    let layers = seq_len(&sd, "layers");
    let wsq = dim(&sd, "layers.0.swin1.attn.relative_position_bias_table", 0)?;
    let ws = ((wsq as f64).sqrt() as usize + 1) / 2;
    let scale = if sd.contains("conv_last.weight") { Some(pixelshuffle_params(&sd, "upsample", 64).0) } else { None };
    let resi = sd.contains("conv_after_body.weight");
    let img_size = match sd.shape("layers.0.swin2.attn_mask") {
        Some(s) => (s[0] as f64).sqrt() as usize * ws,
        None => ws,
    };
    let mut tags = vec![];
    if layers >= 10 {
        tags.push("large".to_string());
    }
    tags.push(format!("s{img_size}w{ws}"));
    tags.push(format!("{embed}dim"));
    tags.push(if resi { "1conv".into() } else { "identity".into() });
    let net = Drct { layers, ws, img_size, scale, resi, mean: in_ch == 3, ape: sd.contains("absolute_pos_embed"), patch_norm: sd.contains("patch_embed.norm.weight") };
    let mut d = Desc::sr(scale.unwrap_or(1), in_ch, in_ch, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 16, false);
    Ok(ModelDescriptor::new("DRCT", "DRCT", d, Box::new(net), sd))
}
