//! RealESRGAN Compact (SRVGGNetCompact).

use anyhow::Result;
use burn::tensor::Tensor;

use super::util::{dim, has_all, scale_and_out, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

pub fn detect(sd: &StateDict) -> bool {
    has_all(sd, &["body.0.weight", "body.1.weight"])
}

struct Compact {
    num_conv: usize,
    scale: usize,
}

impl Network for Compact {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let mut out = nn::conv(p, "body.0", x.clone(), 1, 1)?;
        out = nn::prelu(p, "body.1", out)?;
        for i in 0..self.num_conv {
            out = nn::conv(p, &format!("body.{}", 2 + 2 * i), out, 1, 1)?;
            out = nn::prelu(p, &format!("body.{}", 3 + 2 * i), out)?;
        }
        out = nn::conv(p, &format!("body.{}", 2 + 2 * self.num_conv), out, 1, 1)?;
        out = nn::pixel_shuffle(out, self.scale);
        Ok(out + nn::upsample_nearest(x, self.scale))
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let highest = seq_len(&sd, "body") - 1;
    let in_nc = dim(&sd, "body.0.weight", 1)?;
    let num_feat = dim(&sd, "body.0.weight", 0)?;
    let num_conv = (highest - 2) / 2;
    let ps = dim(&sd, &format!("body.{highest}.bias"), 0)?;
    let (scale, out_nc) = scale_and_out(ps, in_nc)?;
    let d = Desc::sr(scale, in_nc, out_nc, vec![format!("{num_feat}nf"), format!("{num_conv}nc")]);
    Ok(ModelDescriptor::new("Compact", "RealESRGAN Compact", d, Box::new(Compact { num_conv, scale }), sd))
}
