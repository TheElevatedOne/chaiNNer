//! MMRealSR (RRDB net modulated by estimated degradation degrees).

use anyhow::{Result, bail};
use burn::tensor::Tensor;
use burn::tensor::activation::{relu, sigmoid};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

struct Mm {
    scale: usize,
    blocks: usize,
    degradations: usize,
}

fn lrelu(x: Tensor<4>) -> Tensor<4> {
    nn::leaky(x, 0.2)
}

fn rdb(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let mut feats = vec![x.clone()];
    for i in 1..=4 {
        let y = lrelu(nn::conv(p, &format!("{pre}.conv{i}"), Tensor::cat(feats.clone(), 1), 1, 1)?);
        feats.push(y);
    }
    Ok(nn::conv(p, &format!("{pre}.conv5"), Tensor::cat(feats, 1), 1, 1)? * 0.2 + x)
}

fn rrdb(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let mut y = x.clone();
    for r in 1..=3 {
        y = rdb(p, &format!("{pre}.rdb{r}"), y)?;
    }
    Ok(y * 0.2 + x)
}

impl Mm {
    /// DEResNet: one degradation degree per branch, (b, n).
    fn degrees(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<2>> {
        let mut out = vec![];
        for i in 0..self.degradations {
            let mut f = nn::conv(p, &format!("de_net.conv_first.{i}"), x.clone(), 1, 1)?;
            let pre = format!("de_net.body.{i}");
            for j in 0.. {
                let bp = format!("{pre}.{j}");
                if p.has(&format!("{bp}.conv1.weight")) {
                    let y = nn::conv(p, &format!("{bp}.conv2"), relu(nn::conv(p, &format!("{bp}.conv1"), f.clone(), 1, 1)?), 1, 1)?;
                    f = f + y;
                } else if p.has(&format!("{bp}.weight")) {
                    // spandrel's detection makes every plain conv a stride-2 downscale
                    f = nn::conv(p, &bp, f, 2, 1)?;
                } else {
                    break;
                }
            }
            let [b, c, _, _] = f.dims();
            let v = f.mean_dim(2).mean_dim(3).reshape([b, c]);
            let v = nn::linear(p, &format!("de_net.fc_degree.{i}.2"), relu(nn::linear(p, &format!("de_net.fc_degree.{i}.0"), v)?))?;
            out.push(sigmoid(v));
        }
        Ok(Tensor::cat(out, 1))
    }
}

impl Network for Mm {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let feat = match self.scale {
            2 => nn::pixel_unshuffle(x.clone(), 2),
            1 => nn::pixel_unshuffle(x.clone(), 4),
            _ => x.clone(),
        };
        let feat = nn::conv(p, "conv_first", feat, 1, 1)?;
        let res = feat.clone();
        let d = relu(nn::linear(p, "dd_embed.0", self.degrees(p, x)?)?);
        let mut f = feat;
        for i in 0..self.blocks {
            f = rrdb(p, &format!("body.{i}"), f)?;
            let am = format!("am_list.{i}.fc");
            let g = relu(nn::linear(p, &format!("{am}.0"), d.clone())?);
            let g = relu(nn::linear(p, &format!("{am}.2"), g)?);
            let g = nn::linear(p, &format!("{am}.4"), g)?;
            let [b, c2] = g.dims();
            let c = c2 / 2;
            let gamma = g.clone().slice([0..b, 0..c]).reshape([b, c, 1, 1]);
            let beta = g.slice([0..b, c..c2]).reshape([b, c, 1, 1]);
            f = (gamma + 1.0) * f + beta;
        }
        let f = nn::conv(p, "conv_body", f, 1, 1)? + res;
        let f = lrelu(nn::conv(p, "conv_up1", nn::upsample_nearest(f, 2), 1, 1)?);
        let f = lrelu(nn::conv(p, "conv_up2", nn::upsample_nearest(f, 2), 1, 1)?);
        nn::conv(p, "conv_last", lrelu(nn::conv(p, "conv_hr", f, 1, 1)?), 1, 1)
    }
}

fn in_ch_and_scale(combined: usize, out: usize) -> Result<(usize, usize)> {
    let in_ch = if [out, out * 4, out * 16].contains(&combined) {
        out
    } else if combined % 3 == 0 {
        3
    } else if combined % 16 == 0 && combined > 16 {
        combined / 16
    } else if combined % 4 != 0 {
        combined
    } else if combined == 16 {
        1
    } else {
        4
    };
    let scale = match combined / in_ch.max(1) {
        _ if in_ch == combined => 4,
        _ if in_ch * 4 == combined => 2,
        _ if in_ch * 16 == combined => 1,
        _ => bail!("Could not infer scale from num_in_ch={in_ch} and num_out_ch={out}"),
    };
    Ok((in_ch, scale))
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let out_ch = dim(&sd, "conv_last.weight", 0)?;
    let nf = dim(&sd, "conv_last.weight", 1)?;
    let (in_ch, scale) = in_ch_and_scale(dim(&sd, "conv_first.weight", 1)?, out_ch)?;
    let blocks = seq_len(&sd, "body");
    let degradations = dim(&sd, "dd_embed.0.weight", 1)?;
    let d = {
        let mut d = Desc::sr(scale, in_ch, out_ch, vec![format!("{nf}nf"), format!("{blocks}nb")]);
        d.size_req = SizeReq::new(16, 1, false);
        d
    };
    Ok(ModelDescriptor::new("MMRealSR", "MMRealSR", d, Box::new(Mm { scale, blocks, degradations }), sd))
}
