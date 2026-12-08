//! M3SNet (NAFNet blocks with multi-scale skip fusion and MDTA bottleneck).

use anyhow::Result;
use burn::tensor::Tensor;

use super::restore::naf_block;
use super::restormer::mdta;
use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

struct M3 {
    enc: Vec<usize>,
    middle: usize,
    dec: Vec<usize>,
}

fn ps_up(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    Ok(nn::pixel_shuffle(nn::conv(p, &format!("{name}.0"), x, 1, 0)?, 2))
}

fn blocks(p: &Params, pre: &str, x: Tensor<4>, n: usize) -> Result<Tensor<4>> {
    let mut x = x;
    for i in 0..n {
        x = naf_block(p, &format!("{pre}.{i}"), x)?;
    }
    Ok(x)
}

impl Network for M3 {
    fn forward(&self, p: &Params, inp: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = inp.dims();
        let m = 1 << self.enc.len();
        let inp = nn::pad_zero(inp, (m - w % m) % m, (m - h % m) % m);
        let mut x = nn::conv(p, "intro", inp.clone(), 1, 1)?;
        let mut encs = vec![];
        for (i, &n) in self.enc.iter().enumerate() {
            x = blocks(p, &format!("encoders.{i}"), x, n)?;
            encs.push(x.clone());
            x = nn::conv(p, &format!("downs.{i}"), x, 2, 0)?;
        }
        for i in 0..self.middle {
            x = mdta(p, &format!("middle_blks.{i}"), x, 8)?;
        }
        let mut fuse = vec![];
        for i in 0..encs.len() - 1 {
            let t = encs[i].clone() + ps_up(p, &format!("middle_ups.{i}"), encs[i + 1].clone())?;
            fuse.push(naf_block(p, &format!("middle.{i}.0"), t)?);
        }
        fuse.push(encs[encs.len() - 1].clone());
        for i in 0..fuse.len().saturating_sub(2) {
            let t = fuse[i].clone() + ps_up(p, &format!("middle_ups.{}", i + 3), fuse[i + 1].clone())?;
            fuse[i] = naf_block(p, &format!("middle.{}.0", i + 3), t)?;
        }
        for (i, &n) in self.dec.iter().enumerate() {
            x = ps_up(p, &format!("ups.{i}"), x)? + fuse[fuse.len() - 1 - i].clone();
            x = blocks(p, &format!("decoders.{i}"), x, n)?;
        }
        Ok(nn::conv(p, "ending", x, 1, 1)? + inp)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let img_ch = dim(&sd, "intro.weight", 1)?;
    let width = dim(&sd, "intro.weight", 0)?;
    let middle = seq_len(&sd, "middle_blks");
    let enc = (0..seq_len(&sd, "encoders")).map(|i| seq_len(&sd, &format!("encoders.{i}"))).collect();
    let dec = (0..seq_len(&sd, "decoders")).map(|i| seq_len(&sd, &format!("decoders.{i}"))).collect();
    let mut d = Desc::sr(1, img_ch, img_ch, vec![format!("{width}w")]);
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 16, false);
    Ok(ModelDescriptor::new("M3SNet", "M3SNet", d, Box::new(M3 { enc, middle, dec }), sd))
}
