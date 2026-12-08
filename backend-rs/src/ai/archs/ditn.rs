//! DITN (Deployment-friendly Inception Transformer Network).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::softmax;

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

const PATCH: usize = 8;

struct Ditn {
    ufone: usize,
    itl: usize,
    sal: usize,
    scale: usize,
}

fn ffn(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let x = nn::conv(p, &format!("{pre}.project_in"), x, 1, 0)?;
    let x = nn::conv_auto(p, &format!("{pre}.dwconv"), x)?;
    let c = x.dims()[1] / 2;
    let y = nn::gelu(nn::chans(x.clone(), 0, c)) * nn::chans(x, c, 2 * c);
    nn::conv(p, &format!("{pre}.project_out"), y, 1, 0)
}

fn isa(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let [b, c, h, w] = x.dims();
    let t = x.reshape([b, c, h * w]).swap_dims(1, 2);
    let qkv = nn::linear(p, &format!("{pre}.qkv"), t)?;
    let part = |i: usize| qkv.clone().slice([0..b, 0..h * w, i * c..(i + 1) * c]).swap_dims(1, 2);
    let q = nn::l2_normalize(part(0));
    let k = nn::l2_normalize(part(1));
    let temp = p.get::<3>(&format!("{pre}.temperature"))?;
    let attn = softmax(q.matmul(k.swap_dims(1, 2)) * temp, 2);
    let out = attn.matmul(part(2)).reshape([b, c, h, w]);
    nn::conv(p, &format!("{pre}.project_out"), out, 1, 0)
}

fn sda(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let x = nn::conv(p, &format!("{pre}.proj_first.0"), x, 1, 0)?;
    let c = x.dims()[1] / 2;
    let a = nn::chans(x.clone(), 0, c);
    let x = nn::chans(x, c, 2 * c);
    let a = nn::conv_ext(p, &format!("{pre}.DConvs.0"), a, 1, 2, 1, c)?;
    let a = nn::conv_ext(p, &format!("{pre}.DConvs.1"), a, 1, 9, 3, c)?;
    let a = nn::conv(p, &format!("{pre}.DConvs.2"), a, 1, 0)?;
    Ok(nn::conv(p, &format!("{pre}.proj_last.0"), x * a, 1, 0)? * p.get::<4>(&format!("{pre}.scale"))?)
}

fn layer(p: &Params, pre: &str, x: Tensor<4>, sal: bool) -> Result<Tensor<4>> {
    let a = nn::conv(p, &format!("{pre}.conv1"), x.clone().tanh(), 1, 0)?;
    let x = x + if sal { sda(p, &format!("{pre}.SDA"), a)? } else { isa(p, &format!("{pre}.attn"), a)? };
    let f = nn::conv(p, &format!("{pre}.conv2"), x.clone().tanh(), 1, 0)?;
    Ok(x + ffn(p, &format!("{pre}.ffn"), f)?)
}

impl Network for Ditn {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h0, w0] = x.dims();
        let x = nn::pad_reflect(x, (PATCH - w0 % PATCH) % PATCH, (PATCH - h0 % PATCH) % PATCH);
        let [b, _, h, w] = x.dims();
        let sft = nn::conv(p, "sft", x, 1, 1)?;
        let c = sft.dims()[1];
        let (nh, nw) = (h / PATCH, w / PATCH);
        let mut f = sft.clone();
        for u in 0..self.ufone {
            let mut l = f.reshape([b, c, nh, PATCH, nw, PATCH]).permute([0, 2, 4, 1, 3, 5]).reshape([b * nh * nw, c, PATCH, PATCH]);
            for i in 0..self.itl {
                l = layer(p, &format!("UFONE.{u}.ITLs.{i}"), l, false)?;
            }
            f = l.reshape([b, nh, nw, c, PATCH, PATCH]).permute([0, 3, 1, 4, 2, 5]).reshape([b, c, h, w]);
            for i in 0..self.sal {
                f = layer(p, &format!("UFONE.{u}.SALs.{i}"), f, true)?;
            }
        }
        let f = nn::conv(p, "conv_after_body", f, 1, 1)?;
        let y = nn::pixel_shuffle(nn::conv(p, "upsample.0", f + sft, 1, 1)?, self.scale);
        let [n, cc, _, _] = y.dims();
        Ok(y.slice([0..n, 0..cc, 0..h0 * self.scale, 0..w0 * self.scale]))
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "sft.weight", 1)?;
    let ufone = seq_len(&sd, "UFONE");
    let itl = seq_len(&sd, "UFONE.0.ITLs");
    let sal = seq_len(&sd, "UFONE.0.SALs");
    let scale = ((dim(&sd, "upsample.0.weight", 0)? as f64 / 3.0).sqrt()) as usize;
    let mut d = Desc::sr(scale, in_ch, 3, vec!["60dim".into()]);
    d.size_req = SizeReq::new(0, PATCH, false);
    Ok(ModelDescriptor::new("DITN", "DITN", d, Box::new(Ditn { ufone, itl, sal, scale }), sd))
}
