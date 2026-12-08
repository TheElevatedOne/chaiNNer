//! MIRNet-v2.

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::softmax;
use burn::tensor::module::{avg_pool2d, interpolate};
use burn::tensor::ops::{AvgPoolOptions, InterpolateMode, InterpolateOptions};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

struct Mir {
    n_mrb: usize,
    defocus: bool,
}

fn lrelu(x: Tensor<4>) -> Tensor<4> {
    nn::leaky(x, 0.2)
}

fn rcb(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let r = nn::conv_auto(p, &format!("{pre}.body.2"), lrelu(nn::conv_auto(p, &format!("{pre}.body.0"), x.clone())?))?;
    // ContextBlock
    let [b, c, h, w] = r.dims();
    let m = softmax(nn::conv(p, &format!("{pre}.gcnet.conv_mask"), r.clone(), 1, 0)?.reshape([b, 1, h * w]), 2);
    let ctx = r.clone().reshape([b, c, h * w]).matmul(m.swap_dims(1, 2)).reshape([b, c, 1, 1]);
    let add = nn::conv(p, &format!("{pre}.gcnet.channel_add_conv.2"), lrelu(nn::conv(p, &format!("{pre}.gcnet.channel_add_conv.0"), ctx, 1, 0)?), 1, 0)?;
    Ok(lrelu(r + add) + x)
}

fn down(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let x = avg_pool2d(x, AvgPoolOptions::new([2, 2]).with_stride([2, 2]).with_ceil_mode(true).with_count_include_pad(false));
    nn::conv(p, &format!("{pre}.body.0.bot.1"), x, 1, 0)
}

fn up(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let x = nn::conv(p, &format!("{pre}.body.0.bot.0"), x, 1, 0)?;
    let [_, _, h, w] = x.dims();
    Ok(interpolate(x, InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false).with_output_size([h * 2, w * 2])))
}

fn skff(p: &Params, pre: &str, a: Tensor<4>, b2: Tensor<4>) -> Result<Tensor<4>> {
    let [b, c, h, w] = a.dims();
    let s = (a.clone() + b2.clone()).mean_dim(2).mean_dim(3);
    let z = lrelu(nn::conv(p, &format!("{pre}.conv_du.0"), s, 1, 0)?);
    let att = Tensor::cat(vec![nn::conv(p, &format!("{pre}.fcs.0"), z.clone(), 1, 0)?, nn::conv(p, &format!("{pre}.fcs.1"), z, 1, 0)?], 1);
    let att = softmax(att.reshape([b, 2, c, 1, 1]), 1);
    Ok((Tensor::stack::<5>(vec![a, b2], 1) * att).sum_dim(1).reshape([b, c, h, w]))
}

fn mrb(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let f = |n: &str| format!("{pre}.{n}");
    let mid = down(p, &f("down2"), x.clone())?;
    let bot = down(p, &f("down4.1"), down(p, &f("down4.0"), x.clone())?)?;
    let top = rcb(p, &f("dau_top"), x.clone())?;
    let mid = rcb(p, &f("dau_mid"), mid)?;
    let bot = rcb(p, &f("dau_bot"), bot)?;
    let mid = skff(p, &f("skff_mid"), mid, up(p, &f("up32_1"), bot.clone())?)?;
    let top = skff(p, &f("skff_top"), top, up(p, &f("up21_1"), mid.clone())?)?;
    let top = rcb(p, &f("dau_top"), top)?;
    let mid = rcb(p, &f("dau_mid"), mid)?;
    let bot = rcb(p, &f("dau_bot"), bot)?;
    let mid = skff(p, &f("skff_mid"), mid, up(p, &f("up32_2"), bot)?)?;
    let top = skff(p, &f("skff_top"), top, up(p, &f("up21_2"), mid)?)?;
    Ok(nn::conv(p, &f("conv_out"), top, 1, 0)? + x)
}

impl Network for Mir {
    fn forward(&self, p: &Params, inp: Tensor<4>) -> Result<Tensor<4>> {
        let shallow = nn::conv(p, "conv_in", inp.clone(), 1, 1)?;
        let mut x = shallow.clone();
        for g in 0..4 {
            let mut r = x.clone();
            for m in 0..self.n_mrb {
                r = mrb(p, &format!("body.{g}.body.{m}"), r)?;
            }
            x = nn::conv(p, &format!("body.{g}.body.{}", self.n_mrb), r, 1, 1)? + x;
        }
        if self.defocus {
            return nn::conv(p, "conv_out", x + shallow, 1, 1);
        }
        Ok(nn::conv(p, "conv_out", x, 1, 1)? + inp)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "conv_in.weight", 1)?;
    let out_ch = dim(&sd, "conv_out.weight", 0)?;
    let n_feat = dim(&sd, "conv_in.weight", 0)?;
    let n_mrb = seq_len(&sd, "body.0.body") - 1;
    let mut d = Desc::sr(1, in_ch, out_ch, vec![format!("{n_feat}nf")]);
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 4, false);
    Ok(ModelDescriptor::new("MIRNet2", "MIRNet2", d, Box::new(Mir { n_mrb, defocus: in_ch == 6 }), sd))
}
