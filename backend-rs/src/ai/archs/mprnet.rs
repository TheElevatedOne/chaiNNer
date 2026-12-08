//! MPRNet (multi-stage progressive restoration).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::{relu, sigmoid};
use burn::tensor::module::interpolate;
use burn::tensor::ops::{InterpolateMode, InterpolateOptions};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

struct Mpr {
    num_cab: usize,
}

fn bilinear(x: Tensor<4>, up: bool) -> Tensor<4> {
    let [_, _, h, w] = x.dims();
    let (h2, w2) = if up { (h * 2, w * 2) } else { (h / 2, w / 2) };
    interpolate(x, InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false).with_output_size([h2, w2]))
}

fn cab(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let r = nn::conv_auto(p, &format!("{pre}.body.0"), x.clone())?;
    let r = nn::conv_auto(p, &format!("{pre}.body.2"), nn::prelu(p, &format!("{pre}.body.1"), r)?)?;
    let y = r.clone().mean_dim(2).mean_dim(3);
    let y = sigmoid(nn::conv(p, &format!("{pre}.CA.conv_du.2"), relu(nn::conv(p, &format!("{pre}.CA.conv_du.0"), y, 1, 0)?), 1, 0)?);
    Ok(r * y + x)
}

fn cabs(p: &Params, pre: &str, x: Tensor<4>, n: usize) -> Result<Tensor<4>> {
    let mut x = x;
    for i in 0..n {
        x = cab(p, &format!("{pre}.{i}"), x)?;
    }
    Ok(x)
}

fn sam(p: &Params, pre: &str, x: Tensor<4>, img: Tensor<4>) -> Result<(Tensor<4>, Tensor<4>)> {
    let x1 = nn::conv_auto(p, &format!("{pre}.conv1"), x.clone())?;
    let img = nn::conv_auto(p, &format!("{pre}.conv2"), x.clone())? + img;
    let x2 = sigmoid(nn::conv_auto(p, &format!("{pre}.conv3"), img.clone())?);
    Ok((x1 * x2 + x, img))
}

fn shallow(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    cab(p, &format!("{pre}.1"), nn::conv_auto(p, &format!("{pre}.0"), x)?)
}

fn encoder(p: &Params, pre: &str, x: Tensor<4>, csff: Option<(&[Tensor<4>; 3], &[Tensor<4>; 3])>) -> Result<[Tensor<4>; 3]> {
    let add = |e: Tensor<4>, i: usize| -> Result<Tensor<4>> {
        Ok(match csff {
            Some((eo, dco)) => e + nn::conv(p, &format!("{pre}.csff_enc{}", i + 1), eo[i].clone(), 1, 0)? + nn::conv(p, &format!("{pre}.csff_dec{}", i + 1), dco[i].clone(), 1, 0)?,
            None => e,
        })
    };
    let e1 = add(cabs(p, &format!("{pre}.encoder_level1"), x, 2)?, 0)?;
    let x = nn::conv(p, &format!("{pre}.down12.down.1"), bilinear(e1.clone(), false), 1, 0)?;
    let e2 = add(cabs(p, &format!("{pre}.encoder_level2"), x, 2)?, 1)?;
    let x = nn::conv(p, &format!("{pre}.down23.down.1"), bilinear(e2.clone(), false), 1, 0)?;
    let e3 = add(cabs(p, &format!("{pre}.encoder_level3"), x, 2)?, 2)?;
    Ok([e1, e2, e3])
}

fn decoder(p: &Params, pre: &str, outs: &[Tensor<4>; 3]) -> Result<[Tensor<4>; 3]> {
    let d3 = cabs(p, &format!("{pre}.decoder_level3"), outs[2].clone(), 2)?;
    let x = nn::conv(p, &format!("{pre}.up32.up.1"), bilinear(d3.clone(), true), 1, 0)? + cab(p, &format!("{pre}.skip_attn2"), outs[1].clone())?;
    let d2 = cabs(p, &format!("{pre}.decoder_level2"), x, 2)?;
    let x = nn::conv(p, &format!("{pre}.up21.up.1"), bilinear(d2.clone(), true), 1, 0)? + cab(p, &format!("{pre}.skip_attn1"), outs[0].clone())?;
    let d1 = cabs(p, &format!("{pre}.decoder_level1"), x, 2)?;
    Ok([d1, d2, d3])
}

fn cat3(a: &[Tensor<4>; 3], b: &[Tensor<4>; 3], d: usize) -> [Tensor<4>; 3] {
    [0, 1, 2].map(|i| Tensor::cat(vec![a[i].clone(), b[i].clone()], d))
}

fn crop(x: &Tensor<4>, y0: usize, y1: usize, x0: usize, x1: usize) -> Tensor<4> {
    let [b, c, _, _] = x.dims();
    x.clone().slice([0..b, 0..c, y0..y1, x0..x1])
}

impl Mpr {
    fn orb(&self, p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
        let r = cabs(p, &format!("{pre}.body"), x.clone(), self.num_cab)?;
        Ok(nn::conv_auto(p, &format!("{pre}.body.{}", self.num_cab), r)? + x)
    }
}

impl Network for Mpr {
    fn forward(&self, p: &Params, x3: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x3.dims();
        let (h2, w2) = (h / 2, w / 2);
        let top = crop(&x3, 0, h2, 0, w);
        let bot = crop(&x3, h2, h, 0, w);
        let quads = [crop(&top, 0, h2, 0, w2), crop(&top, 0, h2, w2, w), crop(&bot, 0, h - h2, 0, w2), crop(&bot, 0, h - h2, w2, w)];
        let mut f1 = vec![];
        for q in quads {
            f1.push(encoder(p, "stage1_encoder", shallow(p, "shallow_feat1", q)?, None)?);
        }
        let f1_top = cat3(&f1[0], &f1[1], 3);
        let f1_bot = cat3(&f1[2], &f1[3], 3);
        let r1_top = decoder(p, "stage1_decoder", &f1_top)?;
        let r1_bot = decoder(p, "stage1_decoder", &f1_bot)?;
        let (s_top, _) = sam(p, "sam12", r1_top[0].clone(), top.clone())?;
        let (s_bot, _) = sam(p, "sam12", r1_bot[0].clone(), bot.clone())?;
        let x2t = nn::conv_auto(p, "concat12", Tensor::cat(vec![shallow(p, "shallow_feat2", top)?, s_top], 1))?;
        let x2b = nn::conv_auto(p, "concat12", Tensor::cat(vec![shallow(p, "shallow_feat2", bot)?, s_bot], 1))?;
        let f2_top = encoder(p, "stage2_encoder", x2t, Some((&f1_top, &r1_top)))?;
        let f2_bot = encoder(p, "stage2_encoder", x2b, Some((&f1_bot, &r1_bot)))?;
        let f2 = cat3(&f2_top, &f2_bot, 2);
        let r2 = decoder(p, "stage2_decoder", &f2)?;
        let (s3, _) = sam(p, "sam23", r2[0].clone(), x3.clone())?;
        let x = nn::conv_auto(p, "concat23", Tensor::cat(vec![shallow(p, "shallow_feat3", x3.clone())?, s3], 1))?;
        // ORSNet
        let o = "stage3_orsnet";
        let up = |n: &str, t: Tensor<4>| nn::conv(p, &format!("{o}.{n}.up.1"), bilinear(t, true), 1, 0);
        let x = self.orb(p, &format!("{o}.orb1"), x)?;
        let x = x + nn::conv(p, &format!("{o}.conv_enc1"), f2[0].clone(), 1, 0)? + nn::conv(p, &format!("{o}.conv_dec1"), r2[0].clone(), 1, 0)?;
        let x = self.orb(p, &format!("{o}.orb2"), x)?;
        let x = x + nn::conv(p, &format!("{o}.conv_enc2"), up("up_enc1", f2[1].clone())?, 1, 0)? + nn::conv(p, &format!("{o}.conv_dec2"), up("up_dec1", r2[1].clone())?, 1, 0)?;
        let x = self.orb(p, &format!("{o}.orb3"), x)?;
        let e3 = up("up_enc2.1", up("up_enc2.0", f2[2].clone())?)?;
        let d3 = up("up_dec2.1", up("up_dec2.0", r2[2].clone())?)?;
        let x = x + nn::conv(p, &format!("{o}.conv_enc3"), e3, 1, 0)? + nn::conv(p, &format!("{o}.conv_dec3"), d3, 1, 0)?;
        Ok(nn::conv_auto(p, "tail", x)? + x3)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_c = dim(&sd, "shallow_feat1.0.weight", 1)?;
    let n_feat = dim(&sd, "shallow_feat1.0.weight", 0)?;
    let out_c = dim(&sd, "tail.weight", 0)?;
    let num_cab = seq_len(&sd, "stage3_orsnet.orb1.body") - 1;
    let mut d = Desc::sr(1, in_c, out_c, vec![format!("{n_feat}nf")]);
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 8, false);
    Ok(ModelDescriptor::new("MPRNet", "MPRNet", d, Box::new(Mpr { num_cab }), sd))
}
