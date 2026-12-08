//! GFPGAN v1 (clean): U-Net encoder + StyleGAN2 decoder with spatial feature transforms.

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::module::{conv2d, interpolate};
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions};

use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

pub(super) fn bilinear(x: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
    interpolate(x, InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false).with_output_size([h, w]))
}

fn lrelu(x: Tensor<4>) -> Tensor<4> {
    nn::leaky(x, 0.2)
}

/// StyleGAN2 `ModulatedConv2d` (clean) for each batch item; `up` = bilinear x2 first.
pub(super) fn modulated_conv(p: &Params, pre: &str, x: Tensor<4>, style: Tensor<2>, demodulate: bool, up: bool) -> Result<Tensor<4>> {
    let w = p.get::<5>(&format!("{pre}.weight"))?; // 1, out, in, k, k
    let [_, o, i, k, _] = w.dims();
    let s = nn::linear(p, &format!("{pre}.modulation"), style)?; // b, in
    let x = if up {
        let [_, _, h, ww] = x.dims();
        bilinear(x, h * 2, ww * 2)
    } else {
        x
    };
    let [b, _, h, ww] = x.dims();
    let mut outs = vec![];
    for bi in 0..b {
        let mut wt = w.clone().reshape([o, i, k, k]) * s.clone().slice([bi..bi + 1, 0..i]).reshape([1, i, 1, 1]);
        if demodulate {
            let d = (wt.clone().powi_scalar(2).sum_dim(1).sum_dim(2).sum_dim(3) + 1e-8).sqrt().recip();
            wt = wt * d;
        }
        let xi = x.clone().slice([bi..bi + 1, 0..i, 0..h, 0..ww]);
        outs.push(conv2d(xi, wt, None, ConvOptions::new([1, 1], [k / 2, k / 2], [1, 1], 1)));
    }
    Ok(Tensor::cat(outs, 0))
}

/// `StyleConv`; noise is random like the Python model (`randomize_noise=True`).
pub(super) fn style_conv(p: &Params, pre: &str, x: Tensor<4>, style: Tensor<2>, up: bool) -> Result<Tensor<4>> {
    let out = modulated_conv(p, &format!("{pre}.modulated_conv"), x, style, true, up)? * 2f64.sqrt();
    let [b, c, h, w] = out.dims();
    let noise = Tensor::<4>::random([b, 1, h, w], burn::tensor::Distribution::Normal(0.0, 1.0), &out.device()).cast(out.dtype());
    let out = out + noise * p.get::<1>(&format!("{pre}.weight"))?.reshape([1, 1, 1, 1]);
    Ok(lrelu(out + p.get::<4>(&format!("{pre}.bias"))?.reshape([1, c, 1, 1])))
}

pub(super) fn to_rgb(p: &Params, pre: &str, x: Tensor<4>, style: Tensor<2>, skip: Option<Tensor<4>>) -> Result<Tensor<4>> {
    let out = modulated_conv(p, &format!("{pre}.modulated_conv"), x, style, false, false)? + p.get::<4>(&format!("{pre}.bias"))?;
    Ok(match skip {
        Some(s) => {
            let [_, _, h, w] = s.dims();
            out + bilinear(s, h * 2, w * 2)
        }
        None => out,
    })
}

fn resblock(p: &Params, pre: &str, x: Tensor<4>, up: bool) -> Result<Tensor<4>> {
    let [_, _, h, w] = x.dims();
    let (h2, w2) = if up { (h * 2, w * 2) } else { (h / 2, w / 2) };
    let out = lrelu(nn::conv(p, &format!("{pre}.conv1"), x.clone(), 1, 1)?);
    let out = lrelu(nn::conv(p, &format!("{pre}.conv2"), bilinear(out, h2, w2), 1, 1)?);
    Ok(out + nn::conv(p, &format!("{pre}.skip"), bilinear(x, h2, w2), 1, 0)?)
}

struct Gfpgan {
    log_size: usize,
}

impl Network for Gfpgan {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let n = self.log_size - 2;
        let mut feat = lrelu(nn::conv(p, "conv_body_first", x, 1, 0)?);
        let mut skips = vec![];
        for i in 0..n {
            feat = resblock(p, &format!("conv_body_down.{i}"), feat, false)?;
            skips.insert(0, feat.clone());
        }
        let feat0 = lrelu(nn::conv(p, "final_conv", feat, 1, 1)?);
        let [b, c, h, w] = feat0.dims();
        let style = nn::linear(p, "final_linear", feat0.clone().reshape([b, c * h * w]))?;
        let nsf = style.dims()[1] / (self.log_size * 2 - 2);
        let latent = style.reshape([b, self.log_size * 2 - 2, nsf]);
        let lat = |i: usize| latent.clone().slice([0..b, i..i + 1, 0..nsf]).reshape([b, nsf]);
        let mut conditions = vec![];
        let mut feat = feat0;
        for i in 0..n {
            feat = resblock(p, &format!("conv_body_up.{i}"), feat + skips[i].clone(), true)?;
            for k in ["condition_scale", "condition_shift"] {
                let c = lrelu(nn::conv(p, &format!("{k}.{i}.0"), feat.clone(), 1, 1)?);
                conditions.push(nn::conv(p, &format!("{k}.{i}.2"), c, 1, 1)?);
            }
        }
        // StyleGAN2GeneratorCSFT
        let d = "stylegan_decoder";
        let ci = p.get::<4>(&format!("{d}.constant_input.weight"))?;
        let [_, cc, ch, cw] = ci.dims();
        let out = ci.expand([b, cc, ch, cw]);
        let mut out = style_conv(p, &format!("{d}.style_conv1"), out, lat(0), false)?;
        let mut skip = to_rgb(p, &format!("{d}.to_rgb1"), out.clone(), lat(1), None)?;
        let mut i = 1;
        for j in 0..n {
            out = style_conv(p, &format!("{d}.style_convs.{}", 2 * j), out, lat(i), true)?;
            if i < conditions.len() {
                let [bb, oc, hh, ww] = out.dims();
                let (same, sft) = (out.clone().slice([0..bb, 0..oc / 2, 0..hh, 0..ww]), out.slice([0..bb, oc / 2..oc, 0..hh, 0..ww]));
                out = Tensor::cat(vec![same, sft * conditions[i - 1].clone() + conditions[i].clone()], 1);
            }
            out = style_conv(p, &format!("{d}.style_convs.{}", 2 * j + 1), out, lat(i + 1), false)?;
            skip = to_rgb(p, &format!("{d}.to_rgbs.{j}"), out.clone(), lat(i + 2), Some(skip))?;
            i += 2;
        }
        Ok(skip)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let mut d = Desc::sr(1, 3, 3, vec![]);
    d.purpose = "FaceSR";
    d.supports_half = false;
    d.size_req = SizeReq::new(512, 1, false);
    Ok(ModelDescriptor::new("GFPGAN", "GFPGAN", d, Box::new(Gfpgan { log_size: 9 }), sd))
}
