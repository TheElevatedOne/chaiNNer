//! FFTformer. The 8x8 patch `rfft2`/`irfft2` pairs are exact real DFT matrices.

use std::f64::consts::PI;

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::module::interpolate;
use burn::tensor::ops::{InterpolateMode, InterpolateOptions};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

const P: usize = 8;
const K2: usize = P / 2 + 1;
const NF: usize = P * K2; // complex bins

struct Fft {
    blocks: [usize; 3],
    refine: usize,
}

/// (rfft2 as 64 -> [re | im] 80, irfft2 as 80 -> 64), both row-vector maps.
fn dft_mats(like: &Tensor<4>) -> (Tensor<2>, Tensor<2>) {
    let mut a = vec![0f32; P * P * 2 * NF];
    let mut b = vec![0f32; 2 * NF * P * P];
    for p1 in 0..P {
        for p2 in 0..P {
            let i = p1 * P + p2;
            for k1 in 0..P {
                for k2 in 0..K2 {
                    let f = k1 * K2 + k2;
                    let ang = 2.0 * PI * ((k1 * p1) as f64 + (k2 * p2) as f64) / P as f64;
                    a[i * 2 * NF + f] = ang.cos() as f32;
                    a[i * 2 * NF + NF + f] = (-ang.sin()) as f32;
                    let c = if k2 == 0 || k2 == P / 2 { 1.0 } else { 2.0 };
                    let s = c / (P * P) as f64;
                    b[f * P * P + i] = (s * ang.cos()) as f32;
                    b[(NF + f) * P * P + i] = (-s * ang.sin()) as f32;
                }
            }
        }
    }
    let dev = like.device();
    let mk = |v: Vec<f32>, r: usize, c: usize| Tensor::<2>::from_data(burn::tensor::TensorData::new(v, [r, c]), &dev).cast(like.dtype());
    (mk(a, P * P, 2 * NF), mk(b, 2 * NF, P * P))
}

/// b c H W -> b c (h w) 64
fn patches(x: Tensor<4>) -> Tensor<4> {
    let [b, c, h, w] = x.dims();
    x.reshape([b, c, h / P, P, w / P, P]).permute([0, 1, 2, 4, 3, 5]).reshape([b, c, (h / P) * (w / P), P * P])
}

fn unpatches(x: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
    let [b, c, _, _] = x.dims();
    x.reshape([b, c, h / P, w / P, P, P]).permute([0, 1, 2, 4, 3, 5]).reshape([b, c, h, w])
}

fn rfft(x: Tensor<4>, a: &Tensor<2>) -> Tensor<4> {
    let [b, c, n, _] = x.dims();
    x.reshape([b * c * n, P * P]).matmul(a.clone()).reshape([b, c, n, 2 * NF])
}

fn irfft(x: Tensor<4>, m: &Tensor<2>) -> Tensor<4> {
    let [b, c, n, _] = x.dims();
    x.reshape([b * c * n, 2 * NF]).matmul(m.clone()).reshape([b, c, n, P * P])
}

fn re_im(x: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
    let [b, c, n, _] = x.dims();
    (x.clone().slice([0..b, 0..c, 0..n, 0..NF]), x.slice([0..b, 0..c, 0..n, NF..2 * NF]))
}

fn dffn(p: &Params, pre: &str, x: Tensor<4>, m: &(Tensor<2>, Tensor<2>)) -> Result<Tensor<4>> {
    let x = nn::conv(p, &format!("{pre}.project_in"), x, 1, 0)?;
    let [_, c, h, w] = x.dims();
    let wt = p.get::<5>(&format!("{pre}.fft"))?.reshape([1, c, 1, NF]);
    let wt = Tensor::cat(vec![wt.clone(), wt], 3);
    let x = unpatches(irfft(rfft(patches(x), &m.0) * wt, &m.1), h, w);
    let x = nn::conv_auto(p, &format!("{pre}.dwconv"), x)?;
    let hc = c / 2;
    let x = nn::gelu(nn::chans(x.clone(), 0, hc)) * nn::chans(x, hc, c);
    nn::conv(p, &format!("{pre}.project_out"), x, 1, 0)
}

fn fsas(p: &Params, pre: &str, x: Tensor<4>, m: &(Tensor<2>, Tensor<2>)) -> Result<Tensor<4>> {
    let hdn = nn::conv_auto(p, &format!("{pre}.to_hidden_dw"), nn::conv(p, &format!("{pre}.to_hidden"), x, 1, 0)?)?;
    let [_, c3, h, w] = hdn.dims();
    let c = c3 / 3;
    let (qr, qi) = re_im(rfft(patches(nn::chans(hdn.clone(), 0, c)), &m.0));
    let (kr, ki) = re_im(rfft(patches(nn::chans(hdn.clone(), c, 2 * c)), &m.0));
    let prod = Tensor::cat(vec![qr.clone() * kr.clone() - qi.clone() * ki.clone(), qr * ki + qi * kr], 3);
    let out = unpatches(irfft(prod, &m.1), h, w);
    let out = nn::layer_norm_c(p, &format!("{pre}.norm.body"), out, 1e-5)?;
    nn::conv(p, &format!("{pre}.project_out"), nn::chans(hdn, 2 * c, 3 * c) * out, 1, 0)
}

fn block(p: &Params, pre: &str, x: Tensor<4>, att: bool, m: &(Tensor<2>, Tensor<2>)) -> Result<Tensor<4>> {
    let x = if att { x.clone() + fsas(p, &format!("{pre}.attn"), nn::layer_norm_c(p, &format!("{pre}.norm1.body"), x, 1e-5)?, m)? } else { x };
    Ok(x.clone() + dffn(p, &format!("{pre}.ffn"), nn::layer_norm_c(p, &format!("{pre}.norm2.body"), x, 1e-5)?, m)?)
}

fn seq(p: &Params, pre: &str, x: Tensor<4>, n: usize, att: bool, m: &(Tensor<2>, Tensor<2>)) -> Result<Tensor<4>> {
    let mut x = x;
    for i in 0..n {
        x = block(p, &format!("{pre}.{i}"), x, att, m)?;
    }
    Ok(x)
}

fn resample(p: &Params, pre: &str, x: Tensor<4>, up: bool) -> Result<Tensor<4>> {
    let [_, _, h, w] = x.dims();
    let (h2, w2) = if up { (h * 2, w * 2) } else { (h / 2, w / 2) };
    let x = interpolate(x, InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false).with_output_size([h2, w2]));
    nn::conv(p, &format!("{pre}.body.1"), x, 1, 1)
}

fn fuse(p: &Params, pre: &str, enc: Tensor<4>, dnc: Tensor<4>, m: &(Tensor<2>, Tensor<2>)) -> Result<Tensor<4>> {
    let x = nn::conv(p, &format!("{pre}.conv"), Tensor::cat(vec![enc, dnc], 1), 1, 0)?;
    let x = block(p, &format!("{pre}.att_channel"), x, false, m)?;
    let x = nn::conv(p, &format!("{pre}.conv2"), x, 1, 0)?;
    let c = x.dims()[1] / 2;
    Ok(nn::chans(x.clone(), 0, c) + nn::chans(x, c, 2 * c))
}

impl Network for Fft {
    fn forward(&self, p: &Params, inp: Tensor<4>) -> Result<Tensor<4>> {
        let m = dft_mats(&inp);
        let [n1, n2, n3] = self.blocks;
        let e1 = seq(p, "encoder_level1", nn::conv(p, "patch_embed.proj", inp.clone(), 1, 1)?, n1, false, &m)?;
        let e2 = seq(p, "encoder_level2", resample(p, "down1_2", e1.clone(), false)?, n2, false, &m)?;
        let e3 = seq(p, "encoder_level3", resample(p, "down2_3", e2.clone(), false)?, n3, false, &m)?;
        let d3 = seq(p, "decoder_level3", e3, n3, true, &m)?;
        let d2 = fuse(p, "fuse2", resample(p, "up3_2", d3, true)?, e2, &m)?;
        let d2 = seq(p, "decoder_level2", d2, n2, true, &m)?;
        let d1 = fuse(p, "fuse1", resample(p, "up2_1", d2, true)?, e1, &m)?;
        let d1 = seq(p, "decoder_level1", d1, n1, true, &m)?;
        let d1 = seq(p, "refinement", d1, self.refine, true, &m)?;
        Ok(nn::conv(p, "output", d1, 1, 1)? + inp)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "patch_embed.proj.weight", 1)?;
    let out_ch = dim(&sd, "output.weight", 0)?;
    let d0 = dim(&sd, "patch_embed.proj.weight", 0)?;
    let blocks = [seq_len(&sd, "encoder_level1"), seq_len(&sd, "encoder_level2"), seq_len(&sd, "encoder_level3")];
    let refine = seq_len(&sd, "refinement");
    let mut d = Desc::sr(1, in_ch, out_ch, vec![format!("{d0}dim")]);
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 32, false);
    Ok(ModelDescriptor::new("FFTformer", "FFTformer", d, Box::new(Fft { blocks, refine }), sd))
}
