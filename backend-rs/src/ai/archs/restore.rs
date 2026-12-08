//! Restoration / SR CNNs: NAFNet, MoSR, FBCNN.

use anyhow::{Result, bail};
use burn::tensor::Tensor;
use burn::tensor::activation::{relu, sigmoid, tanh};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

// ------------------------------------------------------------------ NAFNet

struct NafNet {
    enc: Vec<usize>,
    dec: Vec<usize>,
    middle: usize,
}

pub(super) fn naf_block(p: &Params, pre: &str, inp: Tensor<4>) -> Result<Tensor<4>> {
    let x = nn::layer_norm_c(p, &format!("{pre}.norm1"), inp.clone(), 1e-6)?;
    let x = nn::conv(p, &format!("{pre}.conv1"), x, 1, 0)?;
    let x = nn::conv_auto(p, &format!("{pre}.conv2"), x)?;
    let c = x.dims()[1] / 2;
    let x = nn::chans(x.clone(), 0, c) * nn::chans(x, c, 2 * c);
    let a = nn::conv(p, &format!("{pre}.sca.1"), x.clone().mean_dim(2).mean_dim(3), 1, 0)?;
    let x = nn::conv(p, &format!("{pre}.conv3"), x * a, 1, 0)?;
    let cc = inp.dims()[1];
    let y = inp + x * p.get::<4>(&format!("{pre}.beta"))?.reshape([1, cc, 1, 1]);
    let x = nn::conv(p, &format!("{pre}.conv4"), nn::layer_norm_c(p, &format!("{pre}.norm2"), y.clone(), 1e-6)?, 1, 0)?;
    let c = x.dims()[1] / 2;
    let x = nn::conv(p, &format!("{pre}.conv5"), nn::chans(x.clone(), 0, c) * nn::chans(x, c, 2 * c), 1, 0)?;
    Ok(y + x * p.get::<4>(&format!("{pre}.gamma"))?.reshape([1, cc, 1, 1]))
}

fn naf_seq(p: &Params, pre: &str, x: Tensor<4>, n: usize) -> Result<Tensor<4>> {
    let mut x = x;
    for i in 0..n {
        x = naf_block(p, &format!("{pre}.{i}"), x)?;
    }
    Ok(x)
}

impl Network for NafNet {
    fn forward(&self, p: &Params, inp: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = inp.dims();
        let m = 1 << self.enc.len();
        let inp = nn::pad_zero(inp, (m - w % m) % m, (m - h % m) % m);
        let mut x = nn::conv_same(p, "intro", inp.clone())?;
        let mut encs = vec![];
        for (i, &n) in self.enc.iter().enumerate() {
            x = naf_seq(p, &format!("encoders.{i}"), x, n)?;
            encs.push(x.clone());
            x = nn::conv(p, &format!("downs.{i}"), x, 2, 0)?;
        }
        x = naf_seq(p, "middle_blks", x, self.middle)?;
        for (i, &n) in self.dec.iter().enumerate() {
            x = nn::pixel_shuffle(nn::conv(p, &format!("ups.{i}.0"), x, 1, 0)?, 2);
            x = x + encs[encs.len() - 1 - i].clone();
            x = naf_seq(p, &format!("decoders.{i}"), x, n)?;
        }
        let x = nn::conv_same(p, "ending", x)? + inp;
        let [n, c, _, _] = x.dims();
        Ok(x.slice([0..n, 0..c, 0..h, 0..w]))
    }
}

pub fn load_nafnet(sd: StateDict) -> Result<ModelDescriptor> {
    let ch = dim(&sd, "intro.weight", 1)?;
    let width = dim(&sd, "intro.weight", 0)?;
    let middle = seq_len(&sd, "middle_blks");
    let enc = (0..seq_len(&sd, "encoders")).map(|i| seq_len(&sd, &format!("encoders.{i}"))).collect();
    let dec = (0..seq_len(&sd, "decoders")).map(|i| seq_len(&sd, &format!("decoders.{i}"))).collect();
    let mut d = Desc::sr(1, ch, ch, vec![format!("{width}w")]);
    d.supports_half = false;
    Ok(ModelDescriptor::new("NAFNet", "NAFNet", d, Box::new(NafNet { enc, dec, middle }), sd))
}

// ------------------------------------------------------------------ MoSR

#[derive(Clone, Copy)]
enum MoUp {
    Ps,
    Gps,
    Dys,
}

struct MoSr {
    n_block: usize,
    hidden: usize,
    conv_ch: usize,
    scale: usize,
    up: MoUp,
}

impl Network for MoSr {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let sc = nn::mish(nn::conv_same(p, "shortcut.block.0", x.clone())?);
        let sc = nn::mish(nn::conv_same(p, "shortcut.block.2", sc)?) + nn::conv(p, "shortcut.conv11", x.clone(), 1, 0)?;
        let mut g = nn::conv_same(p, "gblocks.0", x)?;
        for i in 1..=self.n_block {
            let pre = format!("gblocks.{i}");
            let n = nn::layer_norm_c(p, &format!("{pre}.norm"), g.clone(), 1e-6)?;
            let f = nn::conv_same(p, &format!("{pre}.fc1"), n)?;
            let hd = self.hidden;
            let gg = nn::chans(f.clone(), 0, hd);
            let ii = nn::chans(f.clone(), hd, 2 * hd - self.conv_ch);
            let cc = nn::conv_auto(p, &format!("{pre}.conv"), nn::chans(f, 2 * hd - self.conv_ch, 2 * hd))?;
            let y = nn::mish(nn::conv_same(p, &format!("{pre}.fc2"), nn::mish(gg) * Tensor::cat(vec![ii, cc], 1))?);
            g = y + (g - 0.5);
        }
        let b = self.n_block;
        let g = nn::mish(nn::conv_same(p, &format!("gblocks.{}", b + 1), g)?);
        let g = nn::mish(nn::conv_same(p, &format!("gblocks.{}", b + 3), g)?);
        let g = nn::conv(p, &format!("gblocks.{}", b + 5), g, 1, 0)?;
        let x = g + (sc - 0.5);
        match self.up {
            MoUp::Ps => Ok(nn::pixel_shuffle(nn::conv_same(p, "upsampler.0", x)?, self.scale)),
            MoUp::Gps => {
                let y = nn::conv_same(p, "upsampler.in_to_k", x)?;
                let [b, c, h, w] = y.dims();
                let y = y.reshape([b, 8, c / 8, h, w]).mean_dim(1).reshape([b, c / 8, h, w]);
                Ok(nn::pixel_shuffle(y, self.scale))
            }
            MoUp::Dys => nn::dysample(p, "upsampler", x, self.scale, 4, true),
        }
    }
}

pub fn load_mosr(sd: StateDict) -> Result<ModelDescriptor> {
    let n_block = seq_len(&sd, "gblocks") - 6;
    let in_ch = dim(&sd, "gblocks.0.weight", 1)?;
    let d0 = dim(&sd, "gblocks.0.weight", 0)?;
    let hidden = dim(&sd, "gblocks.1.fc1.weight", 0)? / 2;
    let conv_ch = dim(&sd, "gblocks.1.conv.weight", 0)?;
    let (up, out_ch, scale) = if sd.contains("upsampler.init_pos") {
        let s = ((dim(&sd, "upsampler.offset.weight", 0)? / 8) as f64).sqrt() as usize;
        (MoUp::Dys, dim(&sd, "upsampler.end_conv.weight", 0)?, s)
    } else if sd.contains("upsampler.in_to_k.weight") {
        (MoUp::Gps, in_ch, ((dim(&sd, "upsampler.in_to_k.weight", 0)? / 8 / in_ch) as f64).sqrt() as usize)
    } else {
        (MoUp::Ps, in_ch, ((dim(&sd, "upsampler.0.weight", 0)? / in_ch) as f64).sqrt() as usize)
    };
    let _ = d0;
    let mut d = Desc::sr(scale, in_ch, out_ch, vec![]);
    d.purpose = "SR";
    Ok(ModelDescriptor::new("MoSR", "MoSR", d, Box::new(MoSr { n_block, hidden, conv_ch, scale, up }), sd))
}

// ------------------------------------------------------------------ FBCNN

#[derive(Clone, Copy, PartialEq)]
enum FbUp {
    ConvT,
    UpConv,
    Ps,
}

struct Fbcnn {
    nb: usize,
    stride_down: bool,
    up: FbUp,
}

fn res(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let y = nn::conv_same(p, &format!("{pre}.res.2"), relu(nn::conv_same(p, &format!("{pre}.res.0"), x.clone())?))?;
    Ok(x + y)
}

impl Fbcnn {
    fn down(&self, p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
        let mut x = x;
        for i in 0..self.nb {
            x = res(p, &format!("{pre}.{i}"), x)?;
        }
        if self.stride_down {
            nn::conv(p, &format!("{pre}.{}", self.nb), x, 2, 0)
        } else {
            let x = burn::tensor::module::avg_pool2d(x, burn::tensor::ops::AvgPoolOptions::new([2, 2]).with_stride([2, 2]));
            nn::conv_same(p, &format!("{pre}.{}", self.nb + 1), x)
        }
    }

    fn up(&self, p: &Params, pre: &str, x: Tensor<4>, gamma: &Tensor<2>, beta: &Tensor<2>) -> Result<Tensor<4>> {
        let mut x = match self.up {
            FbUp::ConvT => nn::conv_t(p, &format!("{pre}.0"), x, 2, 0)?,
            FbUp::UpConv => nn::conv_same(p, &format!("{pre}.0.1"), nn::upsample_nearest(x, 2))?,
            FbUp::Ps => nn::pixel_shuffle(nn::conv_same(p, &format!("{pre}.0.0"), x)?, 2),
        };
        let [b, c] = gamma.dims();
        let g = gamma.clone().reshape([b, c, 1, 1]);
        let bt = beta.clone().reshape([b, c, 1, 1]);
        for i in 1..=self.nb {
            let r = format!("{pre}.{i}.res");
            let y = nn::conv_same(p, &format!("{r}.2"), relu(nn::conv_same(p, &format!("{r}.0"), x.clone())?))?;
            x = x + (g.clone() * y + bt.clone());
        }
        Ok(x)
    }
}

impl Network for Fbcnn {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let x = x.pad((0, (8 - w % 8) % 8, 0, (8 - h % 8) % 8), burn::tensor::ops::PadMode::Edge);
        let x1 = nn::conv_same(p, "m_head", x)?;
        let x2 = self.down(p, "m_down1", x1.clone())?;
        let x3 = self.down(p, "m_down2", x2.clone())?;
        let x4 = self.down(p, "m_down3", x3.clone())?;
        let mut x = x4.clone();
        for i in 0..self.nb {
            x = res(p, &format!("m_body_encoder.{i}"), x)?;
        }
        // quality factor prediction
        let mut q = x.clone();
        for i in 0..self.nb {
            q = res(p, &format!("qf_pred.{i}"), q)?;
        }
        let [b, c, _, _] = q.dims();
        let mut q: Tensor<2> = q.mean_dim(2).mean_dim(3).reshape([b, c]);
        let n = self.nb;
        q = relu(nn::linear(p, &format!("qf_pred.{}", n + 2), q)?);
        q = relu(nn::linear(p, &format!("qf_pred.{}", n + 4), q)?);
        q = sigmoid(nn::linear(p, &format!("qf_pred.{}", n + 6), q)?);
        let mut e = relu(nn::linear(p, "qf_embed.0", q)?);
        e = relu(nn::linear(p, "qf_embed.2", e)?);
        e = relu(nn::linear(p, "qf_embed.4", e)?);
        let gb = |k: usize| -> Result<(Tensor<2>, Tensor<2>)> {
            Ok((sigmoid(nn::linear(p, &format!("to_gamma_{k}.0"), e.clone())?), tanh(nn::linear(p, &format!("to_beta_{k}.0"), e.clone())?)))
        };
        for i in 0..self.nb {
            x = res(p, &format!("m_body_decoder.{i}"), x)?;
        }
        let (g3, b3) = gb(3)?;
        let (g2, b2) = gb(2)?;
        let (g1, b1) = gb(1)?;
        let x = self.up(p, "m_up3", x + x4, &g3, &b3)?;
        let x = self.up(p, "m_up2", x + x3, &g2, &b2)?;
        let x = self.up(p, "m_up1", x + x2, &g1, &b1)?;
        let x = nn::conv_same(p, "m_tail", x + x1)?;
        let [n, c, _, _] = x.dims();
        Ok(x.slice([0..n, 0..c, 0..h, 0..w]))
    }
}

pub fn load_fbcnn(sd: StateDict) -> Result<ModelDescriptor> {
    let in_nc = dim(&sd, "m_head.weight", 1)?;
    let out_nc = dim(&sd, "m_tail.weight", 0)?;
    let nb = seq_len(&sd, "m_body_encoder");
    let stride_down = sd.contains(&format!("m_down1.{nb}.weight"));
    let up = if sd.contains("m_up3.0.weight") {
        FbUp::ConvT
    } else if sd.contains("m_up3.0.1.weight") {
        FbUp::UpConv
    } else if sd.contains("m_up3.0.0.weight") {
        FbUp::Ps
    } else {
        bail!("Unable to detect upsample mode")
    };
    let d = Desc::sr(1, in_nc, out_nc, vec![]);
    Ok(ModelDescriptor::new("FBCNN", "FBCNN", d, Box::new(Fbcnn { nb, stride_down, up }), sd))
}

// ------------------------------------------------------------------ MoESR

/// spandrel's `UniUpsample` at `pre` (method index from its MetaUpsample buffer).
pub fn uni_upsample(p: &Params, pre: &str, x: Tensor<4>, method: usize, scale: usize, group: usize) -> Result<Tensor<4>> {
    let c = |i: usize, x: Tensor<4>| nn::conv_same(p, &format!("{pre}.{i}"), x);
    if scale == 1 || method == 0 {
        return c(0, x);
    }
    match method {
        1 => Ok(nn::pixel_shuffle(c(0, x)?, scale)),
        2 => {
            let mut x = nn::leaky(c(0, x)?, 0.01);
            let mut i = 2;
            if scale == 3 {
                x = nn::pixel_shuffle(c(2, x)?, 3);
                i = 4;
            } else {
                let mut s = scale;
                while s > 1 {
                    x = nn::pixel_shuffle(c(i, x)?, 2);
                    i += 2;
                    s /= 2;
                }
            }
            c(i, x)
        }
        3 => {
            if scale == 3 {
                let x = nn::leaky(nn::upsample_nearest(c(0, x)?, 3), 0.2);
                let x = nn::leaky(c(3, x)?, 0.2);
                return c(5, x);
            }
            let mut x = x;
            let n = (scale as f64).log2() as usize;
            for k in 0..n {
                x = nn::leaky(nn::upsample_nearest(c(3 * k, x)?, 2), 0.2);
            }
            let x = nn::leaky(c(3 * n, x)?, 0.2);
            c(3 * n + 2, x)
        }
        4 => nn::dysample(p, &format!("{pre}.0"), x, scale, group, true),
        m => bail!("Unknown upsampler {m}"),
    }
}

struct MoEsr {
    n_blocks: usize,
    n_block: usize,
    method: usize,
    scale: usize,
    group: usize,
}

fn gated_cnn(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let n = nn::layer_norm_c(p, &format!("{pre}.norm"), x.clone(), 1e-6)?;
    let f = nn::conv_same(p, &format!("{pre}.fc1"), n)?;
    let hidden = f.dims()[1] / 2;
    let cc = p.shape(&format!("{pre}.conv.dwconv_hw.weight")).map(|s| s[0]).unwrap_or(0);
    let conv_ch = p.shape(&format!("{pre}.fc2.weight")).map(|s| s[0]).unwrap_or(hidden); // dim
    let g = nn::chans(f.clone(), 0, hidden);
    let i = nn::chans(f.clone(), hidden, 2 * hidden - conv_ch);
    let c = nn::chans(f, 2 * hidden - conv_ch, 2 * hidden);
    // InceptionDWConv2d: identity | 3x3 | 1xk | kx1 on channel groups
    let idn = conv_ch - 3 * cc;
    let c = Tensor::cat(
        vec![
            nn::chans(c.clone(), 0, idn),
            nn::conv_auto(p, &format!("{pre}.conv.dwconv_hw"), nn::chans(c.clone(), idn, idn + cc))?,
            nn::conv_auto(p, &format!("{pre}.conv.dwconv_w"), nn::chans(c.clone(), idn + cc, idn + 2 * cc))?,
            nn::conv_auto(p, &format!("{pre}.conv.dwconv_h"), nn::chans(c, idn + 2 * cc, idn + 3 * cc))?,
        ],
        1,
    );
    let y = nn::mish(nn::conv_same(p, &format!("{pre}.fc2"), nn::mish(g) * Tensor::cat(vec![i, c], 1))?);
    let d = y.dims()[1];
    Ok(y * p.get::<4>(&format!("{pre}.gamma"))?.reshape([1, d, 1, 1]) + x)
}

impl Network for MoEsr {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let x = nn::pad_reflect(x, w % 2, h % 2);
        let x = nn::conv_same(p, "in_to_dim", x)?;
        let mut f = x.clone();
        for b in 0..self.n_blocks {
            let pre = format!("blocks.{b}");
            for i in 0..self.n_block {
                f = gated_cnn(p, &format!("{pre}.blocks.{i}"), f)?;
            }
            let o = nn::leaky(nn::pixel_unshuffle(nn::conv_same(p, &format!("{pre}.msg.down.0"), f.clone())?, 2), 0.1);
            let mut o = o;
            for g in 0..3 {
                o = gated_cnn(p, &format!("{pre}.msg.gated.{g}"), o)?;
            }
            f = nn::leaky(nn::pixel_shuffle(nn::conv_same(p, &format!("{pre}.msg.up.0"), o)?, 2), 0.1) + f;
        }
        let y = uni_upsample(p, "upscale", f + x, self.method, self.scale, self.group)?;
        let [n, c, _, _] = y.dims();
        Ok(y.slice([0..n, 0..c, 0..h * self.scale, 0..w * self.scale]))
    }
}

pub fn load_moesr(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "in_to_dim.weight", 1)?;
    let d0 = dim(&sd, "in_to_dim.weight", 0)?;
    let n_blocks = seq_len(&sd, "blocks");
    let n_block = seq_len(&sd, "blocks.0.blocks");
    let meta = &sd.map.get("upscale.MetaUpsample").ok_or_else(|| anyhow::anyhow!("missing upscale.MetaUpsample"))?.data;
    let (method, mut scale, out_ch, group) = (meta[1] as usize, meta[2] as usize, meta[4] as usize, meta[6] as usize);
    if method == 0 {
        scale = 1;
    }
    let names = ["conv", "pixelshuffledirect", "pixelshuffle", "nearest+conv", "dysample"];
    let tags = vec![format!("{d0}dim"), format!("{n_blocks}nbs"), format!("{n_block}nb"), names.get(method).unwrap_or(&"?").to_string()];
    let mut d = Desc::sr(scale, in_ch, out_ch, tags);
    d.size_req = crate::ai::model::SizeReq::new(2, 1, false);
    Ok(ModelDescriptor::new("MoESR", "MoESR", d, Box::new(MoEsr { n_blocks, n_block, method, scale, group }), sd))
}
