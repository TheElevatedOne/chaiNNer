//! Real-CUGAN (UpCunet 2x/3x/4x and 2x fast).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::{relu, sigmoid};

use super::util::dim;
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    X2,
    X3,
    X4,
    Fast,
}

struct Cugan {
    kind: Kind,
    pro: bool,
}

fn lrelu(x: Tensor<4>) -> Tensor<4> {
    nn::leaky(x, 0.1)
}

fn unet_conv(p: &Params, pre: &str, x: Tensor<4>, se: bool) -> Result<Tensor<4>> {
    let z = lrelu(nn::conv(p, &format!("{pre}.conv.0"), x, 1, 0)?);
    let z = lrelu(nn::conv(p, &format!("{pre}.conv.2"), z, 1, 0)?);
    if !se {
        return Ok(z);
    }
    let m = z.clone().mean_dim(2).mean_dim(3);
    let m = relu(nn::conv(p, &format!("{pre}.seblock.conv1"), m, 1, 0)?);
    let m = sigmoid(nn::conv(p, &format!("{pre}.seblock.conv2"), m, 1, 0)?);
    Ok(z * m)
}

/// UNet1 / UNet1x3 (deconv bottom: k4 s2 p3, or k5 s3 p2).
fn unet1(p: &Params, x: Tensor<4>, x3: bool) -> Result<Tensor<4>> {
    let x1 = unet_conv(p, "unet1.conv1", x, false)?;
    let x2 = lrelu(nn::conv(p, "unet1.conv1_down", x1.clone(), 2, 0)?);
    let x1 = nn::crop(x1, 4);
    let x2 = unet_conv(p, "unet1.conv2", x2, true)?;
    let x2 = lrelu(nn::conv_t(p, "unet1.conv2_up", x2, 2, 0)?);
    let x3t = lrelu(nn::conv(p, "unet1.conv3", x1 + x2, 1, 0)?);
    if x3 { nn::conv_t(p, "unet1.conv_bottom", x3t, 3, 2) } else { nn::conv_t(p, "unet1.conv_bottom", x3t, 2, 3) }
}

fn unet2(p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
    let x1 = unet_conv(p, "unet2.conv1", x, false)?;
    let x2 = lrelu(nn::conv(p, "unet2.conv1_down", x1.clone(), 2, 0)?);
    let x1 = nn::crop(x1, 16);
    let x2 = unet_conv(p, "unet2.conv2", x2, true)?;
    let x3 = lrelu(nn::conv(p, "unet2.conv2_down", x2.clone(), 2, 0)?);
    let x2 = nn::crop(x2, 4);
    let x3 = unet_conv(p, "unet2.conv3", x3, true)?;
    let x3 = lrelu(nn::conv_t(p, "unet2.conv3_up", x3, 2, 0)?);
    let x4 = unet_conv(p, "unet2.conv4", x2 + x3, true)?;
    let x4 = lrelu(nn::conv_t(p, "unet2.conv4_up", x4, 2, 0)?);
    let x5 = lrelu(nn::conv(p, "unet2.conv5", x1 + x4, 1, 0)?);
    nn::conv(p, "unet2.conv_bottom", x5, 1, 0)
}

impl Network for Cugan {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h0, w0] = x.dims();
        let x = if self.pro { x * 0.7 + 0.15 } else { x };
        let x00 = x.clone();
        let (m, pad, s) = match self.kind {
            Kind::X2 => (2, 18, 2),
            Kind::X3 => (4, 14, 3),
            Kind::X4 => (2, 19, 4),
            Kind::Fast => (2, 38, 2),
        };
        let ph = ((h0 - 1) / m + 1) * m;
        let pw = ((w0 - 1) / m + 1) * m;
        let mut x = nn::pad_reflect4(x, pad, pad + pw - w0, pad, pad + ph - h0);
        if self.kind == Kind::Fast {
            x = nn::pixel_unshuffle(x, 2);
        }
        let x = unet1(p, x, self.kind == Kind::X3)?;
        let x0 = unet2(p, x.clone())?;
        let mut x = x0 + nn::crop(x, 20);
        if matches!(self.kind, Kind::X4 | Kind::Fast) {
            x = nn::pixel_shuffle(nn::crop(nn::conv(p, "conv_final", x, 1, 0)?, 1), 2);
        }
        let [n, c, _, _] = x.dims();
        x = x.slice([0..n, 0..c, 0..h0 * s, 0..w0 * s]);
        if matches!(self.kind, Kind::X4 | Kind::Fast) {
            x = x + nn::upsample_nearest(x00, s);
        }
        Ok(if self.pro { (x - 0.15) / 0.7 } else { x })
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let pro = sd.contains("pro");
    let mut tags = vec![];
    if pro {
        tags.push("pro".to_string());
    }
    let mut in_ch = dim(&sd, "unet1.conv1.conv.0.weight", 1)?;
    let mut size_req = SizeReq::new(32, 1, false);
    let (kind, scale, out_ch) = if sd.contains("conv_final.weight") {
        let out = dim(&sd, "conv_final.weight", 0)? / 4;
        if out * 4 == in_ch {
            in_ch /= 4;
            size_req = SizeReq::new(40, 4, false);
            tags.push("fast".into());
            (Kind::Fast, 2, out)
        } else {
            (Kind::X4, 4, out)
        }
    } else if dim(&sd, "unet1.conv_bottom.weight", 2)? == 5 {
        (Kind::X3, 3, dim(&sd, "unet2.conv_bottom.weight", 0)?)
    } else {
        (Kind::X2, 2, dim(&sd, "unet2.conv_bottom.weight", 0)?)
    };
    let mut d = Desc::sr(scale, in_ch, out_ch, tags);
    d.purpose = "SR";
    d.size_req = size_req;
    Ok(ModelDescriptor::new("RealCUGAN", "RealCUGAN", d, Box::new(Cugan { kind, pro: pro && kind != Kind::Fast }), sd))
}
