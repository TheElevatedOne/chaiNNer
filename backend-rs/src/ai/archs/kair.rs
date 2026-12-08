//! KAIR models: DnCNN / FDnCNN and DRUNet.

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::relu;
use burn::tensor::module::avg_pool2d;
use burn::tensor::ops::AvgPoolOptions;

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

/// Runs a KAIR `sequential` from `pre.{from}` to `pre.{to-1}`: convs keep
/// their size, BatchNorms (eps 1e-4), and parameterless entries are ReLU.
fn run_seq(p: &Params, pre: &str, x: Tensor<4>, from: usize, to: usize) -> Result<Tensor<4>> {
    let mut x = x;
    for i in from..to {
        let k = format!("{pre}.{i}");
        x = if p.has(&format!("{k}.running_mean")) {
            nn::batch_norm(p, &k, x, 1e-4)?
        } else if p.has(&format!("{k}.weight")) {
            nn::conv_same(p, &k, x)?
        } else {
            relu(x)
        };
    }
    Ok(x)
}

/// Adds the FDnCNN / DRUNet noise level map (15/255).
fn with_noise(x: Tensor<4>) -> Tensor<4> {
    let [b, _, h, w] = x.dims();
    let n = Tensor::<4>::zeros([b, 1, h, w], &x.device()).cast(x.dtype()) + 15.0 / 255.0;
    Tensor::cat(vec![x, n], 1)
}

struct DnCnn {
    layers: usize,
    fd: bool,
}

impl Network for DnCnn {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        if self.fd {
            return run_seq(p, "model", with_noise(x), 0, self.layers);
        }
        let n = run_seq(p, "model", x.clone(), 0, self.layers)?;
        Ok(x - n)
    }
}

pub fn load_dncnn(sd: StateDict) -> Result<ModelDescriptor> {
    let mut in_nc = dim(&sd, "model.0.weight", 1)?;
    let nc = dim(&sd, "model.0.weight", 0)?;
    let layers = seq_len(&sd, "model");
    let out_nc = dim(&sd, &format!("model.{}.weight", layers - 1), 0)?;
    let nb = if sd.contains("model.3.weight") { (layers - 3) / 3 + 2 } else { (layers - 3) / 2 + 2 };
    let fd = in_nc != out_nc;
    let mut tags = vec![format!("{nc}nc"), format!("{nb}nb")];
    if fd {
        tags.insert(0, "FDnCNN".into());
        in_nc -= 1;
    }
    let mut d = Desc::sr(1, in_nc, out_nc, tags);
    d.supports_half = false;
    Ok(ModelDescriptor::new("DnCNN", "DnCNN", d, Box::new(DnCnn { layers, fd }), sd))
}

#[derive(Clone, Copy, PartialEq)]
enum Down {
    StrideConv,
    AvgPool,
}

#[derive(Clone, Copy, PartialEq)]
enum Up {
    UpConv,
    PixelShuffle,
    ConvTranspose,
}

struct DrUNet {
    nb: usize,
    down: Down,
    up: Up,
}

fn resblocks(p: &Params, pre: &str, x: Tensor<4>, from: usize, n: usize) -> Result<Tensor<4>> {
    let mut x = x;
    for i in from..from + n {
        let r = format!("{pre}.{i}.res");
        let y = nn::conv_same(p, &format!("{r}.2"), relu(nn::conv_same(p, &format!("{r}.0"), x.clone())?))?;
        x = x + y;
    }
    Ok(x)
}

impl DrUNet {
    fn down(&self, p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
        let x = resblocks(p, pre, x, 0, self.nb)?;
        match self.down {
            Down::StrideConv => nn::conv(p, &format!("{pre}.{}", self.nb), x, 2, 0),
            Down::AvgPool => {
                let x = avg_pool2d(x, AvgPoolOptions::new([2, 2]).with_stride([2, 2]));
                nn::conv_same(p, &format!("{pre}.{}", self.nb + 1), x)
            }
        }
    }

    fn up(&self, p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
        let (x, from) = match self.up {
            Up::ConvTranspose => (nn::conv_t(p, &format!("{pre}.0"), x, 2, 0)?, 1),
            Up::PixelShuffle => (nn::pixel_shuffle(nn::conv_same(p, &format!("{pre}.0"), x)?, 2), 2),
            Up::UpConv => (nn::conv_same(p, &format!("{pre}.1"), nn::upsample_nearest(x, 2))?, 2),
        };
        resblocks(p, pre, x, from, self.nb)
    }
}

impl Network for DrUNet {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let x1 = nn::conv_same(p, "m_head", with_noise(x))?;
        let x2 = self.down(p, "m_down1", x1.clone())?;
        let x3 = self.down(p, "m_down2", x2.clone())?;
        let x4 = self.down(p, "m_down3", x3.clone())?;
        let x = resblocks(p, "m_body", x4.clone(), 0, self.nb)?;
        let x = self.up(p, "m_up3", x + x4)?;
        let x = self.up(p, "m_up2", x + x3)?;
        let x = self.up(p, "m_up1", x + x2)?;
        nn::conv_same(p, "m_tail", x + x1)
    }
}

pub fn load_drunet(sd: StateDict) -> Result<ModelDescriptor> {
    let in_nc = dim(&sd, "m_head.weight", 1)?;
    let out_nc = dim(&sd, "m_tail.weight", 0)?;
    let nb = seq_len(&sd, "m_body");
    let down = if sd.contains(&format!("m_down1.{nb}.weight")) { Down::StrideConv } else { Down::AvgPool };
    let up = if sd.contains("m_up3.1.weight") {
        Up::UpConv
    } else if dim(&sd, "m_up3.0.weight", 2)? == 3 {
        Up::PixelShuffle
    } else {
        Up::ConvTranspose
    };
    let mut d = Desc::sr(1, in_nc - 1, out_nc, vec![format!("{nb}nb")]);
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 8, false);
    Ok(ModelDescriptor::new("DRUNet", "DRUNet", d, Box::new(DrUNet { nb, down, up }), sd))
}
