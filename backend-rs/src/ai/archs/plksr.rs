//! PLKSR and RealPLKSR (partial large kernel networks), with DySample.

use anyhow::{Result, bail};
use burn::tensor::Tensor;
use burn::tensor::activation::sigmoid;
use burn::tensor::ops::{GridSampleOptions, GridSamplePaddingMode, InterpolateMode};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

#[derive(Clone, Copy, PartialEq)]
enum Lk {
    Plk,
    Sparse,
    Rect,
}

struct Plksr {
    real: bool,
    n_blocks: usize,
    pdim: usize,
    lk: Lk,
    /// (kernel, dilation) of the SparsePLK sub convs
    sparse: Vec<(usize, usize)>,
    ccm: [usize; 2],
    use_ea: bool,
    layer_norm: bool,
    dysample: Option<(usize, bool)>,
    scale: usize,
}

fn same(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    nn::conv_same(p, name, x)
}

/// Conv with (possibly rectangular) kernel and same padding.
fn conv_rect(p: &Params, name: &str, x: Tensor<4>, dilation: usize) -> Result<Tensor<4>> {
    use burn::tensor::module::conv2d;
    use burn::tensor::ops::ConvOptions;
    let w = p.get::<4>(&format!("{name}.weight"))?;
    let [_, _, kh, kw] = w.dims();
    let b = p.opt::<1>(&format!("{name}.bias"))?;
    Ok(conv2d(x, w, b, ConvOptions::new([1, 1], [(kh / 2) * dilation, (kw / 2) * dilation], [dilation, dilation], 1)))
}

impl Plksr {
    fn block(&self, p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
        let skip = x.clone();
        let mut x = if self.layer_norm { nn::layer_norm_c(p, &format!("{pre}.layer_norm"), x, 1e-6)? } else { x };
        let mixer = if self.real { "channel_mixer" } else { "channe_mixer" };
        x = nn::conv(p, &format!("{pre}.{mixer}.0"), x, 1, self.ccm[0] / 2)?;
        x = if self.real { nn::mish(x) } else { nn::gelu(x) };
        x = nn::conv(p, &format!("{pre}.{mixer}.2"), x, 1, self.ccm[1] / 2)?;
        let c = x.dims()[1];
        let x1 = nn::chans(x.clone(), 0, self.pdim);
        let x2 = nn::chans(x, self.pdim, c);
        let y1 = match self.lk {
            Lk::Plk => same(p, &format!("{pre}.lk.conv"), x1)?,
            Lk::Rect => {
                conv_rect(p, &format!("{pre}.lk.mn_conv"), x1.clone(), 1)?
                    + conv_rect(p, &format!("{pre}.lk.nm_conv"), x1.clone(), 1)?
                    + conv_rect(p, &format!("{pre}.lk.nn_conv"), x1, 1)?
            }
            Lk::Sparse => {
                let mut out: Option<Tensor<4>> = None;
                for (i, (_, d)) in self.sparse.iter().enumerate() {
                    let y = conv_rect(p, &format!("{pre}.lk.convs.{i}"), x1.clone(), *d)?;
                    out = Some(match out {
                        Some(o) => o + y,
                        None => y,
                    });
                }
                out.unwrap()
            }
        };
        let mut x = Tensor::cat(vec![y1, x2], 1);
        if self.use_ea {
            x = x.clone() * sigmoid(same(p, &format!("{pre}.attn.f.0"), x)?);
        }
        x = nn::conv(p, &format!("{pre}.refine"), x, 1, 0)?;
        if self.real && !self.layer_norm {
            x = nn::group_norm(p, &format!("{pre}.norm"), x, 4, 1e-5)?;
        }
        Ok(x + skip)
    }

    fn dysample(&self, p: &Params, x: Tensor<4>, groups: usize, end_conv: bool) -> Result<Tensor<4>> {
        let s = self.scale;
        let [b, c, h, w] = x.dims();
        let dev = x.device();
        let init = p.get::<4>("to_img.init_pos")?;
        let offset = nn::conv(p, "to_img.offset", x.clone(), 1, 0)? * sigmoid(nn::conv(p, "to_img.scope", x.clone(), 1, 0)?) * 0.5 + init;
        let k = offset.dims()[1] / 2;
        let offset = offset.reshape([b, 2, k, h, w]);
        // coords[0] = x + 0.5 (along W), coords[1] = y + 0.5
        let cw = nn::floats((0..w).map(|i| i as f32 + 0.5).collect(), &dev, x.dtype());
        let ch = nn::floats((0..h).map(|i| i as f32 + 0.5).collect(), &dev, x.dtype());
        let cx = cw.reshape([1, 1, 1, 1, w]).expand([1, 1, 1, h, w]);
        let cy = ch.reshape([1, 1, 1, h, 1]).expand([1, 1, 1, h, w]);
        let coords = Tensor::cat(vec![cx, cy], 1);
        let norm = nn::floats(vec![w as f32, h as f32], &dev, x.dtype()).reshape([1, 2, 1, 1, 1]);
        let coords = (coords + offset) * 2.0 / norm - 1.0;
        let coords = nn::pixel_shuffle(coords.reshape([b, 2 * k, h, w]), s)
            .reshape([b, 2, k / (s * s), s * h, s * w])
            .permute([0, 2, 3, 4, 1])
            .reshape([b * groups, s * h, s * w, 2]);
        let opts = GridSampleOptions::new(InterpolateMode::Bilinear).with_padding_mode(GridSamplePaddingMode::Border).with_align_corners(false);
        let out = x.reshape([b * groups, c / groups, h, w]).grid_sample_2d(coords, opts).reshape([b, c, s * h, s * w]);
        if end_conv { nn::conv(p, "to_img.end_conv", out, 1, 0) } else { Ok(out) }
    }
}

impl Network for Plksr {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let rep = nn::repeat_interleave_c(x.clone(), self.scale * self.scale);
        let mut f = same(p, "feats.0", x)?;
        for i in 1..=self.n_blocks {
            f = self.block(p, &format!("feats.{i}"), f)?;
        }
        // RealPLKSR has a Dropout2d before the last conv
        let last = if self.real { self.n_blocks + 2 } else { self.n_blocks + 1 };
        let f = same(p, &format!("feats.{last}"), f)? + rep;
        match self.dysample {
            Some((groups, end)) => self.dysample(p, f, groups, end),
            None => Ok(nn::pixel_shuffle(f, self.scale)),
        }
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let d = dim(&sd, "feats.0.weight", 0)?;
    let total = seq_len(&sd, "feats");
    let scale = ((dim(&sd, &format!("feats.{}.weight", total - 1), 0)? / 3) as f64).sqrt() as usize;
    let use_ea = sd.contains("feats.1.attn.f.0.weight");
    let mut supports_half = true;
    let (net, n_blocks, kernel_size, more): (Plksr, usize, usize, Vec<String>);
    if sd.contains("feats.1.channe_mixer.0.weight") {
        n_blocks = total - 2;
        let m0 = dim(&sd, "feats.1.channe_mixer.0.weight", 2)?;
        let m2 = dim(&sd, "feats.1.channe_mixer.2.weight", 2)?;
        let ccm = match (m0, m2) {
            (3, 1) => "CCM",
            (3, 3) => "DCCM",
            (1, 3) => "ICCM",
            _ => bail!("Unknown CCM type"),
        };
        let mut ks = 17;
        let (lk, pdim) = if sd.contains("feats.1.lk.conv.weight") {
            ks = dim(&sd, "feats.1.lk.conv.weight", 2)?;
            (Lk::Plk, dim(&sd, "feats.1.lk.conv.weight", 0)?)
        } else if sd.contains("feats.1.lk.convs.0.weight") {
            (Lk::Sparse, dim(&sd, "feats.1.lk.convs.0.weight", 0)?)
        } else if sd.contains("feats.1.lk.mn_conv.weight") {
            ks = dim(&sd, "feats.1.lk.mn_conv.weight", 2)?;
            (Lk::Rect, dim(&sd, "feats.1.lk.mn_conv.weight", 0)?)
        } else {
            bail!("Unknown LK type")
        };
        let sparse = [(5, 1), (5, 2), (5, 3), (5, 4)].to_vec();
        net = Plksr {
            real: false,
            n_blocks,
            pdim,
            lk,
            sparse,
            ccm: [m0, m2],
            use_ea,
            layer_norm: false,
            dysample: None,
            scale,
        };
        kernel_size = ks;
        more = vec![ccm.into()];
    } else if sd.contains("feats.1.channel_mixer.0.weight") {
        n_blocks = total - 3;
        kernel_size = dim(&sd, "feats.1.lk.conv.weight", 2)?;
        let pdim = dim(&sd, "feats.1.lk.conv.weight", 0)?;
        let layer_norm = sd.contains("feats.1.layer_norm.bias");
        let dys = sd.contains("to_img.init_pos");
        let mut m = vec!["Real".to_string()];
        if dys {
            m.push("DySample".into());
        }
        if layer_norm {
            m.push("LayerNorm".into());
        } else {
            supports_half = false;
        }
        let groups = if scale % 2 != 0 { 3 } else { 4 };
        net = Plksr {
            real: true,
            n_blocks,
            pdim,
            lk: Lk::Plk,
            sparse: vec![],
            ccm: [3, 3],
            use_ea,
            layer_norm,
            dysample: dys.then_some((groups, scale != 1)),
            scale,
        };
        more = m;
    } else {
        bail!("Unknown model type")
    }
    let mut tags = vec![format!("{d}dim"), format!("{n_blocks}nb"), format!("{kernel_size}ks")];
    tags.extend(more);
    let mut desc = Desc::sr(scale, 3, 3, tags);
    desc.supports_half = supports_half;
    Ok(ModelDescriptor::new("PLKSR", "PLKSR", desc, Box::new(net), sd))
}
