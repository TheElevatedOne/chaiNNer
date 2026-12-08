//! DDColor colorization: ConvNeXt encoder, pixel-shuffle U-Net decoder and a
//! query-based color decoder; spandrel's call converts through Lab.

use anyhow::{Result, bail};
use burn::tensor::activation::{gelu, relu, softmax};
use burn::tensor::module::{avg_pool2d, interpolate};
use burn::tensor::ops::{AvgPoolOptions, InterpolateMode, InterpolateOptions, PadMode};
use burn::tensor::{Tensor, TensorCreationOptions, TensorData};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, Tiling};
use crate::ai::nn;
use crate::ai::statedict::{RawTensor, StateDict};

fn bilinear(x: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
    interpolate(x, InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false).with_output_size([h, w]))
}

// ------------------------------------------------------------------ color

fn chan(x: &Tensor<4>, c: usize) -> Tensor<4> {
    let [b, _, h, w] = x.dims();
    x.clone().slice([0..b, c..c + 1, 0..h, 0..w])
}

fn linear_rgb_to_lab(x: Tensor<4>) -> Tensor<4> {
    let (r, g, b) = (chan(&x, 0), chan(&x, 1), chan(&x, 2));
    let xx = (r.clone() * 0.412453 + g.clone() * 0.357580 + b.clone() * 0.180423) / 0.95047;
    let yy = r.clone() * 0.212671 + g.clone() * 0.715160 + b.clone() * 0.072169;
    let zz = (r * 0.019334 + g * 0.119193 + b * 0.950227) / 1.08883;
    let f = |t: Tensor<4>| {
        let th = 0.008856;
        let power = t.clone().clamp_min(th).powf_scalar(1.0 / 3.0);
        let scale = t.clone() * 7.787 + 4.0 / 29.0;
        scale.mask_where(t.greater_elem(th), power)
    };
    let (fx, fy, fz) = (f(xx), f(yy), f(zz));
    let l = fy.clone() * 116.0 - 16.0;
    let a = (fx - fy.clone()) * 500.0;
    let bb = (fy - fz) * 200.0;
    Tensor::cat(vec![l, a, bb], 1)
}

fn lab_to_rgb(x: Tensor<4>) -> Tensor<4> {
    let (l, a, b) = (chan(&x, 0), chan(&x, 1), chan(&x, 2));
    let fy = (l + 16.0) / 116.0;
    let fx = a / 500.0 + fy.clone();
    let fz = (fy.clone() - b / 200.0).clamp_min(0.0);
    let inv = |t: Tensor<4>| {
        let power = t.clone().powi_scalar(3);
        let scale = (t.clone() - 4.0 / 29.0) / 7.787;
        scale.mask_where(t.greater_elem(0.2068966), power)
    };
    let xx = inv(fx) * 0.95047;
    let yy = inv(fy);
    let zz = inv(fz) * 1.08883;
    let r = xx.clone() * 3.2404813432005266 + yy.clone() * -1.5371515162713185 + zz.clone() * -0.4985363261688878;
    let g = xx.clone() * -0.9692549499965682 + yy.clone() * 1.8759900014898907 + zz.clone() * 0.0415559265582928;
    let bl = xx * 0.0556466391351772 + yy * -0.2040413383665112 + zz * 1.0573110696453443;
    Tensor::cat(vec![r, g, bl], 1).clamp(0.0, 1.0).powf_scalar(1.0 / 2.2)
}

// ------------------------------------------------------------------ layers

fn mha(p: &Params, pre: &str, q: Tensor<3>, k: Tensor<3>, v: Tensor<3>, heads: usize) -> Result<Tensor<3>> {
    let [b, nq, d] = q.dims();
    let nk = k.dims()[1];
    let w = p.get::<2>(&format!("{pre}.in_proj_weight"))?;
    let bias = p.get::<1>(&format!("{pre}.in_proj_bias"))?;
    let hd = d / heads;
    let proj = |x: Tensor<3>, i: usize, n: usize| {
        let wi = w.clone().slice([i * d..(i + 1) * d, 0..d]);
        let bi = bias.clone().slice([i * d..(i + 1) * d]).reshape([1, d]);
        (x.reshape([b * n, d]).matmul(wi.transpose()) + bi).reshape([b, n, heads, hd]).swap_dims(1, 2)
    };
    let q = proj(q, 0, nq) * (hd as f64).powf(-0.5);
    let k = proj(k, 1, nk);
    let v = proj(v, 2, nk);
    let o = softmax(q.matmul(k.swap_dims(2, 3)), 3).matmul(v).swap_dims(1, 2).reshape([b, nq, d]);
    nn::linear(p, &format!("{pre}.out_proj"), o)
}

fn ln3(p: &Params, name: &str, x: Tensor<3>) -> Result<Tensor<3>> {
    nn::layer_norm(p, name, x, 1e-5)
}

fn ffn(p: &Params, pre: &str, x: Tensor<3>) -> Result<Tensor<3>> {
    let y = nn::linear(p, &format!("{pre}.linear2"), relu(nn::linear(p, &format!("{pre}.linear1"), x.clone())?))?;
    Ok(x + y)
}

/// `PositionEmbeddingSine(128, normalize=True)` of an h x w map: (h*w, 256).
fn pos_embed(h: usize, w: usize, like: &Tensor<4>) -> Tensor<3> {
    let npf = 128;
    let scale = 2.0 * std::f32::consts::PI;
    let dim_t: Vec<f32> = (0..npf).map(|k| 10000f32.powf((2 * (k / 2)) as f32 / npf as f32)).collect();
    let mut v = vec![0f32; h * w * 2 * npf];
    for i in 0..h {
        for j in 0..w {
            let ye = (i + 1) as f32 / (h as f32 + 1e-6) * scale;
            let xe = (j + 1) as f32 / (w as f32 + 1e-6) * scale;
            let row = &mut v[(i * w + j) * 2 * npf..(i * w + j + 1) * 2 * npf];
            for k in 0..npf {
                let (py, px) = (ye / dim_t[k], xe / dim_t[k]);
                row[k] = if k % 2 == 0 { py.sin() } else { py.cos() };
                row[npf + k] = if k % 2 == 0 { px.sin() } else { px.cos() };
            }
        }
    }
    Tensor::<3>::from_data(TensorData::new(v, [1, h * w, 2 * npf]), TensorCreationOptions::new(like.device()).with_dtype(like.dtype()))
}

fn tokens(x: Tensor<4>) -> Tensor<3> {
    let [b, c, h, w] = x.dims();
    x.reshape([b, c, h * w]).swap_dims(1, 2)
}

/// `CustomPixelShuffle_ICNR` (blur): conv (+BN), ReLU, pixel shuffle, replicate pad + 2x2 average.
fn pixel_shuffle_icnr(p: &Params, pre: &str, x: Tensor<4>, scale: usize) -> Result<Tensor<4>> {
    let mut y = nn::conv(p, &format!("{pre}.conv.0"), x, 1, 0)?;
    if p.has(&format!("{pre}.conv.1.running_mean")) {
        y = nn::batch_norm(p, &format!("{pre}.conv.1"), y, 1e-5)?;
    }
    let y = nn::pixel_shuffle(relu(y), scale);
    let y = y.pad((1, 0, 1, 0), PadMode::Edge);
    Ok(avg_pool2d(y, AvgPoolOptions::new([2, 2]).with_stride([1, 1])))
}

fn unet_block(p: &Params, pre: &str, up_in: Tensor<4>, skip: Tensor<4>) -> Result<Tensor<4>> {
    let up = pixel_shuffle_icnr(p, &format!("{pre}.shuf"), up_in, 2)?;
    let s = nn::batch_norm(p, &format!("{pre}.bn"), skip, 1e-5)?;
    let x = relu(Tensor::cat(vec![up, s], 1));
    let x = relu(nn::conv(p, &format!("{pre}.conv.0"), x, 1, 1)?);
    nn::batch_norm(p, &format!("{pre}.conv.2"), x, 1e-5)
}

struct DDColor {
    out_nc: usize,
    depths: [usize; 4],
    multiscale: bool,
    scales: usize,
    layers: usize,
}

impl DDColor {
    fn net(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let c = x.dims()[1];
        let x = if c == 3 {
            (x - p.get::<4>("mean")?) / p.get::<4>("std")?
        } else {
            x
        };
        // ConvNeXt; the hooks capture norm0..3 of each stage
        let e = "encoder.arch";
        let mut h = x.clone();
        let mut hooks = vec![];
        for i in 0..4 {
            h = if i == 0 {
                nn::layer_norm_c(p, &format!("{e}.downsample_layers.0.1"), nn::conv(p, &format!("{e}.downsample_layers.0.0"), h, 4, 0)?, 1e-6)?
            } else {
                nn::conv(p, &format!("{e}.downsample_layers.{i}.1"), nn::layer_norm_c(p, &format!("{e}.downsample_layers.{i}.0"), h, 1e-6)?, 2, 0)?
            };
            for j in 0..self.depths[i] {
                let pre = format!("{e}.stages.{i}.{j}");
                let y = nn::conv_ext(p, &format!("{pre}.dwconv"), h.clone(), 1, 3, 1, h.dims()[1])?.permute([0, 2, 3, 1]);
                let y = nn::layer_norm(p, &format!("{pre}.norm"), y, 1e-6)?;
                let y = nn::linear(p, &format!("{pre}.pwconv2"), gelu(nn::linear(p, &format!("{pre}.pwconv1"), y)?))?;
                let y = y * p.get::<1>(&format!("{pre}.gamma"))?.reshape([1, 1, 1, h.dims()[1]]);
                h = h + y.permute([0, 3, 1, 2]);
            }
            hooks.push(nn::layer_norm_c(p, &format!("{e}.norm{i}"), h.clone(), 1e-6)?);
        }
        // U-Net decoder
        let d = "decoder";
        let out0 = unet_block(p, &format!("{d}.layers.0"), hooks[3].clone(), hooks[2].clone())?;
        let out1 = unet_block(p, &format!("{d}.layers.1"), out0.clone(), hooks[1].clone())?;
        let out2 = unet_block(p, &format!("{d}.layers.2"), out1.clone(), hooks[0].clone())?;
        let out3 = pixel_shuffle_icnr(p, &format!("{d}.last_shuf"), out2.clone(), 4)?;
        let cd = format!("{d}.color_decoder");
        let embed = if self.multiscale {
            let feats = [out0, out1, out2];
            let mut src = vec![];
            let mut pos = vec![];
            for (i, f) in feats.iter().enumerate().take(self.scales) {
                let [_, _, fh, fw] = f.dims();
                pos.push(pos_embed(fh, fw, f));
                let lvl = p.get::<2>(&format!("{cd}.level_embed.weight"))?;
                let ld = lvl.dims()[1];
                let lvl = lvl.slice([i..i + 1, 0..ld]).reshape([1, 1, ld]);
                src.push(tokens(nn::conv(p, &format!("{cd}.input_proj.{i}"), f.clone(), 1, 0)?) + lvl);
            }
            let b = src[0].dims()[0];
            let qe = p.get::<2>(&format!("{cd}.query_embed.weight"))?;
            let [nq, hd] = qe.dims();
            let qe = qe.reshape([1, nq, hd]).expand([b, nq, hd]);
            let mut out = p.get::<2>(&format!("{cd}.query_feat.weight"))?.reshape([1, nq, hd]).expand([b, nq, hd]);
            for i in 0..self.layers {
                let l = i % self.scales;
                let ca = format!("{cd}.transformer_cross_attention_layers.{i}");
                let t = mha(p, &format!("{ca}.multihead_attn"), out.clone() + qe.clone(), src[l].clone() + pos[l].clone(), src[l].clone(), 8)?;
                out = ln3(p, &format!("{ca}.norm"), out + t)?;
                let sa = format!("{cd}.transformer_self_attention_layers.{i}");
                let qk = out.clone() + qe.clone();
                let t = mha(p, &format!("{sa}.self_attn"), qk.clone(), qk, out.clone(), 8)?;
                out = ln3(p, &format!("{sa}.norm"), out + t)?;
                let fl = format!("{cd}.transformer_ffn_layers.{i}");
                out = ln3(p, &format!("{fl}.norm"), ffn(p, &fl, out)?)?;
            }
            let mut ce = ln3(p, &format!("{cd}.decoder_norm"), out)?;
            for k in 0..3 {
                ce = nn::linear(p, &format!("{cd}.color_embed.layers.{k}"), ce)?;
                if k < 2 {
                    ce = relu(ce);
                }
            }
            ce
        } else {
            let enc = hooks[3].clone();
            let [b, _, eh, ew] = enc.dims();
            let pos = pos_embed(eh, ew, &enc);
            let mem = tokens(nn::conv(p, &format!("{cd}.input_proj"), enc, 1, 0)?);
            let qe = p.get::<2>(&format!("{cd}.query_embed.weight"))?;
            let [nq, hd] = qe.dims();
            let qe = qe.reshape([1, nq, hd]).expand([b, nq, hd]);
            let mut out = qe.zeros_like();
            let t = format!("{cd}.transformer.decoder");
            let mut i = 0;
            while p.has(&format!("{t}.layers.{i}.norm1.weight")) {
                let pre = format!("{t}.layers.{i}");
                let qk = out.clone() + qe.clone();
                let a = mha(p, &format!("{pre}.self_attn"), qk.clone(), qk, out.clone(), 8)?;
                out = ln3(p, &format!("{pre}.norm1"), out + a)?;
                let a = mha(p, &format!("{pre}.multihead_attn"), out.clone() + qe.clone(), mem.clone() + pos.clone(), mem.clone(), 8)?;
                out = ln3(p, &format!("{pre}.norm2"), out + a)?;
                out = ln3(p, &format!("{pre}.norm3"), ffn(p, &pre, out)?)?;
                i += 1;
            }
            ln3(p, &format!("{t}.norm"), out)?
        };
        // einsum("bqc,bchw->bqhw")
        let [b, c, h, w] = out3.dims();
        let nq = embed.dims()[1];
        let col = embed.matmul(out3.reshape([b, c, h * w])).reshape([b, nq, h, w]);
        nn::conv(p, "refine_net.0.0", Tensor::cat(vec![col, x], 1), 1, 0)
    }
}

impl Network for DDColor {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        if self.out_nc != 2 {
            bail!("The call API for DDColor only supports 2 output channels");
        }
        let [b, c, h, w] = x.dims();
        if b != 1 || c != 1 {
            bail!("The call API for DDColor expected the input tensor to be of the shape (1, 1, H, W)");
        }
        let lin = x.powf_scalar(2.2);
        let rgb = Tensor::cat(vec![lin.clone(), lin.clone(), lin], 1);
        let orig_l = chan(&linear_rgb_to_lab(rgb.clone()), 0);
        let img = bilinear(rgb, 256, 256);
        let img_l = chan(&linear_rgb_to_lab(img), 0);
        let gray = lab_to_rgb(Tensor::cat(vec![img_l.clone(), img_l.zeros_like(), img_l.zeros_like()], 1));
        let ab = bilinear(self.net(p, gray)?, h, w);
        Ok(lab_to_rgb(Tensor::cat(vec![orig_l, ab], 1)))
    }
}

/// The effective weights of spectral- and weight-normalized convs (eval mode, stored u/v).
fn normalized_weights(sd: &StateDict) -> StateDict {
    let mut extra = StateDict::default();
    for k in &sd.keys {
        if let Some(pre) = k.strip_suffix(".weight_orig") {
            let (Some(w), Some(u), Some(v)) = (sd.map.get(k), sd.map.get(&format!("{pre}.weight_u")), sd.map.get(&format!("{pre}.weight_v"))) else {
                continue;
            };
            let rows = w.shape[0];
            let cols = w.data.len() / rows;
            let mut sigma = 0f64;
            for r in 0..rows {
                let wv: f64 = (0..cols).map(|c| w.data[r * cols + c] as f64 * v.data[c] as f64).sum();
                sigma += u.data[r] as f64 * wv;
            }
            let data = w.data.iter().map(|x| (*x as f64 / sigma) as f32).collect();
            extra.insert(format!("{pre}.weight"), RawTensor { shape: w.shape.clone(), data });
        } else if let Some(pre) = k.strip_suffix(".weight_g") {
            let (Some(g), Some(v)) = (sd.map.get(k), sd.map.get(&format!("{pre}.weight_v"))) else { continue };
            let rows = v.shape[0];
            let cols = v.data.len() / rows;
            let mut data = Vec::with_capacity(v.data.len());
            for r in 0..rows {
                let row = &v.data[r * cols..(r + 1) * cols];
                let n = row.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
                data.extend(row.iter().map(|x| (g.data[r] as f64 * *x as f64 / n) as f32));
            }
            extra.insert(format!("{pre}.weight"), RawTensor { shape: v.shape.clone(), data });
        }
    }
    extra
}

pub fn load(mut sd: StateDict) -> Result<ModelDescriptor> {
    sd.remove("encoder.arch.head_cls.weight");
    sd.remove("encoder.arch.head_cls.bias");
    let depths = [0, 1, 2, 3].map(|i| seq_len(&sd, &format!("encoder.arch.stages.{i}")));
    let dims = [0, 1, 2, 3].map(|i| dim(&sd, &format!("encoder.arch.stages.{i}.0.norm.weight"), 0).unwrap_or(0));
    let encoder = match (depths, dims) {
        ([3, 3, 9, 3], [96, 192, 384, 768]) => "convnext-t",
        ([3, 3, 27, 3], [96, 192, 384, 768]) => "convnext-s",
        ([3, 3, 27, 3], [128, 256, 512, 1024]) => "convnext-b",
        ([3, 3, 27, 3], [192, 384, 768, 1536]) => "convnext-l",
        _ => bail!("Unknown encoder architecture"),
    };
    let out_nc = dim(&sd, "refine_net.0.0.weight_orig", 0)?;
    let nq = dim(&sd, "refine_net.0.0.weight_orig", 1)? - 3;
    let (last_norm, nf) = if sd.contains("decoder.last_shuf.conv.1.weight") {
        ("Batch", dim(&sd, "decoder.last_shuf.conv.1.weight", 0)? / 8)
    } else if sd.contains("decoder.last_shuf.conv.0.weight_orig") {
        ("Spectral", dim(&sd, "decoder.last_shuf.conv.0.weight_orig", 0)? / 8)
    } else if sd.contains("decoder.last_shuf.conv.0.weight_g") {
        ("Weight", dim(&sd, "decoder.last_shuf.conv.0.weight_g", 0)? / 8)
    } else {
        bail!("Unknown last norm")
    };
    let multiscale = sd.contains("decoder.color_decoder.query_feat.weight");
    let (decoder, scales, layers) = if multiscale {
        (
            "MultiScaleColorDecoder",
            dim(&sd, "decoder.color_decoder.level_embed.weight", 0)?,
            seq_len(&sd, "decoder.color_decoder.transformer_self_attention_layers"),
        )
    } else {
        ("SingleColorDecoder", 3, 9)
    };
    let tags = vec![
        decoder.to_string(),
        last_norm.to_string(),
        encoder.to_string(),
        format!("{nf}nf"),
        format!("{nq}nq {scales}ns {layers}dl"),
    ];
    let mut d = Desc::sr(1, 1, 3, tags);
    d.purpose = "Restoration";
    d.supports_half = false;
    d.tiling = Tiling::Internal;
    let extra = normalized_weights(&sd);
    let mut m = ModelDescriptor::new("DDColor", "DDColor", d, Box::new(DDColor { out_nc, depths, multiscale, scales, layers }), sd);
    m.extra = extra;
    Ok(m)
}
