//! Layer helpers on Burn tensors, named after their PyTorch counterparts.

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation;
use burn::tensor::module;
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions};

use super::model::Params;

/// `nn.Conv2d` with the weights `{name}.weight` / `{name}.bias`.
pub fn conv(p: &Params, name: &str, x: Tensor<4>, stride: usize, padding: usize) -> Result<Tensor<4>> {
    conv_ext(p, name, x, stride, padding, 1, 1)
}

pub fn conv_ext(p: &Params, name: &str, x: Tensor<4>, stride: usize, padding: usize, dilation: usize, groups: usize) -> Result<Tensor<4>> {
    let w = p.get::<4>(&format!("{name}.weight"))?;
    let b = p.opt::<1>(&format!("{name}.bias"))?;
    Ok(module::conv2d(x, w, b, ConvOptions::new([stride, stride], [padding, padding], [dilation, dilation], groups)))
}

/// Same-padded stride-1 conv (padding = kernel/2).
pub fn conv_same(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let k = p.shape(&format!("{name}.weight")).map(|s| s[2]).unwrap_or(3);
    conv(p, name, x, 1, k / 2)
}

pub fn leaky(x: Tensor<4>, slope: f64) -> Tensor<4> {
    activation::leaky_relu(x, slope)
}

pub fn prelu(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    Ok(activation::prelu(x, p.get::<1>(&format!("{name}.weight"))?))
}

/// `nn.PixelShuffle(r)`.
pub fn pixel_shuffle(x: Tensor<4>, r: usize) -> Tensor<4> {
    if r == 1 {
        return x;
    }
    let [n, c, h, w] = x.dims();
    let oc = c / (r * r);
    x.reshape([n * oc, r, r, h * w])
        .reshape([n, oc, r, r, h, w])
        .permute([0, 1, 4, 2, 5, 3])
        .reshape([n, oc, h * r, w * r])
}

/// `torch.pixel_unshuffle(x, r)`.
pub fn pixel_unshuffle(x: Tensor<4>, r: usize) -> Tensor<4> {
    if r == 1 {
        return x;
    }
    let [n, c, h, w] = x.dims();
    x.reshape([n, c, h / r, r, w / r, r]).permute([0, 1, 3, 5, 2, 4]).reshape([n, c * r * r, h / r, w / r])
}

/// `F.interpolate(x, scale_factor=s, mode="nearest")` for integer s.
pub fn upsample_nearest(x: Tensor<4>, s: usize) -> Tensor<4> {
    let [_, _, h, w] = x.dims();
    module::interpolate(x, InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([h * s, w * s]))
}

/// Reflect padding on the right/bottom up to a multiple (`pad_to_multiple`).
pub fn pad_reflect(x: Tensor<4>, right: usize, bottom: usize) -> Tensor<4> {
    let [n, c, h, w] = x.dims();
    let mut x = x;
    if right > 0 {
        let cols: Vec<Tensor<4>> = (0..right).map(|i| x.clone().slice([0..n, 0..c, 0..h, (w - 2 - i)..(w - 1 - i)])).collect();
        x = Tensor::cat([vec![x], cols].concat(), 3);
    }
    let w2 = w + right;
    if bottom > 0 {
        let rows: Vec<Tensor<4>> = (0..bottom).map(|i| x.clone().slice([0..n, 0..c, (h - 2 - i)..(h - 1 - i), 0..w2])).collect();
        x = Tensor::cat([vec![x], rows].concat(), 2);
    }
    x
}

pub fn gelu<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    activation::gelu(x)
}

pub fn mish(x: Tensor<4>) -> Tensor<4> {
    activation::mish(x)
}

/// LayerNorm over the channel dim of NCHW (`x.mean(1)` style, biased variance).
pub fn layer_norm_c(p: &Params, name: &str, x: Tensor<4>, eps: f64) -> Result<Tensor<4>> {
    let c = x.dims()[1];
    let u = x.clone().mean_dim(1);
    let d = x - u;
    let s = d.clone().powi_scalar(2).mean_dim(1);
    let x = d / (s + eps).sqrt();
    let w = p.get::<1>(&format!("{name}.weight"))?.reshape([1, c, 1, 1]);
    let b = p.get::<1>(&format!("{name}.bias"))?.reshape([1, c, 1, 1]);
    Ok(x * w + b)
}

/// `nn.LayerNorm(dim)` over the last dim.
pub fn layer_norm<const D: usize>(p: &Params, name: &str, x: Tensor<D>, eps: f64) -> Result<Tensor<D>> {
    let c = x.dims()[D - 1];
    let u = x.clone().mean_dim(D - 1);
    let d = x - u;
    let s = d.clone().powi_scalar(2).mean_dim(D - 1);
    let x = d / (s + eps).sqrt();
    let mut shape = [1usize; D];
    shape[D - 1] = c;
    let w = p.get::<1>(&format!("{name}.weight"))?.reshape(shape);
    Ok(match p.opt::<1>(&format!("{name}.bias"))? {
        Some(b) => x * w + b.reshape(shape),
        None => x * w,
    })
}

/// `nn.GroupNorm(groups, c)`.
pub fn group_norm(p: &Params, name: &str, x: Tensor<4>, groups: usize, eps: f64) -> Result<Tensor<4>> {
    let [n, c, h, w] = x.dims();
    let g = x.reshape([n, groups, (c / groups) * h * w]);
    let u = g.clone().mean_dim(2);
    let d = g - u;
    let s = d.clone().powi_scalar(2).mean_dim(2);
    let x = (d / (s + eps).sqrt()).reshape([n, c, h, w]);
    let wt = p.get::<1>(&format!("{name}.weight"))?.reshape([1, c, 1, 1]);
    let b = p.get::<1>(&format!("{name}.bias"))?.reshape([1, c, 1, 1]);
    Ok(x * wt + b)
}

/// `nn.Linear` on the last dim.
pub fn linear<const D: usize>(p: &Params, name: &str, x: Tensor<D>) -> Result<Tensor<D>> {
    let w = p.get::<2>(&format!("{name}.weight"))?; // [out, in]
    let dims = x.dims();
    let (o, i) = (w.dims()[0], w.dims()[1]);
    let rows: usize = dims[..D - 1].iter().product();
    let y = x.reshape([rows, i]).matmul(w.transpose());
    let y = match p.opt::<1>(&format!("{name}.bias"))? {
        Some(b) => y + b.reshape([1, o]),
        None => y,
    };
    let mut out = dims;
    out[D - 1] = o;
    Ok(y.reshape(out))
}

/// `torch.repeat_interleave(x, n, dim=1)`.
pub fn repeat_interleave_c(x: Tensor<4>, n: usize) -> Tensor<4> {
    let [b, c, h, w] = x.dims();
    x.reshape([b, c, 1, h * w]).repeat_dim(2, n).reshape([b, c * n, h, w])
}

/// Channels `a..b` of NCHW.
pub fn chans(x: Tensor<4>, a: usize, b: usize) -> Tensor<4> {
    let [n, _, h, w] = x.dims();
    x.slice([0..n, a..b, 0..h, 0..w])
}

/// A 1-D tensor from host values.
pub fn floats(v: Vec<f32>, device: &burn::tensor::Device, dtype: burn::tensor::DType) -> Tensor<1> {
    let n = v.len();
    Tensor::<1>::from_data(burn::tensor::TensorData::new(v, [n]), burn::tensor::TensorCreationOptions::new(device.clone()).with_dtype(dtype))
}

/// `nn.BatchNorm2d` in eval mode.
pub fn batch_norm(p: &Params, name: &str, x: Tensor<4>, eps: f64) -> Result<Tensor<4>> {
    let c = x.dims()[1];
    let g = |k: &str| p.get::<1>(&format!("{name}.{k}")).map(|t| t.reshape([1, c, 1, 1]));
    Ok((x - g("running_mean")?) / (g("running_var")? + eps).sqrt() * g("weight")? + g("bias")?)
}

/// Depthwise 3x3 conv (groups = channels), padding 1.
pub fn dwconv(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let c = x.dims()[1];
    let k = p.shape(&format!("{name}.weight")).map(|s| s[2]).unwrap_or(3);
    conv_ext(p, name, x, 1, k / 2, 1, c)
}

/// `F.normalize(x, dim=-1)`.
pub fn l2_normalize<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let n = x.clone().powi_scalar(2).sum_dim(D - 1).sqrt().clamp_min(1e-12);
    x / n
}

/// Zero padding on the right/bottom of NCHW.
pub fn pad_zero(x: Tensor<4>, right: usize, bottom: usize) -> Tensor<4> {
    if right == 0 && bottom == 0 {
        return x;
    }
    x.pad((0, right, 0, bottom), burn::tensor::ops::PadMode::Constant(0.0))
}

/// `F.pad(x, (l, r, t, b), "reflect")`.
pub fn pad_reflect4(x: Tensor<4>, l: usize, r: usize, t: usize, b: usize) -> Tensor<4> {
    x.pad((l, r, t, b), burn::tensor::ops::PadMode::Reflect)
}

/// `F.pad(x, (-n, -n, -n, -n))`: crop n from every side.
pub fn crop(x: Tensor<4>, n: usize) -> Tensor<4> {
    let [b, c, h, w] = x.dims();
    x.slice([0..b, 0..c, n..h - n, n..w - n])
}

/// `nn.ConvTranspose2d` with `{name}.weight` / `{name}.bias`.
pub fn conv_t(p: &Params, name: &str, x: Tensor<4>, stride: usize, padding: usize) -> Result<Tensor<4>> {
    use burn::tensor::ops::ConvTransposeOptions;
    let w = p.get::<4>(&format!("{name}.weight"))?;
    let b = p.opt::<1>(&format!("{name}.bias"))?;
    Ok(module::conv_transpose2d(x, w, b, ConvTransposeOptions::new([stride, stride], [padding, padding], [0, 0], [1, 1], 1)))
}

/// spandrel's `DySample` upsampler at `pre`.
pub fn dysample(p: &Params, pre: &str, x: Tensor<4>, s: usize, groups: usize, end_conv: bool) -> Result<Tensor<4>> {
    let [b, c, h, w] = x.dims();
    let dev = x.device();
    let init = p.get::<4>(&format!("{pre}.init_pos"))?;
    let offset = conv(p, &format!("{pre}.offset"), x.clone(), 1, 0)? * activation::sigmoid(conv(p, &format!("{pre}.scope"), x.clone(), 1, 0)?) * 0.5 + init;
    let k = offset.dims()[1] / 2;
    let offset = offset.reshape([b, 2, k, h, w]);
    // coords[0] = x + 0.5 (along W), coords[1] = y + 0.5
    let cw = floats((0..w).map(|i| i as f32 + 0.5).collect(), &dev, x.dtype());
    let ch = floats((0..h).map(|i| i as f32 + 0.5).collect(), &dev, x.dtype());
    let cx = cw.reshape([1, 1, 1, 1, w]).expand([1, 1, 1, h, w]);
    let cy = ch.reshape([1, 1, 1, h, 1]).expand([1, 1, 1, h, w]);
    let coords = Tensor::cat(vec![cx, cy], 1);
    let norm = floats(vec![w as f32, h as f32], &dev, x.dtype()).reshape([1, 2, 1, 1, 1]);
    let coords = (coords + offset) * 2.0 / norm - 1.0;
    let coords = pixel_shuffle(coords.reshape([b, 2 * k, h, w]), s)
        .reshape([b, 2, k / (s * s), s * h, s * w])
        .permute([0, 2, 3, 4, 1])
        .reshape([b * groups, s * h, s * w, 2]);
    let opts = burn::tensor::ops::GridSampleOptions::new(InterpolateMode::Bilinear).with_padding_mode(burn::tensor::ops::GridSamplePaddingMode::Border).with_align_corners(false);
    let out = x.reshape([b * groups, c / groups, h, w]).grid_sample_2d(coords, opts).reshape([b, c, s * h, s * w]);
    if end_conv { conv(p, &format!("{pre}.end_conv"), out, 1, 0) } else { Ok(out) }
}


/// Conv with same padding whose group count comes from the weight shape
/// (`in_channels / weight.shape[1]`), for depthwise / grouped convs.
pub fn conv_auto(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let s = p.shape(&format!("{name}.weight")).map(|s| s.to_vec()).unwrap_or_default();
    let groups = x.dims()[1] / s.get(1).copied().unwrap_or(1).max(1);
    let (kh, kw) = (s.get(2).copied().unwrap_or(1), s.get(3).copied().unwrap_or(1));
    let w = p.get::<4>(&format!("{name}.weight"))?;
    let b = p.opt::<1>(&format!("{name}.bias"))?;
    Ok(module::conv2d(x, w, b, ConvOptions::new([1, 1], [kh / 2, kw / 2], [1, 1], groups)))
}
