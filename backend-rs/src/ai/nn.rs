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
