//! image (channels): combine/split channels, transparency, chroma key, fill alpha.

use anyhow::{Result, bail, ensure};
use glam::Vec4;
use image_core::Size;
use image_ops::fill_alpha::{FillMode, fill_alpha};

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::ops::cv;
use crate::value::{Args, Color, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:combine_rgba", combine_rgba);
    r.regular("chainner:image:merge_channels", merge_channels);
    r.regular("chainner:image:split_channels", split_channels);
    r.regular("chainner:image:merge_transparency", merge_transparency);
    r.regular("chainner:image:split_transparency", split_transparency);
    r.regular("chainner:image:chroma_key", chroma_key);
    r.regular("chainner:image:fill_alpha", fill_alpha_node);
}

/// An image or a colour input, as an image of the given size.
fn image_or_color(v: &Value, w: usize, h: usize) -> Option<Image> {
    match v {
        Value::Image(i) => Some((**i).clone()),
        Value::Color(c) => Some(c.to_image(w, h)),
        _ => None,
    }
}

fn first_size(values: &[&Value]) -> Option<(usize, usize)> {
    values.iter().find_map(|v| if let Value::Image(i) = v { Some((i.width, i.height)) } else { None })
}

fn combine_rgba(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let alpha = if a.is_none(3) { Value::Color(Color(vec![1.0])) } else { a.raw(3).clone() };
    let inputs = [a.raw(2), a.raw(1), a.raw(0), &alpha];
    let Some((w, h)) = first_size(&inputs) else {
        bail!("At least one channels must be an image, but all given channels are colors.");
    };
    let mut chans = Vec::new();
    for v in inputs {
        let img = image_or_color(v, w, h).ok_or_else(|| anyhow::anyhow!("missing channel"))?;
        ensure!(img.size() == (w, h), "All channel images must have the same resolution");
        chans.push(img.channel(0));
    }
    let refs: Vec<&Image> = chans.iter().collect();
    out([Value::image(Image::stack(&refs)?)])
}

fn merge_channels(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let first = a.image(0)?;
    let mut imgs = vec![first.clone()];
    for i in 1..4 {
        if let Some(img) = a.opt_image(i)? {
            ensure!(img.size() == first.size(), "All images to be merged must be the same resolution");
            imgs.push(img);
        }
    }
    let refs: Vec<&Image> = imgs.iter().map(|i| i.as_ref()).collect();
    let mut img = Image::stack(&refs)?;
    if img.channels == 2 {
        img = Image::stack(&[&img.channel(0), &img.channel(1), &img.channel(1)])?;
    } else if img.channels > 4 {
        img = img.map_px(4, |p, o| o.copy_from_slice(&p[..4]));
    }
    out([Value::image(img)])
}

fn split_channels(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let ones = Image::filled(img.width, img.height, &[1.0]);
    if img.channels == 1 {
        return out([Value::Image(img), Value::image(ones.clone()), Value::image(ones.clone()), Value::image(ones)]);
    }
    let c = img.channels.min(4);
    let mut chans: Vec<Image> = (0..c).map(|i| img.channel(i)).collect();
    while chans.len() < 4 {
        chans.push(ones.clone());
    }
    out([Value::image(chans[2].clone()), Value::image(chans[1].clone()), Value::image(chans[0].clone()), Value::image(chans[3].clone())])
}

fn merge_transparency(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let Some((w, h)) = first_size(&[a.raw(0), a.raw(1)]) else {
        bail!("At least one input must be an image, but both RGB and Alpha are colors.");
    };
    let rgb = image_or_color(a.raw(0), w, h).ok_or_else(|| anyhow::anyhow!("missing RGB"))?;
    let alpha = image_or_color(a.raw(1), w, h).ok_or_else(|| anyhow::anyhow!("missing alpha"))?;
    ensure!(rgb.size() == (w, h) && alpha.size() == (w, h), "All channel images must have the same resolution");
    let rgb = rgb.with_channels(3);
    out([Value::image(Image::stack(&[&rgb, &alpha])?)])
}

fn split_transparency(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    if img.channels == 3 {
        return out([Value::Image(img.clone()), Value::image(Image::filled(img.width, img.height, &[1.0]))]);
    }
    let img = img.with_channels(4);
    out([Value::image(img.with_channels(3)), Value::image(img.channel(3))])
}

/// Per-pixel colour distance to the key: `sum(|img - key|) / 3`.
fn key_diff(img: &Image, key: &Color) -> Result<Vec<f32>> {
    ensure!(key.channels() == img.channels || key.channels() == 1, "The key color must have the same number of channels as the image");
    let k = &key.0;
    Ok(img.data.chunks(img.channels).map(|p| p.iter().enumerate().map(|(i, v)| (v - k[i.min(k.len() - 1)]).abs()).sum::<f32>() / 3.0).collect())
}

fn chroma_key(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let key = a.color(1)?;
    let diff = key_diff(&img, &key)?;
    let (w, h) = img.size();
    if a.i64(2)? == 1 {
        let t = a.f32(3)? / 100.0;
        let alpha = Image::from_data(w, h, 1, diff.iter().map(|d| if *d > t { 1.0 } else { 0.0 }).collect())?;
        return out([Value::image(Image::stack(&[&img, &alpha])?)]);
    }
    let (tbg, tfg) = (a.f32(4)? / 100.0, a.f32(5)? / 100.0);
    let (cbg, cfg) = (a.usize(6)?, a.usize(7)?);
    let mask = |f: &dyn Fn(f32) -> bool| Image::from_data(w, h, 1, diff.iter().map(|d| if f(*d) { 255.0 } else { 0.0 }).collect());
    let mut bg = mask(&|d| d <= tbg)?;
    let mut fg = mask(&|d| d > tfg)?;
    if cbg > 0 {
        bg = cv::morph(&bg, &cv::structuring_element(2, 2 * cbg + 1, 2 * cbg + 1), false, 1);
    }
    if cfg > 0 {
        fg = cv::morph(&fg, &cv::structuring_element(2, 2 * cfg + 1, 2 * cfg + 1), false, 1);
    }
    let trimap: Vec<f32> =
        bg.data.iter().zip(&fg.data).map(|(b, f)| if *f > 128.0 { 1.0 } else if *b > 128.0 { 0.0 } else { 0.5 }).collect();
    if a.bool(8)? {
        let t = Image::from_data(w, h, 1, trimap)?;
        return out([Value::image(Image::stack(&[&img, &t])?)]);
    }
    let t: Vec<f64> = trimap.iter().map(|v| *v as f64).collect();
    out([Value::image(crate::ops::matting::matte(&img, &t)?)])
}

fn to_vec4(img: &Image) -> image_core::Image<Vec4> {
    image_core::Image::new(Size::new(img.width, img.height), img.data.chunks(4).map(|p| Vec4::new(p[0], p[1], p[2], p[3])).collect())
}

fn from_vec4(img: &image_core::Image<Vec4>) -> Image {
    let s = img.size();
    Image::from_data(s.width, s.height, 4, img.data().iter().flat_map(|p| p.to_array()).collect()).expect("size")
}

fn fill_alpha_node(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    ensure!(img.channels == 4, "The image must have an alpha channel");
    let alpha = img.channel(3);
    let mut v = to_vec4(&img);
    match a.i64(1)? {
        1 => {
            fill_alpha(&mut v, 0.05, FillMode::Fragment { iterations: 6, fragment_count: 5 }, None);
            fill_alpha(&mut v, 0.05, FillMode::ExtendColor { iterations: 100_000 }, None);
        }
        2 => fill_alpha(&mut v, 0.05, FillMode::ExtendColor { iterations: 100_000 }, None),
        _ => fill_alpha(&mut v, 0.05, FillMode::Nearest { min_radius: 100_000, anti_aliasing: true }, None),
    }
    let filled = from_vec4(&v);
    out([Value::image(filled.with_channels(3)), Value::image(alpha)])
}
