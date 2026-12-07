//! image (filters): blurs, sharpening, high pass, pixelate, morphology.

use anyhow::{Result, ensure};

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::ops::cv::{self, box_blur, fast_gaussian_blur, filter2d, morph, reflect101, sep_filter, structuring_element};
use crate::ops::pil;
use crate::util::round_half_even;
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:blur", blur);
    r.regular("chainner:image:gaussian_blur", |_, a| {
        let img = a.image(0)?;
        let (sx, sy) = (a.f64(1)?, a.f64(2)?);
        if sx == 0.0 && sy == 0.0 {
            return out([Value::Image(img)]);
        }
        out([Value::image(fast_gaussian_blur(&img, sx, sy))])
    });
    r.regular("chainner:image:median_blur", median);
    r.regular("chainner:image:sharpen", unsharp);
    r.regular("chainner:image:sharpen_hbf", high_boost);
    r.regular("chainner:image:high_pass", high_pass);
    r.regular("chainner:image:pixelate", pixelate);
    r.regular("chainner:image:dilate", |_, a| morph_node(a, true));
    r.regular("chainner:image:erode", |_, a| morph_node(a, false));
}

fn kernel_1d(r: f64) -> Vec<f32> {
    let mut k = vec![1f32; r.ceil() as usize * 2 + 1];
    let d = (r % 1.0) as f32;
    if d != 0.0 {
        let n = k.len();
        k[0] *= d;
        k[n - 1] *= d;
    }
    let s: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    k
}

fn blur(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let mut img = (*a.image(0)?).clone();
    let (mut rx, mut ry) = (a.f64(1)?, a.f64(2)?);
    if rx == 0.0 && ry == 0.0 {
        return out([Value::image(img)]);
    }
    if rx > 200.0 {
        rx = round_half_even(rx);
    }
    if ry > 200.0 {
        ry = round_half_even(ry);
    }
    let int = |v: f64| v.trunc() == v;
    if int(rx) && int(ry) {
        return out([Value::image(box_blur(&img, rx as usize * 2 + 1, ry as usize * 2 + 1, reflect101))]);
    }
    if rx >= 15.0 && int(rx) {
        img = box_blur(&img, rx as usize * 2 + 1, 1, reflect101);
        rx = 1.0;
    }
    if ry >= 15.0 && int(ry) {
        img = box_blur(&img, 1, ry as usize * 2 + 1, reflect101);
        ry = 1.0;
    }
    // filter2D with get_kernel_2d is the same separable kernel
    out([Value::image(sep_filter(&img, &kernel_1d(rx), &kernel_1d(ry), reflect101))])
}

fn median(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let r = a.usize(1)?;
    if r == 0 {
        return out([Value::Image(img)]);
    }
    let size = 2 * r + 1;
    if size <= 5 {
        return out([Value::image(cv::median_blur(&img, size))]);
    }
    // OpenCV needs uint8 for larger kernels
    let u = pil::from_u8(&pil::to_u8(&img));
    out([Value::image(cv::median_blur(&u, size))])
}

fn unsharp(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (radius, amount, threshold) = (a.f64(1)?, a.f32(2)?, a.f32(3)? / 100.0);
    if radius == 0.0 || amount == 0.0 {
        return out([Value::Image(img)]);
    }
    let blurred = fast_gaussian_blur(&img, radius, radius);
    let mut o = (*img).clone();
    for (v, b) in o.data.iter_mut().zip(&blurred.data) {
        *v = if threshold == 0.0 {
            *v * (amount + 1.0) + b * -amount
        } else {
            let d = *v - b;
            *v + d.signum() * if d == 0.0 { 0.0 } else { 1.0 } * (d.abs() - threshold).max(0.0) * amount
        };
    }
    out([Value::image(o)])
}

fn luminance(img: &Image) -> Vec<f64> {
    match img.channels {
        1 => img.data.iter().map(|v| *v as f64).collect(),
        2 => img.data.chunks(2).map(|p| p[0] as f64).collect(),
        c => img.data.chunks(c).map(|p| p[0] as f64 * 0.2126 + p[1] as f64 * 0.7152 + p[2] as f64 * 0.0722).collect(),
    }
}

/// chaiNNer's `cas_mix` (contrast adaptive sharpening mask).
fn cas_mix(img: &Image, sharpened: &Image, kernel: &[Vec<bool>], bias: f64) -> Image {
    let (w, h) = img.size();
    let l = luminance(img);
    let lf = Image::from_data(w, h, 1, l.iter().map(|v| *v as f32).collect()).expect("size");
    // erode/dilate on f64: compute directly
    let off: Vec<(isize, isize)> = (0..3).flat_map(|y| (0..3).map(move |x| (y, x))).filter(|(y, x)| kernel[*y][*x]).map(|(y, x)| (y as isize - 1, x as isize - 1)).collect();
    let _ = lf;
    let c = img.channels;
    let mut o = img.clone();
    for y in 0..h {
        for x in 0..w {
            let (mut mn, mut mx) = (f64::INFINITY, f64::NEG_INFINITY);
            for (dy, dx) in &off {
                let (sx, sy) = (x as isize + dx, y as isize + dy);
                if sx < 0 || sy < 0 || sx >= w as isize || sy >= h as isize {
                    continue;
                }
                let v = l[sy as usize * w + sx as usize];
                mn = mn.min(v);
                mx = mx.max(v);
            }
            let mut m = (1.0 - mx).min(mn) / (mx + 1e-8);
            if bias != 1.0 {
                m = m.powf(1.0 / bias);
            }
            let i = (y * w + x) * c;
            for k in 0..c {
                o.data[i + k] = (img.data[i + k] as f64 * (1.0 - m) + sharpened.data[i + k] as f64 * m) as f32;
            }
        }
    }
    o
}

fn high_boost(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let strong = a.i64(1)? == 1;
    let amount = a.f64(2)?;
    if amount == 0.0 {
        return out([Value::Image(img)]);
    }
    let mut k = vec![vec![0f64; 3]; 3];
    for y in 0..3 {
        for x in 0..3 {
            let id = if x == 1 && y == 1 { 1.0 } else { 0.0 };
            let nb = if strong { 1.0 / 9.0 } else if x == 1 || y == 1 { 1.0 / 5.0 } else { 0.0 };
            k[y][x] = (id - nb) * amount + id;
        }
    }
    let kf: Vec<Vec<f32>> = k.iter().map(|r| r.iter().map(|v| *v as f32).collect()).collect();
    let sharpened = filter2d(&img, &kf, reflect101);
    if a.bool(3)? {
        let el = structuring_element(if strong { 0 } else { 1 }, 3, 3);
        return out([Value::image(cas_mix(&img, &sharpened, &el, a.f64(4)?))]);
    }
    out([Value::image(sharpened)])
}

fn high_pass(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (rgb, alpha) = if img.channels > 3 { (img.with_channels(3), Some(img.channel(3))) } else { ((*img).clone(), None) };
    let blurred = if a.i64(1)? == 0 {
        fast_gaussian_blur(&rgb, a.f64(2)?, a.f64(2)?)
    } else {
        let b = a.opt_image(3)?.ok_or_else(|| anyhow::anyhow!("Expected a blurred image to be given."))?;
        (*b).clone()
    };
    ensure!(blurred.shape() == rgb.shape(), "Expected blurred image to have same shape as the input image.");
    let contrast = a.f32(4)?;
    let mut o = rgb.clone();
    for (v, b) in o.data.iter_mut().zip(&blurred.data) {
        *v = contrast * (*v - b) + 0.5;
    }
    let o = match alpha {
        Some(al) => Image::stack(&[&o, &al])?,
        None => o,
    };
    out([Value::image(o)])
}

fn pixelate(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (bx, by) = (a.usize(1)?, a.usize(2)?);
    let (w, h, c) = img.shape();
    let mut o = Image::new(w, h, c);
    for y0 in (0..h).step_by(by) {
        for x0 in (0..w).step_by(bx) {
            for ch in 0..c {
                // mean over rows of each column, then over columns (reflect-101 padding)
                let mut total = 0f32;
                for dx in 0..bx {
                    let sx = reflect101((x0 + dx) as isize, w);
                    let mut s = 0f32;
                    for dy in 0..by {
                        let sy = reflect101((y0 + dy) as isize, h);
                        s += img.px(sx, sy)[ch];
                    }
                    total += s / by as f32;
                }
                let m = total / bx as f32;
                for y in y0..(y0 + by).min(h) {
                    for x in x0..(x0 + bx).min(w) {
                        o.px_mut(x, y)[ch] = m;
                    }
                }
            }
        }
    }
    out([Value::image(o)])
}

fn morph_node(a: Args, dilate: bool) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (r, it) = (a.usize(2)?, a.usize(3)?);
    if r == 0 || it == 0 {
        return out([Value::Image(img)]);
    }
    let el = structuring_element(a.i64(1)?, 2 * r + 1, 2 * r + 1);
    out([Value::image(morph(&img, &el, dilate, it))])
}
