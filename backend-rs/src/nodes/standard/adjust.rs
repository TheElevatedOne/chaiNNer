//! image (adjustments): adjustments, arithmetic, gamma, threshold.

use anyhow::{Result, bail};
use rayon::prelude::*;

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::ops::cv;
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:brightness_and_contrast", brightness_and_contrast);
    r.regular("chainner:image:clamp", clamp);
    r.regular("chainner:image:color_levels", color_levels);
    r.regular("chainner:image:hue_and_saturation", hue_and_saturation);
    r.regular("chainner:image:invert", invert);
    r.regular("chainner:image:opacity", opacity);
    r.regular("chainner:image:stretch_contrast", stretch_contrast);
    r.regular("chainner:image:add", |_, a| {
        let add = a.f32(1)?;
        let img = a.image(0)?;
        out([Value::image(if add == 0.0 { (*img).clone() } else { img.map(|v| v + add / 100.0) })])
    });
    r.regular("chainner:image:divide", |_, a| {
        let d = a.f32(1)?;
        let img = a.image(0)?;
        let f = 1.0 / d;
        out([Value::image(if d == 1.0 { (*img).clone() } else { img.map(|v| v * f) })])
    });
    r.regular("chainner:image:multiply", |_, a| {
        let m = a.f32(1)?;
        let img = a.image(0)?;
        out([Value::image(if m == 1.0 { (*img).clone() } else { img.map(|v| v * m) })])
    });
    r.regular("chainner:image:premultiplied_alpha", premultiplied_alpha);
    r.regular("chainner:image:gamma", gamma);
    r.regular("chainner:image:log2lin", log2lin);
    r.regular("chainner:image:generate_threshold", generate_threshold);
    r.regular("chainner:image:threshold", threshold);
    r.regular("chainner:image:threshold_adaptive", threshold_adaptive);
}

/// Applies `f` to the colour channels and keeps alpha as is.
fn on_rgb(img: &Image, f: impl Fn(f32) -> f32 + Sync) -> Image {
    let c = img.channels;
    let k = c.min(3);
    let mut o = img.clone();
    o.data.par_chunks_mut(c).for_each(|p| p[..k].iter_mut().for_each(|v| *v = f(*v)));
    o
}

fn brightness_and_contrast(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let b = a.f64(1)? / 100.0;
    let c = a.f64(2)? / 100.0;
    if b == 0.0 && c == 0.0 {
        return out([Value::Image(img)]);
    }
    let max_c = 259.0 / 255.0;
    let factor = (max_c * (c + 1.0)) / (max_c - c);
    let add = factor * b + 0.5 * (1.0 - factor);
    let clip = add < 0.0 || factor + add > 1.0;
    let (factor, add) = (factor as f32, add as f32);
    let res = on_rgb(&img, |v| {
        let o = if factor == 1.0 { v + add } else { factor * v + add };
        if clip { o.clamp(0.0, 1.0) } else { o }
    });
    out([Value::image(res)])
}

fn clamp(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (min, max) = (a.f32(1)?, a.f32(2)?);
    if min <= 0.0 && max >= 1.0 {
        return out([Value::Image(img)]);
    }
    // np.clip(x, min, max) = min(max(x, min), max)
    out([Value::image(img.map(|v| v.max(min).min(max)))])
}

fn color_levels(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let c = img.channels;
    let (mut r, mut g, mut b) = (a.bool(1)?, a.bool(2)?, a.bool(3)?);
    let alpha = a.bool(4)?;
    if c == 1 {
        r = true;
        g = true;
        b = true;
    }
    let in_gamma = a.f32(7)?.max(0.001);
    let sel = [b, g, r, alpha];
    let params: Vec<[f32; 5]> = (0..c)
        .map(|i| {
            if c > 1 && !sel[i] {
                [0.0, 1.0, 1.0, 0.0, 1.0]
            } else {
                [a.f32(5).unwrap_or(0.0), a.f32(6).unwrap_or(1.0), in_gamma, a.f32(8).unwrap_or(0.0), a.f32(9).unwrap_or(1.0)]
            }
        })
        .collect();
    let mut o = (*img).clone();
    o.data.par_chunks_mut(c).for_each(|p| {
        for (v, [ib, iw, ig, ob, ow]) in p.iter_mut().zip(&params) {
            let x = ((*v - ib) / (iw - ib)).clamp(0.0, 1.0);
            *v = x.powf(1.0 / ig) * (ow - ob) + ob;
        }
    });
    out([Value::image(o)])
}

fn with_lightness(img: &Image, l: f32) -> Image {
    if l > 0.0 {
        img.map(|v| v * (1.0 - l) + l)
    } else if l < 0.0 {
        img.map(|v| v * (1.0 + l))
    } else {
        img.clone()
    }
}

fn hue_and_saturation(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let hue = a.f32(1)?;
    let sat = a.f32(2)? / 100.0;
    let light = a.f32(3)? / 100.0;
    if hue == 0.0 && sat == 0.0 && light == 0.0 {
        return out([Value::Image(img)]);
    }
    if img.channels == 1 {
        return out([Value::image(with_lightness(&img, light))]);
    }
    let (rgb, alpha) = img.split_alpha();
    let mut rgb = rgb;
    if hue != 0.0 || sat != 0.0 {
        let factor = 1.0 + sat;
        rgb = rgb.map_px(3, |p, o| {
            let [mut h, l, mut s] = cv::bgr_to_hls(p);
            if hue != 0.0 {
                h += hue;
                if h >= 360.0 {
                    h -= 360.0;
                }
                if h < 0.0 {
                    h += 360.0;
                }
            }
            if sat != 0.0 {
                s *= factor;
                if factor > 1.0 {
                    s = s.clamp(0.0, 1.0);
                }
            }
            o.copy_from_slice(&cv::hls_to_bgr(h, l, s));
        });
    }
    if light != 0.0 {
        rgb = with_lightness(&rgb, light);
    }
    out([Value::image(rgb.with_alpha(alpha.as_ref()))])
}

fn invert(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    out([Value::image(on_rgb(&img, |v| 1.0 - v))])
}

fn opacity(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let op = a.f32(1)?;
    if op == 100.0 && img.channels == 4 {
        return out([Value::Image(img)]);
    }
    let mut o = img.with_channels(4);
    let f = op / 100.0;
    o.data.par_chunks_mut(4).for_each(|p| p[3] *= f);
    out([Value::image(o)])
}

/// `np.percentile` with linear interpolation.
pub fn percentile(values: &[f32], q: f64) -> f64 {
    let mut v: Vec<f32> = values.to_vec();
    v.par_sort_unstable_by(|a, b| a.total_cmp(b));
    let pos = q / 100.0 * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let f = pos - lo as f64;
    v[lo] as f64 + (v[hi] as f64 - v[lo] as f64) * f
}

fn stretch(img: &Image, min: f64, max: f64) -> Result<Image> {
    if min > max {
        bail!("min must be less than max");
    }
    if min == max {
        return Ok(img.map(|v| v * 0.0));
    }
    let (min, d) = (min as f32, (max - min) as f32);
    Ok(img.map(|v| (v - min) / d))
}

fn stretch_contrast(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let mode = a.i64(1)?;
    let keep = a.bool(2)?;
    let pct = a.f64(3)?;
    let range_of = |data: &[f32]| -> Result<(f64, f64)> {
        Ok(match mode {
            0 => {
                let min = data.iter().copied().fold(f32::INFINITY, f32::min);
                let max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                (min as f64, max as f64)
            }
            1 => (percentile(data, pct), percentile(data, 100.0 - pct)),
            _ => {
                let (mn, mx) = (a.f64(4)?, a.f64(5)?);
                if mn > mx {
                    bail!("Minimum must be less than Maximum");
                }
                (mn / 255.0, mx / 255.0)
            }
        })
    };
    let (rgb, alpha) = img.split_alpha();
    let res = if keep || mode == 2 || rgb.channels == 1 {
        let (mn, mx) = range_of(&rgb.data)?;
        stretch(&rgb, mn, mx)?
    } else {
        let mut chans = Vec::new();
        for i in 0..rgb.channels {
            let ch = rgb.channel(i);
            let (mn, mx) = range_of(&ch.data)?;
            chans.push(stretch(&ch, mn, mx)?);
        }
        let refs: Vec<&Image> = chans.iter().collect();
        Image::stack(&refs)?
    };
    out([Value::image(res.with_alpha(alpha.as_ref()))])
}

fn premultiplied_alpha(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    if img.channels != 4 {
        bail!("The image must have an alpha channel");
    }
    let un = a.choice(1)? == "Premultiplied -> Straight";
    let mut o = (*img).clone();
    o.data.par_chunks_mut(4).for_each(|p| {
        let al = p[3];
        for v in &mut p[..3] {
            *v = if un { *v / al } else { *v * al };
        }
    });
    out([Value::image(o)])
}

fn gamma(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let mut g = a.f32(1)?;
    if g == 1.0 {
        return out([Value::Image(img)]);
    }
    if a.bool(2)? {
        g = 1.0 / g;
    }
    let mut nd = img.to_ndim();
    image_ops::gamma::gamma_ndim(&mut nd, g);
    out([Value::image(Image::from_ndim(&nd))])
}

fn log2lin(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (black, white, gamma) = (a.f64(1)?, a.f64(2)?, a.f64(3)?);
    let offset = 10f64.powf((black - white) * 0.002 / gamma);
    let gain = 1.0 / (1.0 - offset);
    let (offset, gain, white, k) = (offset as f32, gain as f32, white as f32, (0.002 / gamma) as f32);
    let res = if !a.bool(4)? {
        img.map(|v| gain * (10f32.powf((1023.0 * v - white) * k) - offset))
    } else {
        img.map(|v| ((v / gain + offset).log10() / k + white) / 1023.0)
    };
    out([Value::image(res)])
}

/// The mean over channels, as 8-bit (for Otsu/Triangle).
fn gray_u8(img: &Image) -> Vec<u8> {
    let c = img.channels;
    img.data
        .chunks(c)
        .map(|p| {
            let m = p.iter().sum::<f32>() / c as f32;
            (m.clamp(0.0, 1.0) * 255.0).round() as u8
        })
        .collect()
}

fn generate_threshold(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let data = gray_u8(&img);
    let hist = cv::histogram(&data);
    let t = if a.i64(1)? == 0 { cv::otsu(&hist, data.len() as u64) } else { cv::triangle(&hist) };
    out([Value::Number(t / 255.0 * 100.0)])
}

fn threshold(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let t = a.f32(1)? / 100.0;
    let kind = a.i64(2)?;
    let max = a.f32(3)? / 100.0;
    let smooth = a.f32(5)? / 10.0;
    if !a.bool(4)? {
        return out([Value::image(cv::threshold(&img, t, max, kind))]);
    }
    let mut nd = img.to_ndim();
    image_ops::threshold::binary_threshold(&mut nd, t, Some(image_ops::threshold::AntiAliasing { extra_smoothness: smooth }));
    let mut bin = Image::from_ndim(&nd);
    if kind == 1 {
        bin = bin.map(|v| 1.0 - v);
    }
    let res = match kind {
        0 | 1 => {
            if max < 1.0 {
                bin.map(|v| v * max)
            } else {
                bin
            }
        }
        2 => zip(&bin, &img, |b, i| b * t + i * (1.0 - b)),
        3 => zip(&bin, &img, |b, i| b * i),
        _ => zip(&bin, &img, |b, i| (1.0 - b) * i),
    };
    out([Value::image(res)])
}

fn zip(a: &Image, b: &Image, f: impl Fn(f32, f32) -> f32 + Sync) -> Image {
    let mut o = a.clone();
    o.data.par_iter_mut().zip(&b.data).for_each(|(x, y)| *x = f(*x, *y));
    o
}

fn threshold_adaptive(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    if img.channels != 1 {
        bail!("Adaptive threshold requires a grayscale image");
    }
    let inv = a.i64(1)? == 1;
    let maxval = (a.f64(2)? / 100.0 * 255.0).round().clamp(0.0, 255.0) as u8;
    let gaussian = a.i64(3)? == 1;
    let block = a.usize(4)? * 2 + 1;
    let delta = crate::util::round_half_even(a.f64(5)? / 100.0 * 255.0) as i32;
    let u8img = img.to_u8();
    let src = Image::from_data(img.width, img.height, 1, u8img.iter().map(|v| *v as f32).collect())?;
    let mean = if gaussian {
        let g = cv::gaussian_blur_u8(&u8img, img.width, img.height, block, 0.0, cv::replicate);
        Image::from_data(img.width, img.height, 1, g.iter().map(|v| *v as f32).collect())?
    } else {
        cv::box_blur(&src, block, block, cv::replicate)
    };
    let data: Vec<f32> = u8img
        .iter()
        .zip(&mean.data)
        .map(|(s, m)| {
            let m = m.round() as i32;
            let d = *s as i32 - m;
            let on = if inv { d <= -delta } else { d > -delta };
            if on { maxval as f32 / 255.0 } else { 0.0 }
        })
        .collect();
    out([Value::image(Image::from_data(img.width, img.height, 1, data)?)])
}
