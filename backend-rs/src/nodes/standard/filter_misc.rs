//! image (filters): dithering, quantization, colour correction, convolution,
//! distance transform, edge detection.

use anyhow::{Result, bail, ensure};
use glam::{Vec3A, Vec4};
use image_core::{FromFlat, NDimImage, Shape, Size};
use image_ops::dither::{self as dither, ChannelQuantization, Quantizer};

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::ops::cv::{self, filter2d, morph, reflect101, replicate, structuring_element};
use crate::ops::pil;
use crate::ops::resize::{Filter, resize_image};
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:dither", dither_node);
    r.regular("chainner:image:palette_dither", palette_dither);
    r.regular("chainner:image:quantize_to_referece", quantize_to_reference);
    r.regular("chainner:image:average_color_fix", average_color_fix);
    r.regular("chainner:image:image_convolve", convolve);
    r.regular("chainner:image:distance_transform", distance_transform);
    r.regular("chainner:image:canny_edge_detection", canny);
    r.regular("chainner:image:edge_detection", edge_detection);
    r.regular("chainner:image:color_transfer", color_transfer);
}

// ------------------------------------------------------------------ dithering

fn to_ndim(img: &Image) -> NDimImage {
    NDimImage::new(Shape::new(img.width, img.height, img.channels), img.data.clone())
}

fn from_ndim(nd: &NDimImage) -> Image {
    let s = nd.shape();
    Image::from_data(s.width, s.height, s.channels, nd.data().to_vec()).expect("size")
}

/// Runs `f` on the image as `image_core::Image<P>` for 1, 3 or 4 channels.
trait PixelOp {
    fn run<P>(&self, img: &mut image_core::Image<P>)
    where
        P: dither::Pixel + Send + Sync + FromFlat + std::ops::Sub<Output = P> + PartialEq,
        dither::RGB: dither::ColorSpace<P>,
        dither::BoundError: dither::ErrorCombinator<P>,
        ChannelQuantization: Quantizer<P, P>;
}

fn with_pixels(img: &Image, op: &impl PixelOp) -> Result<Image> {
    fn go<P>(img: &Image, op: &impl PixelOp, to: impl Fn(&[f32]) -> P, back: impl Fn(&P) -> Vec<f32>) -> Image
    where
        P: dither::Pixel + Send + Sync + FromFlat + std::ops::Sub<Output = P> + PartialEq,
        dither::RGB: dither::ColorSpace<P>,
        dither::BoundError: dither::ErrorCombinator<P>,
        ChannelQuantization: Quantizer<P, P>,
    {
        let mut im = image_core::Image::new(Size::new(img.width, img.height), img.data.chunks(img.channels).map(to).collect());
        op.run(&mut im);
        Image::from_data(img.width, img.height, img.channels, im.data().iter().flat_map(back).collect()).expect("size")
    }
    Ok(match img.channels {
        1 => go::<f32>(img, op, |p| p[0], |p| vec![*p]),
        3 => go::<Vec3A>(img, op, |p| Vec3A::new(p[0], p[1], p[2]), |p| p.to_array().to_vec()),
        4 => go::<Vec4>(img, op, |p| Vec4::new(p[0], p[1], p[2], p[3]), |p| p.to_array().to_vec()),
        c => bail!("Expected 1, 3, or 4 channels but found {c}."),
    })
}

/// Which quantizer: uniform per channel, or a palette (as an image row).
#[derive(Clone)]
enum Quant {
    Uniform(usize),
    Palette(Image),
}

/// Error diffusion (`algo` 0..8) or Riemersma (`history` > 0) or plain quantization.
struct DitherOp {
    quant: Quant,
    algo: Option<usize>,
    history: usize,
}

fn palette_colors<P: FromFlat + Copy>(pal: &Image) -> Vec<P> {
    let nd = to_ndim(pal);
    let uniq = image_ops::palette::extract_unique_ndim(nd.view(), usize::MAX).expect("palette");
    let img: image_core::Image<P> = image_core::IntoPixels::into_pixels(uniq).expect("palette shape");
    img.take()
}

impl PixelOp for DitherOp {
    fn run<P>(&self, img: &mut image_core::Image<P>)
    where
        P: dither::Pixel + Send + Sync + FromFlat + std::ops::Sub<Output = P> + PartialEq,
        dither::RGB: dither::ColorSpace<P>,
        dither::BoundError: dither::ErrorCombinator<P>,
        ChannelQuantization: Quantizer<P, P>,
    {
        fn apply<P, Q>(img: &mut image_core::Image<P>, q: &Q, algo: Option<usize>, history: usize)
        where
            P: dither::Pixel,
            Q: Quantizer<P, P>,
        {
            use dither::{Atkinson, Burkes, FloydSteinberg, JarvisJudiceNinke, Sierra, SierraLite, Stucki, TwoRowSierra};
            if history > 0 {
                dither::riemersma_dither(img, history, 1.0 / history as f32, q);
                return;
            }
            match algo {
                None => dither::quantize(img, q),
                Some(0) => dither::error_diffusion_dither(img, FloydSteinberg, q),
                Some(1) => dither::error_diffusion_dither(img, JarvisJudiceNinke, q),
                Some(2) => dither::error_diffusion_dither(img, Stucki, q),
                Some(3) => dither::error_diffusion_dither(img, Atkinson, q),
                Some(4) => dither::error_diffusion_dither(img, Burkes, q),
                Some(5) => dither::error_diffusion_dither(img, Sierra, q),
                Some(6) => dither::error_diffusion_dither(img, TwoRowSierra, q),
                _ => dither::error_diffusion_dither(img, SierraLite, q),
            }
        }
        match &self.quant {
            Quant::Uniform(n) => apply(img, &ChannelQuantization::new(*n), self.algo, self.history),
            Quant::Palette(pal) => {
                let q = dither::ColorPalette::new(dither::RGB, palette_colors::<P>(pal), dither::BoundError);
                apply(img, &q, self.algo, self.history)
            }
        }
    }
}

const DIFFUSION_MAPS: [&str; 8] = ["FS", "JJN", "ST", "A", "B", "S", "S2", "SL"];

fn diffusion_index(name: &str) -> Result<usize> {
    DIFFUSION_MAPS.iter().position(|m| *m == name).ok_or_else(|| anyhow::anyhow!("Unknown error diffusion map {name}"))
}

fn dither_node(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let n = a.usize(1)?;
    ensure!(n >= 2, "Argument 'per_channel' must be at least 2.");
    let res = match a.choice(2)?.as_str() {
        "None" => {
            let mut nd = to_ndim(&img);
            dither::quantize_ndim(&mut nd, ChannelQuantization::new(n));
            from_ndim(&nd)
        }
        "Ordered" => {
            let size = match a.choice(3)?.as_str() {
                "B2" => 2,
                "B4" => 4,
                "B8" => 8,
                _ => 16,
            };
            let mut nd = to_ndim(&img);
            dither::ordered_dither(&mut nd, size, ChannelQuantization::new(n));
            from_ndim(&nd)
        }
        "Diffusion" => with_pixels(&img, &DitherOp { quant: Quant::Uniform(n), algo: Some(diffusion_index(&a.choice(4)?)?), history: 0 })?,
        _ => {
            let hl = a.usize(5)?;
            ensure!(hl >= 2, "Argument 'history_length' must be at least 2.");
            with_pixels(&img, &DitherOp { quant: Quant::Uniform(n), algo: None, history: hl })?
        }
    };
    out([Value::image(res)])
}

fn palette_dither(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let pal = a.image(1)?;
    ensure!(img.channels == pal.channels, "Image and palette must have the same number of channels.");
    let pal = pal.crop(0, 0, pal.width, 1);
    let quant = Quant::Palette(pal);
    let op = match a.choice(2)?.as_str() {
        "None" => DitherOp { quant, algo: None, history: 0 },
        "Diffusion" => DitherOp { quant, algo: Some(diffusion_index(&a.choice(3)?)?), history: 0 },
        _ => {
            let hl = a.usize(4)?;
            ensure!(hl >= 2, "Argument 'history_length' must be at least 2.");
            DitherOp { quant, algo: None, history: hl }
        }
    };
    out([Value::image(with_pixels(&img, &op)?)])
}

// ------------------------------------------------------------------ quantize to reference

fn add_xy(img: &Image, scale: f64) -> Vec<Vec<f64>> {
    let (w, h, c) = img.whc();
    let lin = |n: usize, i: usize| if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 };
    let mut v = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let mut p: Vec<f64> = img.px(x, y).iter().map(|v| *v as f64).collect();
            p.push(lin(w, x) * scale);
            p.push(lin(h, y) * scale);
            v.push(p);
        }
        let _ = c;
    }
    v
}

fn quantize_to_reference(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let rf = a.image(1)?;
    let (iw, ih, ic) = img.whc();
    let (rw, rh, rc) = rf.whc();
    ensure!(ic == rc, "Image and reference image must have the same number of channels");
    ensure!(ih >= rh, "Image height must be larger than reference image height");
    ensure!(ih % rh == 0, "Image height must be a multiple of reference image height");
    ensure!(iw >= rw, "Image width must be larger than reference image width");
    ensure!(iw % rw == 0, "Image width must be a multiple of reference image width");
    let kr = a.usize(2)?;
    let sp = a.f64(3)? / 100.0;
    let sp = sp * sp;
    let ix = add_xy(&img, rw as f64 * sp);
    let rx = add_xy(&rf, rw as f64 * sp);
    let scale = ih / rh;
    let mut o = Image::new(iw, ih, ic);
    for hy in 0..rh {
        for wx in 0..rw {
            let mut colors: Vec<&Vec<f64>> = Vec::new();
            for ky in 0..2 * kr + 1 {
                for kx in 0..2 * kr + 1 {
                    let sy = reflect101((hy + ky) as isize - kr as isize, rh);
                    let sx = reflect101((wx + kx) as isize - kr as isize, rw);
                    colors.push(&rx[sy * rw + sx]);
                }
            }
            colors.sort_by(|a, b| a.iter().zip(b.iter()).map(|(x, y)| x.total_cmp(y)).find(|o| o.is_ne()).unwrap_or(std::cmp::Ordering::Equal));
            colors.dedup();
            for y in hy * scale..((hy + 1) * scale).min(ih) {
                for x in wx * scale..((wx + 1) * scale).min(iw) {
                    let p = &ix[y * iw + x];
                    let mut best = 0;
                    let mut bd = f64::INFINITY;
                    for (k, c) in colors.iter().enumerate() {
                        let d = p.iter().zip(c.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
                        if d < bd {
                            bd = d;
                            best = k;
                        }
                    }
                    for (ch, v) in o.px_mut(x, y).iter_mut().enumerate() {
                        *v = colors[best][ch] as f32;
                    }
                }
            }
        }
    }
    out([Value::image(o)])
}

// ------------------------------------------------------------------ average colour fix

/// `cv2.resize(INTER_CUBIC)` for float images.
fn resize_cubic(img: &Image, dw: usize, dh: usize) -> Image {
    let coeffs = |x: f32| {
        let a = -0.75f32;
        let c0 = ((a * (x + 1.0) - 5.0 * a) * (x + 1.0) + 8.0 * a) * (x + 1.0) - 4.0 * a;
        let c1 = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        let c2 = ((a + 2.0) * (1.0 - x) - (a + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
        [c0, c1, c2, 1.0 - c0 - c1 - c2]
    };
    let tab = |ss: usize, ds: usize| -> Vec<([usize; 4], [f32; 4])> {
        let scale = 1.0 / (ds as f64 / ss as f64);
        (0..ds)
            .map(|d| {
                let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
                let s = f.floor() as isize;
                let fx = f - s as f32;
                let idx = [0, 1, 2, 3].map(|k| (s - 1 + k as isize).clamp(0, ss as isize - 1) as usize);
                (idx, coeffs(fx))
            })
            .collect()
    };
    let (xt, yt) = (tab(img.width, dw), tab(img.height, dh));
    let c = img.channels;
    let rows: Vec<Vec<f32>> = (0..img.height)
        .map(|y| {
            let src = img.row(y);
            let mut r = vec![0f32; dw * c];
            for (dx, (ix, w)) in xt.iter().enumerate() {
                for ch in 0..c {
                    r[dx * c + ch] = src[ix[0] * c + ch] * w[0] + src[ix[1] * c + ch] * w[1] + src[ix[2] * c + ch] * w[2] + src[ix[3] * c + ch] * w[3];
                }
            }
            r
        })
        .collect();
    let mut o = Image::new(dw, dh, c);
    for (dy, (iy, w)) in yt.iter().enumerate() {
        for i in 0..dw * c {
            o.data[dy * dw * c + i] = w[0] * rows[iy[0]][i] + w[1] * rows[iy[1]][i] + w[2] * rows[iy[2]][i] + w[3] * rows[iy[3]][i];
        }
    }
    o
}

fn average_color_fix(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let input = a.image(0)?;
    let mut rf = (*a.image(1)?).clone();
    let sf = a.f64(2)?;
    if sf != 100.0 {
        let w = ((rf.width as f64 * (sf / 100.0)).ceil() as usize).max(1);
        let h = ((rf.height as f64 * (sf / 100.0)).ceil() as usize).max(1);
        rf = resize_image(&rf, w, h, Some(Filter::Box), false, false)?;
    }
    let (iw, ih, ic) = input.whc();
    let (rw, rh, rc) = rf.whc();
    ensure!(rw < iw && rh < ih, "Image must be larger than Reference Image");
    let down = resize_image(&input, rw, rh, Some(Filter::Box), false, false)?;
    let (rgb_in, alpha) = if ic > 3 { (input.with_channels(3), Some(input.channel(3))) } else { ((*input).clone(), None) };
    let (down_rgb, down_a) = if ic > 3 { (down.with_channels(3), Some(down.channel(3))) } else { (down.clone(), None) };
    let (ref_rgb, ref_a) = if rc > 3 { (rf.with_channels(3), Some(rf.channel(3))) } else { (rf.clone(), None) };
    let mut diff = ref_rgb.clone();
    for (d, s) in diff.data.iter_mut().zip(&down_rgb.data) {
        *d -= s;
    }
    let mut alpha_diff = None;
    if ref_a.is_some() || down_a.is_some() {
        let dc = diff.channels;
        for i in 0..rw * rh {
            let invalid = ref_a.as_ref().is_some_and(|r| r.data[i] == 0.0) || down_a.as_ref().is_some_and(|d| d.data[i] == 0.0);
            if invalid {
                diff.data[i * dc..(i + 1) * dc].fill(0.0);
            }
        }
        if let (Some(r), Some(d)) = (&ref_a, &down_a) {
            let mut ad = r.clone();
            for (x, y) in ad.data.iter_mut().zip(&d.data) {
                *x -= y;
            }
            alpha_diff = Some(ad);
        }
    }
    let diff = resize_cubic(&diff, iw, ih);
    let mut result = rgb_in.clone();
    for (r, d) in result.data.iter_mut().zip(&diff.data) {
        *r += d;
    }
    let res = match alpha {
        Some(mut al) => {
            if let Some(ad) = alpha_diff {
                let mut ad = resize_cubic(&ad, iw, ih);
                for (x, a0) in ad.data.iter_mut().zip(&al.data) {
                    if *a0 == 0.0 {
                        *x = 0.0;
                    }
                }
                for (a0, x) in al.data.iter_mut().zip(&ad.data) {
                    *a0 += x;
                }
            }
            Image::stack(&[&result, &al])?
        }
        None => result,
    };
    out([Value::image(res)])
}

// ------------------------------------------------------------------ convolve

fn convolve(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let text = a.str(1)?;
    let pad = a.usize(2)?;
    let rows: Vec<Vec<f64>> = text
        .lines()
        .map(|l| l.split_whitespace().map(|v| v.parse::<f64>().map_err(|e| anyhow::anyhow!("could not convert string to float: '{v}' ({e})"))).collect())
        .collect::<Result<_>>()?;
    ensure!(!rows.is_empty() && rows.iter().all(|r| r.len() == rows[0].len() && !r.is_empty()), "all input arrays must have the same shape");
    // np.flipud(np.fliplr(kernel)): true convolution
    let k: Vec<Vec<f32>> = rows.iter().rev().map(|r| r.iter().rev().map(|v| *v as f32).collect()).collect();
    let padded = crate::nodes::standard::dimension::copy_make_border(
        &img,
        crate::nodes::standard::dimension::Padding::all(pad),
        None,
        &[0.0],
    );
    out([Value::image(filter2d(&padded, &k, reflect101))])
}

// ------------------------------------------------------------------ distance transform

/// `cv2.distanceTransform(src, DIST_L2, 5)` (5×5 chamfer, OpenCV fixed point).
fn distance_5x5(src: &[u8], w: usize, h: usize) -> Vec<f32> {
    const INIT: u32 = i32::MAX as u32;
    const DMAX: u32 = (i32::MAX >> 2) as u32;
    let fix = |v: f32| ((v as f64) * 65536.0).round_ties_even() as u32;
    let (hv, dg, lg) = (fix(1.0), fix(1.4), fix(2.1969));
    let scale = 1.0f32 / 65536.0;
    let step = w + 4;
    let mut t = vec![INIT; step * (h + 4)];
    let at = |y: usize, x: usize| y * step + x;
    for i in 0..h {
        for j in 0..w {
            let p = at(i + 2, j + 2);
            if src[i * w + j] == 0 {
                t[p] = 0;
            } else {
                let cand = [
                    t[p - step * 2 - 1].wrapping_add(lg),
                    t[p - step * 2 + 1].wrapping_add(lg),
                    t[p - step - 2].wrapping_add(lg),
                    t[p - step - 1].wrapping_add(dg),
                    t[p - step].wrapping_add(hv),
                    t[p - step + 1].wrapping_add(dg),
                    t[p - step + 2].wrapping_add(lg),
                    t[p - 1].wrapping_add(hv),
                ];
                t[p] = cand.into_iter().min().unwrap();
            }
        }
    }
    let mut d = vec![0f32; w * h];
    for i in (0..h).rev() {
        for j in (0..w).rev() {
            let p = at(i + 2, j + 2);
            let mut t0 = t[p];
            if t0 > hv {
                let cand = [
                    t[p + step * 2 + 1].wrapping_add(lg),
                    t[p + step * 2 - 1].wrapping_add(lg),
                    t[p + step + 2].wrapping_add(lg),
                    t[p + step + 1].wrapping_add(dg),
                    t[p + step].wrapping_add(hv),
                    t[p + step - 1].wrapping_add(dg),
                    t[p + step - 2].wrapping_add(lg),
                    t[p + 1].wrapping_add(hv),
                ];
                for c in cand {
                    t0 = t0.min(c);
                }
                t[p] = t0;
            }
            d[i * w + j] = (t0.min(DMAX) as f32 * scale) as f32;
        }
    }
    d
}

fn distance_transform(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let spread = a.usize(1)?;
    if a.bool(2)? {
        ensure!(img.channels == 1, "Expected a grayscale image");
        let im = image_core::Image::new(Size::new(img.width, img.height), img.data.clone());
        let r = image_ops::esdt::esdf(&im, (spread * 2) as f32, 0.5, false, true);
        return out([Value::image(Image::from_data(img.width, img.height, 1, r.take())?)]);
    }
    ensure!(img.channels == 1, "Expected a single-channel image for the binary distance transform");
    let u = pil::to_u8(&img);
    let bin: Vec<u8> = u.data.iter().map(|v| if *v < 128 { 0 } else { 255 }).collect();
    let inv: Vec<u8> = bin.iter().map(|v| 255 - v).collect();
    let black = distance_5x5(&bin, img.width, img.height);
    let white = distance_5x5(&inv, img.width, img.height);
    let s = spread as f32;
    let data = bin
        .iter()
        .enumerate()
        .map(|(i, v)| if *v == 255 { black[i] / s / 2.0 + 0.5 } else { 0.5 - white[i] / s / 2.0 }.clamp(0.0, 1.0))
        .collect();
    out([Value::image(Image::from_data(img.width, img.height, 1, data)?)])
}

// ------------------------------------------------------------------ canny

/// `cv2.Canny(img_u8, low, high)` (3×3 Sobel, L1 gradient, any channel count).
fn canny_u8(src: &[u8], w: usize, h: usize, c: usize, low: f64, high: f64) -> Vec<u8> {
    let (low, high) = if low > high { (high, low) } else { (low, high) };
    let low = low.floor() as i32;
    let high = high.floor() as i32;
    let px = |x: isize, y: isize, ch: usize| src[(replicate(y, h) * w + replicate(x, w)) * c + ch] as i32;
    let mut dxs = vec![0i32; w * h];
    let mut dys = vec![0i32; w * h];
    let mut mag = vec![0i32; (w + 2) * (h + 2)];
    let ms = w + 2;
    for y in 0..h as isize {
        for x in 0..w as isize {
            let mut best = (-1, 0, 0);
            for ch in 0..c {
                let dx = px(x + 1, y - 1, ch) + 2 * px(x + 1, y, ch) + px(x + 1, y + 1, ch) - px(x - 1, y - 1, ch) - 2 * px(x - 1, y, ch) - px(x - 1, y + 1, ch);
                let dy = px(x - 1, y + 1, ch) + 2 * px(x, y + 1, ch) + px(x + 1, y + 1, ch) - px(x - 1, y - 1, ch) - 2 * px(x, y - 1, ch) - px(x + 1, y - 1, ch);
                let m = dx.abs() + dy.abs();
                if m > best.0 {
                    best = (m, dx, dy);
                }
            }
            let i = y as usize * w + x as usize;
            dxs[i] = best.1;
            dys[i] = best.2;
            mag[(y as usize + 1) * ms + x as usize + 1] = best.0;
        }
    }
    const TG22: i64 = 13573;
    // 0 = maybe edge, 1 = not an edge, 2 = edge
    let mut map = vec![1u8; (w + 2) * (h + 2)];
    let mut stack = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let j = (y + 1) * ms + x + 1;
            let m = mag[j];
            if m <= low {
                continue;
            }
            let (xs, ys) = (dxs[y * w + x] as i64, dys[y * w + x] as i64);
            let ax = xs.abs();
            let ay = ys.abs() << 15;
            let tg22x = ax * TG22;
            let keep = if ay < tg22x {
                m > mag[j - 1] && m >= mag[j + 1]
            } else {
                let tg67x = tg22x + (ax << 16);
                if ay > tg67x {
                    m > mag[j - ms] && m >= mag[j + ms]
                } else {
                    let s: isize = if (xs ^ ys) < 0 { -1 } else { 1 };
                    m > mag[(j as isize - ms as isize - s) as usize] && m > mag[(j as isize + ms as isize + s) as usize]
                }
            };
            if keep {
                if m > high {
                    map[j] = 2;
                    stack.push(j);
                } else {
                    map[j] = 0;
                }
            }
        }
    }
    while let Some(j) = stack.pop() {
        for off in [-(ms as isize) - 1, -(ms as isize), -(ms as isize) + 1, -1, 1, ms as isize - 1, ms as isize, ms as isize + 1] {
            let n = (j as isize + off) as usize;
            if map[n] == 0 {
                map[n] = 2;
                stack.push(n);
            }
        }
    }
    let mut o = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            if map[(y + 1) * ms + x + 1] == 2 {
                o[y * w + x] = 255;
            }
        }
    }
    o
}

fn canny(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let u = pil::to_u8(&img);
    let e = canny_u8(&u.data, u.w, u.h, u.c, a.f64(1)?, a.f64(2)?);
    out([Value::image(pil::from_u8(&pil::U8 { w: u.w, h: u.h, c: 1, data: e }))])
}

// ------------------------------------------------------------------ edge detection

fn k3(rows: [[f32; 3]; 3], s: f32) -> Vec<Vec<f32>> {
    rows.iter().map(|r| r.iter().map(|v| s * v).collect()).collect()
}

/// `np.rot90(m, 1)` (counter-clockwise).
fn rot90(m: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let n = m.len();
    (0..n).map(|i| (0..n).map(|j| m[j][n - 1 - i]).collect()).collect()
}

fn zip_map(a: &Image, b: &Image, f: impl Fn(f32, f32) -> f32) -> Image {
    let mut o = a.clone();
    for (x, y) in o.data.iter_mut().zip(&b.data) {
        *x = f(*x, *y);
    }
    o
}

fn edge_detection(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let amount = a.f32(1)?;
    let algo = a.i64(2)?;
    let mut comp = a.i64(3)?;
    let (img, alpha) = if img.channels >= 4 { (img.with_channels(3), Some(img.channel(3))) } else { ((*img).clone(), None) };
    let f = |k: &[Vec<f32>]| filter2d(&img, k, reflect101);
    let res = match algo {
        1..=5 => {
            let fx = match algo {
                1 => k3([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], 0.25),
                2 => k3([[-47.0, 0.0, 47.0], [-162.0, 0.0, 162.0], [-47.0, 0.0, 47.0]], (1.0f64 / 256.0) as f32),
                3 => k3([[0.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 0.0]], 1.0),
                4 => k3([[0.0, 0.0, 0.0], [0.0, -1.0, 1.0], [0.0, -1.0, 1.0]], 0.5),
                _ => k3([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], 1.0),
            };
            let fy = match algo {
                4 => k3([[0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, -1.0, -1.0]], 0.5),
                5 => k3([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], 1.0),
                _ => rot90(&fx),
            };
            if algo == 5 {
                comp = 1;
            }
            let half = amount / 2.0;
            match comp {
                1 => zip_map(&f(&fx), &f(&fy), |x, y| x.hypot(y)).map(|v| v * half),
                2 => f(&fx).map(|v| v * half + 0.5),
                _ => f(&fy).map(|v| v * half + 0.5),
            }
        }
        6 => {
            let f0 = k3([[-1.0, 1.0, 1.0], [-1.0, -2.0, 1.0], [-1.0, 1.0, 1.0]], 0.25);
            let f45 = k3([[1.0, 1.0, 1.0], [-1.0, -2.0, 1.0], [-1.0, -1.0, 1.0]], 0.25);
            let mut g = f(&f0).map(f32::abs);
            let mut k = f0.clone();
            for _ in 1..4 {
                k = rot90(&k);
                g = zip_map(&g, &f(&k).map(f32::abs), f32::max);
            }
            let mut k = f45.clone();
            for i in 0..4 {
                if i > 0 {
                    k = rot90(&k);
                }
                g = zip_map(&g, &f(&k).map(f32::abs), f32::max);
            }
            g.map(|v| v * (amount / 2.0))
        }
        7 => f(&k3([[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]], 0.25)).map(|v| v * amount),
        8 => {
            let cross = structuring_element(1, 3, 3);
            let mx = morph(&img, &cross, true, 1);
            let mn = morph(&img, &cross, false, 1);
            let lap = f(&k3([[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]], 0.25));
            let mut o = img.clone();
            for i in 0..o.data.len() {
                let v = img.data[i];
                o.data[i] = (mx.data[i] - v).max(v - mn.data[i]) * (lap.data[i] * 10.0).clamp(-0.75, 0.75) * amount;
            }
            o
        }
        _ => {
            let g1 = cv::fast_gaussian_blur(&img, a.f64(4)?, a.f64(4)?);
            let g2 = cv::fast_gaussian_blur(&img, a.f64(5)?, a.f64(5)?);
            zip_map(&g1, &g2, |x, y| (x - y) * amount)
        }
    };
    let res = res.clip();
    let res = match alpha {
        Some(al) => Image::stack(&[&res, &al])?,
        None => res,
    };
    out([Value::image(res)])
}

// ------------------------------------------------------------------ colour transfer

fn srgb_to_lin(v: f64) -> f64 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn lin_to_srgb(v: f64) -> f64 {
    if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// `cv2.cvtColor(BGR2LAB)` for float images (sRGB, D65).
fn bgr_to_lab(p: &[f32]) -> [f32; 3] {
    let (b, g, r) = (srgb_to_lin(p[0].clamp(0.0, 1.0) as f64), srgb_to_lin(p[1].clamp(0.0, 1.0) as f64), srgb_to_lin(p[2].clamp(0.0, 1.0) as f64));
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754;
    let f = |t: f64| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    let l = if y > 0.008856 { 116.0 * fy - 16.0 } else { 903.3 * y };
    [l as f32, (500.0 * (fx - fy)) as f32, (200.0 * (fy - fz)) as f32]
}

fn lab_to_bgr(p: &[f32]) -> [f32; 3] {
    let (l, a, b) = (p[0] as f64, p[1] as f64, p[2] as f64);
    let (y, fy) = if l <= 0.008856 * 903.3 {
        let y = l / 903.3;
        (y, 7.787 * y + 16.0 / 116.0)
    } else {
        let fy = (l + 16.0) / 116.0;
        (fy * fy * fy, fy)
    };
    let inv = |f: f64| if f <= 0.206893 { (f - 16.0 / 116.0) / 7.787 } else { f * f * f };
    let x = inv(a / 500.0 + fy) * 0.950456;
    let z = inv(fy - b / 200.0) * 1.088754;
    let r = 3.240479 * x - 1.53715 * y - 0.498535 * z;
    let g = -0.969256 * x + 1.875991 * y + 0.041556 * z;
    let bl = 0.055648 * x - 0.204043 * y + 1.057311 * z;
    let q = |v: f64| lin_to_srgb(v.clamp(0.0, 1.0)) as f32;
    [q(bl), q(g), q(r)]
}

/// Jacobi eigen decomposition of a symmetric 3×3 matrix: (values, vectors as columns).
fn eig_sym(m: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut a = m;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..100 {
        let (mut p, mut q, mut best) = (0, 1, 0.0);
        for i in 0..3 {
            for j in i + 1..3 {
                if a[i][j].abs() > best {
                    best = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if best < 1e-300 {
            break;
        }
        let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
        let t = if theta == 0.0 { 1.0 } else { t };
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;
        for k in 0..3 {
            let (akp, akq) = (a[k][p], a[k][q]);
            a[k][p] = c * akp - s * akq;
            a[k][q] = s * akp + c * akq;
        }
        for k in 0..3 {
            let (apk, aqk) = (a[p][k], a[q][k]);
            a[p][k] = c * apk - s * aqk;
            a[q][k] = s * apk + c * aqk;
        }
        for k in 0..3 {
            let (vkp, vkq) = (v[k][p], v[k][q]);
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

type M3 = [[f64; 3]; 3];

fn mul(a: &M3, b: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}

fn transpose(a: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = a[j][i];
        }
    }
    o
}

fn diag(d: [f64; 3]) -> M3 {
    [[d[0], 0.0, 0.0], [0.0, d[1], 0.0], [0.0, 0.0, d[2]]]
}

fn sqrtm(m: M3) -> M3 {
    let (l, v) = eig_sym(m);
    mul(&mul(&v, &diag(l.map(|x| x.max(0.0).sqrt()))), &transpose(&v))
}

fn det(m: &M3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn inv(m: &M3) -> M3 {
    let d = det(m);
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let (c, e) = ((i + 1) % 3, (i + 2) % 3);
            o[i][j] = (m[a][c] * m[b][e] - m[a][e] * m[b][c]) / d;
        }
    }
    o
}

/// Mean (f32 like NumPy) and covariance (f64, ddof 1) of the given pixels.
fn mean_cov(px: &[[f32; 3]]) -> ([f32; 3], M3) {
    let n = px.len() as f64;
    let mut mu = [0f64; 3];
    for p in px {
        for k in 0..3 {
            mu[k] += p[k] as f64;
        }
    }
    let mu = mu.map(|v| v / n);
    let mut c = [[0f64; 3]; 3];
    for p in px {
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] += (p[i] as f64 - mu[i]) * (p[j] as f64 - mu[j]);
            }
        }
    }
    (mu.map(|v| v as f32), c.map(|r| r.map(|v| v / (n - 1.0))))
}

fn color_transfer(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let rf = a.image(1)?;
    ensure!(img.channels >= 3 && rf.channels >= 3, "Color transfer needs RGB images");
    let alpha = (img.channels == 4).then(|| img.channel(3));
    let valid: Vec<bool> = (0..img.width * img.height).map(|i| alpha.as_ref().is_none_or(|al| al.data[i] > 0.0)).collect();
    let rvalid: Vec<bool> = (0..rf.width * rf.height).map(|i| rf.channels != 4 || rf.data[i * 4 + 3] > 0.0).collect();
    let bgr: Vec<[f32; 3]> = img.data.chunks(img.channels).map(|p| [p[0], p[1], p[2]]).collect();
    let rbgr: Vec<[f32; 3]> = rf.data.chunks(rf.channels).map(|p| [p[0], p[1], p[2]]).collect();
    let pick = |v: &[[f32; 3]], m: &[bool]| -> Vec<[f32; 3]> { v.iter().zip(m).filter(|(_, ok)| **ok).map(|(p, _)| *p).collect() };
    let out_px: Vec<[f32; 3]> = match a.choice(2)?.as_str() {
        "mean_std" => {
            let lab = a.choice(3)? == "L*a*b*";
            let clip_ovf = a.i64(4)? == 1;
            let recip = a.bool(5)?;
            let conv = |v: &[[f32; 3]]| -> Vec<[f32; 3]> { if lab { v.iter().map(|p| bgr_to_lab(p)).collect() } else { v.to_vec() } };
            let (t, r) = (conv(&bgr), conv(&rbgr));
            let (tv, rv) = (pick(&t, &valid), pick(&r, &rvalid));
            let stats = |v: &[[f32; 3]], k: usize| {
                let n = v.len() as f64;
                let m = v.iter().map(|p| p[k] as f64).sum::<f64>() / n;
                let s = (v.iter().map(|p| (p[k] as f64 - m).powi(2)).sum::<f64>() / n).sqrt();
                (m as f32, s as f32)
            };
            let limits: [(f32, f32); 3] = if lab { [(0.0, 100.0), (-127.0, 127.0), (-127.0, 127.0)] } else { [(0.0, 1.0); 3] };
            let mut chans: Vec<Vec<f32>> = Vec::new();
            for k in 0..3 {
                let (mt, st) = stats(&tv, k);
                let (mr, sr) = stats(&rv, k);
                let f = if recip { sr / st } else { st / sr };
                let mut ch: Vec<f32> = t.iter().map(|p| f * (p[k] - mt) + mr).collect();
                let (lo, hi) = limits[k];
                if clip_ovf {
                    ch.iter_mut().for_each(|v| *v = v.clamp(lo, hi));
                } else {
                    let vals: Vec<f32> = ch.iter().zip(&valid).filter(|(_, ok)| **ok).map(|(v, _)| *v).collect();
                    let (vmn, vmx) = vals.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
                    let (rlo, rhi) = (vmn.max(lo), vmx.min(hi));
                    if vmn < rlo || vmx > rhi {
                        ch.iter_mut().for_each(|v| *v = (rhi - rlo) * (*v - vmn) / (vmx - vmn) + rlo);
                    }
                }
                chans.push(ch);
            }
            (0..t.len())
                .map(|i| {
                    let p = [chans[0][i], chans[1][i], chans[2][i]];
                    if lab { lab_to_bgr(&p) } else { p }
                })
                .collect()
        }
        algo => {
            let (mc, cc) = mean_cov(&pick(&bgr, &valid));
            let (mr, cr) = mean_cov(&pick(&rbgr, &rvalid));
            let tr: M3 = if algo == "linear_histogram" {
                let t = sqrtm(cr);
                let mut sc = sqrtm(cc);
                if det(&sc) == 0.0 {
                    for k in 0..3 {
                        sc[k][k] += 1.0 / 255.0;
                    }
                }
                mul(&t, &inv(&sc))
            } else {
                let (lc, vc) = eig_sym(cc);
                let (lr, vr) = eig_sym(cr);
                let mut ord_c = [0usize, 1, 2];
                ord_c.sort_by(|a, b| lc[*b].total_cmp(&lc[*a]));
                let mut ord_r = [0usize, 1, 2];
                ord_r.sort_by(|a, b| lr[*b].total_cmp(&lr[*a]));
                let col = |v: &M3, k: usize| {
                    let c = [v[0][k], v[1][k], v[2][k]];
                    let big = c.iter().copied().fold(0.0f64, |m, x| if x.abs() > m.abs() { x } else { m });
                    if big < 0.0 { c.map(|x| -x) } else { c }
                };
                let mut out = [[0.0; 3]; 3];
                for k in 0..3 {
                    let ec = col(&vc, ord_c[k]);
                    let er = col(&vr, ord_r[k]);
                    let lcv = if lc[ord_c[k]] == 0.0 { 1e-42 } else { lc[ord_c[k]] };
                    let s = (lr[ord_r[k]] / lcv).max(0.0).sqrt();
                    for i in 0..3 {
                        for j in 0..3 {
                            out[i][j] += er[i] * s * ec[j];
                        }
                    }
                }
                out
            };
            bgr.iter()
                .map(|p| {
                    let d = [p[0] - mc[0], p[1] - mc[1], p[2] - mc[2]].map(|v| v as f64);
                    let mut o = [0f32; 3];
                    for i in 0..3 {
                        o[i] = ((tr[i][0] * d[0] + tr[i][1] * d[1] + tr[i][2] * d[2]) + mr[i] as f64).clamp(0.0, 1.0) as f32;
                    }
                    o
                })
                .collect()
        }
    };
    let rgb = Image::from_data(img.width, img.height, 3, out_px.iter().flatten().copied().collect())?;
    let res = match alpha {
        Some(al) => Image::stack(&[&rgb, &al])?,
        None => rgb,
    };
    out([Value::image(res)])
}
