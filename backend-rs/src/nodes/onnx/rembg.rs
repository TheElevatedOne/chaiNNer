//! Remove Background (`nodes/impl/rembg`): U²-Net / IS-Net / anime-segmentation
//! masks and the 3-mask U²-Net cloth model.

use anyhow::{Result, ensure};

use super::{OnnxModel, image_to_input, onnx_device, parse_shape};
use crate::image::Image;
use crate::node::{Ctx, out};
use crate::ops::resize::{Filter, resize_image};
use crate::value::{Args, Value};

/// PIL's `Image.resize(..., LANCZOS)` for 8-bit single-channel images.
fn pil_lanczos_u8(src: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    const PREC: u32 = 22;
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
    let lanczos = |x: f64| if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 };
    let coeffs = |ins: usize, outs: usize| -> Vec<(usize, Vec<i64>)> {
        let scale = ins as f64 / outs as f64;
        let fscale = scale.max(1.0);
        let support = 3.0 * fscale;
        let ss = 1.0 / fscale;
        (0..outs)
            .map(|xx| {
                let center = (xx as f64 + 0.5) * scale;
                let xmin = ((center - support + 0.5) as i64).max(0) as usize;
                let xmax = ((center + support + 0.5) as i64).min(ins as i64) as usize - xmin;
                let mut k: Vec<f64> = (0..xmax).map(|x| lanczos((x as f64 + xmin as f64 - center + 0.5) * ss)).collect();
                let ww: f64 = k.iter().sum();
                if ww != 0.0 {
                    k.iter_mut().for_each(|v| *v /= ww);
                }
                let fixed = k.iter().map(|&v| (v * (1u64 << PREC) as f64 + if v < 0.0 { -0.5 } else { 0.5 }) as i64).collect();
                (xmin, fixed)
            })
            .collect()
    };
    let clip8 = |v: i64| (v >> PREC).clamp(0, 255) as u8;
    let mut cur = src.to_vec();
    let (mut cw, ch) = (w, h);
    if nw != w {
        let cx = coeffs(w, nw);
        let mut o = vec![0u8; nw * ch];
        for y in 0..ch {
            for (x, (xmin, k)) in cx.iter().enumerate() {
                let mut s = 1i64 << (PREC - 1);
                for (i, kv) in k.iter().enumerate() {
                    s += cur[y * cw + xmin + i] as i64 * kv;
                }
                o[y * nw + x] = clip8(s);
            }
        }
        cur = o;
        cw = nw;
    }
    if nh != ch {
        let cy = coeffs(ch, nh);
        let mut o = vec![0u8; cw * nh];
        for (y, (ymin, k)) in cy.iter().enumerate() {
            for x in 0..cw {
                let mut s = 1i64 << (PREC - 1);
                for (i, kv) in k.iter().enumerate() {
                    s += cur[(ymin + i) * cw + x] as i64 * kv;
                }
                o[y * cw + x] = clip8(s);
            }
        }
        cur = o;
    }
    cur
}

/// `cv2.morphologyEx(MORPH_OPEN, 3x3 ellipse)` (a cross), borders ignored.
fn open_cross(m: &[f32], w: usize, h: usize) -> Vec<f32> {
    let pass = |src: &[f32], erode: bool| -> Vec<f32> {
        let mut o = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut v = src[y * w + x];
                for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let q = src[ny as usize * w + nx as usize];
                        v = if erode { v.min(q) } else { v.max(q) };
                    }
                }
                o[y * w + x] = v;
            }
        }
        o
    };
    pass(&pass(m, true), false)
}

/// `cv2.GaussianBlur(m, (5, 5), 2)` with reflect-101 borders.
fn blur5(m: &[f32], w: usize, h: usize) -> Vec<f32> {
    let k: Vec<f64> = {
        let v: Vec<f64> = (0..5).map(|i| (-((i as f64 - 2.0).powi(2)) / 8.0).exp()).collect();
        let s: f64 = v.iter().sum();
        v.into_iter().map(|x| x / s).collect()
    };
    let refl = |i: i64, n: usize| -> usize {
        let n = n as i64;
        if n == 1 {
            return 0;
        }
        let mut i = i;
        while i < 0 || i >= n {
            i = if i < 0 { -i } else { 2 * n - 2 - i };
        }
        i as usize
    };
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            tmp[y * w + x] = (0..5).map(|i| k[i] as f32 * m[y * w + refl(x as i64 + i as i64 - 2, w)]).sum();
        }
    }
    let mut o = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            o[y * w + x] = (0..5).map(|i| k[i] as f32 * tmp[refl(y as i64 + i as i64 - 2, h) * w + x]).sum();
        }
    }
    o
}

/// `scipy.ndimage.binary_erosion` with a k x k square.
fn erode_square(m: &[bool], w: usize, h: usize, k: usize, border: bool) -> Vec<bool> {
    let c = (k / 2) as i64;
    let get = |x: i64, y: i64| if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 { border } else { m[y as usize * w + x as usize] };
    // separable: rows then columns
    let mut rows = vec![false; w * h];
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            rows[(y as usize) * w + x as usize] = (0..k as i64).all(|i| get(x + i - c, y));
        }
    }
    let getr = |x: i64, y: i64| if y < 0 || y >= h as i64 { border } else { rows[y as usize * w + x as usize] };
    let mut o = vec![false; w * h];
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            o[(y as usize) * w + x as usize] = (0..k as i64).all(|i| getr(x, y + i - c));
        }
    }
    o
}

fn cutout(img: &Image, mask: &[f32], matting: Option<(f64, f64, usize)>) -> Result<Image> {
    let (w, h) = (img.width, img.height);
    if let Some((fg, bg, k)) = matting {
        let isf: Vec<bool> = mask.iter().map(|&v| v as f64 > fg / 255.0).collect();
        let isb: Vec<bool> = mask.iter().map(|&v| (v as f64) < bg / 255.0).collect();
        let (isf, isb) = if k > 0 { (erode_square(&isf, w, h, k, false), erode_square(&isb, w, h, k, true)) } else { (isf, isb) };
        let trimap: Vec<f64> = (0..w * h).map(|i| if isb[i] { 0.0 } else if isf[i] { 1.0 } else { 0.5 }).collect();
        if let Ok(o) = crate::ops::matting::matte(img, &trimap) {
            return Ok(o);
        }
    }
    let mut o = Image::new(w, h, 4);
    for (i, p) in o.data.chunks_mut(4).enumerate() {
        p[..3].copy_from_slice(&img.data[i * 3..i * 3 + 3]);
        p[3] = mask[i];
    }
    Ok(o)
}

pub fn remove_background(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let model = a.opaque::<OnnxModel>(1)?;
    let post = a.bool(2)?;
    let matting = if a.bool(3)? { Some((a.f64(4)?, a.f64(5)?, a.usize(6)?)) } else { None };
    let img = if img.channels == 4 { img.with_channels(3) } else { (*img).clone() };
    ensure!(img.channels == 3, "Remove Background expects an RGB image");
    let (w, h) = (img.width, img.height);
    let dev = onnx_device(ctx);
    let session = model.session(&dev)?;
    let ishape = session.model.inputs.first().and_then(|i| i.shape.clone()).ok_or_else(|| anyhow::anyhow!("model input has no shape"))?;
    let iw = parse_shape(&ishape).2;
    let (mean, std, size, cloth) = match iw {
        Some(768) => ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], 768, true),
        Some(1024) => ([0.5, 0.5, 0.5], [1.0, 1.0, 1.0], 1024, false),
        Some(512) => ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 512, false),
        Some(s) => ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225], s, false),
        None => ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 320, false),
    };
    // BaseSession.normalize on the RGB image (our image is BGR)
    let small = resize_image(&img, size, size, Some(Filter::Lanczos), false, false)?;
    let mut norm = Image::new(size, size, 3);
    for (i, p) in small.data.chunks(3).enumerate() {
        for c in 0..3 {
            // channel c of the RGB image = BGR channel 2-c; stored BGR so image_to_input flips back
            norm.data[i * 3 + 2 - c] = ((p[2 - c] as f64 - mean[c]) / std[c]) as f32;
        }
    }
    let (t, shape) = image_to_input(&norm, false, &dev)?;
    let (y, ys) = session.run(t, shape, &|| ctx.check())?;
    let pred = y.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    ensure!(ys.len() == 4, "unexpected rembg output shape {ys:?}");
    let (oc, oh, ow) = (ys[1], ys[2], ys[3]);
    let masks: Vec<Vec<f32>> = if cloth {
        let labels: Vec<u8> = (0..oh * ow)
            .map(|i| {
                let mut best = 0;
                for c in 1..oc {
                    if pred[c * oh * ow + i] > pred[best * oh * ow + i] {
                        best = c;
                    }
                }
                best as u8
            })
            .collect();
        let big = pil_lanczos_u8(&labels, ow, oh, w, h);
        (1..=3u8).map(|k| big.iter().map(|&v| if v < 4 { if v == k { 1.0 } else { 0.0 } } else { v as f32 / 255.0 }).collect()).collect()
    } else {
        let p = &pred[..oh * ow];
        let (mi, ma) = p.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let m = Image::from_data(ow, oh, 1, p.iter().map(|&v| (v - mi) / (ma - mi)).collect())?;
        vec![resize_image(&m, w, h, Some(Filter::Lanczos), false, false)?.data]
    };
    let mut cut = vec![];
    let mut last = vec![];
    for mut m in masks {
        if post {
            m = blur5(&open_cross(&m, w, h), w, h).into_iter().map(|v| if v < 0.5 { 0.0 } else { 1.0 }).collect();
        }
        cut.push(cutout(&img, &m, matting)?);
        last = m;
    }
    let mut stacked = Image::new(w, h * cut.len(), 4);
    for (k, c) in cut.iter().enumerate() {
        stacked.data[k * w * h * 4..(k + 1) * w * h * 4].copy_from_slice(&c.data);
    }
    out([Value::image(stacked), Value::image(Image::from_data(w, h, 1, last)?)])
}
