//! image (filters): noise, lens blur, surface (bilateral) blur, NL-means denoise.

use anyhow::{Result, bail, ensure};

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::ops::cv::reflect101;
use crate::ops::nprandom::Generator;
use crate::ops::pil;
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:add_noise", add_noise);
    r.regular("chainner:image:lens_blur", lens_blur);
    r.regular("chainner:image:bilateral_blur", bilateral);
    r.regular("chainner:image:fast_nlmeans", nlmeans);
}

// ------------------------------------------------------------------ noise

fn add_noise(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let image = a.image(0)?;
    let kind = a.choice(1)?;
    let nc = if a.choice(2)? == "rgb" { 3 } else { 1 };
    let amount = a.f64(3)? / 100.0;
    let seed = a.f64(4)?.max(0.0) as u128;
    let (w, h, c) = image.whc();
    ensure!(c != 2, "Noise cannot be added to 2-channel images.");
    let img = if c > 3 { image.with_channels(3) } else { (*image).clone() };
    let n = w * h * nc;
    let mut rng = Generator::new(seed);
    let mc = c.min(3).max(nc);
    let widen = |v: Vec<f32>| Image::from_data(w, h, nc, v).map(|i| i.with_channels(mc));
    let img = img.with_channels(mc);
    let mut res = img.clone();
    match kind.as_str() {
        "gaussian" | "uniform" | "speckle" => {
            let noise: Vec<f32> = (0..n)
                .map(|_| if kind == "uniform" { rng.uniform(-amount, amount) } else { rng.normal(0.0, amount) } as f32)
                .collect();
            let noise = widen(noise)?;
            for (r, nv) in res.data.iter_mut().zip(&noise.data) {
                *r = if kind == "speckle" { *r + *r * nv } else { *r + nv };
            }
        }
        "poisson" => {
            let noise: Vec<f32> = (0..n).map(|_| rng.poisson(amount) as u8 as f32).collect();
            let noise = widen(noise)?;
            for (r, nv) in res.data.iter_mut().zip(&noise.data) {
                *r += nv;
            }
        }
        "salt_and_pepper" => {
            let amt = amount / 2.0;
            let mut choice = |p0: f64, p1: f64| -> Vec<f32> {
                let s = p0 + p1;
                let cdf0 = p0 / s;
                (0..n).map(|_| if rng.next_double() >= cdf0 { 1.0 } else { 0.0 }).collect()
            };
            let pepper = widen(choice(amt, 1.0 - amt))?;
            let salt = widen(choice(1.0 - amt, amt))?;
            for (k, r) in res.data.iter_mut().enumerate() {
                if salt.data[k] == 1.0 {
                    *r = 1.0;
                } else if pepper.data[k] == 0.0 {
                    *r = 0.0;
                }
            }
        }
        other => bail!("Unknown noise type: {other}"),
    }
    let res = if c > 3 { Image::stack(&[&res, &image.channel(3)])? } else { res };
    out([Value::image(res.clip())])
}

// ------------------------------------------------------------------ lens blur

const KERNEL_SCALES: [f32; 6] = [1.4, 1.2, 1.2, 1.2, 1.2, 1.2];
const KERNEL_PARAMS: [&[[f64; 4]]; 6] = [
    &[[0.862325, 1.624835, 0.767583, 1.862321]],
    &[[0.886528, 5.268909, 0.411259, -0.548794], [1.960518, 1.558213, 0.513282, 4.56111]],
    &[[2.17649, 5.043495, 1.621035, -2.105439], [1.019306, 9.027613, -0.28086, -0.162882], [2.81511, 1.597273, -0.366471, 10.300301]],
    &[
        [4.338459, 1.553635, -5.767909, 46.164397],
        [3.839993, 4.693183, 9.795391, -15.227561],
        [2.791880, 8.178137, -3.048324, 0.302959],
        [1.342190, 12.328289, 0.010001, 0.244650],
    ],
    &[
        [4.892608, 1.685979, -22.356787, 85.91246],
        [4.71187, 4.998496, 35.918936, -28.875618],
        [4.052795, 8.244168, -13.212253, -1.578428],
        [2.929212, 11.900859, 0.507991, 1.816328],
        [1.512961, 16.116382, 0.138051, -0.01],
    ],
    &[
        [5.143778, 2.079813, -82.326596, 111.231024],
        [5.612426, 6.153387, 113.878661, 58.004879],
        [5.982921, 9.802895, 39.479083, -162.028887],
        [6.505167, 11.059237, -71.286026, 95.027069],
        [3.869579, 14.81052, 1.405746, -3.704914],
        [2.201904, 19.032909, -0.152784, -0.107988],
    ],
];

/// 1-D correlation of a single-channel plane (reflect-101), horizontal or vertical.
fn conv1d(src: &[f32], w: usize, h: usize, k: &[f32], horizontal: bool) -> Vec<f32> {
    let r = (k.len() / 2) as isize;
    let mut o = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0f32;
            for (i, kv) in k.iter().enumerate() {
                let d = i as isize - r;
                let v = if horizontal { src[y * w + reflect101(x as isize + d, w)] } else { src[reflect101(y as isize + d, h) * w + x] };
                s += v * kv;
            }
            o[y * w + x] = s;
        }
    }
    o
}

fn lens_blur(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let radius = a.usize(1)?;
    if radius == 0 {
        return out([Value::Image(img)]);
    }
    let comps = a.i64(2)?;
    let gamma = a.f32(3)?;
    let pi = (comps - 1).clamp(0, 5) as usize;
    let (params, scale) = (KERNEL_PARAMS[pi], KERNEL_SCALES[pi]);
    let inv_r = (1.0 / radius as f64) as f32;
    let ax: Vec<f32> = (0..2 * radius + 1).map(|i| (i as f32 - radius as f32) * scale * inv_r).collect();
    let mut kernels: Vec<(Vec<f32>, Vec<f32>)> = params
        .iter()
        .map(|p| {
            let (pa, pb) = (p[0] as f32, p[1] as f32);
            let re = ax.iter().map(|x| (-pa * (x * x)).exp() * (pb * (x * x)).cos()).collect();
            let im = ax.iter().map(|x| (-pa * (x * x)).exp() * (pb * (x * x)).sin()).collect();
            (re, im)
        })
        .collect();
    let mut total = 0f64;
    for ((re, im), p) in kernels.iter().zip(params) {
        for i in 0..re.len() {
            for j in 0..re.len() {
                total += p[2] * (re[i] * re[j] - im[i] * im[j]) as f64 + p[3] * (re[i] * im[j] + im[i] * re[j]) as f64;
            }
        }
    }
    let sc = (1.0 / total.sqrt()) as f32;
    for (re, im) in &mut kernels {
        re.iter_mut().for_each(|v| *v *= sc);
        im.iter_mut().for_each(|v| *v *= sc);
    }
    let (w, h, c) = img.whc();
    let mut o = Image::new(w, h, c);
    for ch in 0..c {
        let plane: Vec<f32> = img.data.iter().skip(ch).step_by(c).map(|v| v.powf(gamma)).collect();
        let mut acc = vec![0f32; w * h];
        for ((re, im), p) in kernels.iter().zip(params) {
            let ir = conv1d(&plane, w, h, re, true);
            let ii = conv1d(&plane, w, h, im, true);
            let f1 = conv1d(&ir, w, h, re, false);
            let f2 = conv1d(&ir, w, h, im, false);
            let f3 = conv1d(&ii, w, h, re, false);
            let f4 = conv1d(&ii, w, h, im, false);
            let (pa, pb) = (p[2] as f32, p[3] as f32);
            for k in 0..w * h {
                acc[k] += (f1[k] - f4[k]) * pa + (f2[k] + f3[k]) * pb;
            }
        }
        for (k, v) in acc.iter().enumerate() {
            o.data[k * c + ch] = v.max(0.0).powf(1.0 / gamma).clamp(0.0, 1.0);
        }
    }
    out([Value::image(o)])
}

// ------------------------------------------------------------------ bilateral

/// `cv2.bilateralFilter` for 1- or 3-channel float images (reflect-101 border).
fn bilateral_filter(img: &Image, d: usize, sigma_color: f64, sigma_space: f64) -> Image {
    let (w, h, cn) = img.whc();
    let sigma_color = if sigma_color <= 0.0 { 1.0 } else { sigma_color };
    let sigma_space = if sigma_space <= 0.0 { 1.0 } else { sigma_space };
    let gcc = -0.5 / (sigma_color * sigma_color);
    let gsc = -0.5 / (sigma_space * sigma_space);
    let radius = (d / 2).max(1) as isize;
    let (mn, mx) = img.data.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
    if ((mn as f64) - (mx as f64)).abs() < f32::EPSILON as f64 {
        return img.clone();
    }
    let len = (mx as f64 - mn as f64) as f32 * cn as f32;
    let bins = (1 << 12) * cn;
    let scale_index = bins as f32 / len;
    let mut lut = vec![0f32; bins + 2];
    let mut last = 1f32;
    for (i, l) in lut.iter_mut().enumerate() {
        if last > 0.0 {
            let val = (i as f32 / scale_index) as f64;
            *l = (val * val * gcc).exp() as f32;
            last = *l;
        }
    }
    let mut taps: Vec<(isize, isize, f32)> = Vec::new();
    for i in -radius..=radius {
        for j in -radius..=radius {
            let r = ((i * i + j * j) as f64).sqrt();
            if r > radius as f64 || (i == 0 && j == 0) {
                continue;
            }
            taps.push((i, j, (r * r * gsc).exp() as f32));
        }
    }
    let mut o = Image::new(w, h, cn);
    for y in 0..h {
        for x in 0..w {
            let center = img.px(x, y);
            let mut sum = [0f32; 3];
            let mut wsum = 0f32;
            for (dy, dx, sw) in &taps {
                let p = img.px(reflect101(x as isize + dx, w), reflect101(y as isize + dy, h));
                let mut alpha = 0f32;
                for k in 0..cn {
                    alpha += (p[k] - center[k]).abs();
                }
                alpha *= scale_index;
                let idx = alpha.floor() as usize;
                let alpha = alpha - idx as f32;
                let idx = idx.min(bins);
                let wt = sw * (lut[idx] + alpha * (lut[idx + 1] - lut[idx]));
                wsum += wt;
                for k in 0..cn {
                    sum[k] += p[k] * wt;
                }
            }
            let dst = o.px_mut(x, y);
            for k in 0..cn {
                dst[k] = (sum[k] + center[k]) / (wsum + 1.0);
            }
        }
    }
    o
}

fn bilateral(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (r, sc, ss) = (a.usize(1)?, a.f64(2)?, a.f64(3)?);
    if r == 0 || sc == 0.0 || ss == 0.0 {
        return out([Value::Image(img)]);
    }
    let (sc, d) = (sc / 255.0, r * 2 + 1);
    let res = if img.channels == 4 {
        let rgb = bilateral_filter(&img.with_channels(3), d, sc, ss);
        let alpha = bilateral_filter(&img.channel(3), d, sc, ss);
        Image::stack(&[&rgb, &alpha])?
    } else {
        bilateral_filter(&img, d, sc, ss)
    };
    out([Value::image(res)])
}

// ------------------------------------------------------------------ NL-means

/// OpenCV's `fastNlMeansDenoising` (NORM_L2) on an interleaved u8 image with 1 or 2 channels.
fn nlm_u8(src: &[u8], w: usize, h: usize, cn: usize, hval: f32, tws: usize, sws: usize) -> Vec<u8> {
    let (tp, sp) = (tws / 2, sws / 2);
    let (t, s) = (tp * 2 + 1, sp * 2 + 1);
    let fixed = (i32::MAX / (s as i32 * s as i32 * 255)) as i64;
    let tsq = t * t;
    let mut shift = 0;
    while (1usize << shift) < tsq {
        shift += 1;
    }
    let mult = (1u64 << shift) as f64 / tsq as f64;
    let max_dist = 255 * 255 * cn as i64;
    let almost_max = (max_dist as f64 / mult + 1.0) as usize;
    let denom = (hval * hval * cn as f32) as f64;
    let table: Vec<i64> = (0..almost_max)
        .map(|ad| {
            let dist = ad as f64 * mult;
            let mut wv = (-dist / denom).exp();
            if wv.is_nan() {
                wv = 1.0;
            }
            let weight = (fixed as f64 * wv).round_ties_even() as i64;
            if (weight as f64) < 0.001 * fixed as f64 { 0 } else { weight }
        })
        .collect();
    let b = (sp + tp) as isize;
    let (ew, eh) = (w + 2 * b as usize, h + 2 * b as usize);
    let mut ext = vec![0u8; ew * eh * cn];
    for y in 0..eh {
        for x in 0..ew {
            let sy = reflect101(y as isize - b, h);
            let sx = reflect101(x as isize - b, w);
            for k in 0..cn {
                ext[(y * ew + x) * cn + k] = src[(sy * w + sx) * cn + k];
            }
        }
    }
    let mut est = vec![0i64; w * h * cn];
    let mut wsum = vec![0i64; w * h];
    // rows/cols of the diff image cover pixel positions -tp..h+tp
    let (dw, dh) = (w + 2 * tp, h + 2 * tp);
    let mut integ = vec![0i64; (dw + 1) * (dh + 1)];
    for oy in 0..s {
        for ox in 0..s {
            let (oy, ox) = (oy as isize - sp as isize, ox as isize - sp as isize);
            for yy in 0..dh {
                let mut row = 0i64;
                for xx in 0..dw {
                    let (ay, ax) = (yy as isize - tp as isize + b, xx as isize - tp as isize + b);
                    let pa = ((ay as usize) * ew + ax as usize) * cn;
                    let pb = (((ay + oy) as usize) * ew + (ax + ox) as usize) * cn;
                    let mut d = 0i64;
                    for k in 0..cn {
                        let v = ext[pa + k] as i64 - ext[pb + k] as i64;
                        d += v * v;
                    }
                    row += d;
                    integ[(yy + 1) * (dw + 1) + xx + 1] = integ[yy * (dw + 1) + xx + 1] + row;
                }
            }
            for i in 0..h {
                for j in 0..w {
                    let at = |y: usize, x: usize| integ[y * (dw + 1) + x];
                    let ds = at(i + t, j + t) - at(i, j + t) - at(i + t, j) + at(i, j);
                    let wt = table[(ds >> shift) as usize];
                    let p = (((b + i as isize + oy) as usize) * ew + (b + j as isize + ox) as usize) * cn;
                    for k in 0..cn {
                        est[(i * w + j) * cn + k] += wt * ext[p + k] as i64;
                    }
                    wsum[i * w + j] += wt;
                }
            }
        }
    }
    let mut o = vec![0u8; w * h * cn];
    for (k, v) in o.iter_mut().enumerate() {
        let ws = wsum[k / cn] as u32 as u64;
        let e = est[k] as i32 as u32 as u64;
        *v = ((e + ws / 2) / ws).min(255) as u8;
    }
    o
}

fn lab_f(t: f64) -> f64 {
    if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 }
}

/// `COLOR_LBGR2Lab` for u8 (float formula; OpenCV's integer path may differ by one).
fn lbgr_to_lab(p: &[u8]) -> [u8; 3] {
    let (bl, g, r) = (p[0] as f64 / 255.0, p[1] as f64 / 255.0, p[2] as f64 / 255.0);
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * bl) / 0.950456;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * bl;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * bl) / 1.088754;
    let (fx, fy, fz) = (lab_f(x), lab_f(y), lab_f(z));
    let l = if y > 0.008856 { 116.0 * fy - 16.0 } else { 903.3 * y };
    let q = |v: f64| v.round().clamp(0.0, 255.0) as u8;
    [q(l * 255.0 / 100.0), q(500.0 * (fx - fy) + 128.0), q(200.0 * (fy - fz) + 128.0)]
}

fn lab_to_lbgr(p: &[u8]) -> [u8; 3] {
    let l = p[0] as f64 * 100.0 / 255.0;
    let (a, b) = (p[1] as f64 - 128.0, p[2] as f64 - 128.0);
    let (y, fy) = if l <= 8.0 {
        let y = l / 903.3;
        (y, 7.787 * y + 16.0 / 116.0)
    } else {
        let fy = (l + 16.0) / 116.0;
        (fy * fy * fy, fy)
    };
    let inv = |f: f64| if f > 0.206893 { f * f * f } else { (f - 16.0 / 116.0) / 7.787 };
    let x = inv(a / 500.0 + fy) * 0.950456;
    let z = inv(fy - b / 200.0) * 1.088754;
    let r = 3.240479 * x - 1.53715 * y - 0.498535 * z;
    let g = -0.969256 * x + 1.875991 * y + 0.041556 * z;
    let bl = 0.055648 * x - 0.204043 * y + 1.057311 * z;
    let q = |v: f64| (v * 255.0).round().clamp(0.0, 255.0) as u8;
    [q(bl), q(g), q(r)]
}

fn nlmeans(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (hl, hc) = (a.f32(1)?, a.f32(2)?);
    let (tws, sws) = (2 * a.usize(3)? + 1, 2 * a.usize(4)? + 1);
    let u = pil::to_u8(&img);
    let (w, h, c) = (u.w, u.h, u.c);
    if c == 1 {
        let d = nlm_u8(&u.data, w, h, 1, hl, tws, sws);
        return out([Value::image(pil::from_u8(&pil::U8 { w, h, c: 1, data: d }))]);
    }
    let lab: Vec<[u8; 3]> = u.data.chunks(c).map(lbgr_to_lab).collect();
    let l: Vec<u8> = lab.iter().map(|p| p[0]).collect();
    let ab: Vec<u8> = lab.iter().flat_map(|p| [p[1], p[2]]).collect();
    let l = nlm_u8(&l, w, h, 1, hl, tws, sws);
    let ab = nlm_u8(&ab, w, h, 2, hc, tws, sws);
    let mut data = Vec::with_capacity(w * h * c);
    for k in 0..w * h {
        data.extend_from_slice(&lab_to_lbgr(&[l[k], ab[2 * k], ab[2 * k + 1]]));
        if c == 4 {
            data.push(u.data[k * 4 + 3]);
        }
    }
    out([Value::image(pil::from_u8(&pil::U8 { w, h, c, data }))])
}
