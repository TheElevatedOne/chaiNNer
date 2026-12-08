//! OpenCV routines used by facexlib's face helper, reproduced bit for bit where
//! OpenCV uses fixed point: `warpAffine` (bilinear, constant border),
//! `resize` with `INTER_LANCZOS4` on 8-bit images, `GaussianBlur` on float64,
//! `invertAffineTransform` and `estimateAffinePartial2D` (LMEDS).

use rayon::prelude::*;

pub type Affine = [[f64; 3]; 2];

/// An 8-bit HWC image.
#[derive(Clone)]
pub struct U8Image {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub data: Vec<u8>,
}

pub fn invert_affine(m: &Affine) -> Affine {
    let d = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let (a11, a22, a12, a21) = (m[1][1] * d, m[0][0] * d, -m[0][1] * d, -m[1][0] * d);
    let b1 = -a11 * m[0][2] - a12 * m[1][2];
    let b2 = -a21 * m[0][2] - a22 * m[1][2];
    [[a11, a12, b1], [a21, a22, b2]]
}

fn cv_round(x: f64) -> i32 {
    x.round_ties_even().clamp(i32::MIN as f64, i32::MAX as f64) as i32
}

const INTER_BITS: i32 = 5;
const INTER_TAB: i32 = 1 << INTER_BITS;
const AB_BITS: i32 = 10;
const AB_SCALE: f64 = (1 << AB_BITS) as f64;

/// Source coordinates (integer part, fractional table index) of every
/// destination pixel, like `WarpAffineInvoker` for bilinear interpolation.
fn warp_coords(m: &Affine, dw: usize, dh: usize) -> Vec<(i32, i32, usize)> {
    let m = invert_affine(m);
    let round_delta = (AB_SCALE as i32) / INTER_TAB / 2;
    let adelta: Vec<i32> = (0..dw).map(|x| cv_round(m[0][0] * x as f64 * AB_SCALE)).collect();
    let bdelta: Vec<i32> = (0..dw).map(|x| cv_round(m[1][0] * x as f64 * AB_SCALE)).collect();
    let mut out = Vec::with_capacity(dw * dh);
    for y in 0..dh {
        let x0 = cv_round((m[0][1] * y as f64 + m[0][2]) * AB_SCALE) + round_delta;
        let y0 = cv_round((m[1][1] * y as f64 + m[1][2]) * AB_SCALE) + round_delta;
        for x in 0..dw {
            let xx = (x0.wrapping_add(adelta[x])) >> (AB_BITS - INTER_BITS);
            let yy = (y0.wrapping_add(bdelta[x])) >> (AB_BITS - INTER_BITS);
            let sx = (xx >> INTER_BITS).clamp(i16::MIN as i32, i16::MAX as i32);
            let sy = (yy >> INTER_BITS).clamp(i16::MIN as i32, i16::MAX as i32);
            let a = ((yy & (INTER_TAB - 1)) * INTER_TAB + (xx & (INTER_TAB - 1))) as usize;
            out.push((sx, sy, a));
        }
    }
    out
}

/// Bilinear weights of table entry `a` (`initInterTab2D`), as floats.
fn wtab_f(a: usize) -> [f32; 4] {
    let fy = (a / INTER_TAB as usize) as f32 / INTER_TAB as f32;
    let fx = (a % INTER_TAB as usize) as f32 / INTER_TAB as f32;
    let vy = [1.0 - fy, fy];
    let vx = [1.0 - fx, fx];
    [vy[0] * vx[0], vy[0] * vx[1], vy[1] * vx[0], vy[1] * vx[1]]
}

fn wtab_i(a: usize) -> [i32; 4] {
    // the products are multiples of 1/1024, so they are exact and sum to 1
    wtab_f(a).map(|w| (w * 32768.0).round_ties_even() as i32)
}

/// `cv2.warpAffine(src, m, (dw, dh), borderValue=border)` for 8-bit images.
pub fn warp_affine_u8(src: &U8Image, m: &Affine, dw: usize, dh: usize, border: &[u8]) -> U8Image {
    let c = src.c;
    let coords = warp_coords(m, dw, dh);
    let (sw, sh) = (src.w as i32, src.h as i32);
    let mut data = vec![0u8; dw * dh * c];
    data.par_chunks_mut(dw * c).enumerate().for_each(|(y, row)| {
        for x in 0..dw {
            let (sx, sy, a) = coords[y * dw + x];
            let d = &mut row[x * c..x * c + c];
            if sx >= sw || sx + 1 < 0 || sy >= sh || sy + 1 < 0 {
                d.copy_from_slice(&border[..c]);
                continue;
            }
            let w = wtab_i(a);
            let px = |xx: i32, yy: i32, k: usize| -> i32 {
                if xx >= 0 && xx < sw && yy >= 0 && yy < sh { src.data[(yy as usize * src.w + xx as usize) * c + k] as i32 } else { border[k] as i32 }
            };
            for (k, dk) in d.iter_mut().enumerate() {
                let v = px(sx, sy, k) * w[0] + px(sx + 1, sy, k) * w[1] + px(sx, sy + 1, k) * w[2] + px(sx + 1, sy + 1, k) * w[3];
                *dk = ((v + (1 << 14)) >> 15).clamp(0, 255) as u8;
            }
        }
    });
    U8Image { w: dw, h: dh, c, data }
}

/// `cv2.warpAffine` of a single-channel float64 image, border 0.
pub fn warp_affine_f64(src: &[f64], sw: usize, sh: usize, m: &Affine, dw: usize, dh: usize) -> Vec<f64> {
    let coords = warp_coords(m, dw, dh);
    let (swi, shi) = (sw as i32, sh as i32);
    let mut out = vec![0f64; dw * dh];
    out.par_chunks_mut(dw).enumerate().for_each(|(y, row)| {
        for (x, d) in row.iter_mut().enumerate() {
            let (sx, sy, a) = coords[y * dw + x];
            if sx >= swi || sx + 1 < 0 || sy >= shi || sy + 1 < 0 {
                *d = 0.0;
                continue;
            }
            let w = wtab_f(a);
            let px = |xx: i32, yy: i32| -> f64 { if xx >= 0 && xx < swi && yy >= 0 && yy < shi { src[yy as usize * sw + xx as usize] } else { 0.0 } };
            *d = px(sx, sy) * w[0] as f64 + px(sx + 1, sy) * w[1] as f64 + px(sx, sy + 1) * w[2] as f64 + px(sx + 1, sy + 1) * w[3] as f64;
        }
    });
    out
}

fn lanczos4(x: f32) -> [f32; 8] {
    const S45: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const CS: [[f64; 2]; 8] = [[1.0, 0.0], [-S45, -S45], [0.0, 1.0], [S45, -S45], [-1.0, 0.0], [S45, S45], [0.0, -1.0], [-S45, S45]];
    let mut c = [0f32; 8];
    let mut sum = 0f32;
    let y0 = -(x as f64 + 3.0) * std::f64::consts::PI * 0.25;
    let (s0, c0) = (y0.sin(), y0.cos());
    for i in 0..8 {
        let y = x + 3.0 - i as f32;
        c[i] = if y.abs() >= 1e-6 {
            let y = -(y as f64) * std::f64::consts::PI * 0.25;
            ((CS[i][0] * s0 + CS[i][1] * c0) / (y * y)) as f32
        } else {
            1e30
        };
        sum += c[i];
    }
    let sum = 1.0 / sum;
    c.map(|v| v * sum)
}

/// Lanczos4 taps of every destination index: (first source index, fixed-point weights).
fn lanczos_tab(src: usize, dst: usize) -> Vec<(i64, [i32; 8])> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let s = f.floor();
            let c = lanczos4(f - s);
            (s as i64 - 3, c.map(|v| (v * 2048.0).round_ties_even().clamp(-32768.0, 32767.0) as i32))
        })
        .collect()
}

/// `cv2.resize(src, (dw, dh), interpolation=cv2.INTER_LANCZOS4)` for 8-bit images.
pub fn resize_lanczos4_u8(src: &U8Image, dw: usize, dh: usize) -> U8Image {
    if (dw, dh) == (src.w, src.h) {
        return src.clone();
    }
    let c = src.c;
    let xt = lanczos_tab(src.w, dw);
    let yt = lanczos_tab(src.h, dh);
    let clampi = |i: i64, n: usize| i.clamp(0, n as i64 - 1) as usize;
    // horizontal pass of every source row
    let rows: Vec<Vec<i32>> = (0..src.h)
        .into_par_iter()
        .map(|y| {
            let s = &src.data[y * src.w * c..(y + 1) * src.w * c];
            let mut r = vec![0i32; dw * c];
            for (x, (x0, w)) in xt.iter().enumerate() {
                for k in 0..c {
                    let mut v = 0i32;
                    for (j, wj) in w.iter().enumerate() {
                        v += s[clampi(x0 + j as i64, src.w) * c + k] as i32 * wj;
                    }
                    r[x * c + k] = v;
                }
            }
            r
        })
        .collect();
    let mut data = vec![0u8; dw * dh * c];
    data.par_chunks_mut(dw * c).enumerate().for_each(|(y, out)| {
        let (y0, w) = yt[y];
        for (i, o) in out.iter_mut().enumerate() {
            let mut v = 0i64;
            for (j, wj) in w.iter().enumerate() {
                v += rows[clampi(y0 + j as i64, src.h)][i] as i64 * *wj as i64;
            }
            let v = v as i32;
            *o = ((v.wrapping_add(1 << 21)) >> 22).clamp(0, 255) as u8;
        }
    });
    U8Image { w: dw, h: dh, c, data }
}

fn reflect101(i: isize, n: usize) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let mut i = i;
    loop {
        if i < 0 {
            i = -i;
        } else if i >= n {
            i = 2 * n - 2 - i;
        } else {
            return i as usize;
        }
    }
}

/// `cv2.GaussianBlur(img, (k, k), sigma)` on a single-channel float64 image.
pub fn gaussian_blur_f64(src: &[f64], w: usize, h: usize, k: usize, sigma: f64) -> Vec<f64> {
    let s2 = -0.5 / (sigma * sigma);
    let mut kern: Vec<f64> = (0..k)
        .map(|i| {
            let x = i as f64 - (k - 1) as f64 * 0.5;
            (s2 * x * x).exp()
        })
        .collect();
    let sum: f64 = kern.iter().sum();
    let inv = 1.0 / sum;
    kern.iter_mut().for_each(|v| *v *= inv);
    let r = (k / 2) as isize;
    let mut tmp = vec![0f64; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let s = &src[y * w..(y + 1) * w];
        for (x, o) in row.iter_mut().enumerate() {
            let mut v = 0.0;
            for (j, kj) in kern.iter().enumerate() {
                v += kj * s[reflect101(x as isize + j as isize - r, w)];
            }
            *o = v;
        }
    });
    let mut out = vec![0f64; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut v = kern[r as usize] * tmp[y * w + x];
            for j in 1..=r {
                v += kern[(r + j) as usize] * (tmp[reflect101(y as isize + j, h) * w + x] + tmp[reflect101(y as isize - j, h) * w + x]);
            }
            *o = v;
        }
    });
    out
}

fn similarity_lsq(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Affine {
    let n = src.len() as f64;
    let (mut sx, mut sy, mut dx, mut dy) = (0.0, 0.0, 0.0, 0.0);
    for (p, q) in src.iter().zip(dst) {
        sx += p[0];
        sy += p[1];
        dx += q[0];
        dy += q[1];
    }
    let (sx, sy, dx, dy) = (sx / n, sy / n, dx / n, dy / n);
    let (mut num_a, mut num_b, mut den) = (0.0, 0.0, 0.0);
    for (p, q) in src.iter().zip(dst) {
        let (px, py, qx, qy) = (p[0] - sx, p[1] - sy, q[0] - dx, q[1] - dy);
        num_a += px * qx + py * qy;
        num_b += px * qy - py * qx;
        den += px * px + py * py;
    }
    let (a, b) = if den > 0.0 { (num_a / den, num_b / den) } else { (1.0, 0.0) };
    [[a, -b, dx - (a * sx - b * sy)], [b, a, dy - (b * sx + a * sy)]]
}

fn err2(m: &Affine, p: [f64; 2], q: [f64; 2]) -> f64 {
    let x = m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] - q[0];
    let y = m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] - q[1];
    x * x + y * y
}

/// `cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)[0]`: the 2-point
/// similarity with the least median error, then a least-squares refit on its inliers.
pub fn estimate_affine_partial_lmeds(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Affine {
    let n = src.len();
    if n < 2 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    }
    let mut best: Option<(f64, Affine)> = None;
    for i in 0..n {
        for j in i + 1..n {
            let m = similarity_lsq(&[src[i], src[j]], &[dst[i], dst[j]]);
            let mut e: Vec<f64> = (0..n).map(|k| err2(&m, src[k], dst[k])).collect();
            e.sort_by(|a, b| a.total_cmp(b));
            let med = e[n / 2];
            if best.as_ref().is_none_or(|(b, _)| med < *b) {
                best = Some((med, m));
            }
        }
    }
    let (med, m) = best.unwrap();
    let sigma = 2.5 * 1.4826 * (1.0 + 5.0 / (n as f64 - 2.0)) * med.max(0.0).sqrt();
    let t = (sigma * sigma).max(f64::EPSILON);
    let (mut s2, mut d2) = (vec![], vec![]);
    for k in 0..n {
        if err2(&m, src[k], dst[k]) <= t {
            s2.push(src[k]);
            d2.push(dst[k]);
        }
    }
    if s2.len() < 2 { m } else { similarity_lsq(&s2, &d2) }
}
