//! Re-implementations of the OpenCV functions the Python nodes call, with
//! OpenCV's conventions (BGR order, border modes, rounding).

use rayon::prelude::*;

use crate::image::Image;

// ---------------------------------------------------------------- color

/// `cv2.cvtColor(img, COLOR_BGR2HLS)` for float images: H in 0..360, L and S in 0..1.
pub fn bgr_to_hls(p: &[f32]) -> [f32; 3] {
    let (b, g, r) = (p[0], p[1], p[2]);
    let vmax = r.max(g).max(b);
    let vmin = r.min(g).min(b);
    let diff = vmax - vmin;
    let l = (vmax + vmin) * 0.5;
    let (mut h, mut s) = (0.0, 0.0);
    if diff > f32::EPSILON {
        s = if l < 0.5 { diff / (vmax + vmin) } else { diff / (2.0 - vmax - vmin) };
        let d = 60.0 / diff;
        h = if vmax == r {
            (g - b) * d
        } else if vmax == g {
            (b - r) * d + 120.0
        } else {
            (r - g) * d + 240.0
        };
        if h < 0.0 {
            h += 360.0;
        }
    }
    [h, l, s]
}

/// `cv2.cvtColor(img, COLOR_HLS2BGR)` for float images.
pub fn hls_to_bgr(h: f32, l: f32, s: f32) -> [f32; 3] {
    if s == 0.0 {
        return [l, l, l];
    }
    const SECTOR: [[usize; 3]; 6] = [[1, 3, 0], [1, 0, 2], [3, 0, 1], [0, 2, 1], [0, 1, 3], [2, 1, 0]];
    let p2 = if l <= 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p1 = 2.0 * l - p2;
    let mut h = h * (6.0 / 360.0);
    while h < 0.0 {
        h += 6.0;
    }
    while h >= 6.0 {
        h -= 6.0;
    }
    let sector = (h.floor() as usize).min(5);
    let f = h - sector as f32;
    let tab = [p2, p1, p1 + (p2 - p1) * (1.0 - f), p1 + (p2 - p1) * f];
    let k = SECTOR[sector];
    [tab[k[0]], tab[k[1]], tab[k[2]]]
}

// ---------------------------------------------------------------- threshold

/// `cv2.threshold` types.
pub fn threshold(img: &Image, thresh: f32, maxval: f32, kind: i64) -> Image {
    img.map(|v| match kind {
        0 => {
            if v > thresh { maxval } else { 0.0 }
        }
        1 => {
            if v > thresh { 0.0 } else { maxval }
        }
        2 => {
            if v > thresh { thresh } else { v }
        }
        3 => {
            if v > thresh { v } else { 0.0 }
        }
        _ => {
            if v > thresh { 0.0 } else { v }
        }
    })
}

/// Otsu's threshold of an 8-bit histogram (OpenCV's `getThreshVal_Otsu_8u`).
pub fn otsu(hist: &[u64; 256], total: u64) -> f64 {
    let scale = 1.0 / total as f64;
    let mut mu = 0.0;
    for (i, h) in hist.iter().enumerate() {
        mu += i as f64 * *h as f64;
    }
    mu *= scale;
    let (mut mu1, mut q1) = (0.0f64, 0.0f64);
    let (mut max_sigma, mut max_val) = (0.0f64, 0.0f64);
    for (i, h) in hist.iter().enumerate() {
        let p_i = *h as f64 * scale;
        mu1 *= q1;
        q1 += p_i;
        let q2 = 1.0 - q1;
        if q1.min(q2) < f64::EPSILON || q1.max(q2) > 1.0 - f64::EPSILON {
            continue;
        }
        mu1 = (mu1 + i as f64 * p_i) / q1;
        let mu2 = (mu - q1 * mu1) / q2;
        let sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
        if sigma > max_sigma {
            max_sigma = sigma;
            max_val = i as f64;
        }
    }
    max_val
}

/// The triangle threshold of an 8-bit histogram (OpenCV's `getThreshVal_Triangle_8u`).
pub fn triangle(hist: &[u64; 256]) -> f64 {
    let n = 256i32;
    let h = |i: i32| hist[i as usize] as f64;
    let mut left_bound = 0i32;
    let mut right_bound = 0i32;
    let mut max_ind = 0i32;
    for i in 0..n {
        if hist[i as usize] > 0 {
            left_bound = i;
            break;
        }
    }
    if left_bound > 0 {
        left_bound -= 1;
    }
    for i in (1..n).rev() {
        if hist[i as usize] > 0 {
            right_bound = i;
            break;
        }
    }
    if right_bound < n - 1 {
        right_bound += 1;
    }
    let mut max = 0.0;
    for i in 0..n {
        if h(i) > max {
            max = h(i);
            max_ind = i;
        }
    }
    let mut flip = false;
    let mut hist_v: Vec<f64> = (0..n).map(h).collect();
    if max_ind - left_bound < right_bound - max_ind {
        flip = true;
        hist_v.reverse();
        left_bound = n - 1 - right_bound;
        max_ind = n - 1 - max_ind;
    }
    let mut thresh = left_bound;
    let a = hist_v[max_ind as usize];
    let b = (left_bound - max_ind) as f64;
    let mut dist = 0.0;
    for i in left_bound + 1..=max_ind {
        let tempdist = a * i as f64 + b * hist_v[i as usize];
        if tempdist > dist {
            dist = tempdist;
            thresh = i;
        }
    }
    thresh -= 1;
    if flip {
        thresh = n - 1 - thresh;
    }
    thresh as f64
}

// ---------------------------------------------------------------- filters

/// Index with OpenCV's `BORDER_REFLECT_101` (default border): `gfedcb|abcdefgh|gfedcba`.
#[inline]
pub fn reflect101(i: isize, n: usize) -> usize {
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

/// `BORDER_REPLICATE`: `aaaaaa|abcdefgh|hhhhhhh`.
#[inline]
pub fn replicate(i: isize, n: usize) -> usize {
    i.clamp(0, n as isize - 1) as usize
}

/// `BORDER_REFLECT`: `fedcba|abcdefgh|hgfedcb`.
#[inline]
pub fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    let mut i = i;
    loop {
        if i < 0 {
            i = -i - 1;
        } else if i >= n {
            i = 2 * n - 1 - i;
        } else {
            return i as usize;
        }
    }
}

pub type Border = fn(isize, usize) -> usize;

/// Separable filter with float kernels (`cv2.sepFilter2D` for float images).
pub fn sep_filter(img: &Image, kx: &[f32], ky: &[f32], border: Border) -> Image {
    let (w, h, c) = (img.width, img.height, img.channels);
    let rx = (kx.len() / 2) as isize;
    let ry = (ky.len() / 2) as isize;
    let mut tmp = Image::new(w, h, c);
    tmp.data.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
        let src = img.row(y);
        for x in 0..w {
            for ch in 0..c {
                let mut s = 0.0f32;
                for (k, wt) in kx.iter().enumerate() {
                    let sx = border(x as isize + k as isize - rx, w);
                    s += src[sx * c + ch] * wt;
                }
                row[x * c + ch] = s;
            }
        }
    });
    let mut out = Image::new(w, h, c);
    out.data.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
        for (k, wt) in ky.iter().enumerate() {
            let sy = border(y as isize + k as isize - ry, h);
            let src = tmp.row(sy);
            for (o, s) in row.iter_mut().zip(src) {
                *o += s * wt;
            }
        }
    });
    out
}

/// OpenCV 4.8's `getGaussianKernelBitExact` (softdouble, here IEEE double).
pub fn gaussian_kernel_exact(n: usize, sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 {
        let fixed: Option<&[f64]> = match n {
            1 => Some(&[1.0]),
            3 => Some(&[0.25, 0.5, 0.25]),
            5 => Some(&[0.0625, 0.25, 0.375, 0.25, 0.0625]),
            7 => Some(&[0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125]),
            9 => Some(&[4.0 / 256.0, 13.0 / 256.0, 30.0 / 256.0, 51.0 / 256.0, 60.0 / 256.0, 51.0 / 256.0, 30.0 / 256.0, 13.0 / 256.0, 4.0 / 256.0]),
            _ => None,
        };
        if let Some(f) = fixed {
            return f.to_vec();
        }
    }
    let sigma_x = if sigma > 0.0 { sigma } else { (n as f64).mul_add(0.15, 0.35) };
    let scale2 = -0.125 / (sigma_x * sigma_x);
    let n2 = (n - 1) / 2;
    let mut values = Vec::with_capacity(n2);
    let mut sum = 0f64;
    let mut x = 1 - n as i64;
    for _ in 0..n2 {
        let t = ((x * x) as f64 * scale2).exp();
        values.push(t);
        sum += t;
        x += 2;
    }
    sum *= 2.0;
    sum += 1.0;
    if n % 2 == 0 {
        sum += 1.0;
    }
    let mul1 = 1.0 / sum;
    let mut r = vec![0f64; n];
    for i in 0..n2 {
        let t = values[i] * mul1;
        r[i] = t;
        r[n - 1 - i] = t;
    }
    r[n2] = mul1;
    if n % 2 == 0 {
        r[n2 + 1] = r[n2];
    }
    r
}

/// OpenCV's `getGaussianKernel(ksize, sigma, CV_32F)` (4.8: the bit-exact kernel as float).
pub fn gaussian_kernel(ksize: usize, sigma: f64) -> Vec<f32> {
    gaussian_kernel_exact(ksize, sigma).into_iter().map(|v| v as f32).collect()
}

/// The 8-bit fixed-point kernel (`getGaussianKernelFixedPoint_ED`, 8 fraction bits).
fn gaussian_kernel_u8(n: usize, sigma: f64) -> Vec<u32> {
    let k = gaussian_kernel_exact(n, sigma);
    let n2 = n / 2;
    let mut r = vec![0u32; n];
    let mut err = 0f64;
    let mut sum = 0i64;
    for i in 0..n2 {
        let adj = k[i] * 256.0 + err;
        let v = adj.round_ties_even() as i64;
        err = adj - v as f64;
        r[i] = v as u32;
        r[n - 1 - i] = v as u32;
        sum += v;
    }
    r[n2] = (256 - 2 * sum) as u32;
    r
}

/// `cv2.GaussianBlur` on a single-channel u8 image (OpenCV's bit-exact fixed-point path).
pub fn gaussian_blur_u8(src: &[u8], w: usize, h: usize, ksize: usize, sigma: f64, border: Border) -> Vec<u8> {
    let k = gaussian_kernel_u8(ksize, sigma);
    let r = (ksize / 2) as isize;
    let mut tmp = vec![0u32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0u32;
            for (i, kv) in k.iter().enumerate() {
                s += kv * src[y * w + border(x as isize + i as isize - r, w)] as u32;
            }
            tmp[y * w + x] = s.min(0xffff);
        }
    }
    let mut o = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0u64;
            for (i, kv) in k.iter().enumerate() {
                s += *kv as u64 * tmp[border(y as isize + i as isize - r, h) * w + x] as u64;
            }
            o[y * w + x] = ((s.min(u32::MAX as u64) + (1 << 15)) >> 16).min(255) as u8;
        }
    }
    o
}

/// `cv2.GaussianBlur(img, (0, 0), sigmaX, sigmaY)` for float images (sigmaY 0 = sigmaX).
pub fn gaussian_blur(img: &Image, sigma_x: f64, sigma_y: f64) -> Image {
    gaussian_blur_border(img, sigma_x, sigma_y, reflect101)
}

pub fn gaussian_blur_border(img: &Image, sigma_x: f64, sigma_y: f64, border: Border) -> Image {
    let sigma_y = if sigma_y <= 0.0 { sigma_x } else { sigma_y };
    let ksize = |s: f64| ((s * 4.0 * 2.0 + 1.0).round_ties_even() as usize) | 1;
    let kx = gaussian_kernel(ksize(sigma_x), sigma_x);
    let ky = gaussian_kernel(ksize(sigma_y), sigma_y);
    sep_filter(img, &kx, &ky, border)
}

/// `cv2.filter2D` (correlation, float) with a small dense kernel; rows of `k` are y.
pub fn filter2d(img: &Image, k: &[Vec<f32>], border: Border) -> Image {
    let (w, h, c) = (img.width, img.height, img.channels);
    let (ay, ax) = ((k.len() / 2) as isize, (k[0].len() / 2) as isize);
    let taps: Vec<(isize, isize, f32)> = k
        .iter()
        .enumerate()
        .flat_map(|(y, r)| r.iter().enumerate().filter(|(_, v)| **v != 0.0).map(move |(x, v)| (y as isize - ay, x as isize - ax, *v)))
        .collect();
    let mut o = Image::new(w, h, c);
    o.data.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            for ch in 0..c {
                let mut s = 0f32;
                for (dy, dx, v) in &taps {
                    let sx = border(x as isize + dx, w);
                    let sy = border(y as isize + dy, h);
                    s += img.data[(sy * w + sx) * c + ch] * v;
                }
                row[x * c + ch] = s;
            }
        }
    });
    o
}

/// `cv2.resize(INTER_LINEAR)` for float images.
pub fn resize_linear(img: &Image, dw: usize, dh: usize) -> Image {
    let tab = |ss: usize, ds: usize| -> Vec<(usize, usize, f32)> {
        let scale = 1.0 / (ds as f64 / ss as f64);
        (0..ds)
            .map(|d| {
                let mut f = ((d as f64 + 0.5) * scale - 0.5) as f32;
                let mut s = f.floor() as isize;
                f -= s as f32;
                if s < 0 {
                    f = 0.0;
                    s = 0;
                }
                if s >= ss as isize - 1 {
                    f = 0.0;
                    s = ss as isize - 1;
                }
                let s = s as usize;
                (s, (s + 1).min(ss - 1), f)
            })
            .collect()
    };
    let (xt, yt) = (tab(img.width, dw), tab(img.height, dh));
    let c = img.channels;
    let hrow = |y: usize| -> Vec<f32> {
        let src = img.row(y);
        let mut r = vec![0f32; dw * c];
        for (dx, (s0, s1, f)) in xt.iter().enumerate() {
            for ch in 0..c {
                r[dx * c + ch] = if *f == 0.0 { src[s0 * c + ch] } else { src[s0 * c + ch] * (1.0 - f) + src[s1 * c + ch] * f };
            }
        }
        r
    };
    let mut o = Image::new(dw, dh, c);
    o.data.par_chunks_mut(dw * c).enumerate().for_each(|(dy, row)| {
        let (s0, s1, f) = yt[dy];
        let (r0, r1) = (hrow(s0), hrow(s1));
        for i in 0..row.len() {
            row[i] = r0[i] * (1.0 - f) + r1[i] * f;
        }
    });
    o
}

/// OpenCV's `computeResizeAreaTab`: (dst, src, weight) entries.
fn area_tab(ss: usize, ds: usize, scale: f64) -> Vec<(usize, usize, f32)> {
    let mut t = Vec::new();
    for dx in 0..ds {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell = scale.min(ss as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as isize;
        let sx2 = (fsx2.floor() as isize).min(ss as isize - 1);
        sx1 = sx1.min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            t.push((dx, (sx1 - 1) as usize, ((sx1 as f64 - fsx1) / cell) as f32));
        }
        for sx in sx1..sx2 {
            t.push((dx, sx as usize, (1.0 / cell) as f32));
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            t.push((dx, sx2 as usize, ((fsx2 - sx2 as f64).min(1.0).min(cell) / cell) as f32));
        }
    }
    t
}

/// `cv2.resize(INTER_AREA)` when downscaling, for float images.
pub fn resize_area(img: &Image, dw: usize, dh: usize) -> Image {
    let (sw, sh, c) = (img.width, img.height, img.channels);
    let sx = 1.0 / (dw as f64 / sw as f64);
    let sy = 1.0 / (dh as f64 / sh as f64);
    let (isx, isy) = (sx.round() as usize, sy.round() as usize);
    if (sx - isx as f64).abs() < f64::EPSILON && (sy - isy as f64).abs() < f64::EPSILON && isx >= 1 && isy >= 1 {
        // resizeAreaFast: plain block average
        let scale = 1.0 / (isx * isy) as f32;
        let mut o = Image::new(dw, dh, c);
        for y in 0..dh {
            for x in 0..dw {
                for ch in 0..c {
                    let mut s = 0f32;
                    for yy in 0..isy {
                        for xx in 0..isx {
                            s += img.px((x * isx + xx).min(sw - 1), (y * isy + yy).min(sh - 1))[ch];
                        }
                    }
                    o.px_mut(x, y)[ch] = s * scale;
                }
            }
        }
        return o;
    }
    let xt = area_tab(sw, dw, sx);
    let yt = area_tab(sh, dh, sy);
    let mut o = Image::new(dw, dh, c);
    let mut sum = vec![0f32; dw * c];
    let mut prev: Option<usize> = None;
    for (dy, sy, beta) in &yt {
        let src = img.row(*sy);
        let mut buf = vec![0f32; dw * c];
        for (dx, sx, a) in &xt {
            for ch in 0..c {
                buf[dx * c + ch] += src[sx * c + ch] * a;
            }
        }
        if prev != Some(*dy) {
            if let Some(p) = prev {
                o.data[p * dw * c..(p + 1) * dw * c].copy_from_slice(&sum);
            }
            for (s, b) in sum.iter_mut().zip(&buf) {
                *s = beta * b;
            }
            prev = Some(*dy);
        } else {
            for (s, b) in sum.iter_mut().zip(&buf) {
                *s += beta * b;
            }
        }
    }
    if let Some(p) = prev {
        o.data[p * dw * c..(p + 1) * dw * c].copy_from_slice(&sum);
    }
    o
}

/// chaiNNer's `fast_gaussian_blur` (downscale, blur, upscale, post-blur).
pub fn fast_gaussian_blur(img: &Image, sigma_x: f64, sigma_y: f64) -> Image {
    if sigma_x == 0.0 || sigma_y == 0.0 {
        return img.clone();
    }
    let factor = |s: f64| -> f64 { match s {
        s if s < 11.0 => 1.0,
        s if s < 15.0 => 1.25,
        s if s < 20.0 => 1.5,
        s if s < 25.0 => 2.0,
        s if s < 30.0 => 2.5,
        s if s < 50.0 => 3.0,
        s if s < 100.0 => 4.0,
        s if s < 200.0 => 6.0,
        _ => 8.0,
    } };
    let sizing = |size: usize, sigma: f64, f: f64| -> (usize, f64, f64) {
        if f <= 1.0 {
            return (size, 0.0, sigma);
        }
        let down = (size as f64 / f).ceil() as usize;
        let f = size as f64 / down as f64;
        (down, (sigma * sigma - f * f).sqrt() / f, f)
    };
    let f = factor(sigma_x).min(factor(sigma_y));
    let (hd, yds, yus) = sizing(img.height, sigma_y, f);
    let (wd, xds, xus) = sizing(img.width, sigma_x, f);
    let mut img = img.clone();
    if hd != img.height || wd != img.width {
        let (w, h) = (img.width, img.height);
        img = resize_area(&img, wd, hd);
        img = gaussian_blur_border(&img, xds, yds, reflect);
        img = resize_linear(&img, w, h);
    }
    if xus != 0.0 || yus != 0.0 {
        img = gaussian_blur_border(&img, xus, yus, reflect);
    }
    img
}

/// `cv2.medianBlur` (replicated border), per channel.
pub fn median_blur(img: &Image, ksize: usize) -> Image {
    let (w, h, c) = (img.width, img.height, img.channels);
    let r = (ksize / 2) as isize;
    let mut o = Image::new(w, h, c);
    o.data.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
        let mut v = Vec::with_capacity(ksize * ksize);
        for x in 0..w {
            for ch in 0..c {
                v.clear();
                for dy in -r..=r {
                    for dx in -r..=r {
                        let sx = replicate(x as isize + dx, w);
                        let sy = replicate(y as isize + dy, h);
                        v.push(img.data[(sy * w + sx) * c + ch]);
                    }
                }
                v.sort_by(|a, b| a.total_cmp(b));
                row[x * c + ch] = v[v.len() / 2];
            }
        }
    });
    o
}

/// `cv2.boxFilter` / `cv2.blur` (normalized) with a w×h kernel.
pub fn box_blur(img: &Image, kw: usize, kh: usize, border: Border) -> Image {
    let kx = vec![1.0 / kw as f32; kw];
    let ky = vec![1.0 / kh as f32; kh];
    sep_filter_anchor(img, &kx, &ky, border)
}

/// Like `sep_filter` but with OpenCV's default anchor for even kernels (k/2).
pub fn sep_filter_anchor(img: &Image, kx: &[f32], ky: &[f32], border: Border) -> Image {
    sep_filter(img, kx, ky, border)
}

/// 8-bit histogram of a single-channel u8 image.
pub fn histogram(data: &[u8]) -> [u64; 256] {
    let mut h = [0u64; 256];
    for v in data {
        h[*v as usize] += 1;
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hls_round_trip() {
        for p in [[0.1f32, 0.5, 0.9], [0.9, 0.2, 0.2], [0.3, 0.3, 0.3], [0.0, 1.0, 0.5]] {
            let [h, l, s] = bgr_to_hls(&p);
            let q = hls_to_bgr(h, l, s);
            for i in 0..3 {
                assert!((p[i] - q[i]).abs() < 1e-5, "{p:?} {q:?}");
            }
        }
    }

    #[test]
    fn borders() {
        assert_eq!(reflect101(-1, 5), 1);
        assert_eq!(reflect101(5, 5), 3);
        assert_eq!(reflect(-1, 5), 0);
        assert_eq!(replicate(9, 5), 4);
    }
}

// ---------------------------------------------------------------- morphology

/// `cv2.getStructuringElement(shape, (w, h))`: 0 rect, 1 cross, 2 ellipse.
pub fn structuring_element(shape: i64, w: usize, h: usize) -> Vec<Vec<bool>> {
    let mut k = vec![vec![false; w]; h];
    let (r, c) = ((h / 2) as i64, (w / 2) as i64);
    let inv_r2 = if r > 0 { 1.0 / (r * r) as f64 } else { 0.0 };
    for (i, row) in k.iter_mut().enumerate() {
        let (j1, j2) = match shape {
            0 => (0, w as i64),
            1 => {
                if i as i64 == r { (0, w as i64) } else { (c, c + 1) }
            }
            _ => {
                let dy = i as i64 - r;
                if dy.abs() <= r {
                    let dx = crate::util::round_half_even(c as f64 * (((r * r - dy * dy) as f64) * inv_r2).sqrt()) as i64;
                    ((c - dx).max(0), (c + dx + 1).min(w as i64))
                } else {
                    (0, 0)
                }
            }
        };
        for j in j1..j2 {
            row[j as usize] = true;
        }
    }
    k
}

/// `cv2.erode` / `cv2.dilate` (default border: ignored), any channel count.
pub fn morph(img: &Image, kernel: &[Vec<bool>], dilate: bool, iterations: usize) -> Image {
    let kh = kernel.len();
    let kw = kernel.first().map_or(0, Vec::len);
    let (ay, ax) = ((kh / 2) as isize, (kw / 2) as isize);
    let offsets: Vec<(isize, isize)> = (0..kh)
        .flat_map(|y| (0..kw).map(move |x| (y, x)))
        .filter(|(y, x)| kernel[*y][*x])
        .map(|(y, x)| (y as isize - ay, x as isize - ax))
        .collect();
    let (w, h, c) = (img.width, img.height, img.channels);
    let mut cur = img.clone();
    for _ in 0..iterations {
        let src = cur.clone();
        cur.data.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                for ch in 0..c {
                    let mut v = if dilate { f32::NEG_INFINITY } else { f32::INFINITY };
                    for (dy, dx) in &offsets {
                        let (sx, sy) = (x as isize + dx, y as isize + dy);
                        if sx < 0 || sy < 0 || sx >= w as isize || sy >= h as isize {
                            continue;
                        }
                        let s = src.data[(sy as usize * w + sx as usize) * c + ch];
                        v = if dilate { v.max(s) } else { v.min(s) };
                    }
                    if v.is_finite() {
                        row[x * c + ch] = v;
                    }
                }
            }
        });
    }
    cur
}
