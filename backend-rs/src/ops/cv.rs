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

/// OpenCV's `getGaussianKernel(ksize, sigma)` (float).
pub fn gaussian_kernel(ksize: usize, sigma: f64) -> Vec<f32> {
    const SMALL: [&[f32]; 4] = [&[1.0], &[0.25, 0.5, 0.25], &[0.0625, 0.25, 0.375, 0.25, 0.0625], &[0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125]];
    if ksize % 2 == 1 && ksize <= 7 && sigma <= 0.0 {
        return SMALL[ksize / 2].to_vec();
    }
    let sigma = if sigma > 0.0 { sigma } else { ((ksize as f64 - 1.0) * 0.5 - 1.0) * 0.3 + 0.8 };
    let scale2 = -0.5 / (sigma * sigma);
    let mut k: Vec<f64> = (0..ksize)
        .map(|i| {
            let x = i as f64 - (ksize as f64 - 1.0) * 0.5;
            (scale2 * x * x).exp()
        })
        .collect();
    let sum: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= sum);
    k.into_iter().map(|v| v as f32).collect()
}

/// `cv2.GaussianBlur(img, (0, 0), sigmaX, sigmaY)` for float images.
pub fn gaussian_blur(img: &Image, sigma_x: f64, sigma_y: f64) -> Image {
    let ksize = |s: f64| ((s * 4.0 * 2.0 + 1.0).round() as usize) | 1; // depth CV_32F: round(sigma*4*2+1)|1
    let kx = if sigma_x > 0.0 { gaussian_kernel(ksize(sigma_x), sigma_x) } else { vec![1.0] };
    let ky = if sigma_y > 0.0 { gaussian_kernel(ksize(sigma_y), sigma_y) } else { vec![1.0] };
    sep_filter(img, &kx, &ky, reflect101)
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
