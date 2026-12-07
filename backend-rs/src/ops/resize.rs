//! Resizing with the filters of chaiNNer's `ResizeFilter` (separable
//! convolution, widened kernels when downscaling, like Pillow/chainner_ext).

use rayon::prelude::*;

use crate::image::Image;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Nearest,
    Box,
    Linear,
    CatRom,
    Lanczos,
    Hermite,
    Mitchell,
    BSpline,
    Hamming,
    Hann,
    Lagrange,
    Gauss,
}

impl Filter {
    /// From the Python enum value (`ResizeFilter`); -1 (auto) is `None`.
    pub fn from_value(v: i64) -> Option<Filter> {
        Some(match v {
            0 => Filter::Nearest,
            4 => Filter::Box,
            2 => Filter::Linear,
            3 => Filter::CatRom,
            1 => Filter::Lanczos,
            5 => Filter::Hermite,
            6 => Filter::Mitchell,
            7 => Filter::BSpline,
            8 => Filter::Hamming,
            9 => Filter::Hann,
            10 => Filter::Lagrange,
            11 => Filter::Gauss,
            _ => return None,
        })
    }

    fn support(self) -> f64 {
        match self {
            Filter::Nearest | Filter::Box => 0.5,
            Filter::Linear | Filter::Hermite | Filter::Hamming => 1.0,
            Filter::CatRom | Filter::Mitchell | Filter::BSpline | Filter::Lagrange | Filter::Gauss => 2.0,
            Filter::Hann => 2.0,
            Filter::Lanczos => 3.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        let ax = x.abs();
        match self {
            Filter::Nearest | Filter::Box => {
                if (-0.5..0.5).contains(&x) { 1.0 } else { 0.0 }
            }
            Filter::Linear => (1.0 - ax).max(0.0),
            Filter::Hermite => cubic(ax, 0.0, 0.0),
            Filter::CatRom => cubic(ax, 0.0, 0.5),
            Filter::Mitchell => cubic(ax, 1.0 / 3.0, 1.0 / 3.0),
            Filter::BSpline => cubic(ax, 1.0, 0.0),
            Filter::Lanczos => {
                if ax < 3.0 { sinc(x) * sinc(x / 3.0) } else { 0.0 }
            }
            Filter::Hamming => {
                if ax < 1.0 { sinc(x) * (0.54 + 0.46 * (std::f64::consts::PI * x).cos()) } else { 0.0 }
            }
            Filter::Hann => {
                if ax < 2.0 { sinc(x) * (0.5 + 0.5 * (std::f64::consts::PI * x / 2.0).cos()) } else { 0.0 }
            }
            Filter::Lagrange => {
                // 4-point Lagrange (cubic) interpolation kernel
                if ax < 1.0 {
                    0.5 * (ax - 2.0) * (ax + 1.0) * (ax - 1.0)
                } else if ax < 2.0 {
                    -(ax - 1.0) * (ax - 2.0) * (ax - 3.0) / 6.0
                } else {
                    0.0
                }
            }
            Filter::Gauss => {
                if ax < 2.0 { (-2.0 * x * x).exp() * (2.0 / std::f64::consts::PI).sqrt() } else { 0.0 }
            }
        }
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let p = std::f64::consts::PI * x;
        p.sin() / p
    }
}

/// Mitchell–Netravali cubic with parameters B and C.
fn cubic(x: f64, b: f64, c: f64) -> f64 {
    if x < 1.0 {
        ((12.0 - 9.0 * b - 6.0 * c) * x * x * x + (-18.0 + 12.0 * b + 6.0 * c) * x * x + (6.0 - 2.0 * b)) / 6.0
    } else if x < 2.0 {
        ((-b - 6.0 * c) * x * x * x + (6.0 * b + 30.0 * c) * x * x + (-12.0 * b - 48.0 * c) * x + (8.0 * b + 24.0 * c)) / 6.0
    } else {
        0.0
    }
}

/// Per output position: first source index and its weights.
fn coefficients(src: usize, dst: usize, filter: Filter) -> Vec<(usize, Vec<f32>)> {
    let scale = src as f64 / dst as f64;
    let fscale = scale.max(1.0);
    let support = filter.support() * fscale;
    (0..dst)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let lo = ((center - support).floor() as isize).max(0) as usize;
            let hi = ((center + support).ceil() as usize).min(src);
            let mut w: Vec<f64> = (lo..hi).map(|j| filter.weight((j as f64 + 0.5 - center) / fscale)).collect();
            let sum: f64 = w.iter().sum();
            if sum != 0.0 {
                w.iter_mut().for_each(|v| *v /= sum);
            } else if !w.is_empty() {
                // nothing overlaps: take the nearest pixel
                let k = ((center - lo as f64).floor() as usize).min(w.len() - 1);
                w.iter_mut().for_each(|v| *v = 0.0);
                w[k] = 1.0;
            }
            (lo, w.into_iter().map(|v| v as f32).collect())
        })
        .collect()
}

fn resize_horizontal(img: &Image, w: usize, filter: Filter) -> Image {
    let c = img.channels;
    let coeffs = coefficients(img.width, w, filter);
    let mut out = Image::new(w, img.height, c);
    out.data.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
        let src = img.row(y);
        for (x, (lo, ws)) in coeffs.iter().enumerate() {
            let o = &mut row[x * c..(x + 1) * c];
            for (k, wt) in ws.iter().enumerate() {
                let s = &src[(lo + k) * c..(lo + k + 1) * c];
                for ch in 0..c {
                    o[ch] += s[ch] * wt;
                }
            }
        }
    });
    out
}

fn resize_vertical(img: &Image, h: usize, filter: Filter) -> Image {
    let c = img.channels;
    let stride = img.width * c;
    let coeffs = coefficients(img.height, h, filter);
    let mut out = Image::new(img.width, h, c);
    out.data.par_chunks_mut(stride).enumerate().for_each(|(y, row)| {
        let (lo, ws) = &coeffs[y];
        for (k, wt) in ws.iter().enumerate() {
            let src = img.row(lo + k);
            for (o, s) in row.iter_mut().zip(src) {
                *o += s * wt;
            }
        }
    });
    out
}

fn nearest(img: &Image, w: usize, h: usize) -> Image {
    let c = img.channels;
    let mut out = Image::new(w, h, c);
    let xs: Vec<usize> = (0..w).map(|x| (((x as f64 + 0.5) * img.width as f64 / w as f64) as usize).min(img.width - 1)).collect();
    out.data.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
        let sy = (((y as f64 + 0.5) * img.height as f64 / h as f64) as usize).min(img.height - 1);
        for (x, sx) in xs.iter().enumerate() {
            row[x * c..(x + 1) * c].copy_from_slice(img.px(*sx, sy));
        }
    });
    out
}

/// Plain resize, no alpha handling; values are clamped to 0..=1 afterwards.
pub fn resize(img: &Image, w: usize, h: usize, filter: Filter) -> Image {
    let w = w.max(1);
    let h = h.max(1);
    if (img.width, img.height) == (w, h) && matches!(filter, Filter::Nearest | Filter::Box) {
        return img.clone();
    }
    if filter == Filter::Nearest {
        return nearest(img, w, h);
    }
    let tmp = if img.width != w { resize_horizontal(img, w, filter) } else { img.clone() };
    let out = if img.height != h { resize_vertical(&tmp, h, filter) } else { tmp };
    out.clip()
}

pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

pub fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// chaiNNer's `resize`: `filter` None = auto (Lanczos up, Box down),
/// premultiplied alpha unless `separate_alpha`, optional gamma correction.
pub fn resize_image(img: &Image, w: usize, h: usize, filter: Option<Filter>, separate_alpha: bool, gamma: bool) -> anyhow::Result<Image> {
    let bytes = w as f64 * h as f64 * img.channels as f64 * 4.0;
    let gb = (1u64 << 30) as f64;
    if bytes > 16.0 * gb {
        anyhow::bail!("Resize would require {:.3} GB of memory, but only 16 GB are allowed.", bytes / gb);
    }
    let filter = filter.unwrap_or(if w > img.width || h > img.height { Filter::Lanczos } else { Filter::Box });
    if (img.width, img.height) == (w, h) && matches!(filter, Filter::Nearest | Filter::Box) {
        return Ok(img.clone());
    }
    let separate_alpha = separate_alpha || filter == Filter::Nearest;
    let c = img.channels;
    let premultiply = !separate_alpha && c == 4;
    let mut src = img.clone();
    if gamma {
        let k = c.min(3);
        src.data.par_chunks_mut(c).for_each(|p| p[..k].iter_mut().for_each(|v| *v = srgb_to_linear(*v)));
    }
    if premultiply {
        src.data.par_chunks_mut(4).for_each(|p| {
            let a = p[3];
            p[0] *= a;
            p[1] *= a;
            p[2] *= a;
        });
    }
    let mut out = resize(&src, w, h, filter);
    if premultiply {
        out.data.par_chunks_mut(4).for_each(|p| {
            let r = 1.0 / p[3].max(0.0001);
            p[0] = (p[0] * r).min(1.0);
            p[1] = (p[1] * r).min(1.0);
            p[2] = (p[2] * r).min(1.0);
        });
    }
    if gamma {
        let k = c.min(3);
        out.data.par_chunks_mut(c).for_each(|p| p[..k].iter_mut().for_each(|v| *v = linear_to_srgb(*v)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_downscale_averages() {
        let mut img = Image::new(4, 1, 1);
        img.data = vec![0.0, 1.0, 0.0, 1.0];
        let r = resize(&img, 2, 1, Filter::Box);
        assert!((r.data[0] - 0.5).abs() < 1e-6 && (r.data[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn constant_stays_constant() {
        let img = Image::filled(7, 5, &[0.3, 0.6, 0.9]);
        for f in [Filter::Linear, Filter::CatRom, Filter::Lanczos, Filter::Mitchell, Filter::Gauss, Filter::Hann] {
            let r = resize(&img, 13, 3, f);
            assert!(r.data.iter().zip([0.3, 0.6, 0.9].iter().cycle()).all(|(a, b)| (a - b).abs() < 1e-4), "{f:?}");
        }
    }
}
