//! Resizing exactly like the Python backend: `nodes/impl/resize.py` on top of
//! chainner_ext's `resize`, which is `image_ops::scale` from chaiNNer-rs.

use anyhow::{Result, bail};
use image_core::{ClipFloat, NDimImage, Shape, Size};
use image_ops::scale::{Filter as NativeFilter, FloatPixelFormat, PixelFormat};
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
    /// From the Python `ResizeFilter` value; -1 (auto) is `None`.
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

    fn native(self) -> NativeFilter {
        match self {
            Filter::Nearest => NativeFilter::Nearest,
            Filter::Box => NativeFilter::Box,
            Filter::Linear => NativeFilter::Linear,
            Filter::CatRom => NativeFilter::CubicCatrom,
            Filter::Lanczos => NativeFilter::Lanczos3,
            Filter::Hermite => NativeFilter::Hermite,
            Filter::Mitchell => NativeFilter::CubicMitchell,
            Filter::BSpline => NativeFilter::CubicBSpline,
            Filter::Hamming => NativeFilter::Hamming,
            Filter::Hann => NativeFilter::Hann,
            Filter::Lagrange => NativeFilter::Lagrange,
            Filter::Gauss => NativeFilter::Gauss,
        }
    }
}

fn scale_px<P, const N: usize>(img: &Image, size: Size, filter: NativeFilter) -> Result<Vec<f32>>
where
    P: Clone + Default + From<[f32; N]> + Into<[f32; N]>,
    FloatPixelFormat<P>: PixelFormat<InputPixel = P, OutputPixel = P>,
{
    let pixels: Vec<P> = img.data.chunks_exact(N).map(|c| P::from(c.try_into().unwrap())).collect();
    let src = image_core::Image::new(Size::new(img.width, img.height), pixels);
    let out = image_ops::scale::scale(src.view(), size, filter)
        .map_err(|_| anyhow::anyhow!("Not enough memory to allocate a {}x{} image.", size.width, size.height))?;
    Ok(out.take().into_iter().flat_map(|p| p.into()).collect())
}

/// chainner_ext's `resize` (no alpha handling).
pub fn native_resize(img: &Image, w: usize, h: usize, filter: Filter, gamma_correction: bool) -> Result<Image> {
    let size = Size::new(w, h);
    let nf = filter.native();
    let gamma = gamma_correction && filter != Filter::Nearest;
    let mut src = img.clone();
    if gamma {
        let mut nd = NDimImage::new(Shape::new(src.width, src.height, src.channels), std::mem::take(&mut src.data));
        image_ops::gamma::gamma_ndim(&mut nd, 2.2);
        src.data = nd.data().to_vec();
    }
    let mut data = match img.channels {
        1 => {
            let s = image_core::Image::new(Size::new(src.width, src.height), src.data.clone());
            image_ops::scale::scale(s.view(), size, nf)
                .map_err(|_| anyhow::anyhow!("Not enough memory to allocate a {w}x{h} image."))?
                .take()
        }
        3 => scale_px::<[f32; 3], 3>(&src, size, nf)?,
        4 => scale_px::<[f32; 4], 4>(&src, size, nf)?,
        c => bail!("Expected 1, 3 or 4 channels but found {c}."),
    };
    if filter != Filter::Nearest && filter != Filter::Linear {
        // the filters may overshoot
        data.par_iter_mut().for_each(|x| *x = x.clip(0.0, 1.0));
    }
    if gamma {
        let mut nd = NDimImage::new(Shape::new(w, h, img.channels), data);
        image_ops::gamma::gamma_ndim(&mut nd, 1.0 / 2.2);
        data = nd.data().to_vec();
    }
    Image::from_data(w, h, img.channels, data)
}

/// Plain resize (used for previews).
pub fn resize(img: &Image, w: usize, h: usize, filter: Filter) -> Image {
    native_resize(img, w.max(1), h.max(1), filter, false).unwrap_or_else(|_| img.clone())
}

/// chaiNNer's `resize`: `filter` None = auto (Lanczos up, Box down),
/// premultiplied alpha unless `separate_alpha`, optional gamma correction.
pub fn resize_image(img: &Image, w: usize, h: usize, filter: Option<Filter>, separate_alpha: bool, gamma: bool) -> Result<Image> {
    let bytes = w as f64 * h as f64 * img.channels as f64 * 4.0;
    let gb = (1u64 << 30) as f64;
    if bytes > 16.0 * gb {
        bail!("Resize would require {} GB of memory, but only 16 GB are allowed.", (bytes / gb * 1000.0).round() / 1000.0);
    }
    let filter = filter.unwrap_or(if w > img.width || h > img.height { Filter::Lanczos } else { Filter::Box });
    if (img.width, img.height) == (w, h) && matches!(filter, Filter::Nearest | Filter::Box) {
        return Ok(img.clone());
    }
    let separate_alpha = separate_alpha || filter == Filter::Nearest;
    let premultiply = !separate_alpha && img.channels == 4;
    let mut src = img.clone();
    if premultiply {
        src.data.par_chunks_mut(4).for_each(|p| {
            let a = p[3];
            p[0] *= a;
            p[1] *= a;
            p[2] *= a;
        });
    }
    let mut out = native_resize(&src, w, h, filter, gamma)?;
    if premultiply {
        out.data.par_chunks_mut(4).for_each(|p| {
            let r = 1.0 / p[3].max(0.0001);
            p[0] = (p[0] * r).min(1.0);
            p[1] = (p[1] * r).min(1.0);
            p[2] = (p[2] * r).min(1.0);
            p[3] = p[3].min(1.0);
        });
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
}
