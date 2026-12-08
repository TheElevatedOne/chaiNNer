//! Images as the Python backend has them: `f32`, height × width × channels
//! (1, 3 or 4), values normally in 0..=1, colour order BGR / BGRA (OpenCV).

use anyhow::{Result, bail};
use rayon::prelude::*;

#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<f32>,
}

impl Image {
    pub fn new(width: usize, height: usize, channels: usize) -> Self {
        Self { width, height, channels, data: vec![0.0; width * height * channels] }
    }

    pub fn from_data(width: usize, height: usize, channels: usize, data: Vec<f32>) -> Result<Self> {
        if data.len() != width * height * channels {
            bail!("image data has {} values, expected {}x{}x{}", data.len(), width, height, channels);
        }
        Ok(Self { width, height, channels, data })
    }

    pub fn filled(width: usize, height: usize, value: &[f32]) -> Self {
        let mut data = Vec::with_capacity(width * height * value.len());
        for _ in 0..width * height {
            data.extend_from_slice(value);
        }
        Self { width, height, channels: value.len(), data }
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize) -> usize {
        (y * self.width + x) * self.channels
    }

    #[inline]
    pub fn px(&self, x: usize, y: usize) -> &[f32] {
        let i = self.idx(x, y);
        &self.data[i..i + self.channels]
    }

    #[inline]
    pub fn px_mut(&mut self, x: usize, y: usize) -> &mut [f32] {
        let i = self.idx(x, y);
        let c = self.channels;
        &mut self.data[i..i + c]
    }

    pub fn row(&self, y: usize) -> &[f32] {
        let s = self.width * self.channels;
        &self.data[y * s..(y + 1) * s]
    }

    pub fn shape(&self) -> (usize, usize, usize) {
        (self.height, self.width, self.channels)
    }

    /// (width, height, channels).
    pub fn whc(&self) -> (usize, usize, usize) {
        (self.width, self.height, self.channels)
    }

    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Applies `f` to every value.
    pub fn map(&self, f: impl Fn(f32) -> f32 + Sync) -> Image {
        let data = self.data.par_iter().map(|&v| f(v)).collect();
        Image { width: self.width, height: self.height, channels: self.channels, data }
    }

    /// Applies `f` to every pixel (all channels at once).
    pub fn map_px(&self, out_channels: usize, f: impl Fn(&[f32], &mut [f32]) + Sync) -> Image {
        let mut out = Image::new(self.width, self.height, out_channels);
        out.data
            .par_chunks_mut(out_channels)
            .zip(self.data.par_chunks(self.channels))
            .for_each(|(o, i)| f(i, o));
        out
    }

    pub fn clip(&self) -> Image {
        self.map(|v| v.clamp(0.0, 1.0))
    }

    /// Converts between 1, 3 and 4 channels like chaiNNer's `as_target_channels`.
    pub fn with_channels(&self, c: usize) -> Image {
        if c == self.channels {
            return self.clone();
        }
        match (self.channels, c) {
            (1, 3) => self.map_px(3, |i, o| o.fill(i[0])),
            (1, 4) => self.map_px(4, |i, o| {
                o[..3].fill(i[0]);
                o[3] = 1.0;
            }),
            (3, 4) => self.map_px(4, |i, o| {
                o[..3].copy_from_slice(i);
                o[3] = 1.0;
            }),
            (3 | 4, 1) => self.map_px(1, |i, o| o[0] = gray(i)),
            (4, 3) => self.map_px(3, |i, o| o.copy_from_slice(&i[..3])),
            _ => self.clone(),
        }
    }

    /// Channel `c` as a single-channel image.
    pub fn channel(&self, c: usize) -> Image {
        self.map_px(1, |i, o| o[0] = i[c])
    }

    pub fn stack(channels: &[&Image]) -> Result<Image> {
        let Some(first) = channels.first() else { bail!("no channels") };
        let (w, h) = first.size();
        if channels.iter().any(|c| c.size() != (w, h)) {
            bail!("all channels must have the same size");
        }
        let n: usize = channels.iter().map(|c| c.channels).sum();
        let mut out = Image::new(w, h, n);
        out.data.par_chunks_mut(n).enumerate().for_each(|(p, o)| {
            let mut k = 0;
            for c in channels {
                let s = &c.data[p * c.channels..(p + 1) * c.channels];
                o[k..k + s.len()].copy_from_slice(s);
                k += s.len();
            }
        });
        Ok(out)
    }

    /// `img[y:y+h, x:x+w]` (clipped to the image).
    pub fn crop(&self, x: usize, y: usize, w: usize, h: usize) -> Image {
        let x = x.min(self.width);
        let y = y.min(self.height);
        let w = w.min(self.width - x);
        let h = h.min(self.height - y);
        let c = self.channels;
        let mut out = Image::new(w, h, c);
        out.data.par_chunks_mut((w * c).max(1)).enumerate().for_each(|(r, row)| {
            let src = self.row(y + r);
            row.copy_from_slice(&src[x * c..(x + w) * c]);
        });
        out
    }

    /// `np.concatenate(images, axis=1)`.
    pub fn hconcat(images: &[&Image]) -> Result<Image> {
        let Some(first) = images.first() else { bail!("nothing to concatenate") };
        let (h, c) = (first.height, first.channels);
        if images.iter().any(|i| i.height != h || i.channels != c) {
            bail!("all the input array dimensions except for the concatenation axis must match exactly");
        }
        let w: usize = images.iter().map(|i| i.width).sum();
        let mut out = Image::new(w, h, c);
        out.data.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
            let mut x = 0;
            for img in images {
                let r = img.row(y);
                row[x..x + r.len()].copy_from_slice(r);
                x += r.len();
            }
        });
        Ok(out)
    }

    /// `np.concatenate(images, axis=0)`.
    pub fn vconcat(images: &[&Image]) -> Result<Image> {
        let Some(first) = images.first() else { bail!("nothing to concatenate") };
        let (w, c) = (first.width, first.channels);
        if images.iter().any(|i| i.width != w || i.channels != c) {
            bail!("all the input array dimensions except for the concatenation axis must match exactly");
        }
        let h: usize = images.iter().map(|i| i.height).sum();
        let mut data = Vec::with_capacity(w * h * c);
        for img in images {
            data.extend_from_slice(&img.data);
        }
        Ok(Image { width: w, height: h, channels: c, data })
    }

    // ------------------------------------------------------------ 8/16 bit

    /// `to_uint8` with `normalized=True`: clip, ×255, round.
    pub fn to_u8(&self) -> Vec<u8> {
        self.data.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect()
    }

    pub fn to_u16(&self) -> Vec<u16> {
        self.data.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect()
    }

    // ------------------------------------------------------------ image crate

    /// From the `image` crate (RGB order) to chaiNNer's BGR order.
    pub fn from_dynamic(img: &::image::DynamicImage) -> Image {
        use ::image::DynamicImage as D;
        let (w, h) = (img.width() as usize, img.height() as usize);
        let (c, data): (usize, Vec<f32>) = match img {
            D::ImageLuma8(b) => (1, b.as_raw().iter().map(|&v| v as f32 / 255.0).collect()),
            D::ImageLuma16(b) => (1, b.as_raw().iter().map(|&v| v as f32 / 65535.0).collect()),
            D::ImageLumaA8(_) | D::ImageLumaA16(_) | D::ImageRgba8(_) | D::ImageRgba16(_) | D::ImageRgba32F(_) => {
                (4, img.to_rgba32f().into_raw())
            }
            D::ImageRgb8(b) => (3, b.as_raw().iter().map(|&v| v as f32 / 255.0).collect()),
            D::ImageRgb16(b) => (3, b.as_raw().iter().map(|&v| v as f32 / 65535.0).collect()),
            D::ImageRgb32F(b) => (3, b.as_raw().clone()),
            _ => (4, img.to_rgba32f().into_raw()),
        };
        let mut out = Image { width: w, height: h, channels: c, data };
        out.swap_rb();
        out
    }

    /// To the `image` crate (RGB order), 8 bit.
    pub fn to_dynamic_u8(&self) -> ::image::DynamicImage {
        use ::image::{DynamicImage, ImageBuffer};
        let mut img = self.clone();
        img.swap_rb();
        let (w, h) = (self.width as u32, self.height as u32);
        let raw = img.to_u8();
        match self.channels {
            1 => DynamicImage::ImageLuma8(ImageBuffer::from_raw(w, h, raw).unwrap()),
            3 => DynamicImage::ImageRgb8(ImageBuffer::from_raw(w, h, raw).unwrap()),
            _ => DynamicImage::ImageRgba8(ImageBuffer::from_raw(w, h, raw).unwrap()),
        }
    }

    pub fn to_dynamic_u16(&self) -> ::image::DynamicImage {
        use ::image::{DynamicImage, ImageBuffer};
        let mut img = self.clone();
        img.swap_rb();
        let (w, h) = (self.width as u32, self.height as u32);
        let raw = img.to_u16();
        match self.channels {
            1 => DynamicImage::ImageLuma16(ImageBuffer::from_raw(w, h, raw).unwrap()),
            3 => DynamicImage::ImageRgb16(ImageBuffer::from_raw(w, h, raw).unwrap()),
            _ => DynamicImage::ImageRgba16(ImageBuffer::from_raw(w, h, raw).unwrap()),
        }
    }

    pub fn to_dynamic_f32(&self) -> ::image::DynamicImage {
        use ::image::{DynamicImage, ImageBuffer};
        let img = self.with_channels(if self.channels == 1 { 3 } else { self.channels });
        let mut img = img;
        img.swap_rb();
        let (w, h) = (self.width as u32, self.height as u32);
        match img.channels {
            3 => DynamicImage::ImageRgb32F(ImageBuffer::from_raw(w, h, img.data).unwrap()),
            _ => DynamicImage::ImageRgba32F(ImageBuffer::from_raw(w, h, img.data).unwrap()),
        }
    }

    /// Swaps channel 0 and 2 (RGB ↔ BGR) in place.
    pub fn swap_rb(&mut self) {
        if self.channels >= 3 {
            let c = self.channels;
            self.data.par_chunks_mut(c).for_each(|p| p.swap(0, 2));
        }
    }
}

/// Grey value of a BGR(A) pixel (OpenCV's BGR2GRAY weights).
#[inline]
pub fn gray(p: &[f32]) -> f32 {
    0.114 * p[0] + 0.587 * p[1] + 0.299 * p[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_conversions() {
        let img = Image::filled(2, 2, &[0.1, 0.2, 0.3]);
        assert_eq!(img.with_channels(4).px(1, 1), &[0.1, 0.2, 0.3, 1.0]);
        let g = img.with_channels(1);
        assert!((g.px(0, 0)[0] - (0.114 * 0.1 + 0.587 * 0.2 + 0.299 * 0.3)).abs() < 1e-6);
    }

    #[test]
    fn dynamic_round_trip_keeps_bgr() {
        let img = Image::filled(3, 1, &[1.0, 0.0, 0.0]); // blue in BGR
        let d = img.to_dynamic_u8();
        assert_eq!(d.to_rgb8().get_pixel(0, 0).0, [0, 0, 255]);
        let back = Image::from_dynamic(&d);
        assert_eq!(back.px(0, 0), &[1.0, 0.0, 0.0]);
    }
}

// ------------------------------------------------------------ chainner_ext interop

impl Image {
    pub fn to_ndim(&self) -> image_core::NDimImage {
        image_core::NDimImage::new(image_core::Shape::new(self.width, self.height, self.channels), self.data.clone())
    }

    pub fn from_ndim(nd: &image_core::NDimImage) -> Image {
        let s = nd.shape();
        Image { width: s.width, height: s.height, channels: s.channels, data: nd.data().to_vec() }
    }

    /// Splits off the alpha channel of a 4-channel image.
    pub fn split_alpha(&self) -> (Image, Option<Image>) {
        if self.channels == 4 { (self.with_channels(3), Some(self.channel(3))) } else { (self.clone(), None) }
    }

    /// Adds an alpha channel back (`np.dstack`).
    pub fn with_alpha(&self, alpha: Option<&Image>) -> Image {
        match alpha {
            Some(a) => Image::stack(&[self, a]).expect("same size"),
            None => self.clone(),
        }
    }
}
