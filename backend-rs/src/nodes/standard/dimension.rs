//! image (dimensions): padding, crop, resize, bounding box, dimensions.

use anyhow::{Result, bail, ensure};
use glam::{Vec3A, Vec4};
use image_core::Size;

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::ops::cv;
use crate::ops::resize::{Filter, resize_image};
use crate::util::round_half_up;
use crate::value::{Args, Color, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:pad", pad);
    r.regular("chainner:image:crop", crop);
    r.regular("chainner:image:remove_border", remove_border);
    r.regular("chainner:image:crop_content", crop_content);
    r.regular("chainner:image:resize", resize);
    r.regular("chainner:image:resize_pixel_art", resize_pixel_art);
    r.regular("chainner:image:resize_to_side", resize_to_side);
    r.regular("chainner:image:get_bbox", get_bbox);
    r.regular("chainner:image:get_dims", |_, a| {
        let i = a.image(0)?;
        out([Value::Number(i.width as f64), Value::Number(i.height as f64), Value::Number(i.channels as f64)])
    });
}

#[derive(Clone, Copy)]
pub struct Padding {
    pub top: usize,
    pub right: usize,
    pub bottom: usize,
    pub left: usize,
}

impl Padding {
    pub fn all(v: usize) -> Self {
        Self { top: v, right: v, bottom: v, left: v }
    }

    fn is_empty(&self) -> bool {
        self.top == 0 && self.right == 0 && self.bottom == 0 && self.left == 0
    }
}

/// `cv2.copyMakeBorder` with a border index function or a constant.
pub fn copy_make_border(img: &Image, p: Padding, border: Option<cv::Border>, value: &[f32]) -> Image {
    let (w, h, c) = (img.width, img.height, img.channels);
    let (nw, nh) = (w + p.left + p.right, h + p.top + p.bottom);
    let mut o = Image::new(nw, nh, c);
    for y in 0..nh {
        for x in 0..nw {
            let sx = x as isize - p.left as isize;
            let sy = y as isize - p.top as isize;
            let dst = o.px_mut(x, y);
            if sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h {
                dst.copy_from_slice(img.px(sx as usize, sy as usize));
            } else if let Some(b) = border {
                dst.copy_from_slice(img.px(b(sx, w), b(sy, h)));
            } else {
                for (ch, d) in dst.iter_mut().enumerate() {
                    *d = value.get(ch).copied().unwrap_or(0.0);
                }
            }
        }
    }
    o
}

fn wrap(i: isize, n: usize) -> usize {
    i.rem_euclid(n as isize) as usize
}

/// chaiNNer's `create_border` (BorderType values from the Python enum).
pub fn create_border(img: &Image, border_type: i64, p: Padding, color: Option<&Color>) -> Result<Image> {
    if p.is_empty() {
        return Ok(img.clone());
    }
    let c = img.channels;
    Ok(match border_type {
        4 => copy_make_border(img, p, Some(cv::reflect101), &[]),
        3 => copy_make_border(img, p, Some(wrap), &[]),
        1 => copy_make_border(img, p, Some(cv::replicate), &[]),
        0 => copy_make_border(img, p, None, if c == 4 { &[0.0, 0.0, 0.0, 1.0] } else { &[0.0] }),
        6 => copy_make_border(img, p, None, &vec![1.0; c]),
        5 => copy_make_border(&img.with_channels(4), p, None, &[0.0]),
        7 => {
            let color = color.ok_or_else(|| anyhow::anyhow!("Creating a border with a custom color requires supplying a custom color."))?;
            let (img, value) = if color.channels() > c {
                (img.with_channels(color.channels()), color.0.clone())
            } else if c > color.channels() {
                (img.clone(), Image::from_data(1, 1, color.channels(), color.0.clone())?.with_channels(c).data)
            } else {
                (img.clone(), color.0.clone())
            };
            copy_make_border(&img, p, None, &value)
        }
        other => bail!("Unknown border type {other}"),
    })
}

fn pad(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let bt = a.i64(1)?;
    let color = a.color(2).ok();
    let n = |i| a.usize(i);
    let res = match a.i64(3)? {
        0 => create_border(&img, bt, Padding::all(n(4)?), color.as_ref())?,
        1 => create_border(&img, bt, Padding { top: n(6)?, right: n(7)?, bottom: n(8)?, left: n(5)? }, color.as_ref())?,
        _ => {
            let (left, top, width, height) = (n(5)? as i64, n(6)? as i64, n(9)? as i64, n(10)? as i64);
            let r = width - left - img.width as i64;
            let b = height - top - img.height as i64;
            let padded = create_border(
                &img,
                bt,
                Padding { top: top as usize, right: r.max(0) as usize, bottom: b.max(0) as usize, left: left as usize },
                color.as_ref(),
            )?;
            if r < 0 || b < 0 { padded.crop(0, 0, width as usize, height as usize) } else { padded }
        }
    };
    out([Value::image(res)])
}

fn crop(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (w, h) = (img.width, img.height);
    let n = |i| a.usize(i);
    let res = match a.i64(1)? {
        0 => {
            let amt = n(2)?;
            if amt == 0 {
                return out([Value::Image(img)]);
            }
            ensure!(2 * amt < h, "Cropped area would result in an image with no height");
            ensure!(2 * amt < w, "Cropped area would result in an image with no width");
            img.crop(amt, amt, w - 2 * amt, h - 2 * amt)
        }
        1 => {
            let (l, t, r, b) = (n(3)?, n(4)?, n(5)?, n(6)?);
            if l == 0 && t == 0 && r == 0 && b == 0 {
                return out([Value::Image(img)]);
            }
            ensure!(t + b < h, "Cropped area would result in an image with no height");
            ensure!(l + r < w, "Cropped area would result in an image with no width");
            img.crop(l, t, w - l - r, h - t - b)
        }
        _ => {
            let (l, t) = (n(3)?, n(4)?);
            ensure!(t < h, "Cropped area would result in an image with no height");
            ensure!(l < w, "Cropped area would result in an image with no width");
            img.crop(l, t, n(7)?, n(8)?)
        }
    };
    out([Value::image(res)])
}

#[derive(Clone, Copy, Debug)]
struct Section {
    start: usize,
    end: usize,
}

impl Section {
    fn len(&self) -> usize {
        self.end - self.start
    }

    fn distance_to(&self, i: usize) -> usize {
        if i < self.start {
            self.start - i
        } else if i >= self.end {
            i - self.end
        } else {
            0
        }
    }
}

fn inner_section(is_content: &[bool], select: i64) -> Section {
    let size = is_content.len();
    let mut sections = Vec::new();
    let mut start = None;
    for (i, c) in is_content.iter().enumerate() {
        if !c {
            if let Some(s) = start.take() {
                sections.push(Section { start: s, end: i });
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        sections.push(Section { start: s, end: size });
    }
    if sections.is_empty() {
        return Section { start: 0, end: size };
    }
    match select {
        1 => Section { start: sections[0].start, end: sections.last().unwrap().end },
        2 => {
            // np.argmin: the first minimum
            let mut best = 0;
            for (k, s) in sections.iter().enumerate() {
                if s.distance_to(size / 2) < sections[best].distance_to(size / 2) {
                    best = k;
                }
            }
            sections[best]
        }
        _ => {
            // max(): the first maximum
            let mut best = 0;
            for (k, s) in sections.iter().enumerate() {
                if s.len() > sections[best].len() {
                    best = k;
                }
            }
            sections[best]
        }
    }
}

/// `np.median(border, axis=0)` of the 1px frame.
fn border_color(img: &Image) -> Vec<f32> {
    let (w, h, c) = (img.width, img.height, img.channels);
    let mut px: Vec<&[f32]> = Vec::new();
    for x in 0..w {
        px.push(img.px(x, 0));
    }
    for x in 0..w {
        px.push(img.px(x, h - 1));
    }
    for y in 0..h {
        px.push(img.px(0, y));
    }
    for y in 0..h {
        px.push(img.px(w - 1, y));
    }
    (0..c)
        .map(|ch| {
            let mut v: Vec<f32> = px.iter().map(|p| p[ch]).collect();
            v.sort_by(|a, b| a.total_cmp(b));
            let n = v.len();
            if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
        })
        .collect()
}

fn remove_border(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let tol = a.f32(1)? / 100.0;
    let select = a.i64(2)?;
    let padding = a.usize(3)?;
    let (w, h, c) = (img.width, img.height, img.channels);
    let bc = border_color(&img);
    let content: Vec<bool> = img
        .data
        .chunks(c)
        .map(|p| p.iter().zip(&bc).map(|(v, b)| (v - b).abs()).sum::<f32>() / c as f32 > tol)
        .collect();
    let at = |x: usize, y: usize| content[y * w + x];
    // horizontally
    let horiz: Vec<bool> = (0..w).map(|x| (0..h).any(|y| at(x, y))).collect();
    let sw = inner_section(&horiz, select);
    // vertically, within the selected columns
    let vert: Vec<bool> = (0..h).map(|y| (sw.start..sw.end).any(|x| at(x, y))).collect();
    let sh = inner_section(&vert, select);
    let (mut x, y, mut cw, ch) = (sw.start, sh.start, sw.len(), sh.len());
    if select != 1 {
        let horiz2: Vec<bool> = (sw.start..sw.end).map(|x| (sh.start..sh.end).any(|y| at(x, y))).collect();
        let s2 = inner_section(&horiz2, 1);
        x += s2.start;
        cw = s2.len();
    }
    // add padding, intersect with the image
    let x0 = x.saturating_sub(padding);
    let y0 = y.saturating_sub(padding);
    let x1 = (x + cw + padding).min(w);
    let y1 = (y + ch + padding).min(h);
    out([Value::image(img.crop(x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)))])
}

fn crop_content(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    if img.channels < 4 {
        return out([Value::Image(img)]);
    }
    let t = (a.f32(1)? / 100.0).min(0.99999);
    let (w, h) = (img.width, img.height);
    let opaque = |x: usize, y: usize| img.px(x, y)[3] > t;
    let rows: Vec<usize> = (0..h).filter(|y| (0..w).any(|x| opaque(x, *y))).collect();
    if rows.is_empty() {
        bail!("Crop results in empty image.");
    }
    let cols: Vec<usize> = (0..w).filter(|x| (0..h).any(|y| opaque(*x, y))).collect();
    let (y0, y1) = (rows[0], rows[rows.len() - 1] + 1);
    let (x0, x1) = (cols[0], cols[cols.len() - 1] + 1);
    out([Value::image(img.crop(x0, y0, x1 - x0, y1 - y0))])
}

fn filter_of(a: &Args, i: usize) -> Result<Option<Filter>> {
    Ok(Filter::from_value(a.i64(i)?))
}

fn resize(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (w, h) = if a.i64(1)? == 0 {
        let s = a.f64(2)? / 100.0;
        ((round_half_up(img.width as f64 * s) as usize).max(1), (round_half_up(img.height as f64 * s) as usize).max(1))
    } else {
        (a.usize(3)?, a.usize(4)?)
    };
    out([Value::image(resize_image(&img, w, h, filter_of(&a, 5)?, a.bool(6)?, false)?)])
}

/// chaiNNer's `resize_to_side_conditional`.
pub fn resize_to_side_dims(w: usize, h: usize, target: usize, side: &str, condition: &str) -> (usize, usize) {
    let keep = |b: usize| match condition {
        "downscale" => target > b,
        "upscale" => target < b,
        _ => false,
    };
    let t = target as f64;
    let sc = |base: usize, v: usize| (round_half_up(t / base as f64 * v as f64) as usize).max(1);
    match side {
        "width" => {
            if keep(w) { (w, h) } else { (target, sc(w, h)) }
        }
        "height" => {
            if keep(h) { (w, h) } else { (sc(h, w), target) }
        }
        "shorter side" => {
            let m = w.min(h);
            if keep(m) { (w, h) } else { (sc(m, w), sc(m, h)) }
        }
        _ => {
            let m = w.max(h);
            if keep(m) { (w, h) } else { (sc(m, w), sc(m, h)) }
        }
    }
}

fn resize_to_side(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (w, h) = resize_to_side_dims(img.width, img.height, a.usize(1)?, &a.choice(2)?, &a.choice(3)?);
    out([Value::image(resize_image(&img, w, h, filter_of(&a, 4)?, false, false)?)])
}

fn pixel_art<P>(img: &Image, algorithm: &str, scale: u32, to: impl Fn(&[f32]) -> P, back: impl Fn(&P) -> Vec<f32>) -> Result<Image>
where
    P: image_core::FromFlat + Default + Copy + PartialEq + image_ops::pixel_art::IntoYuv + std::ops::Add<P, Output = P> + std::ops::Mul<f32, Output = P> + Sync,
{
    use image_ops::pixel_art as pa;
    let src = image_core::Image::new(Size::new(img.width, img.height), img.data.chunks(img.channels).map(&to).collect());
    let r = match (algorithm, scale) {
        ("adv_mame", 2) => pa::adv_mame_2x(&src),
        ("adv_mame", 3) => pa::adv_mame_3x(&src),
        ("adv_mame", 4) => pa::adv_mame_4x(&src),
        ("eagle", 2) => pa::eagle_2x(&src),
        ("eagle", 3) => pa::eagle_3x(&src),
        ("super_eagle", 2) => pa::super_eagle_2x(&src),
        ("sai", 2) => pa::sai_2x(&src),
        ("super_sai", 2) => pa::super_sai_2x(&src),
        ("hqx", 2) => pa::hq2x(&src),
        ("hqx", 3) => pa::hq3x(&src),
        ("hqx", 4) => pa::hq4x(&src),
        _ => bail!("Scale {scale} is not supported for pixel art upscaling algorithm '{algorithm}'."),
    };
    let size = r.size();
    let data: Vec<f32> = r.data().iter().flat_map(&back).collect();
    Image::from_data(size.width, size.height, img.channels, data)
}

fn resize_pixel_art(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let m = a.choice(1)?;
    let algorithm = &m[..m.len() - 2];
    let scale = match m.as_str() {
        "adv_mame4x" | "hqx4x" => 4,
        "adv_mame3x" | "eagle3x" | "hqx3x" => 3,
        _ => 2,
    };
    let res = match img.channels {
        1 => pixel_art::<f32>(&img, algorithm, scale, |p| p[0], |p| vec![*p])?,
        3 => pixel_art::<Vec3A>(&img, algorithm, scale, |p| Vec3A::new(p[0], p[1], p[2]), |p| p.to_array().to_vec())?,
        _ => pixel_art::<Vec4>(&img, algorithm, scale, |p| Vec4::new(p[0], p[1], p[2], p[3]), |p| p.to_array().to_vec())?,
    };
    out([Value::image(res)])
}

fn get_bbox(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let t = (a.f32(1)? / 100.0).min(0.99999);
    let (w, h) = (img.width, img.height);
    let on = |x: usize, y: usize| img.px(x, y).iter().any(|v| *v > t);
    let rows: Vec<usize> = (0..h).filter(|y| (0..w).any(|x| on(x, *y))).collect();
    if rows.is_empty() {
        bail!("Resulting bounding box is empty.");
    }
    let cols: Vec<usize> = (0..w).filter(|x| (0..h).any(|y| on(*x, y))).collect();
    let (x, y) = (cols[0], rows[0]);
    let bw = cols[cols.len() - 1] + 1 - x;
    let bh = rows[rows.len() - 1] + 1 - y;
    out([Value::Number(x as f64), Value::Number(y as f64), Value::Number(bw as f64), Value::Number(bh as f64)])
}
