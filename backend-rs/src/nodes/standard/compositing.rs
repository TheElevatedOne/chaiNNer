//! image (utility / compositing): blend, stack, z-stack.

use anyhow::{Result, bail, ensure};

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::nodes::standard::dimension::{Padding, copy_make_border};
use crate::ops::blend::blend_images;
use crate::util::{round_half_even, round_half_up};
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:blend", blend);
    r.regular("chainner:image:stack", stack);
    r.regular("chainner:image:z_stack", z_stack);
}

fn blend(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let mut crop = a.bool(8)?;
    let (base, ov) = match (a.raw(0), a.raw(1)) {
        (Value::Image(b), Value::Image(o)) => ((**b).clone(), (**o).clone()),
        (Value::Color(c), Value::Image(o)) => {
            crop = false;
            (c.to_image(o.width, o.height), (**o).clone())
        }
        (Value::Image(b), Value::Color(c)) => {
            crop = false;
            ((**b).clone(), c.to_image(b.width, b.height))
        }
        _ => bail!("At least one layer must be an image"),
    };
    let mode = a.i64(2)?;
    let (bw, bh, bc) = (base.width as i64, base.height as i64, base.channels);
    let (ow, oh) = (ov.width as i64, ov.height as i64);
    let pos = a.choice(3)?;
    let (x0, y0) = match pos.as_str() {
        "percent_offset" => (
            round_half_even((bw - ow) as f64 * a.f64(4)? / 100.0) as i64,
            round_half_even((bh - oh) as f64 * a.f64(5)? / 100.0) as i64,
        ),
        "pixel_offset" => (a.i64(6)?, a.i64(7)?),
        p => {
            let (fx, fy) = match p {
                "top_left" => (0.0, 0.0),
                "top_centered" => (0.5, 0.0),
                "top_right" => (1.0, 0.0),
                "centered_left" => (0.0, 0.5),
                "centered" => (0.5, 0.5),
                "centered_right" => (1.0, 0.5),
                "bottom_left" => (0.0, 1.0),
                "bottom_centered" => (0.5, 1.0),
                _ => (1.0, 1.0),
            };
            (((bw - ow) as f64 * fx) as i64, ((bh - oh) as f64 * fy) as i64)
        }
    };
    let (x1, y1) = (x0 + ow, y0 + oh);
    let (mut l, mut r, mut t, mut b) = (0, 0, 0, 0);
    if !crop {
        l = (-x0).max(0);
        r = (x1 - bw).max(0);
        t = (-y0).max(0);
        b = (y1 - bh).max(0);
    }
    let mut base = if l + r + t + b > 0 {
        copy_make_border(
            &base.with_channels(4),
            Padding { top: t as usize, right: r as usize, bottom: b as usize, left: l as usize },
            None,
            &[0.0],
        )
    } else {
        base
    };
    let (ix0, iy0, ov) = if crop {
        let (ix0, ix1, iy0, iy1) = (x0.max(0), x1.min(bw), y0.max(0), y1.min(bh));
        if !(ix0 < ix1 && iy0 < iy1) {
            return out([Value::image(base)]);
        }
        let (ox, oy) = ((-x0).max(0), (-y0).max(0));
        (ix0, iy0, ov.crop(ox as usize, oy as usize, (ix1 - ix0) as usize, (iy1 - iy0) as usize))
    } else {
        (x0 + l, y0 + t, ov)
    };
    let region = base.crop(ix0 as usize, iy0 as usize, ov.width, ov.height);
    let blended = blend_images(&ov, &region, mode);
    if base.channels < blended.channels {
        base = base.with_channels(blended.channels);
    }
    let _ = bc;
    for y in 0..blended.height {
        for x in 0..blended.width {
            base.px_mut(ix0 as usize + x, iy0 as usize + y).copy_from_slice(blended.px(x, y));
        }
    }
    out([Value::image(base)])
}

/// `cv2.resize(..., INTER_NEAREST)`.
fn resize_nearest(img: &Image, w: usize, h: usize) -> Image {
    let ifx = 1.0 / (w as f64 / img.width as f64);
    let ify = 1.0 / (h as f64 / img.height as f64);
    let mut o = Image::new(w, h, img.channels);
    for y in 0..h {
        let sy = ((y as f64 * ify).floor() as usize).min(img.height - 1);
        for x in 0..w {
            let sx = ((x as f64 * ifx).floor() as usize).min(img.width - 1);
            o.px_mut(x, y).copy_from_slice(img.px(sx, sy));
        }
    }
    o
}

fn stack(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let horizontal = a.choice(0)? == "horizontal";
    let mut imgs = Vec::new();
    for i in 1..15 {
        if let Some(img) = a.opt_image(i)? {
            imgs.push(if img.channels == 1 { img.with_channels(3) } else { (*img).clone() });
        }
    }
    let max_h = imgs.iter().map(|i| i.height).max().unwrap_or(0);
    let max_w = imgs.iter().map(|i| i.width).max().unwrap_or(0);
    let max_c = imgs.iter().map(|i| i.channels).max().unwrap_or(1);
    let fixed: Vec<Image> = imgs
        .iter()
        .map(|img| {
            let mut f = if horizontal && img.height < max_h {
                resize_nearest(img, round_half_up(img.width as f64 * max_h as f64 / img.height as f64) as usize, max_h)
            } else if !horizontal && img.width < max_w {
                resize_nearest(img, max_w, round_half_up(img.height as f64 * max_w as f64 / img.width as f64) as usize)
            } else {
                img.clone()
            };
            if f.channels < max_c {
                f = f.map_px(max_c, |p, o| {
                    o.fill(1.0);
                    o[..p.len()].copy_from_slice(p);
                });
            }
            f
        })
        .collect();
    let refs: Vec<&Image> = fixed.iter().collect();
    out([Value::image(if horizontal { Image::hconcat(&refs)? } else { Image::vconcat(&refs)? })])
}

fn z_stack(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let mode = a.choice(0)?;
    let mut imgs = Vec::new();
    for i in 1..16 {
        if let Some(img) = a.opt_image(i)? {
            imgs.push(img);
        }
    }
    ensure!((2..=15).contains(&imgs.len()), "Number of images must be between 2 and 15 ({})", imgs.len());
    ensure!(imgs.iter().all(|i| i.shape() == imgs[0].shape()), "All images must have the same dimensions and channels");
    let n = imgs.len();
    let mut r = (*imgs[0]).clone();
    let mut vals = vec![0f32; n];
    for (k, d) in r.data.iter_mut().enumerate() {
        for (j, img) in imgs.iter().enumerate() {
            vals[j] = img.data[k];
        }
        *d = match mode.as_str() {
            "mean" => vals.iter().fold(0f32, |s, v| s + v) / n as f32,
            "minimum" => vals.iter().copied().fold(f32::INFINITY, f32::min),
            "maximum" => vals.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            _ => {
                vals.sort_by(|a, b| a.total_cmp(b));
                if n % 2 == 1 { vals[n / 2] } else { (vals[n / 2 - 1] + vals[n / 2]) / 2.0 }
            }
        };
    }
    out([Value::image(r)])
}
