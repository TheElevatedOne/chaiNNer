//! image (utility / modification): flip, rotate, shift.

use anyhow::Result;

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::ops::pil;
use crate::util::round_half_up;
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:flip", flip);
    r.regular("chainner:image:rotate", rotate);
    r.regular("chainner:image:shift", shift);
}

fn flip(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (w, h) = (img.width, img.height);
    let (fx, fy) = match a.i64(1)? {
        1 => (true, false),
        0 => (false, true),
        -1 => (true, true),
        _ => return out([Value::Image(img)]),
    };
    let mut o = Image::new(w, h, img.channels);
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = (if fx { w - 1 - x } else { x }, if fy { h - 1 - y } else { y });
            o.px_mut(x, y).copy_from_slice(img.px(sx, sy));
        }
    }
    out([Value::image(o)])
}

/// `FillColor.get_color(channels)`: -1 auto, 0 black, 1 transparent.
fn fill_color(fill: i64, c: usize) -> Vec<f32> {
    match fill {
        0 if c >= 4 => vec![0.0, 0.0, 0.0, 1.0],
        1 => vec![0.0; 4],
        _ => vec![0.0; c],
    }
}

fn rotate(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let fill = a.i64(4)?;
    let fc = fill_color(fill, img.channels);
    let img = if fill == 1 { img.with_channels(4) } else { (*img).clone() };
    let fc: Vec<u8> = fc.iter().map(|v| (v * 255.0) as u8).collect();
    let r = pil::rotate(&pil::to_u8(&img), a.f64(1)?, a.i64(2)?, a.i64(3)? == 1, &fc);
    out([Value::image(pil::from_u8(&r))])
}

fn shift(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (w, h) = (img.width as i64, img.height as i64);
    let (mut dx, mut dy) = if a.i64(1)? == 0 {
        (round_half_up(w as f64 * a.f64(2)? / 100.0) as i64, round_half_up(h as f64 * a.f64(3)? / 100.0) as i64)
    } else {
        (a.i64(4)?, a.i64(5)?)
    };
    let fill = a.i64(6)?;
    if fill == 2 {
        dx = dx.rem_euclid(w);
        dy = dy.rem_euclid(h);
    }
    let fc = fill_color(fill, img.channels);
    let img = if fill == 1 { img.with_channels(4) } else { (*img).clone() };
    let mut o = Image::new(img.width, img.height, img.channels);
    for y in 0..h {
        for x in 0..w {
            let (mut sx, mut sy) = (x - dx, y - dy);
            if fill == 2 {
                sx = sx.rem_euclid(w);
                sy = sy.rem_euclid(h);
            }
            let dst = o.px_mut(x as usize, y as usize);
            if sx >= 0 && sy >= 0 && sx < w && sy < h {
                dst.copy_from_slice(img.px(sx as usize, sy as usize));
            } else {
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = fc.get(i).copied().unwrap_or(0.0);
                }
            }
        }
    }
    out([Value::image(o)])
}
