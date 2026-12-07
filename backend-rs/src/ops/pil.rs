//! Pillow 9.2's `Image.rotate` on 8-bit images, bit for bit (libImaging/Geometry.c).

use crate::image::Image;

#[derive(Clone)]
pub struct U8 {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub data: Vec<u8>,
}

impl U8 {
    fn px(&self, x: usize, y: usize) -> &[u8] {
        let i = (y * self.w + x) * self.c;
        &self.data[i..i + self.c]
    }
}

/// chaiNNer's `to_uint8(img, normalized=True)`: `(img * 255).round()`.
pub fn to_u8(img: &Image) -> U8 {
    let data = img.data.iter().map(|v| (v * 255.0).round_ties_even().clamp(0.0, 255.0) as u8).collect();
    U8 { w: img.width, h: img.height, c: img.channels, data }
}

pub fn from_u8(u: &U8) -> Image {
    Image::from_data(u.w, u.h, u.c, u.data.iter().map(|v| *v as f32 / 255.0).collect()).expect("size")
}

/// Python's `round(x, 15)`.
fn round15(x: f64) -> f64 {
    format!("{x:.15}").parse().unwrap_or(x)
}

fn floor_c(v: f64) -> i64 {
    if v < 0.0 { v.floor() as i64 } else { v as i64 }
}

fn shift_div255(t: u32) -> u32 {
    ((t >> 8) + t) >> 8
}

fn premultiply(img: &mut U8) {
    for p in img.data.chunks_mut(4) {
        let a = p[3] as u32;
        for v in &mut p[..3] {
            *v = shift_div255(*v as u32 * a + 128) as u8;
        }
    }
}

fn unpremultiply(img: &mut U8) {
    for p in img.data.chunks_mut(4) {
        let a = p[3] as u32;
        if a != 0 && a != 255 {
            for v in &mut p[..3] {
                *v = ((255 * *v as u32) / a).min(255) as u8;
            }
        }
    }
}

fn transpose(img: &U8, f: impl Fn(usize, usize) -> (usize, usize), w: usize, h: usize) -> U8 {
    let mut data = Vec::with_capacity(w * h * img.c);
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = f(x, y);
            data.extend_from_slice(img.px(sx, sy));
        }
    }
    U8 { w, h, c: img.c, data }
}

/// `Image.rotate(angle, resample, expand, fillcolor)`; resample 0 nearest, 2 bilinear, 3 bicubic.
pub fn rotate(img: &U8, angle: f64, resample: i64, expand: bool, fill: &[u8]) -> U8 {
    let angle = angle.rem_euclid(360.0);
    let (w, h) = (img.w, img.h);
    if angle == 0.0 {
        return img.clone();
    }
    if angle == 180.0 {
        return transpose(img, |x, y| (w - 1 - x, h - 1 - y), w, h);
    }
    if (angle == 90.0 || angle == 270.0) && (expand || w == h) {
        return if angle == 90.0 {
            transpose(img, |x, y| (w - 1 - y, x), h, w)
        } else {
            transpose(img, |x, y| (y, h - 1 - x), h, w)
        };
    }
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let r = -angle.to_radians();
    let mut m = [round15(r.cos()), round15(r.sin()), 0.0, round15(-r.sin()), round15(r.cos()), 0.0];
    let tf = |x: f64, y: f64, m: &[f64; 6]| (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]);
    let (a, b) = tf(-cx, -cy, &m);
    m[2] = a + cx;
    m[5] = b + cy;
    let (mut ow, mut oh) = (w, h);
    if expand {
        let pts: Vec<(f64, f64)> = [(0.0, 0.0), (w as f64, 0.0), (w as f64, h as f64), (0.0, h as f64)].iter().map(|(x, y)| tf(*x, *y, &m)).collect();
        let fold = |f: fn(f64, f64) -> f64, init: f64, sel: fn(&(f64, f64)) -> f64| pts.iter().map(sel).fold(init, f);
        let nw = fold(f64::max, f64::MIN, |p| p.0).ceil() as i64 - fold(f64::min, f64::MAX, |p| p.0).floor() as i64;
        let nh = fold(f64::max, f64::MIN, |p| p.1).ceil() as i64 - fold(f64::min, f64::MAX, |p| p.1).floor() as i64;
        let (a, b) = tf(-(nw as f64 - w as f64) / 2.0, -(nh as f64 - h as f64) / 2.0, &m);
        m[2] = a;
        m[5] = b;
        (ow, oh) = (nw.max(0) as usize, nh.max(0) as usize);
    }
    let premul = img.c == 4 && resample != 0;
    let mut src = img.clone();
    if premul {
        premultiply(&mut src);
    }
    let c = img.c;
    let mut out = U8 { w: ow, h: oh, c, data: Vec::with_capacity(ow * oh * c) };
    for _ in 0..ow * oh {
        out.data.extend((0..c).map(|i| fill.get(i).copied().unwrap_or(0)));
    }
    if resample == 0 {
        affine_nearest(&src, &mut out, &m);
    } else {
        for y in 0..oh {
            for x in 0..ow {
                let (xin, yin) = (m[0] * (x as f64 + 0.5) + m[1] * (y as f64 + 0.5) + m[2], m[3] * (x as f64 + 0.5) + m[4] * (y as f64 + 0.5) + m[5]);
                let o = (y * ow + x) * c;
                let dst = &mut out.data[o..o + c];
                if resample == 2 { bilinear(&src, xin, yin, dst) } else { bicubic(&src, xin, yin, dst) };
            }
        }
    }
    if premul {
        unpremultiply(&mut out);
    }
    out
}

fn check_fixed(a: &[f64; 6], x: f64, y: f64) -> bool {
    (x * a[0] + y * a[1] + a[2]).abs() < 32768.0 && (x * a[3] + y * a[4] + a[5]).abs() < 32768.0
}

fn affine_nearest(src: &U8, out: &mut U8, a: &[f64; 6]) {
    let (xs, ys) = (src.w as i64, src.h as i64);
    let (ow, oh, c) = (out.w, out.h, out.c);
    let mut put = |x: usize, y: usize, xin: i64, yin: i64| {
        if xin >= 0 && xin < xs && yin >= 0 && yin < ys {
            let o = (y * ow + x) * c;
            out.data[o..o + c].copy_from_slice(src.px(xin as usize, yin as usize));
        }
    };
    let (fw, fh) = (ow as f64, oh as f64);
    if check_fixed(a, 0.0, 0.0) && check_fixed(a, fw, fh) && check_fixed(a, 0.0, fh) && check_fixed(a, fw, 0.0) {
        let fix = |v: f64| floor_c(v * 65536.0 + 0.5) as i32;
        let (a0, a1, a3, a4) = (fix(a[0]), fix(a[1]), fix(a[3]), fix(a[4]));
        let mut a2 = fix(a[2] + a[0] * 0.5 + a[1] * 0.5);
        let mut a5 = fix(a[5] + a[3] * 0.5 + a[4] * 0.5);
        for y in 0..oh {
            let (mut xx, mut yy) = (a2, a5);
            for x in 0..ow {
                put(x, y, (xx >> 16) as i64, (yy >> 16) as i64);
                xx = xx.wrapping_add(a0);
                yy = yy.wrapping_add(a3);
            }
            a2 = a2.wrapping_add(a1);
            a5 = a5.wrapping_add(a4);
        }
    } else {
        let coord = |v: f64| if v < 0.0 { -1 } else { v as i64 };
        let mut xo = a[2] + a[1] * 0.5 + a[0] * 0.5;
        let mut yo = a[5] + a[4] * 0.5 + a[3] * 0.5;
        for y in 0..oh {
            let (mut xx, mut yy) = (xo, yo);
            for x in 0..ow {
                put(x, y, coord(xx), coord(yy));
                xx += a[0];
                yy += a[3];
            }
            xo += a[1];
            yo += a[4];
        }
    }
}

fn clip(i: i64, n: usize) -> usize {
    i.clamp(0, n as i64 - 1) as usize
}

fn bilinear(im: &U8, xin: f64, yin: f64, out: &mut [u8]) {
    if xin < 0.0 || xin >= im.w as f64 || yin < 0.0 || yin >= im.h as f64 {
        return;
    }
    let (xin, yin) = (xin - 0.5, yin - 0.5);
    let (x, y) = (floor_c(xin), floor_c(yin));
    let (dx, dy) = (xin - x as f64, yin - y as f64);
    let (x0, x1) = (clip(x, im.w), clip(x + 1, im.w));
    let lerp = |a: f64, b: f64, d: f64| a + (b - a) * d;
    for (b, o) in out.iter_mut().enumerate() {
        let row = |yy: usize, xx: usize| im.px(xx, yy)[b] as f64;
        let r0 = clip(y, im.h);
        let mut v1 = lerp(row(r0, x0), row(r0, x1), dx);
        let v2 = if y + 1 >= 0 && y + 1 < im.h as i64 { lerp(row((y + 1) as usize, x0), row((y + 1) as usize, x1), dx) } else { v1 };
        v1 = lerp(v1, v2, dy);
        *o = v1 as u8;
    }
}

fn cubic(v1: f64, v2: f64, v3: f64, v4: f64, d: f64) -> f64 {
    let p1 = v2;
    let p2 = -v1 + v3;
    let p3 = 2.0 * (v1 - v2) + v3 - v4;
    let p4 = -v1 + v2 - v3 + v4;
    p1 + d * (p2 + d * (p3 + d * p4))
}

fn bicubic(im: &U8, xin: f64, yin: f64, out: &mut [u8]) {
    if xin < 0.0 || xin >= im.w as f64 || yin < 0.0 || yin >= im.h as f64 {
        return;
    }
    let (xin, yin) = (xin - 0.5, yin - 0.5);
    let (mut x, mut y) = (floor_c(xin), floor_c(yin));
    let (dx, dy) = (xin - x as f64, yin - y as f64);
    x -= 1;
    y -= 1;
    let xs = [clip(x, im.w), clip(x + 1, im.w), clip(x + 2, im.w), clip(x + 3, im.w)];
    for (b, o) in out.iter_mut().enumerate() {
        let row = |yy: usize| {
            let p = |k: usize| im.px(xs[k], yy)[b] as f64;
            cubic(p(0), p(1), p(2), p(3), dx)
        };
        let inside = |k: i64| y + k >= 0 && y + k < im.h as i64;
        let v1 = row(clip(y, im.h));
        let v2 = if inside(1) { row((y + 1) as usize) } else { v1 };
        let v3 = if inside(2) { row((y + 2) as usize) } else { v2 };
        let v4 = if inside(3) { row((y + 3) as usize) } else { v3 };
        let v = cubic(v1, v2, v3, v4, dy);
        *o = if v <= 0.0 { 0 } else if v >= 255.0 { 255 } else { v as u8 };
    }
}
