//! image (create): checkerboard, colour, colour wheel, gradients, noise.

use std::f64::consts::PI;

use anyhow::{Result, bail};
use rustfft::{FftPlanner, num_complex::Complex};

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::ops::nprandom::Generator;
use crate::pyrandom::seed_to_u32;
use crate::value::{Args, Color, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:create_checkerboard", checkerboard);
    r.regular("chainner:image:create_color", |_, a| {
        out([Value::image(a.color(0)?.to_image(a.usize(1)?, a.usize(2)?))])
    });
    r.regular("chainner:image:create_colorwheel", colorwheel);
    r.regular("chainner:image:create_gradient", gradient);
    r.regular("chainner:image:create_noise", create_noise);
}

/// `Color.from_1x1_image(as_target_channels(color.to_1x1_image(), c))`.
fn widen(c: &Color, n: usize) -> Vec<f32> {
    c.to_image(1, 1).with_channels(n).data
}

fn checkerboard(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (w, h) = (a.usize(0)?, a.usize(1)?);
    let (c1, c2) = (a.color(2)?, a.color(3)?);
    let sq = a.usize(4)?;
    let mc = c1.channels().max(c2.channels());
    let (ca, cb) = (widen(&c1, mc), widen(&c2, mc));
    let mut img = Image::new(w, h, mc);
    let rows = h.div_ceil(sq);
    let cols = w.div_ceil(sq);
    for i in 0..rows {
        let y0 = h.saturating_sub((i + 1) * sq);
        let y1 = h.saturating_sub(i * sq);
        for j in 0..cols {
            let col = if (i + j) % 2 == 0 { &ca } else { &cb };
            for y in y0..y1 {
                for x in j * sq..((j + 1) * sq).min(w) {
                    img.px_mut(x, y).copy_from_slice(col);
                }
            }
        }
    }
    out([Value::image(img)])
}

fn conic(h: usize, w: usize, rotation: f64) -> Vec<f64> {
    let mut rot = rotation;
    if rot > PI {
        rot -= 2.0 * PI;
    }
    if rot < -PI {
        rot += 2.0 * PI;
    }
    let c0 = ((h as f32 - 1.0) / 2.0) as f64;
    let c1 = ((w as f32 - 1.0) / 2.0) as f64;
    let mut v = Vec::with_capacity(w * h);
    for r in 0..h {
        for c in 0..w {
            let mut a = (r as f64 - c0).atan2(c as f64 - c1) + rot;
            if a < 0.0 {
                a += 2.0 * PI;
            }
            v.push(a / PI / 2.0);
        }
    }
    v
}

/// OpenCV's float `HSV2BGR` (h in degrees).
pub fn hsv_to_bgr(h: f32, s: f32, v: f32) -> [f32; 3] {
    if s == 0.0 {
        return [v, v, v];
    }
    const SECTOR: [[usize; 3]; 6] = [[1, 3, 0], [1, 0, 2], [3, 0, 1], [0, 2, 1], [0, 1, 3], [2, 1, 0]];
    let mut h = h * (6.0f32 / 360.0);
    h %= 6.0;
    let mut sector = h.floor() as i32;
    h -= sector as f32;
    if !(0..6).contains(&sector) {
        sector = 0;
        h = 0.0;
    }
    let tab = [v, v * (1.0 - s), v * (1.0 - s * h), v * (1.0 - s * (1.0 - h))];
    let sd = SECTOR[sector as usize];
    [tab[sd[0]], tab[sd[1]], tab[sd[2]]]
}

fn colorwheel(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let n = a.usize(0)?;
    let hue = conic(n, n, 0.0);
    let data = hue.iter().flat_map(|h| hsv_to_bgr((*h as f32) * 360.0, 1.0, 1.0)).collect();
    out([Value::image(Image::from_data(n, n, 3, data)?)])
}

fn gradient(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (w, h) = (a.usize(0)?, a.usize(1)?);
    let (mut c1, mut c2) = (a.color(2)?, a.color(3)?);
    let p: Vec<f32> = match a.choice(5)?.as_str() {
        "Horizontal" => (0..h).flat_map(|_| (0..w).map(move |x| (x as f64 / (w as f64 - 1.0)) as f32)).collect(),
        "Vertical" => (0..h).flat_map(|y| (0..w).map(move |_| (y as f64 / (h as f64 - 1.0)) as f32)).collect(),
        "Diagonal" => {
            let angle = a.f64(6)? * PI / 180.0;
            let width = a.f64(7)?;
            let cen = [h as f32 / 2.0, w as f32 / 2.0];
            let dir = [angle.cos() as f32, angle.sin() as f32];
            let start = [cen[0] - dir[0] * width as f32 / 2.0, cen[1] - dir[1] * width as f32 / 2.0];
            let mut v = Vec::with_capacity(w * h);
            for r in 0..h {
                for c in 0..w {
                    let proj = (r as f64 - start[0] as f64) * dir[0] as f64 + (c as f64 - start[1] as f64) * dir[1] as f64;
                    v.push((proj / width).clamp(0.0, 1.0) as f32);
                }
            }
            v
        }
        "Radial" => {
            let inner = a.f64(8)? / 100.0 * w as f64 / 2.0;
            let outer = a.f64(9)? / 100.0 * w as f64 / 2.0;
            let cen = [(h as f32 / 2.0) as f64, (w as f32 / 2.0) as f64];
            let mut v = Vec::with_capacity(w * h);
            for r in 0..h {
                for c in 0..w {
                    let (dr, dc) = (r as f64 - cen[0], c as f64 - cen[1]);
                    let d = (dr * dr + dc * dc).sqrt();
                    v.push(((d - inner) / (outer - inner)) as f32);
                }
            }
            v
        }
        _ => conic(h, w, a.f64(10)? * PI / 180.0).into_iter().map(|v| v as f32).collect(),
    };
    if a.bool(4)? {
        std::mem::swap(&mut c1, &mut c2);
    }
    let n = c1.channels().max(c2.channels());
    let (v1, v2) = (widen(&c1, n), widen(&c2, n));
    let mut img = Image::new(w, h, n);
    for (i, px) in img.data.chunks_mut(n).enumerate() {
        for k in 0..n {
            px[k] = v2[k] * p[i] + v1[k] * (1.0 - p[i]);
        }
    }
    out([Value::image(img)])
}

// ------------------------------------------------------------------ noise

/// NumPy's float `divmod(a, 1)`.
fn divmod1(a: f64) -> (f64, f64) {
    let m = a % 1.0;
    let mut div = a - m;
    let mut m = m;
    if m != 0.0 {
        if m < 0.0 {
            m += 1.0;
            div -= 1.0;
        }
    } else {
        m = 0.0;
    }
    let floordiv = if div != 0.0 {
        let mut f = div.floor();
        if div - f > 0.5 {
            f += 1.0;
        }
        f
    } else {
        0.0f64.copysign(a)
    };
    (floordiv, m)
}

/// NumPy's pairwise sum (what `arr.sum(axis=-1)` does per row).
fn np_sum(v: &[f64]) -> f64 {
    let n = v.len();
    if n < 8 {
        return v.iter().fold(0.0, |s, x| s + x);
    }
    let mut r = [0f64; 8];
    r.copy_from_slice(&v[..8]);
    let mut i = 8;
    while i < n - (n % 8) {
        for j in 0..8 {
            r[j] += v[i + j];
        }
        i += 8;
    }
    let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    while i < n {
        res += v[i];
        i += 1;
    }
    res
}

/// itertools.product([0, 1], repeat=d)
fn corner_patterns(d: usize) -> Vec<Vec<i32>> {
    (0..1usize << d).map(|i| (0..d).map(|k| ((i >> (d - 1 - k)) & 1) as i32).collect()).collect()
}

trait Noise {
    fn eval(&self, p: &[f64]) -> f64;
}

struct ValueNoise {
    smooth: bool,
    perm: Vec<i64>,
    patterns: Vec<Vec<i32>>,
}

impl ValueNoise {
    fn new(d: usize, seed: u32, smooth: bool) -> Self {
        let mut perm: Vec<i64> = (0..256).collect();
        Generator::new(seed as u128).shuffle(&mut perm);
        ValueNoise { smooth, perm, patterns: corner_patterns(d) }
    }
}

impl Noise for ValueNoise {
    fn eval(&self, p: &[f64]) -> f64 {
        let (block, mut frac): (Vec<f64>, Vec<f64>) = p.iter().map(|v| divmod1(*v)).unzip();
        if self.smooth {
            frac.iter_mut().for_each(|t| *t = *t * *t * (3.0 - 2.0 * *t));
        }
        let mut terms = Vec::with_capacity(self.patterns.len());
        for pat in &self.patterns {
            let mut wt = 1.0;
            let mut idx: i64 = 0;
            for (k, b) in pat.iter().enumerate() {
                let bf = *b as f64;
                wt *= frac[k] * bf + (1.0 - frac[k]) * (1.0 - bf);
                let corner = ((block[k] + bf) as i32) as i64;
                idx = self.perm[(idx + corner).rem_euclid(256) as usize];
            }
            let value = ((idx.rem_euclid(16)) as f32 / 15.0f32) as f64;
            terms.push(value * wt);
        }
        np_sum(&terms)
    }
}

struct Simplex {
    d: usize,
    f: f64,
    g: f64,
    grads: Vec<Vec<f64>>,
    perm: Vec<i64>,
}

impl Simplex {
    fn new(d: usize, seed: u32) -> Result<Self> {
        if !(2..=6).contains(&d) {
            bail!("{d}D Simplex noise is not implemented here.");
        }
        let df = d as f64;
        let grads: Vec<Vec<f64>> = if d == 2 {
            (0..16).map(|i| vec![(2.0 * PI * i as f64 / 16.0).cos(), (2.0 * PI * i as f64 / 16.0).sin()]).collect()
        } else {
            let mut g = Vec::new();
            for zero in 0..d {
                for vec in corner_patterns(d - 1) {
                    let v: Vec<f64> = vec.iter().map(|b| if *b == 0 { -1.0 } else { 1.0 }).collect();
                    let mut row = vec![0.0; d];
                    row[..zero].copy_from_slice(&v[..zero]);
                    row[zero + 1..].copy_from_slice(&v[zero..]);
                    g.push(row);
                }
            }
            g
        };
        let mut perm: Vec<i64> = (0..grads.len() as i64 * 16).collect();
        Generator::new(seed as u128).shuffle(&mut perm);
        Ok(Simplex { d, f: ((df + 1.0).sqrt() - 1.0) / df, g: (1.0 - 1.0 / (df + 1.0).sqrt()) / df, grads, perm })
    }
}

const SIMPLEX_SCALE: [f64; 7] = [0.0, 0.0, 50.0, 39.0, 32.0, 28.0, 26.0];

impl Noise for Simplex {
    fn eval(&self, p: &[f64]) -> f64 {
        let d = self.d;
        let s = p.iter().fold(0.0, |a, v| a + v) * self.f;
        let (base, mut rem): (Vec<f64>, Vec<f64>) = p.iter().map(|v| divmod1(v + s)).unzip();
        let mut verts: Vec<Vec<i32>> = (0..=d).map(|_| base.iter().map(|b| *b as i32).collect()).collect();
        for v in &mut verts[d] {
            *v += 1;
        }
        for i in 1..d {
            let mut largest = 0;
            for o in 1..d {
                if rem[o] > rem[largest] {
                    largest = o;
                }
            }
            for v in &mut verts[i..d] {
                v[largest] += 1;
            }
            if i != d - 1 {
                rem[largest] = -1.0;
            }
        }
        let size = self.perm.len() as i64;
        let mut contribs = Vec::with_capacity(d + 1);
        for v in &verts {
            let mut gi: i64 = 0;
            for k in 0..d {
                gi = self.perm[(gi + v[k] as i64).rem_euclid(size) as usize];
            }
            let grad = &self.grads[gi.rem_euclid(self.grads.len() as i64) as usize];
            let vs = v.iter().map(|x| *x as i64).sum::<i64>() as f64 * self.g;
            let x: Vec<f64> = (0..d).map(|k| p[k] - (v[k] as f64 - vs)).collect();
            let disp = x.iter().fold(0.0, |a, t| a + t * t);
            let dot = x.iter().zip(grad).fold(0.0, |a, (t, g)| a + t * g);
            contribs.push((0.5f64 - disp).max(0.0).powf(4.0) * dot);
        }
        contribs.iter().fold(0.0, |a, c| a + c) * SIMPLEX_SCALE[d] + 0.5
    }
}

/// chaiNNer's `_generate_noise`.
fn generate(make: &dyn Fn(usize) -> Result<Box<dyn Noise>>, w: usize, h: usize, scale: f64, brightness: f64, th: bool, tv: bool, ts: bool) -> Result<Vec<f64>> {
    let (th, tv) = if ts { (false, false) } else { (th, tv) };
    let mut pts: Vec<Vec<f64>> = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let (yf, xf) = (y as f64, x as f64);
            let mut p = vec![yf, xf];
            if th {
                let a = xf * 2.0 * PI / w as f64;
                p = vec![p[0], w as f64 * a.cos() / PI / 2.0, w as f64 * a.sin() / PI / 2.0];
            }
            if tv {
                let a = yf * 2.0 * PI / h as f64;
                let mut q = p[1..].to_vec();
                q.push(h as f64 * a.cos() / PI / 2.0);
                q.push(h as f64 * a.sin() / PI / 2.0);
                p = q;
            }
            if ts {
                let theta = yf * PI / h as f64;
                let alpha = xf * 2.0 * PI / w as f64;
                let yy = w as f64 * theta.cos() / PI / 2.0;
                let r = h as f64 * theta.sin();
                p = vec![r * alpha.cos() / PI / 2.0, yy, r * alpha.sin() / PI / 2.0];
            }
            pts.push(p);
        }
    }
    let noise = make(pts[0].len())?;
    Ok(pts.iter().map(|p| noise.eval(&p.iter().map(|v| v / scale).collect::<Vec<_>>()) * brightness).collect())
}

fn fft2(data: &mut [Complex<f64>], h: usize, w: usize, inverse: bool) {
    let mut planner = FftPlanner::new();
    let (fr, fc) = if inverse { (planner.plan_fft_inverse(w), planner.plan_fft_inverse(h)) } else { (planner.plan_fft_forward(w), planner.plan_fft_forward(h)) };
    for row in data.chunks_mut(w) {
        fr.process(row);
    }
    let mut col = vec![Complex::new(0.0, 0.0); h];
    for x in 0..w {
        for y in 0..h {
            col[y] = data[y * w + x];
        }
        fc.process(&mut col);
        for y in 0..h {
            data[y * w + x] = col[y];
        }
    }
    if inverse {
        let n = (w * h) as f64;
        data.iter_mut().for_each(|v| *v /= n);
    }
}

/// `ifftn(fourier_gaussian(fftn(pattern), sigma)).real`
fn gaussian_filtered(bp: &[bool], h: usize, w: usize, sigma: f64) -> Vec<f64> {
    let mut d: Vec<Complex<f64>> = bp.iter().map(|b| Complex::new(if *b { 1.0 } else { 0.0 }, 0.0)).collect();
    fft2(&mut d, h, w, false);
    let freq = |i: usize, n: usize| -> f64 { if i <= (n - 1) / 2 { i as f64 } else { i as f64 - n as f64 } };
    let wt = |i: usize, n: usize| (-2.0 * PI * PI * sigma * sigma * freq(i, n) * freq(i, n) / (n as f64 * n as f64)).exp();
    for y in 0..h {
        let wy = wt(y, h);
        for x in 0..w {
            d[y * w + x] *= wy * wt(x, w);
        }
    }
    fft2(&mut d, h, w, true);
    d.iter().map(|c| c.re).collect()
}

fn effective(bp: &[bool]) -> Vec<bool> {
    if bp.iter().filter(|b| **b).count() * 2 >= bp.len() { bp.iter().map(|b| !b).collect() } else { bp.to_vec() }
}

fn largest_void(bp: &[bool], h: usize, w: usize, sigma: f64) -> usize {
    let p = effective(bp);
    let f = gaussian_filtered(&p, h, w, sigma);
    let mut best = 0;
    for i in 0..p.len() {
        let v = if p[i] { 2.0 } else { f[i] };
        let b = if p[best] { 2.0 } else { f[best] };
        if v < b {
            best = i;
        }
    }
    best
}

fn tightest_cluster(bp: &[bool], h: usize, w: usize, sigma: f64) -> usize {
    let p = effective(bp);
    let f = gaussian_filtered(&p, h, w, sigma);
    let mut best = 0;
    for i in 0..p.len() {
        let v = if p[i] { f[i] } else { -1.0 };
        let b = if p[best] { f[best] } else { -1.0 };
        if v > b {
            best = i;
        }
    }
    best
}

/// Ulichney's void-and-cluster blue noise (`create_blue_noise`).
fn blue_noise(h: usize, w: usize, sigma: f64, seed: u32) -> Vec<i32> {
    let n = h * w;
    // max(1, min(int((n - 1) / 2), int(n * 0.1)))
    let n_one = (((n as f64 - 1.0) / 2.0) as usize).min((n as f64 * 0.1) as usize).max(1);
    let mut order: Vec<i64> = (0..n as i64).collect();
    Generator::new(seed as u128).shuffle(&mut order);
    let mut init: Vec<bool> = order.iter().map(|v| (*v as usize) < n_one).collect();
    loop {
        let c = tightest_cluster(&init, h, w, sigma);
        init[c] = false;
        let v = largest_void(&init, h, w, sigma);
        if v == c {
            init[c] = true;
            break;
        }
        init[v] = true;
    }
    let mut dither = vec![0i32; n];
    let mut bp = init.clone();
    for rank in (0..n_one).rev() {
        let c = tightest_cluster(&bp, h, w, sigma);
        bp[c] = false;
        dither[c] = rank as i32;
    }
    let mut bp = init;
    let half = ((n as f64 + 1.0) / 2.0) as usize;
    for rank in n_one..half {
        let v = largest_void(&bp, h, w, sigma);
        bp[v] = true;
        dither[v] = rank as i32;
    }
    for rank in half..n {
        let c = tightest_cluster(&bp, h, w, sigma);
        bp[c] = true;
        dither[c] = rank as i32;
    }
    dither
}

fn create_noise(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (w, h) = (a.usize(0)?, a.usize(1)?);
    let seed = seed_to_u32(a.f64(2)? as i128);
    let method = a.choice(3)?;
    if method == "Blue Noise" {
        let d = blue_noise(h, w, a.f64(14)?, seed);
        let denom = (w * h - 1) as f32;
        return out([Value::image(Image::from_data(w, h, 1, d.iter().map(|v| *v as f32 / denom).collect())?)]);
    }
    let scale = a.f64(4)?;
    let brightness = a.f64(5)? / 100.0;
    let (th, tv, ts) = (a.bool(6)?, a.bool(7)?, a.bool(8)?);
    let make = |seed: u32| {
        let method = method.clone();
        move |d: usize| -> Result<Box<dyn Noise>> {
            Ok(match method.as_str() {
                "Simplex" => Box::new(Simplex::new(d, seed)?),
                "Value Noise" => Box::new(ValueNoise::new(d, seed, false)),
                _ => Box::new(ValueNoise::new(d, seed, true)),
            })
        }
    };
    if a.choice(9)? == "None" {
        let v = generate(&make(seed), w, h, scale, brightness, th, tv, ts)?;
        return out([Value::image(Image::from_data(w, h, 1, v.iter().map(|x| *x as f32).collect())?)]);
    }
    let (layers, sr, br, inc) = (a.usize(10)?, a.f64(11)?, a.f64(12)?, a.bool(13)?);
    let mut img = vec![0f32; w * h];
    let mut total = 0f64;
    let mut s = seed;
    for i in 0..layers {
        let rel = 1.0 / br.powi(i as i32);
        total += rel;
        let v = generate(&make(s), w, h, scale / sr.powi(i as i32), brightness * rel, th, tv, ts)?;
        for (o, x) in img.iter_mut().zip(&v) {
            *o = (*o as f64 + x) as f32;
        }
        if inc {
            s = s.wrapping_add(1);
        }
    }
    let t = total as f32;
    img.iter_mut().for_each(|v| *v /= t);
    out([Value::image(Image::from_data(w, h, 1, img)?)])
}
