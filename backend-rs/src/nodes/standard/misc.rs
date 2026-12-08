//! image (utility / miscellaneous): LUT, colour models, hash, metrics,
//! statistics, grayscale check, palettes, pick colour.

use anyhow::{Result, bail, ensure};
use base64::Engine;
use blake2::digest::{Update, VariableOutput};

use crate::image::{Image, gray};
use crate::node::{Ctx, Registry, out};
use crate::nodes::standard::create::hsv_to_bgr;
use crate::ops::cvlab::{bgr_to_lab, lab_to_bgr_image};
use crate::ops::cv::{self, bgr_to_hls, filter2d, hls_to_bgr, reflect101};
use crate::ops::pil;
use crate::util::round_half_up;
use crate::value::{Args, Color, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:lut", lut);
    r.regular("chainner:image:change_colorspace", change_colorspace);
    r.regular("chainner:image:generate_hash", generate_hash);
    r.regular("chainner:image:image_metrics", image_metrics);
    r.regular("chainner:image:image_statistics", image_statistics);
    r.regular("chainner:image:is_grayscale", is_grayscale);
    r.regular("chainner:image:palette_from_image", palette_from_image);
    r.regular("chainner:image:pick_color", pick_color);
    r.regular("chainner:image:inpaint", inpaint);
    r.regular("chainner:image:alpha_matting", alpha_matting);
}

// ------------------------------------------------------------------ numpy helpers

/// NumPy's pairwise summation (`np.add.reduce` over a contiguous run).
pub fn np_pairwise_f32(v: &[f32]) -> f32 {
    let n = v.len();
    if n < 8 {
        let mut r = 0f32;
        for x in v {
            r += x;
        }
        r
    } else if n <= 128 {
        let mut r = [0f32; 8];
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
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_pairwise_f32(&v[..n2]) + np_pairwise_f32(&v[n2..])
    }
}

/// `np.mean` of a float32 array: float32 pairwise sum, divided in double.
pub fn np_mean_f32(v: &[f32]) -> f32 {
    (np_pairwise_f32(v) as f64 / v.len() as f64) as f32
}

/// Python's `round(x, n)` for floats (correctly rounded decimal).
fn py_round(x: f64, n: usize) -> f64 {
    format!("{x:.n$}").parse().unwrap_or(x)
}

// ------------------------------------------------------------------ LUT

fn lut(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let lut = a.image(1)?;
    ensure!(img.channels == 1, "The image must be grayscale to apply a palette.");
    let levels = lut.width;
    let row = lut.crop(0, 0, lut.width, 1);
    let c = lut.channels;
    let mut o = Image::new(img.width, img.height, c);
    for (i, v) in img.data.iter().enumerate() {
        let q = (v * (levels as f32 - 1.0)).round_ties_even();
        ensure!(q >= 0.0 && (q as usize) < levels, "index {q} is out of bounds for axis 0 with size {levels}");
        o.data[i * c..(i + 1) * c].copy_from_slice(row.px(q as usize, 0));
    }
    out([Value::image(o)])
}

// ------------------------------------------------------------------ colour models

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Cs {
    Gray,
    Rgb,
    Rgba,
    Yuv,
    Hsv,
    Hsl,
    Cmyk,
    Yuva,
    Hsva,
    Hsla,
    Lab,
    Laba,
    Lch,
    Lcha,
}

impl Cs {
    fn from_id(id: i64) -> Option<Cs> {
        Some(match id {
            0 => Cs::Gray,
            1 => Cs::Rgb,
            2 => Cs::Rgba,
            3 => Cs::Yuv,
            4 => Cs::Hsv,
            5 => Cs::Hsl,
            6 => Cs::Cmyk,
            7 => Cs::Yuva,
            8 => Cs::Hsva,
            9 => Cs::Hsla,
            10 => Cs::Lab,
            11 => Cs::Laba,
            12 => Cs::Lch,
            13 => Cs::Lcha,
            _ => return None,
        })
    }

    fn channels(self) -> usize {
        match self {
            Cs::Gray => 1,
            Cs::Rgba | Cs::Cmyk | Cs::Yuva | Cs::Hsva | Cs::Hsla | Cs::Laba | Cs::Lcha => 4,
            _ => 3,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Cs::Gray => "Gray",
            Cs::Rgb => "RGB",
            Cs::Rgba => "RGBA",
            Cs::Yuv => "YUV",
            Cs::Hsv => "HSV",
            Cs::Hsl => "HSL",
            Cs::Cmyk => "CMYK",
            Cs::Yuva => "YUVA",
            Cs::Hsva => "HSVA",
            Cs::Hsla => "HSLA",
            Cs::Lab => "L*a*b*",
            Cs::Laba => "L*a*b*A",
            Cs::Lch => "L*C*h°",
            Cs::Lcha => "L*C*h°A",
        }
    }

    fn alpha_partner(self) -> Option<Cs> {
        Some(match self {
            Cs::Rgb => Cs::Rgba,
            Cs::Yuv => Cs::Yuva,
            Cs::Hsv => Cs::Hsva,
            Cs::Hsl => Cs::Hsla,
            Cs::Lab => Cs::Laba,
            Cs::Lch => Cs::Lcha,
            _ => return None,
        })
    }
}

/// Per-pixel 3-channel conversion functions.
type Px3 = fn(&[f32]) -> Vec<f32>;

#[derive(Clone, Copy)]
enum Conv {
    Px(Px3, usize),
    AddAlpha,
    DropAlpha,
    /// a whole-image 3-channel conversion
    Img(fn(&Image) -> Image),
    /// a 3-channel conversion applied to the colour of a 4-channel image
    WithAlpha(Px3),
    WithAlphaImg(fn(&Image) -> Image),
}

const CHANNEL_LOST: u32 = 1000;
const CHROMA_LOST: u32 = 100;

fn rev3(p: [f32; 3]) -> Vec<f32> {
    vec![p[2], p[1], p[0]]
}

fn bgr_to_hsv(p: &[f32]) -> [f32; 3] {
    let (b, g, r) = (p[0], p[1], p[2]);
    let mut v = r;
    let mut vmin = r;
    if v < g {
        v = g;
    }
    if v < b {
        v = b;
    }
    if vmin > g {
        vmin = g;
    }
    if vmin > b {
        vmin = b;
    }
    let diff = v - vmin;
    let s = diff / (v.abs() + f32::EPSILON);
    let diff = (60.0 / (diff as f64 + f32::EPSILON as f64)) as f32;
    let mut h = if v == r {
        (g - b) * diff
    } else if v == g {
        (b - r) * diff + 120.0
    } else {
        (r - g) * diff + 240.0
    };
    if h < 0.0 {
        h += 360.0;
    }
    [h, s, v]
}

fn rgb_gray(p: &[f32]) -> Vec<f32> {
    vec![gray(p)]
}
fn gray_rgb(p: &[f32]) -> Vec<f32> {
    vec![p[0]; 3]
}
fn rgb_yuv(p: &[f32]) -> Vec<f32> {
    let (b, g, r) = (p[0], p[1], p[2]);
    let y = b * 0.114 + g * 0.587 + r * 0.299;
    let v = (r - y) * 0.877 + 0.5;
    let u = (b - y) * 0.492 + 0.5;
    rev3([y, u, v])
}
fn yuv_rgb(p: &[f32]) -> Vec<f32> {
    let (y, u, v) = (p[2], p[1], p[0]);
    let b = y + (u - 0.5) * 2.032;
    let g = y + (u - 0.5) * -0.395 + (v - 0.5) * -0.581;
    let r = y + (v - 0.5) * 1.140;
    vec![b.clamp(0.0, 1.0), g.clamp(0.0, 1.0), r.clamp(0.0, 1.0)]
}
fn rgb_hsv(p: &[f32]) -> Vec<f32> {
    let [h, s, v] = bgr_to_hsv(p);
    rev3([h / 360.0, s, v])
}
fn hsv_rgb(p: &[f32]) -> Vec<f32> {
    hsv_to_bgr(p[2] * 360.0, p[1], p[0]).to_vec()
}
fn rgb_hsl(p: &[f32]) -> Vec<f32> {
    let [h, l, s] = bgr_to_hls(p);
    vec![l, s, h / 360.0]
}
fn hsl_rgb(p: &[f32]) -> Vec<f32> {
    hls_to_bgr(p[2] * 360.0, p[0], p[1]).to_vec()
}
fn hsv_hsl(p: &[f32]) -> Vec<f32> {
    let [_, l, s] = bgr_to_hls(&hsv_rgb(p));
    vec![l, s, p[2]]
}
fn hsl_hsv(p: &[f32]) -> Vec<f32> {
    let [_, s, v] = bgr_to_hsv(&hsl_rgb(p));
    vec![v, s, p[2]]
}
fn rgb_cmyk(p: &[f32]) -> Vec<f32> {
    let (b, g, r) = (p[0], p[1], p[2]);
    let m = b.max(g).max(r);
    let soft = m.max(0.001);
    vec![1.0 - b / soft, 1.0 - g / soft, 1.0 - r / soft, 1.0 - m]
}
fn cmyk_rgb(p: &[f32]) -> Vec<f32> {
    let (y, m, c, k) = (p[0], p[1], p[2], p[3]);
    let mx = 1.0 - k;
    vec![(1.0 - y) * mx, (1.0 - m) * mx, (1.0 - c) * mx]
}
pub(crate) fn rgb_lab(p: &[f32]) -> Vec<f32> {
    let [l, a, b] = bgr_to_lab(p);
    vec![(b + 127.0) / 254.0, (a + 127.0) / 254.0, l / 100.0]
}
pub(crate) fn lab_rgb(img: &Image) -> Image {
    let lab: Vec<f32> = img.data.chunks(3).flat_map(|p| [p[2] * 100.0, p[1] * 254.0 - 127.0, p[0] * 254.0 - 127.0]).collect();
    Image::from_data(img.width, img.height, 3, lab_to_bgr_image(&lab, img.width)).unwrap()
}
fn lab_lch(p: &[f32]) -> Vec<f32> {
    let (l, a, b) = (p[2], p[1] - 0.5, p[0] - 0.5);
    let c = a.hypot(b);
    let h = b.atan2(a);
    let cmax = 0.5 / h.sin().abs().max(h.cos().abs());
    vec![h / (std::f64::consts::PI * 2.0) as f32 + 0.5, c / cmax, l]
}
fn lch_lab(p: &[f32]) -> Vec<f32> {
    let l = p[2];
    let h = (p[0] - 0.5) * (std::f64::consts::PI * 2.0) as f32;
    let (s, c) = (h.sin(), h.cos());
    let cmax = 0.5 / s.abs().max(c.abs());
    let ch = p[1] * cmax;
    vec![ch * s + 0.5, ch * c + 0.5, l]
}

fn conversions() -> Vec<(Cs, Cs, Conv, u32)> {
    use Cs::*;
    let mut v: Vec<(Cs, Cs, Conv, u32)> = vec![
        (Rgb, Gray, Conv::Px(rgb_gray, 1), CHANNEL_LOST * 2),
        (Gray, Rgb, Conv::Px(gray_rgb, 3), 1),
        (Rgba, Gray, Conv::Px(rgb_gray, 1), CHANNEL_LOST * 3),
        (Gray, Rgba, Conv::AddAlpha, 1),
        (Rgb, Yuv, Conv::Px(rgb_yuv, 3), 1),
        (Yuv, Rgb, Conv::Px(yuv_rgb, 3), CHROMA_LOST),
        (Rgb, Hsv, Conv::Px(rgb_hsv, 3), 1),
        (Hsv, Rgb, Conv::Px(hsv_rgb, 3), CHROMA_LOST),
        (Rgb, Hsl, Conv::Px(rgb_hsl, 3), 1),
        (Hsl, Rgb, Conv::Px(hsl_rgb, 3), CHROMA_LOST),
        (Hsv, Hsl, Conv::Px(hsv_hsl, 3), 1),
        (Hsl, Hsv, Conv::Px(hsl_hsv, 3), 1),
        (Rgb, Cmyk, Conv::Px(rgb_cmyk, 4), 1),
        (Cmyk, Rgb, Conv::Px(cmyk_rgb, 3), CHROMA_LOST),
        (Rgb, Lab, Conv::Px(rgb_lab, 3), 1),
        (Lab, Rgb, Conv::Img(lab_rgb), 1),
        (Lab, Lch, Conv::Px(lab_lch, 3), 1),
        (Lch, Lab, Conv::Px(lch_lab, 3), CHROMA_LOST),
    ];
    for c3 in [Rgb, Yuv, Hsv, Hsl, Lab, Lch] {
        let c4 = c3.alpha_partner().unwrap();
        v.push((c3, c4, Conv::AddAlpha, 1));
        v.push((c4, c3, Conv::DropAlpha, CHANNEL_LOST));
    }
    for (i, o, conv, cost) in v.clone() {
        if let (Some(i4), Some(o4)) = (i.alpha_partner(), o.alpha_partner()) {
            match conv {
                Conv::Px(f, 3) => v.push((i4, o4, Conv::WithAlpha(f), cost)),
                Conv::Img(f) => v.push((i4, o4, Conv::WithAlphaImg(f), cost)),
                _ => {}
            }
        }
    }
    v
}

/// chaiNNer's `get_shortest_path` (same tie-breaking).
fn shortest_path(convs: &[(Cs, Cs, Conv, u32)], start: Cs, end: Cs) -> Option<Vec<Cs>> {
    let mut processed: Vec<Cs> = Vec::new();
    let mut front: Vec<(Cs, u32, Vec<Cs>)> = vec![(start, 0, vec![start])];
    while !front.is_empty() {
        let mut bi = 0;
        for (i, x) in front.iter().enumerate() {
            if x.1 < front[bi].1 {
                bi = i;
            }
        }
        let (current, cost, path) = front.remove(bi);
        processed.push(current);
        if current == end {
            return Some(path);
        }
        for (i, o, _, c) in convs {
            if *i != current {
                continue;
            }
            let total = cost + c;
            if let Some(old) = front.iter_mut().find(|f| f.0 == *o) {
                if old.1 > total {
                    old.1 = total;
                    old.2 = path.clone();
                    old.2.push(*o);
                }
            } else if !processed.contains(o) {
                let mut p = path.clone();
                p.push(*o);
                front.push((*o, total, p));
            }
        }
    }
    None
}

fn apply_conv(img: &Image, conv: Conv) -> Result<Image> {
    Ok(match conv {
        Conv::Px(f, oc) => img.map_px(oc, |p, o| o.copy_from_slice(&f(p))),
        Conv::AddAlpha => img.with_channels(4),
        Conv::DropAlpha => img.with_channels(3),
        Conv::Img(f) => f(img),
        Conv::WithAlphaImg(f) => {
            let color = f(&img.with_channels(3));
            let mut o = img.clone();
            for (d, s) in o.data.chunks_mut(4).zip(color.data.chunks(3)) {
                d[..3].copy_from_slice(s);
            }
            o
        }
        Conv::WithAlpha(f) => img.map_px(4, |p, o| {
            o[..3].copy_from_slice(&f(&p[..3]));
            o[3] = p[3];
        }),
    })
}

fn change_colorspace(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let from_id = a.i64(1)?;
    let c = img.channels;
    let from = match from_id {
        1000 => match c {
            1 => Cs::Gray,
            3 => Cs::Rgb,
            4 => Cs::Rgba,
            _ => bail!("Expected the input image for RGB to be a grayscale, RGB or RGBA image but found an image with {c} channels."),
        },
        1001..=1005 => {
            let (c3, name) = match from_id {
                1001 => (Cs::Yuv, "YUV"),
                1002 => (Cs::Hsv, "HSV"),
                1003 => (Cs::Hsl, "HSL"),
                1004 => (Cs::Lab, "L*a*b*"),
                _ => (Cs::Lch, "L*C*h°"),
            };
            match c {
                3 => c3,
                4 => c3.alpha_partner().unwrap(),
                _ => bail!("Expected the input image for {name} to be an RGB or RGBA image but found an image with {c} channels."),
            }
        }
        id => Cs::from_id(id).ok_or_else(|| anyhow::anyhow!("There is no color space with the id {id}."))?,
    };
    let mut to = Cs::from_id(a.i64(2)?).ok_or_else(|| anyhow::anyhow!("Unknown color space"))?;
    if a.bool(3)? {
        if let Some(p) = to.alpha_partner() {
            to = p;
        }
    }
    ensure!(c == from.channels(), "Expected the input image for a {} -> {} conversion to have {} channels but found {c}.", from.name(), to.name(), from.channels());
    if from == to {
        return out([Value::Image(img)]);
    }
    let convs = conversions();
    let path = shortest_path(&convs, from, to).ok_or_else(|| anyhow::anyhow!("Conversion {} -> {} is not possible.", from.name(), to.name()))?;
    let mut cur = (*img).clone();
    for w in path.windows(2) {
        let conv = convs.iter().find(|(i, o, _, _)| *i == w[0] && *o == w[1]).map(|c| c.2).unwrap();
        cur = apply_conv(&cur, conv)?;
    }
    out([Value::image(cur)])
}

// ------------------------------------------------------------------ hash, metrics, stats

fn generate_hash(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let size = a.usize(1)?;
    let bytes = pil::to_u8(&img).data;
    let mut h = blake2::Blake2bVar::new(size).map_err(|_| anyhow::anyhow!("Invalid digest size {size}"))?;
    h.update(&bytes);
    let mut digest = vec![0u8; size];
    h.finalize_variable(&mut digest).map_err(|_| anyhow::anyhow!("hash failed"))?;
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    let b64 = base64::engine::general_purpose::URL_SAFE.encode(&digest);
    out([Value::Str(hex), Value::Str(b64)])
}

/// Y of `cv2.cvtColor(BGR2YCrCb)` for float images.
fn luma(img: &Image) -> Vec<f32> {
    if img.channels == 1 { img.data.clone() } else { img.data.chunks(img.channels).map(|p| p[0] * 0.114 + p[1] * 0.587 + p[2] * 0.299).collect() }
}

fn ssim(a: &Image, b: &Image) -> f64 {
    let (w, h) = (a.width, a.height);
    let k = cv::gaussian_kernel_exact(11, 1.5);
    let win: Vec<Vec<f32>> = k.iter().map(|x| k.iter().map(|y| (x * y) as f32).collect()).collect();
    let f = |img: &Image| filter2d(img, &win, reflect101);
    let mul = |x: &Image, y: &Image| {
        let mut o = x.clone();
        for (p, q) in o.data.iter_mut().zip(&y.data) {
            *p *= q;
        }
        o
    };
    let (mu1, mu2) = (f(a), f(b));
    let (s11, s22, s12) = (f(&mul(a, a)), f(&mul(b, b)), f(&mul(a, b)));
    let (c1, c2) = ((0.01f64 * 0.01) as f32, (0.03f64 * 0.03) as f32);
    let mut map = Vec::new();
    for y in 5..h.saturating_sub(5) {
        for x in 5..w.saturating_sub(5) {
            let i = y * w + x;
            let (m1, m2) = (mu1.data[i], mu2.data[i]);
            let (m1s, m2s, m12) = (m1 * m1, m2 * m2, m1 * m2);
            let (v1, v2, v12) = (s11.data[i] - m1s, s22.data[i] - m2s, s12.data[i] - m12);
            map.push(((2.0 * m12 + c1) * (2.0 * v12 + c2)) / ((m1s + m2s + c1) * (v1 + v2 + c2)));
        }
    }
    np_mean_f32(&map) as f64
}

fn image_metrics(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (o, c) = (a.image(0)?, a.image(1)?);
    ensure!(o.shape() == c.shape(), "Images must have same dimensions and color depth");
    let (lo, lc) = (luma(&o), luma(&c));
    let sq: Vec<f32> = lc.iter().zip(&lo).map(|(x, y)| (x - y) * (x - y)).collect();
    let mean = np_mean_f32(&sq);
    // np.float32 round: (x * 1e6).rint() / 1e6 in float32
    let mse = ((mean * 1e6f32).round_ties_even() / 1e6f32) as f64;
    let psnr = py_round(10.0 * (1.0 / mse).ln(), 6);
    let (yo, yc) = (Image::from_data(o.width, o.height, 1, lo)?, Image::from_data(c.width, c.height, 1, lc)?);
    let s = py_round(ssim(&yc, &yo), 6);
    out([Value::Number(mse), Value::Number(psnr), Value::Number(s)])
}

fn image_statistics(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let q = a.f64(1)?;
    let d = &img.data;
    let mn = d.iter().copied().fold(f32::INFINITY, f32::min);
    let mx = d.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mean = np_mean_f32(d);
    let mut s = d.clone();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = q / 100.0 * (s.len() as f64 - 1.0);
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(s.len() - 1);
    let t = idx - lo as f64;
    let (av, bv) = (s[lo] as f64, s[hi] as f64);
    let diff = bv - av;
    let pct = if t >= 0.5 { bv - diff * (1.0 - t) } else { av + diff * t };
    let f = |n: f64| py_round(n * 255.0, 4);
    out([Value::Number(f(mn as f64)), Value::Number(f(mx as f64)), Value::Number(f(mean as f64)), Value::Number(f(pct))])
}

fn is_grayscale(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    if img.channels == 1 {
        return out([Value::Bool(true)]);
    }
    let t = a.f64(1)? / 255.0 + 1e-6;
    let ok = img.data.chunks(img.channels).all(|p| ((p[0] - p[1]).abs() as f64) <= t && ((p[0] - p[2]).abs() as f64) <= t);
    out([Value::Bool(ok)])
}

// ------------------------------------------------------------------ palettes

fn distinct_colors(img: &Image) -> Vec<Vec<f32>> {
    let mut v: Vec<Vec<f32>> = img.data.chunks(img.channels).map(|p| p.to_vec()).collect();
    v.sort_by(|a, b| a.iter().zip(b).map(|(x, y)| x.total_cmp(y)).find(|o| o.is_ne()).unwrap_or(std::cmp::Ordering::Equal));
    v.dedup();
    v
}

/// OpenCV's `cv::RNG` (multiply-with-carry).
struct CvRng(u64);

impl CvRng {
    fn new(seed: u64) -> Self {
        CvRng(if seed == 0 { 0xffff_ffff } else { seed })
    }
    fn next(&mut self) -> u32 {
        self.0 = (self.0 as u32 as u64).wrapping_mul(4164903690).wrapping_add(self.0 >> 32);
        self.0 as u32
    }
    fn double(&mut self) -> f64 {
        let t = self.next() as u64;
        ((t << 32) | self.next() as u64) as f64 * 5.4210108624275221700372640043497e-20
    }
}

fn norm2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// `cv2.kmeans(data, k, None, (EPS + MAX_ITER, 10, 1.0), 10, KMEANS_PP_CENTERS)` after `cv2.setRNGSeed(0)`.
fn kmeans(data: &[Vec<f32>], k: usize) -> Vec<Vec<f32>> {
    let n = data.len();
    let dims = data[0].len();
    let mut rng = CvRng::new(0);
    let eps = 1.0f64;
    let max_count = 10;
    let attempts = if k == 1 { 1 } else { 10 };
    let max_count = if k == 1 { 2 } else { max_count };
    let mut best_comp = f64::MAX;
    let mut best_centers = Vec::new();
    let mut labels = vec![0usize; n];
    for _ in 0..attempts {
        let mut centers: Vec<Vec<f32>> = vec![vec![0.0; dims]; k];
        let compactness;
        let mut iter = 0;
        loop {
            let mut max_shift = if iter == 0 { f64::MAX } else { 0.0 };
            let old = centers.clone();
            if iter == 0 {
                // generateCentersPP
                let mut cidx = vec![0usize; k];
                cidx[0] = rng.next() as usize % n;
                let mut dist: Vec<f32> = data.iter().map(|d| norm2(d, &data[cidx[0]])).collect();
                let mut sum0: f64 = dist.iter().map(|v| *v as f64).sum();
                for c in cidx.iter_mut().skip(1) {
                    let mut best_sum = f64::MAX;
                    let mut best_c = 0;
                    let mut best_d = Vec::new();
                    for _ in 0..3 {
                        let mut p = rng.double() * sum0;
                        let mut ci = 0;
                        while ci < n - 1 {
                            p -= dist[ci] as f64;
                            if p <= 0.0 {
                                break;
                            }
                            ci += 1;
                        }
                        let t2: Vec<f32> = data.iter().zip(&dist).map(|(d, dv)| norm2(d, &data[ci]).min(*dv)).collect();
                        let s: f64 = t2.iter().map(|v| *v as f64).sum();
                        if s < best_sum {
                            best_sum = s;
                            best_c = ci;
                            best_d = t2;
                        }
                    }
                    *c = best_c;
                    sum0 = best_sum;
                    dist = best_d;
                }
                for (ki, c) in cidx.iter().enumerate() {
                    centers[ki] = data[*c].clone();
                }
            } else {
                centers = vec![vec![0.0; dims]; k];
                let mut counters = vec![0usize; k];
                for (i, d) in data.iter().enumerate() {
                    for j in 0..dims {
                        centers[labels[i]][j] += d[j];
                    }
                    counters[labels[i]] += 1;
                }
                for kk in 0..k {
                    if counters[kk] != 0 {
                        continue;
                    }
                    let mut max_k = 0;
                    for k1 in 1..k {
                        if counters[max_k] < counters[k1] {
                            max_k = k1;
                        }
                    }
                    let scale = 1.0 / counters[max_k] as f32;
                    let base: Vec<f32> = centers[max_k].iter().map(|v| v * scale).collect();
                    let mut max_dist = 0.0f64;
                    let mut far = 0;
                    for i in 0..n {
                        if labels[i] != max_k {
                            continue;
                        }
                        let dd = norm2(&data[i], &base) as f64;
                        if max_dist <= dd {
                            max_dist = dd;
                            far = i;
                        }
                    }
                    counters[max_k] -= 1;
                    counters[kk] += 1;
                    labels[far] = kk;
                    for j in 0..dims {
                        centers[max_k][j] -= data[far][j];
                        centers[kk][j] += data[far][j];
                    }
                }
                for kk in 0..k {
                    let scale = 1.0 / counters[kk] as f32;
                    for v in &mut centers[kk] {
                        *v *= scale;
                    }
                    if iter > 0 {
                        let d: f64 = centers[kk].iter().zip(&old[kk]).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                        max_shift = max_shift.max(d);
                    }
                }
            }
            iter += 1;
            if iter == max_count.max(2) || max_shift <= eps * eps {
                compactness = data.iter().zip(&labels).map(|(d, l)| norm2(d, &centers[*l]) as f64).sum::<f64>();
                break;
            }
            for (i, d) in data.iter().enumerate() {
                let mut md = f64::MAX;
                for (kk, c) in centers.iter().enumerate() {
                    let dd = norm2(d, c) as f64;
                    if md > dd {
                        md = dd;
                        labels[i] = kk;
                    }
                }
            }
        }
        if compactness < best_comp {
            best_comp = compactness;
            best_centers = centers;
        }
    }
    best_centers
}

fn median_f32(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

fn median_cut(data: Vec<Vec<f32>>, k: usize) -> Vec<Vec<f32>> {
    struct Bucket {
        data: Vec<Vec<f32>>,
        ranges: Vec<f32>,
        biggest: f32,
    }
    let mk = |data: Vec<Vec<f32>>| {
        let dims = data[0].len();
        let ranges: Vec<f32> = (0..dims)
            .map(|j| {
                let (mn, mx) = data.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), p| (a.min(p[j]), b.max(p[j])));
                mx - mn
            })
            .collect();
        let biggest = ranges.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        Bucket { data, ranges, biggest }
    };
    let mut buckets = vec![mk(data)];
    while buckets.len() < k {
        let mut bi = 0;
        for (i, b) in buckets.iter().enumerate() {
            if b.biggest > buckets[bi].biggest {
                bi = i;
            }
        }
        if buckets[bi].biggest == 0.0 {
            break;
        }
        let b = buckets.remove(bi);
        let mut wc = 0;
        for (j, r) in b.ranges.iter().enumerate() {
            if *r > b.ranges[wc] {
                wc = j;
            }
        }
        let mut col: Vec<f32> = b.data.iter().map(|p| p[wc]).collect();
        let med = median_f32(&mut col);
        let mut mask: Vec<bool> = b.data.iter().map(|p| p[wc] > med).collect();
        if !mask.iter().any(|m| *m) {
            let mean = np_mean_f32(&b.data.iter().map(|p| p[wc]).collect::<Vec<_>>());
            mask = b.data.iter().map(|p| p[wc] > mean).collect();
        }
        let (hi, lo): (Vec<_>, Vec<_>) = b.data.into_iter().zip(mask).partition(|(_, m)| *m);
        buckets.push(mk(hi.into_iter().map(|(p, _)| p).collect()));
        buckets.push(mk(lo.into_iter().map(|(p, _)| p).collect()));
    }
    buckets
        .iter()
        .map(|b| {
            let dims = b.data[0].len();
            (0..dims).map(|j| np_mean_f32(&b.data.iter().map(|p| p[j]).collect::<Vec<_>>())).collect()
        })
        .collect()
}

fn palette_from_image(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let method = a.choice(1)?;
    let size = a.usize(2)?;
    let c = img.channels;
    let distinct = distinct_colors(&img);
    let row = |colors: &[Vec<f32>]| Image::from_data(colors.len(), 1, c, colors.iter().flatten().copied().collect());
    if method == "all" {
        ensure!(distinct.len() <= 4096, "Image has {} distinct colors, but only palettes with at most 4096 colors are supported.", distinct.len());
        return out([Value::image(row(&distinct)?)]);
    }
    if size >= distinct.len() {
        let mut p = distinct.clone();
        let last = p.last().cloned().unwrap_or_default();
        p.resize(size, last);
        return out([Value::image(row(&p)?)]);
    }
    let flat: Vec<Vec<f32>> = img.data.chunks(c).map(|p| p.to_vec()).collect();
    let res = if method == "k-means" { kmeans(&flat, size) } else { median_cut(flat, size) };
    out([Value::image(row(&res)?)])
}

fn pick_color(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (w, h) = (img.width, img.height);
    let (x, y) = if a.i64(1)? == 1 {
        (round_half_up((w as f64 - 1.0) * a.f64(2)? / 100.0) as i64, round_half_up((h as f64 - 1.0) * a.f64(3)? / 100.0) as i64)
    } else {
        (a.i64(4)?, a.i64(5)?)
    };
    ensure!(
        x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h,
        "The given coordinates (X, Y) are outside the image. Expect X={x} to be to 0 to {} and Y={y} to be to 0 to {}.",
        w - 1,
        h - 1
    );
    let px = img.px(x as usize, y as usize).to_vec();
    ensure!(matches!(px.len(), 1 | 3 | 4), "Unsupported number of channels: {}", px.len());
    out([Value::Color(Color(px))])
}

fn inpaint(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (img, mask) = (a.image(0)?, a.image(1)?);
    ensure!((img.width, img.height) == (mask.width, mask.height), "Input image and mask must have the same resolution");
    ensure!(matches!(img.channels, 1 | 3), "8-bit, 16-bit unsigned or 32-bit float 1-channel and 8-bit 3-channel input/output images are supported");
    ensure!(mask.channels == 1, "The mask must be 8-bit 1-channel image");
    let u = pil::to_u8(&img);
    let m = pil::to_u8(&mask);
    let telea = a.i64(2)? == 1;
    let data = crate::ops::inpaint::inpaint(&u.data, &m.data, img.width, img.height, img.channels, a.f64(3)?, telea);
    out([Value::image(pil::from_u8(&pil::U8 { data, ..u }))])
}

fn alpha_matting(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (img, trimap) = (a.image(0)?, a.image(1)?);
    let (fg, bg) = (a.f64(2)?, a.f64(3)?);
    ensure!(fg > bg, "The foreground threshold must be greater than the background threshold.");
    ensure!((img.width, img.height) == (trimap.width, trimap.height), "The image and trimap must have the same size.");
    let (tf, tb) = ((fg / 255.0) as f32, (bg / 255.0) as f32);
    let t: Vec<f64> = trimap
        .channel(0)
        .data
        .iter()
        .map(|v| {
            let v = if *v > tf { 1.0 } else { *v };
            (if v < tb { 0.0 } else { v }) as f64
        })
        .collect();
    out([Value::image(crate::ops::matting::matte(&img, &t)?)])
}
