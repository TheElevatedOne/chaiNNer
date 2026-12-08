//! material_textures: normal maps and PBR metal/specular conversion.

use anyhow::{Result, bail, ensure};

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::nodes::standard::dimension::{Padding, copy_make_border};
use crate::nodes::standard::misc::np_mean_f32;
use crate::ops::cv::{fast_gaussian_blur, filter2d, reflect101};
use crate::ops::resize::{Filter, resize_image};
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:add_normals", add_normals);
    r.regular("chainner:image:balance_normals", balance_normals);
    r.regular("chainner:image:convert_normal_map", convert_normal_map);
    r.regular("chainner:image:normal_generator", normal_generator);
    r.regular("chainner:image:normalize_normal_map", normalize_normal_map);
    r.regular("chainner:image:strengthen_normals", strengthen_normals);
    r.regular("chainner:image:metal_to_specular", metal_to_specular);
    r.regular("chainner:image:specular_to_metal", specular_to_metal);
}

/// x, y, z planes of a normal map
struct Xyz {
    w: usize,
    h: usize,
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
}

fn normalize_normals(w: usize, h: usize, mut x: Vec<f32>, mut y: Vec<f32>) -> Xyz {
    let mut z = vec![0f32; x.len()];
    for i in 0..x.len() {
        let lsq = x[i] * x[i] + y[i] * y[i];
        let l = lsq.max(1.0).sqrt();
        x[i] /= l;
        y[i] /= l;
        z[i] = (1.0 - lsq.min(1.0)).sqrt();
    }
    Xyz { w, h, x, y, z }
}

fn gr(n: &Image) -> (Vec<f32>, Vec<f32>) {
    let c = n.channels;
    (n.data.chunks(c).map(|p| p[2] * 2.0 - 1.0).collect(), n.data.chunks(c).map(|p| p[1] * 2.0 - 1.0).collect())
}

fn gr_to_xyz(n: &Image) -> Result<Xyz> {
    ensure!(n.channels >= 3, "Expected a normal map with at least 3 channels");
    let (x, y) = gr(n);
    Ok(normalize_normals(n.width, n.height, x, y))
}

fn xyz_to_bgr(v: &Xyz) -> Image {
    let mut o = Image::new(v.w, v.h, 3);
    for (i, p) in o.data.chunks_mut(3).enumerate() {
        p[0] = v.z[i];
        p[1] = (v.y[i] + 1.0) * 0.5;
        p[2] = (v.x[i] + 1.0) * 0.5;
    }
    o
}

fn clamp_angle(a: f32) -> f32 {
    a.clamp(-std::f64::consts::FRAC_PI_2 as f32, std::f64::consts::FRAC_PI_2 as f32)
}

fn partial_derivatives(n1: &Xyz, n2: &Xyz, f1: f32, f2: f32) -> Xyz {
    let len = n1.x.len();
    let (mut x, mut y, mut z) = (vec![0f32; len], vec![0f32; len], vec![0f32; len]);
    for i in 0..len {
        let nf = f1 / n1.z[i].max(0.001);
        let mf = f2 / n2.z[i].max(0.001);
        let xx = n1.x[i] * nf + n2.x[i] * mf;
        let yy = n1.y[i] * nf + n2.y[i] * mf;
        let lr = 1.0 / (xx * xx + yy * yy + 1.0).sqrt();
        x[i] = xx * lr;
        y[i] = yy * lr;
        z[i] = lr;
    }
    Xyz { w: n1.w, h: n1.h, x, y, z }
}

fn angles(n1: &Xyz, n2: Option<&Xyz>, f1: f32, f2: f32) -> Xyz {
    let comb = |a: &[f32], b: Option<&[f32]>| -> Vec<f32> {
        a.iter()
            .enumerate()
            .map(|(i, v)| {
                let s = v.asin() * f1 + b.map_or(0.0, |b| b[i].asin() * f2);
                clamp_angle(s).sin()
            })
            .collect()
    };
    let x = comb(&n1.x, n2.map(|n| &n.x[..]));
    let y = comb(&n1.y, n2.map(|n| &n.y[..]));
    normalize_normals(n1.w, n1.h, x, y)
}

fn add_normals(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (n1, n2) = (a.image(0)?, a.image(2)?);
    let (f1, f2) = ((a.f64(1)? / 100.0) as f32, (a.f64(3)? / 100.0) as f32);
    if (n1.width, n1.height) != (n2.width, n2.height) {
        bail!("operands could not be broadcast together with shapes ({},{}) ({},{})", n1.height, n1.width, n2.height, n2.width);
    }
    let (x1, x2) = (gr_to_xyz(&n1)?, gr_to_xyz(&n2)?);
    let r = if a.i64(4)? == 0 { partial_derivatives(&x1, &x2, f1, f2) } else { angles(&x1, Some(&x2), f1, f2) };
    out([Value::image(xyz_to_bgr(&r))])
}

fn strengthen_normals(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let n = a.image(0)?;
    let f = (a.f64(1)? / 100.0) as f32;
    let v = gr_to_xyz(&n)?;
    let r = if a.i64(2)? == 0 {
        let len = v.x.len();
        let (mut x, mut y, mut z) = (vec![0f32; len], vec![0f32; len], vec![0f32; len]);
        for i in 0..len {
            let nf = f / v.z[i].max(0.001);
            let (xx, yy) = (v.x[i] * nf, v.y[i] * nf);
            let lr = 1.0 / (xx * xx + yy * yy + 1.0).sqrt();
            x[i] = xx * lr;
            y[i] = yy * lr;
            z[i] = lr;
        }
        Xyz { w: v.w, h: v.h, x, y, z }
    } else {
        angles(&v, None, f, 0.0)
    };
    out([Value::image(xyz_to_bgr(&r))])
}

fn balance_normals(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let n = a.image(0)?;
    let v = gr_to_xyz(&n)?;
    let (mx, my) = (np_mean_f32(&v.x), np_mean_f32(&v.y));
    let x = v.x.iter().map(|p| p - mx).collect();
    let y = v.y.iter().map(|p| p - my).collect();
    out([Value::image(xyz_to_bgr(&normalize_normals(v.w, v.h, x, y)))])
}

fn convert_normal_map(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (from, to) = (a.choice(1)?, a.choice(2)?);
    let mut v = if from == "Octahedral" {
        let (r, g) = gr(&img);
        let len = r.len();
        let (mut x, mut y, mut z) = (vec![0f32; len], vec![0f32; len], vec![0f32; len]);
        for i in 0..len {
            let xx = (r[i] + g[i]) / 2.0;
            let yy = r[i] - xx;
            let zz = 1.0 - xx.abs() - yy.abs();
            let l = (xx * xx + yy * yy + zz * zz).sqrt();
            x[i] = xx / l;
            y[i] = yy / l;
            z[i] = zz / l;
        }
        Xyz { w: img.width, h: img.height, x, y, z }
    } else {
        let mut v = gr_to_xyz(&img)?;
        if from == "OpenGL" {
            v.y.iter_mut().for_each(|p| *p = -*p);
        }
        v
    };
    let res = match to.as_str() {
        "OpenGL" => {
            v.y.iter_mut().for_each(|p| *p = -*p);
            xyz_to_bgr(&v)
        }
        "Octahedral" => {
            let mut o = Image::new(v.w, v.h, 3);
            for (i, p) in o.data.chunks_mut(3).enumerate() {
                let abs = v.x[i].abs() + v.y[i].abs() + v.z[i].abs();
                let (x, y) = (v.x[i] / abs, v.y[i] / abs);
                p[0] = 0.0;
                p[1] = ((x - y) + 1.0) * 0.5;
                p[2] = ((x + y) + 1.0) * 0.5;
            }
            o
        }
        _ => xyz_to_bgr(&v),
    };
    out([Value::image(res)])
}

fn normalize_normal_map(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let mut r = xyz_to_bgr(&gr_to_xyz(&*a.image(0)?)?);
    let b = a.i64(1)?;
    for p in r.data.chunks_mut(3) {
        p[0] = match b {
            1 => (p[0] + 1.0) / 2.0,
            2 => 0.0,
            3 => 0.5,
            4 => 1.0,
            _ => p[0],
        };
    }
    out([Value::image(r)])
}

// ------------------------------------------------------------------ generator

fn height_map(img: &Image, source: i64) -> Result<Image> {
    let (w, h, c) = (img.width, img.height, img.channels);
    ensure!(matches!(c, 1 | 3 | 4), "Only grayscale, RGB, and RGBA images are supported");
    if source == 6 {
        return Ok(if c < 4 { Image::from_data(w, h, 1, vec![1.0; w * h])? } else { img.channel(3) });
    }
    if c == 1 {
        return Ok(if source == 2 { img.map_px(1, |p, o| { let x = 1.0 - p[0]; o[0] = 1.0 - x * x * x; }) } else { img.channel(0) });
    }
    Ok(img.map_px(1, |p, o| {
        let (b, g, r) = (p[0], p[1], p[2]);
        o[0] = match source {
            3 => r,
            4 => g,
            5 => b,
            1 => r.max(g).max(b),
            0 => (r + g + b) / 3.0,
            _ => 1.0 - ((1.0 - r) * (1.0 - g)) * (1.0 - b),
        };
    }))
}

fn gauss_kernel(params: &[(f64, f64)]) -> Vec<Vec<f64>> {
    let total: f64 = params.iter().map(|p| p.1).sum();
    if total == 0.0 {
        return vec![vec![0.0]];
    }
    let sample = |x: f64, y: f64| {
        let mut s = 0.0;
        for (o, wt) in params {
            let std2 = 2.0 * o * o;
            s += wt / (std::f64::consts::PI * std2) * (-(x * x + y * y) / std2).exp();
        }
        s
    };
    let mut radius = 1i64;
    for (o, wt) in params {
        if *wt > 0.0 {
            radius = radius.max((2.0 * o).ceil() as i64);
        }
    }
    radius += 1;
    let size = (2 * radius + 1) as usize;
    let mut k = vec![vec![0.0; size]; size];
    for yi in 0..size {
        let y = yi as i64 - radius;
        for xi in 0..size {
            let x = xi as i64 - radius;
            let mut s = 0.0;
            for off in [0.0, 0.25, 0.5, 0.75] {
                s += sample((x.abs() as f64) - 1.0 + off, y as f64);
            }
            k[yi][xi] = s / 4.0 * -(x.signum() as f64);
        }
    }
    k
}

fn filter_x(name: &str, gauss: &[(f64, f64)]) -> Result<Vec<Vec<f64>>> {
    let ints = |rows: &[&[i32]]| -> Vec<Vec<f64>> { rows.iter().map(|r| r.iter().map(|v| *v as f64).collect()).collect() };
    let k = match name {
        "sobel" => ints(&[&[1, 0, -1], &[2, 0, -2], &[1, 0, -1]]),
        "sobel-like-5" => vec![
            vec![1.0 / 16.0, 1.0 / 10.0, 0.0, -1.0 / 10.0, -1.0 / 16.0],
            vec![1.0 / 10.0, 1.0 / 2.8, 0.0, -1.0 / 2.8, -1.0 / 10.0],
            vec![1.0 / 8.0, 1.0 / 2.0, 0.0, -1.0 / 2.0, -1.0 / 8.0],
            vec![1.0 / 10.0, 1.0 / 2.8, 0.0, -1.0 / 2.8, -1.0 / 10.0],
            vec![1.0 / 16.0, 1.0 / 10.0, 0.0, -1.0 / 10.0, -1.0 / 16.0],
        ],
        "sobel-like-7" => ints(&[
            &[1, 2, 3, 0, -3, -2, -1],
            &[2, 3, 4, 0, -4, -3, -2],
            &[3, 4, 5, 0, -5, -4, -3],
            &[4, 5, 6, 0, -6, -5, -4],
            &[3, 4, 5, 0, -5, -4, -3],
            &[2, 3, 4, 0, -4, -3, -2],
            &[1, 2, 3, 0, -3, -2, -1],
        ]),
        "sobel-like-9" => ints(&[
            &[1, 2, 3, 4, 0, -4, -3, -2, -1],
            &[2, 3, 4, 5, 0, -5, -4, -3, -2],
            &[3, 4, 5, 6, 0, -6, -5, -4, -3],
            &[4, 5, 6, 7, 0, -7, -6, -5, -4],
            &[5, 6, 7, 8, 0, -8, -7, -6, -5],
            &[4, 5, 6, 7, 0, -7, -6, -5, -4],
            &[3, 4, 5, 6, 0, -6, -5, -4, -3],
            &[2, 3, 4, 5, 0, -5, -4, -3, -2],
            &[1, 2, 3, 4, 0, -4, -3, -2, -1],
        ]),
        "prewitt" => ints(&[&[1, 0, -1], &[1, 0, -1], &[1, 0, -1]]),
        "scharr" => ints(&[&[3, 0, -3], &[10, 0, -10], &[3, 0, -3]]),
        "4-sample" => ints(&[&[1, 0, -1]]),
        "multi-gauss" => return Ok(gauss_kernel(gauss)),
        f => bail!("Unknown filter '{f}'"),
    };
    // np.sum of the left half (pairwise for small arrays = sequential)
    let w = k[0].len();
    let mut s = 0.0;
    for row in &k {
        for v in &row[..w / 2] {
            s += v;
        }
    }
    Ok(k.iter().map(|r| r.iter().map(|v| v / s).collect()).collect())
}

/// `np.rot90(k, -1)` (clockwise).
fn rot90_cw(k: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (h, w) = (k.len(), k[0].len());
    (0..w).map(|i| (0..h).map(|j| k[h - 1 - j][i]).collect()).collect()
}

fn wrap(i: isize, n: usize) -> usize {
    i.rem_euclid(n as isize) as usize
}

fn normal_generator(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let tileable = a.bool(1)?;
    let mut height = height_map(&img, a.i64(2)?)?;
    let blur_sharp = a.f64(3)?;
    let min_z = a.f64(4)?;
    let scale = a.f64(5)?;
    let sigmas = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
    let gauss: Vec<(f64, f64)> = sigmas.iter().enumerate().map(|(i, s)| Ok((*s, a.f64(7 + i)?))).collect::<Result<_>>()?;
    let fx = filter_x(&a.choice(6)?, &gauss)?;
    let fy = rot90_cw(&fx);
    let (invert_r, invert_g) = (a.bool(15)?, a.bool(16)?);
    let alpha_out = a.choice(17)?;
    let mut padding = 0;
    if tileable {
        padding = 1usize.max(fx.len() / 2).max((blur_sharp.abs() * 2.0).ceil() as usize);
        height = copy_make_border(&height, Padding::all(padding), Some(wrap), &[]);
    }
    if blur_sharp < 0.0 {
        height = fast_gaussian_blur(&height, -blur_sharp, -blur_sharp);
    } else if blur_sharp > 0.0 {
        let blurred = fast_gaussian_blur(&height, blur_sharp, blur_sharp);
        for (h, b) in height.data.iter_mut().zip(&blurred.data) {
            *h = *h * 2.0 - b;
        }
    }
    if min_z > 0.0 {
        let m = min_z as f32;
        height.data.iter_mut().for_each(|h| *h = h.max(m));
    }
    if scale != 0.0 {
        let s = scale as f32;
        height.data.iter_mut().for_each(|h| *h *= s);
    }
    let to32 = |k: &[Vec<f64>]| -> Vec<Vec<f32>> { k.iter().map(|r| r.iter().map(|v| *v as f32).collect()).collect() };
    let mut dx = filter2d(&height, &to32(&fx), reflect101);
    let mut dy = filter2d(&height, &to32(&fy), reflect101);
    if padding > 0 {
        let (w, h) = (height.width - 2 * padding, height.height - 2 * padding);
        dx = dx.crop(padding, padding, w, h);
        dy = dy.crop(padding, padding, w, h);
        height = height.crop(padding, padding, w, h);
    }
    let (w, h) = (img.width, img.height);
    let alpha: Option<Vec<f32>> = match alpha_out.as_str() {
        "none" => None,
        "height" => Some(height.data.clone()),
        "unchanged" if img.channels == 4 => Some(img.channel(3).data),
        _ => Some(vec![1.0; w * h]),
    };
    let oc = if alpha.is_some() { 4 } else { 3 };
    let mut o = Image::new(w, h, oc);
    for (i, p) in o.data.chunks_mut(oc).enumerate() {
        let (x, y) = (dx.data[i], dy.data[i]);
        let l = (x * x + y * y + 4.0).sqrt();
        let (mut nx, mut ny) = (x / l, y / l);
        let nz = 2.0 / l;
        if invert_r {
            nx = -nx;
        }
        if invert_g {
            ny = -ny;
        }
        p[0] = nz.abs();
        p[1] = (ny + 1.0) * 0.5;
        p[2] = (nx + 1.0) * 0.5;
        if let Some(al) = &alpha {
            p[3] = al[i];
        }
    }
    out([Value::image(o)])
}

// ------------------------------------------------------------------ PBR conversion

fn gloss_or_half(img: Option<std::sync::Arc<Image>>) -> Image {
    match img {
        Some(g) => {
            let mut o = (*g).clone();
            o.data.iter_mut().for_each(|v| *v = 1.0 - *v);
            o
        }
        None => Image::from_data(1, 1, 1, vec![0.5]).unwrap(),
    }
}

fn split_alpha(img: &Image) -> (Image, Option<Vec<f32>>) {
    if img.channels == 4 { (img.with_channels(3), Some(img.channel(3).data)) } else { (img.clone(), None) }
}

fn with_alpha(img: Image, alpha: Option<Vec<f32>>) -> Image {
    match alpha {
        None => img,
        Some(a) => {
            let mut o = Image::new(img.width, img.height, 4);
            for (i, p) in o.data.chunks_mut(4).enumerate() {
                p[..3].copy_from_slice(&img.data[i * 3..i * 3 + 3]);
                p[3] = a[i];
            }
            o
        }
    }
}

fn metal_to_specular(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (albedo, alpha) = split_alpha(&*a.image(0)?);
    let metal = a.image(1)?;
    ensure!(albedo.channels == 3, "Expected the albedo map to be an RGB image");
    let metal3 = metal.channel(0).with_channels(3);
    let mut inv = metal3.clone();
    inv.data.iter_mut().for_each(|v| *v = 1.0 - *v);
    let same = (albedo.width, albedo.height) == (metal.width, metal.height);
    let inv_scaled = if same { inv.clone() } else { resize_image(&inv, albedo.width, albedo.height, Some(Filter::Lanczos), false, false)? };
    let mut diff = albedo.clone();
    diff.data.iter_mut().zip(&inv_scaled.data).for_each(|(d, m)| *d *= m);
    let scaled_albedo = if same { albedo.clone() } else { resize_image(&albedo, metal.width, metal.height, Some(Filter::Lanczos), false, false)? };
    let mut spec = metal3.clone();
    for ((s, al), iv) in spec.data.iter_mut().zip(&scaled_albedo.data).zip(&inv.data) {
        *s = *s * al + iv * 0.22;
    }
    out([Value::image(with_alpha(diff, alpha)), Value::image(spec), Value::image(gloss_or_half(a.opt_image(2)?))])
}

fn specular_to_metal(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (diff, alpha) = split_alpha(&*a.image(0)?);
    let spec = a.image(1)?;
    let (mn, mx) = ((a.f64(3)? / 100.0), (a.f64(4)? / 100.0));
    ensure!(diff.channels == 3, "Expected the diffuse map to be an RGB image");
    ensure!(spec.channels == 3, "Expected the specular map to be an RGB image");
    let md = if mn == mx { 0.0001 } else { mx - mn };
    let metal = spec.map_px(1, |p, o| {
        let m = p[0].max(p[1].max(p[2]));
        o[0] = (((m as f64 - mn) / md) as f32).clamp(0.0, 1.0);
    });
    let (spec_s, metal_s) = if (diff.width, diff.height) == (spec.width, spec.height) {
        ((*spec).clone(), metal.clone())
    } else {
        let mut st = Image::new(spec.width, spec.height, 4);
        for (i, p) in st.data.chunks_mut(4).enumerate() {
            p[..3].copy_from_slice(&spec.data[i * 3..i * 3 + 3]);
            p[3] = metal.data[i];
        }
        let s = resize_image(&st, diff.width, diff.height, Some(Filter::Lanczos), false, false)?;
        (s.with_channels(3), s.channel(3))
    };
    let mut albedo = diff.clone();
    for (i, p) in albedo.data.chunks_mut(3).enumerate() {
        let m = metal_s.data[i];
        for k in 0..3 {
            p[k] = m * spec_s.data[i * 3 + k] + (1.0 - m) * p[k];
        }
    }
    out([Value::image(with_alpha(albedo, alpha)), Value::image(metal), Value::image(gloss_or_half(a.opt_image(2)?))])
}
