//! Align Image to Reference: RIFE v4.14 IFNet flow estimation (chaiNNer's
//! align variant) and bicubic backward warping.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use burn::tensor::module::{conv_transpose2d, conv2d, interpolate};
use burn::tensor::ops::{ConvOptions, ConvTransposeOptions, InterpolateMode, InterpolateOptions, PadMode};
use burn::tensor::{DType, Device, Int, Tensor, TensorCreationOptions, TensorData};

use crate::ai::model::Params;
use crate::ai::nn;
use crate::ai::statedict;

const RIFE_URL: &str = "https://drive.usercontent.google.com/download?id=1BjuEY7CHZv1wzmwXSQP9ZTj0mLWu_4xy&export=download&authuser=0";

static RIFE: Mutex<Option<(PathBuf, Device, Arc<Params>)>> = Mutex::new(None);

/// `download_model`: the file, fetched (and taken out of its zip) on first use.
pub fn download(url: &str, dir: &Path, file: &str, zip_inner: Option<&str>) -> Result<PathBuf> {
    let path = dir.join(file);
    if path.exists() {
        return Ok(path);
    }
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("{file}.download"));
    let ok = std::process::Command::new("curl").args(["-sSfL", "-o"]).arg(&tmp).arg(url).status().map(|s| s.success()).unwrap_or(false);
    if !ok {
        let _ = std::fs::remove_file(&tmp);
        bail!("Failed to download the file from {url}.");
    }
    match zip_inner {
        Some(inner) => {
            let f = std::fs::File::open(&tmp)?;
            let mut z = zip::ZipArchive::new(f).context("downloaded file is not a zip")?;
            let mut e = z.by_name(&format!("{inner}/{file}"))?;
            let mut out = std::fs::File::create(&path)?;
            std::io::copy(&mut e, &mut out)?;
            drop(e);
            let _ = std::fs::remove_file(&tmp);
        }
        None => std::fs::rename(&tmp, &path)?,
    }
    Ok(path)
}

fn rife_params(storage: &Path, device: &Device) -> Result<Arc<Params>> {
    let dir = storage.join("rife_v4.14/weights");
    let mut g = RIFE.lock().unwrap();
    if let Some((d, dev, p)) = g.as_ref()
        && *d == dir
        && dev == device
    {
        return Ok(p.clone());
    }
    let path = download(RIFE_URL, &dir, "flownet.pkl", Some("train_log"))?;
    let mut sd = statedict::load_file(&path)?;
    for k in sd.keys.clone() {
        if k.contains("module.") {
            sd.rename(&k, &k.replace("module.", ""));
        }
    }
    let p = Arc::new(Params::from_state(&sd, device, DType::F32));
    *g = Some((dir, device.clone(), p.clone()));
    Ok(p)
}

fn bilinear(x: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
    let [_, _, ih, iw] = x.dims();
    if (ih, iw) == (h, w) {
        return x;
    }
    interpolate(x, InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false).with_output_size([h, w]))
}

/// `F.interpolate(x, scale_factor=f, mode="bilinear")`.
fn rescale(x: Tensor<4>, f: f64) -> Tensor<4> {
    let [_, _, h, w] = x.dims();
    bilinear(x, (h as f64 * f).floor() as usize, (w as f64 * f).floor() as usize)
}

fn lrelu(x: Tensor<4>) -> Tensor<4> {
    nn::leaky(x, 0.2)
}

fn conv_t(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let w = p.get::<4>(&format!("{name}.weight"))?;
    let b = p.opt::<1>(&format!("{name}.bias"))?;
    Ok(conv_transpose2d(x, w, b, ConvTransposeOptions::new([2, 2], [1, 1], [0, 0], [1, 1], 1)))
}

fn head(p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
    let x = lrelu(nn::conv(p, "encode.cnn0", x, 2, 1)?);
    let x = lrelu(nn::conv(p, "encode.cnn1", x, 1, 1)?);
    let x = lrelu(nn::conv(p, "encode.cnn2", x, 1, 1)?);
    conv_t(p, "encode.cnn3", x)
}

fn ifblock(p: &Params, b: usize, x: Tensor<4>, flow: Option<Tensor<4>>, scale: f64) -> Result<(Tensor<4>, Tensor<4>)> {
    let pre = format!("block{b}");
    let mut x = rescale(x, 1.0 / scale);
    if let Some(f) = flow {
        x = Tensor::cat(vec![x, rescale(f, 1.0 / scale) * (1.0 / scale)], 1);
    }
    let x = lrelu(nn::conv(p, &format!("{pre}.conv0.0.0"), x, 2, 1)?);
    let mut f = lrelu(nn::conv(p, &format!("{pre}.conv0.1.0"), x, 2, 1)?);
    for i in 0..8 {
        let c = format!("{pre}.convblock.{i}");
        let y = nn::conv(p, &format!("{c}.conv"), f.clone(), 1, 1)? * p.get::<4>(&format!("{c}.beta"))?;
        f = lrelu(y + f);
    }
    let tmp = nn::pixel_shuffle(conv_t(p, &format!("{pre}.lastconv.0"), f)?, 2);
    let tmp = rescale(tmp, scale);
    let [bb, _, h, w] = tmp.dims();
    let flow = tmp.clone().slice([0..bb, 0..4, 0..h, 0..w]) * scale;
    let mask = tmp.slice([0..bb, 4..5, 0..h, 0..w]);
    Ok((flow, mask))
}

fn chans(x: &Tensor<4>, a: usize, b: usize) -> Tensor<4> {
    let [n, _, h, w] = x.dims();
    x.clone().slice([0..n, a..b, 0..h, 0..w])
}

fn swap_flow(f: &Tensor<4>) -> Tensor<4> {
    Tensor::cat(vec![chans(f, 2, 4), chans(f, 0, 2)], 1)
}

/// `torch.nn.functional.grid_sample(x, grid, "bicubic", "border", align_corners=True)`
/// with the grid given in pixels (gx, gy), shape (h, w) each.
pub(crate) fn grid_sample_bicubic(x: Tensor<4>, gx: Tensor<2>, gy: Tensor<2>) -> Tensor<4> {
    let [b, c, ih, iw] = x.dims();
    let [h, w] = gx.dims();
    let x0 = gx.clone().floor();
    let y0 = gy.clone().floor();
    let tx = gx - x0.clone();
    let ty = gy - y0.clone();
    const A: f64 = -0.75;
    let cc1 = |t: Tensor<2>| ((t.clone() * (A + 2.0) - (A + 3.0)) * t.clone() * t) + 1.0;
    let cc2 = |t: Tensor<2>| ((t.clone() * A - 5.0 * A) * t.clone() + 8.0 * A) * t - 4.0 * A;
    let wts = |t: Tensor<2>| [cc2(t.clone() + 1.0), cc1(t.clone()), cc1(t.clone().neg() + 1.0), cc2(t.neg() + 2.0)];
    let wx = wts(tx);
    let wy = wts(ty);
    let flat = x.reshape([b * c, ih * iw]);
    let mut out: Option<Tensor<2>> = None;
    for (j, wyj) in wy.iter().enumerate() {
        let yi = (y0.clone() + (j as f64 - 1.0)).clamp(0.0, (ih - 1) as f64).int();
        for (i, wxi) in wx.iter().enumerate() {
            let xi = (x0.clone() + (i as f64 - 1.0)).clamp(0.0, (iw - 1) as f64).int();
            let idx: Tensor<2, Int> = (yi.clone() * iw as i64 + xi).reshape([1, h * w]).expand([b * c, h * w]);
            let v = flat.clone().gather(1, idx) * (wyj.clone() * wxi.clone()).reshape([1, h * w]);
            out = Some(match out {
                Some(o) => o + v,
                None => v,
            });
        }
    }
    out.unwrap().reshape([b, c, h, w])
}

/// `warp(input, flow)`: backward warp by a pixel flow (2 channels, x then y).
fn warp(x: Tensor<4>, flow: Tensor<4>) -> Tensor<4> {
    let [_, _, ih, iw] = x.dims();
    let [_, _, h, w] = flow.dims();
    let dev = x.device();
    let opts = || TensorCreationOptions::new(dev.clone()).with_dtype(DType::F32);
    let lin = |n: usize| -> Vec<f32> { (0..n).map(|i| if n == 1 { -1.0 } else { (-1.0 + 2.0 * i as f64 / (n - 1) as f64) as f32 }).collect() };
    let hx = Tensor::<2>::from_data(TensorData::new(lin(w), [1, w]), opts()).expand([h, w]);
    let vy = Tensor::<2>::from_data(TensorData::new(lin(h), [h, 1]), opts()).expand([h, w]);
    let fx = chans(&flow, 0, 1).reshape([h, w]) / ((iw as f64 - 1.0) / 2.0);
    let fy = chans(&flow, 1, 2).reshape([h, w]) / ((ih as f64 - 1.0) / 2.0);
    // grid_sampler_unnormalize with align_corners=True
    let gx = (hx + fx + 1.0) / 2.0 * (iw as f64 - 1.0);
    let gy = (vy + fy + 1.0) / 2.0 * (ih as f64 - 1.0);
    grid_sample_bicubic(x, gx, gy)
}

/// torchvision `GaussianBlur(5, sigma)` (reflect padding).
fn gauss_blur(x: Tensor<4>, sigma: f64) -> Tensor<4> {
    let c = x.dims()[1];
    let k: Vec<f32> = {
        let v: Vec<f64> = (0..5).map(|i| (-0.5 * ((-2.0 + i as f64) / sigma).powi(2)).exp()).collect();
        let s: f64 = v.iter().sum();
        v.iter().map(|x| (x / s) as f32).collect()
    };
    let dev = x.device();
    let opts = || TensorCreationOptions::new(dev.clone()).with_dtype(x.dtype());
    let kx = Tensor::<4>::from_data(TensorData::new(k.repeat(c), [c, 1, 1, 5]), opts());
    let ky = Tensor::<4>::from_data(TensorData::new(k.repeat(c), [c, 1, 5, 1]), opts());
    let x = x.pad((2, 2, 2, 2), PadMode::Reflect);
    let x = conv2d(x, kx, None, ConvOptions::new([1, 1], [0, 0], [1, 1], c));
    conv2d(x, ky, None, ConvOptions::new([1, 1], [0, 0], [1, 1], c))
}

/// Separable box filter of size `k` on the 2 flow channels; `reflect` pads first, else zero `padding="same"`.
fn box_flow(x: Tensor<4>, k: usize, reflect: bool) -> Tensor<4> {
    // Sums of shifted slices instead of a grouped 1xk conv: wgpu autotune can
    // pick a conv kernel that gives wrong results for these shapes.
    let r = k / 2;
    let along = |x: Tensor<4>, dim: usize| -> Tensor<4> {
        let x = match (reflect, dim) {
            (true, 3) => x.pad((r, r, 0, 0), PadMode::Reflect),
            (true, _) => x.pad((0, 0, r, r), PadMode::Reflect),
            (false, 3) => x.pad((r, r, 0, 0), PadMode::Constant(0.0)),
            (false, _) => x.pad((0, 0, r, r), PadMode::Constant(0.0)),
        };
        let n = x.dims()[dim] - 2 * r;
        let mut acc = x.clone().narrow(dim, 0, n);
        for i in 1..k {
            acc = acc + x.clone().narrow(dim, i, n);
        }
        acc / k as f64
    };
    along(along(x, 3), 2)
}

fn idx_tensor(v: Vec<i64>, dev: &Device) -> Tensor<1, Int> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
}

/// `F.interpolate(x, scale_factor=0.5, mode="bilinear")`: torch samples with the
/// given scale (2), not with in/out of the floored output size.
fn half_bilinear(x: Tensor<4>) -> Tensor<4> {
    let dev = x.device();
    let lerp_dim = |x: Tensor<4>, dim: usize| -> Tensor<4> {
        let n = x.dims()[dim];
        let o = n / 2;
        let (mut i0, mut i1, mut l) = (vec![], vec![], vec![]);
        for d in 0..o {
            let src = ((d as f32 + 0.5) * 2.0 - 0.5).max(0.0);
            let a = (src.floor() as usize).min(n - 1);
            i0.push(a as i64);
            i1.push((a + 1).min(n - 1) as i64);
            l.push(src - a as f32);
        }
        let mut shape = [1, 1, 1, 1];
        shape[dim] = o;
        let lt = Tensor::<1>::from_data(TensorData::new(l, [o]), (&dev, x.dtype())).reshape(shape);
        let a = x.clone().select(dim, idx_tensor(i0, &dev));
        let b = x.select(dim, idx_tensor(i1, &dev));
        a.clone() + (b - a) * lt
    };
    lerp_dim(lerp_dim(x, 2), 3)
}

/// `F.interpolate(x, scale_factor=0.5, mode="nearest")`: source index 2*d.
fn half_nearest(x: Tensor<4>) -> Tensor<4> {
    let dev = x.device();
    let [_, _, h, w] = x.dims();
    let ix = |n: usize| idx_tensor((0..n / 2).map(|d| (2 * d) as i64).collect(), &dev);
    x.select(2, ix(h)).select(3, ix(w))
}

fn nearest(x: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
    let [_, _, ih, iw] = x.dims();
    if (ih, iw) == (h, w) {
        return x;
    }
    interpolate(x, InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([h, w]))
}

fn ones_conv(x: Tensor<4>, cin: usize, k: usize, groups: usize) -> Tensor<4> {
    let dev = x.device();
    let w = Tensor::<4>::ones([cin, 1, k, k], &dev).cast(x.dtype());
    // padding="same" for odd k
    conv2d(x, w, None, ConvOptions::new([1, 1], [k / 2, k / 2], [1, 1], groups))
}

/// `inpaint_flow`: fill masked flow from the surroundings (coarse to fine), then feather.
fn inpaint_flow(flow: Tensor<4>, mask: Tensor<4>) -> Result<Tensor<4>> {
    let [_, _, fh, fw] = flow.dims();
    let step = ((fh / 100) * 2 + 1).max(3);
    let flow_orig = flow.clone();
    let mask = mask.greater_elem(0.5).float().cast(flow.dtype());
    let mask = nearest(mask, fh, fw);
    let mask_orig = mask.clone();
    let mut flow = flow;
    let mut fd = flow.clone();
    let mut md = mask;
    for _ in 0..100 {
        let [_, _, dh, dw] = fd.dims();
        if dh > 4 && dw > 4 {
            fd = half_bilinear(fd);
            md = half_nearest(md);
        }
        let inv = md.clone().neg() + 1.0;
        let inpainted = ones_conv(fd.clone() * inv.clone(), 2, step, 2);
        let norm = ones_conv(inv, 1, step, 1).clamp_min(1e-6);
        let up = bilinear(inpainted / norm, fh, fw);
        let mu = nearest(md.clone(), fh, fw);
        flow = flow * (mu.clone().neg() + 1.0) + up * mu;
        md = (ones_conv(md.neg() + 1.0, 1, step - 2, 1).neg() + 1.0).clamp(0.0, 1.0);
        let s: f32 = md.clone().sum().into_scalar::<f32>();
        if s == 0.0 {
            break;
        }
    }
    let k = (fh / 40) * 2 + 1;
    let flow = box_flow(flow, k, false);
    let [_, _, mh, mw] = mask_orig.dims();
    let mo = interpolate(
        mask_orig,
        InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(true).with_output_size([mh / 8, mw / 8]),
    );
    let grown = ones_conv(mo, 1, 3, 1).clamp(0.0, 1.0);
    let feather = (ones_conv(grown, 1, 3, 1) / 9.0).clamp(0.0, 1.0);
    let feather = interpolate(feather, InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(true).with_output_size([fh, fw]));
    Ok(flow_orig.clone() + (flow - flow_orig) * feather)
}


struct Pass<'a> {
    p: &'a Params,
    scales: [f64; 4],
    pad: (usize, usize),
    blur: f64,
    smooth: usize,
    compensate: bool,
}

impl Pass<'_> {
    fn compute_flow(&self, a: &Tensor<4>, b: &Tensor<4>, time: &Tensor<4>) -> Result<Tensor<4>> {
        let p = self.p;
        let (f0, f1) = (head(p, chans(a, 0, 3))?, head(p, chans(b, 0, 3))?);
        let (a3, b3) = (chans(a, 0, 3), chans(b, 0, 3));
        let inv_t = time.clone().neg() + 1.0;
        let mut flow: Option<Tensor<4>> = None;
        let mut mask: Option<Tensor<4>> = None;
        for i in 0..4 {
            let s = self.scales[i];
            match (flow.clone(), mask.clone()) {
                (None, _) => {
                    let (f, m) = ifblock(p, i, Tensor::cat(vec![a3.clone(), b3.clone(), f0.clone(), f1.clone(), time.clone()], 1), None, s)?;
                    let (f_, m_) = ifblock(p, i, Tensor::cat(vec![b3.clone(), a3.clone(), f1.clone(), f0.clone(), inv_t.clone()], 1), None, s)?;
                    flow = Some((f + swap_flow(&f_)) / 2.0);
                    mask = Some((m - m_) / 2.0);
                }
                (Some(fl), Some(mk)) => {
                    let wf0 = warp(f0.clone(), chans(&fl, 0, 2));
                    let wf1 = warp(f1.clone(), chans(&fl, 2, 4));
                    let (fd, m0) = ifblock(p, i, Tensor::cat(vec![a3.clone(), b3.clone(), wf0.clone(), wf1.clone(), time.clone(), mk.clone()], 1), Some(fl.clone()), s)?;
                    let (f_, m_) = ifblock(
                        p,
                        i,
                        Tensor::cat(vec![b3.clone(), a3.clone(), wf1, wf0, inv_t.clone(), mk.neg()], 1),
                        Some(swap_flow(&fl)),
                        s,
                    )?;
                    let fd = (fd + swap_flow(&f_)) / 2.0;
                    mask = Some((m0 - m_) / 2.0);
                    flow = Some(fl + fd);
                }
                _ => unreachable!(),
            }
        }
        Ok(flow.unwrap())
    }

    /// `IFNet.forward` (one iteration, ensemble).
    fn run(&self, fclip: Tensor<4>, fref: Tensor<4>, mask: Option<Tensor<4>>) -> Result<Tensor<4>> {
        let [_, _, rh, rw] = fref.dims();
        let [_, _, ch, cw] = fclip.dims();
        let (hp, wp) = (rh + self.pad.0, rw + self.pad.1);
        let dev = fref.device();
        let time = Tensor::<4>::ones([1, 1, hp, wp], &dev).cast(fref.dtype());
        let mut clip_pref = bilinear(fclip.clone(), hp, wp);
        let fref_r = bilinear(fref, hp, wp);
        let ref_pref = if self.blur > 0.0 {
            clip_pref = gauss_blur(clip_pref, self.blur);
            gauss_blur(fref_r, self.blur)
        } else {
            fref_r
        };
        let flow1 = self.compute_flow(&clip_pref, &ref_pref, &time)?;
        let mut flow = chans(&flow1, 0, 2);
        if self.compensate {
            let flow2 = self.compute_flow(&ref_pref, &ref_pref, &time)?;
            flow = flow - chans(&flow2, 0, 2);
        }
        let mut flow = bilinear(flow, rh, rw);
        if cw as f64 / wp as f64 != 1.0 {
            flow = Tensor::cat(vec![chans(&flow, 0, 1) * (cw as f64 / wp as f64), chans(&flow, 1, 2) * (ch as f64 / hp as f64)], 1);
        }
        if let Some(m) = mask {
            flow = inpaint_flow(flow, m)?;
        }
        if self.smooth > 0 {
            flow = box_flow(flow, self.smooth, true);
        }
        Ok(warp(fclip, flow).clamp(0.0, 1.0))
    }
}

fn padding(h: usize, w: usize, m: usize) -> (usize, usize) {
    ((m - h % m) % m, (m - w % m) % m)
}

/// `align_images` without wide search; `precision` 1..=4 (50% .. 400%).
pub fn align(storage: &Path, device: &Device, fclip: Tensor<4>, fref: Tensor<4>, mask: Option<Tensor<4>>, precision: i64, lq: bool) -> Result<Tensor<4>> {
    let p = rife_params(storage, device)?;
    let blur = if lq { 2.0 } else { 0.0 };
    let smooth = if lq { 11 } else { 0 };
    let s1 = [16.0, 8.0, 4.0, 2.0];
    let s2 = [8.0, 4.0, 2.0, 1.0];
    let s3 = [4.0, 2.0, 1.0, 0.5];
    let s4 = [2.0, 1.0, 0.5, 0.25];
    let [_, _, h, w] = fref.dims();
    let pass = |scales, m: usize, blur: f64, smooth: usize, compensate: bool| Pass { p: &p, scales, pad: padding(h, w, m), blur, smooth, compensate };
    let mut clip = fclip;
    let passes: Vec<Pass> = match precision {
        1 => vec![pass(s1, 64, blur, if smooth > 0 { smooth * 3 } else { 11 }, true)],
        2 => vec![pass(s1, 64, 9.0, 91, false), pass(s2, 32, blur, smooth, true)],
        3 => vec![pass(s2, 32, 9.0, 15, false), pass(s3, 16, blur, smooth, true)],
        4 => vec![pass(s2, 32, 9.0, 15, false), pass(s3, 16, 2.0, 7, false), pass(s4, 8, blur, smooth, true)],
        _ => bail!("unknown precision {precision}"),
    };
    for ps in &passes {
        clip = ps.run(clip, fref.clone(), mask.clone())?;
    }
    Ok(clip)
}
