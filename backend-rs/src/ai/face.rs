//! Face restoration for `Upscale Face`: facexlib 0.3's `FaceRestoreHelper`
//! (RetinaFace ResNet-50 detection, 5-point alignment to the 512px FFHQ
//! template, ParseNet face masks for pasting back).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, bail};
use burn::tensor::activation::relu;
use burn::tensor::module::max_pool2d;
use burn::tensor::ops::MaxPoolOptions;
use burn::tensor::{DType, Device, Int, Tensor, TensorCreationOptions, TensorData};

use crate::ai::model::{ModelDescriptor, Params};
use crate::ai::nn;
use crate::ai::statedict;
use crate::ai::upscale::Exec;
use crate::image::Image;
use crate::ops::cvwarp::{self, Affine, U8Image};

const DET_URL: &str = "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth";
const PARSE_URL: &str = "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth";

const FACE_TEMPLATE: [[f64; 2]; 5] =
    [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935], [201.26117, 371.41043], [313.08905, 371.15118]];

struct Helpers {
    det: Params,
    parse: Params,
}

static HELPERS: Mutex<Option<(PathBuf, Device, Arc<Helpers>)>> = Mutex::new(None);

/// `load_file_from_url`: the file in `dir`, downloaded on first use.
fn weight_file(dir: &Path, url: &str) -> Result<PathBuf> {
    let name = url.rsplit('/').next().unwrap_or("weights.pth");
    let path = dir.join(name);
    if !path.exists() {
        std::fs::create_dir_all(dir)?;
        let tmp = dir.join(format!("{name}.part"));
        let ok = std::process::Command::new("curl")
            .args(["-sSfL", "-o"])
            .arg(&tmp)
            .arg(url)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            let _ = std::fs::remove_file(&tmp);
            bail!("Failed to download {url}");
        }
        std::fs::rename(&tmp, &path)?;
    }
    Ok(path)
}

fn load_params(path: &Path, device: &Device) -> Result<Params> {
    let mut sd = statedict::load_file(path).with_context(|| format!("loading {}", path.display()))?;
    for k in sd.keys.clone() {
        if let Some(s) = k.strip_prefix("module.") {
            sd.rename(&k, s);
        }
    }
    Ok(Params::from_state(&sd, device, DType::F32))
}

fn helpers(dir: &Path, device: &Device) -> Result<Arc<Helpers>> {
    let mut g = HELPERS.lock().unwrap();
    if let Some((d, dev, h)) = g.as_ref()
        && d == dir
        && dev == device
    {
        return Ok(h.clone());
    }
    let det = load_params(&weight_file(dir, DET_URL)?, device)?;
    let parse = load_params(&weight_file(dir, PARSE_URL)?, device)?;
    let h = Arc::new(Helpers { det, parse });
    *g = Some((dir.to_path_buf(), device.clone(), h.clone()));
    Ok(h)
}

fn host(t: Tensor<4>) -> Result<Vec<f32>> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow!("{e:?}"))
}

/// HWC BGR u8 -> NCHW f32 tensor; `rgb` swaps to RGB; `f(channel, value)`.
fn u8_tensor(img: &U8Image, rgb: bool, device: &Device, f: impl Fn(usize, u8) -> f32) -> Tensor<4> {
    let (w, h) = (img.w, img.h);
    let mut data = vec![0f32; 3 * w * h];
    for oc in 0..3 {
        let ic = if rgb { 2 - oc } else { oc };
        for i in 0..w * h {
            data[oc * w * h + i] = f(oc, img.data[i * 3 + ic]);
        }
    }
    Tensor::<4>::from_data(TensorData::new(data, [1, 3, h, w]), TensorCreationOptions::new(device.clone()).with_dtype(DType::F32))
}

// ------------------------------------------------------------------ RetinaFace

fn bn(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    nn::batch_norm(p, name, x, 1e-5)
}

fn conv_bn(p: &Params, pre: &str, x: Tensor<4>, stride: usize, pad: usize) -> Result<Tensor<4>> {
    bn(p, &format!("{pre}.1"), nn::conv(p, &format!("{pre}.0"), x, stride, pad)?)
}

fn idx(v: Vec<i64>, device: &Device) -> Tensor<1, Int> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), device)
}

/// `F.interpolate(x, size=[h, w], mode="nearest")`.
fn nearest_to(x: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
    let [_, _, ih, iw] = x.dims();
    let dev = x.device();
    let ix = |o: usize, i: usize| -> Vec<i64> {
        let s = i as f32 / o as f32;
        (0..o).map(|d| ((d as f32 * s).floor() as i64).min(i as i64 - 1)).collect()
    };
    x.select(2, idx(ix(h, ih), &dev)).select(3, idx(ix(w, iw), &dev))
}

/// One detection: box (x1, y1, x2, y2), score, 5 landmarks.
type Det = [f32; 15];

fn retinaface(p: &Params, img: &U8Image) -> Result<Vec<Det>> {
    const MEAN: [f32; 3] = [104.0, 117.0, 123.0];
    let x = u8_tensor(img, false, &p.device, |c, v| v as f32 - MEAN[c]);
    let mut x = relu(bn(p, "body.bn1", nn::conv(p, "body.conv1", x, 2, 3)?)?);
    x = max_pool2d(x, MaxPoolOptions::new([3, 3]).with_stride([2, 2]).with_padding([1, 1]));
    let mut feats = vec![];
    for (li, stride) in [(1, 1), (2, 2), (3, 2), (4, 2)] {
        let mut b = 0;
        while p.has(&format!("body.layer{li}.{b}.conv1.weight")) {
            let pre = format!("body.layer{li}.{b}");
            let s = if b == 0 { stride } else { 1 };
            let idt = if p.has(&format!("{pre}.downsample.0.weight")) {
                bn(p, &format!("{pre}.downsample.1"), nn::conv(p, &format!("{pre}.downsample.0"), x.clone(), s, 0)?)?
            } else {
                x.clone()
            };
            let o = relu(bn(p, &format!("{pre}.bn1"), nn::conv(p, &format!("{pre}.conv1"), x, 1, 0)?)?);
            let o = relu(bn(p, &format!("{pre}.bn2"), nn::conv(p, &format!("{pre}.conv2"), o, s, 1)?)?);
            let o = bn(p, &format!("{pre}.bn3"), nn::conv(p, &format!("{pre}.conv3"), o, 1, 0)?)?;
            x = relu(o + idt);
            b += 1;
        }
        if li >= 2 {
            feats.push(x.clone());
        }
    }
    // FPN (out_channels 256 > 64: plain ReLU)
    let o1 = relu(conv_bn(p, "fpn.output1", feats[0].clone(), 1, 0)?);
    let o2 = relu(conv_bn(p, "fpn.output2", feats[1].clone(), 1, 0)?);
    let o3 = relu(conv_bn(p, "fpn.output3", feats[2].clone(), 1, 0)?);
    let [_, _, h2, w2] = o2.dims();
    let o2 = relu(conv_bn(p, "fpn.merge2", o2 + nearest_to(o3.clone(), h2, w2), 1, 1)?);
    let [_, _, h1, w1] = o1.dims();
    let o1 = relu(conv_bn(p, "fpn.merge1", o1 + nearest_to(o2.clone(), h1, w1), 1, 1)?);
    let (ih, iw) = (img.h as f32, img.w as f32);
    let min_sizes = [[16.0, 32.0], [64.0, 128.0], [256.0, 512.0]];
    let steps = [8.0, 16.0, 32.0];
    let mut dets = vec![];
    for (k, f) in [o1, o2, o3].into_iter().enumerate() {
        let s = format!("ssh{}", k + 1);
        let c3 = conv_bn(p, &format!("{s}.conv3X3"), f.clone(), 1, 1)?;
        let c51 = relu(conv_bn(p, &format!("{s}.conv5X5_1"), f, 1, 1)?);
        let c5 = conv_bn(p, &format!("{s}.conv5X5_2"), c51.clone(), 1, 1)?;
        let c72 = relu(conv_bn(p, &format!("{s}.conv7X7_2"), c51, 1, 1)?);
        let c7 = conv_bn(p, &format!("{s}.conv7x7_3"), c72, 1, 1)?;
        let feat = relu(Tensor::cat(vec![c3, c5, c7], 1));
        let [_, _, fh, fw] = feat.dims();
        let cls = host(nn::conv(p, &format!("ClassHead.{k}.conv1x1"), feat.clone(), 1, 0)?)?;
        let bbox = host(nn::conv(p, &format!("BboxHead.{k}.conv1x1"), feat.clone(), 1, 0)?)?;
        let ldm = host(nn::conv(p, &format!("LandmarkHead.{k}.conv1x1"), feat, 1, 0)?)?;
        let hw = fh * fw;
        let at = |d: &[f32], n: usize, a: usize, j: usize, pos: usize| d[(a * n + j) * hw + pos];
        for y in 0..fh {
            for x in 0..fw {
                let pos = y * fw + x;
                for (a, &ms) in min_sizes[k].iter().enumerate() {
                    let (c0, c1) = (at(&cls, 2, a, 0, pos), at(&cls, 2, a, 1, pos));
                    let m = c0.max(c1);
                    let (e0, e1) = ((c0 - m).exp(), (c1 - m).exp());
                    let score = e1 / (e0 + e1);
                    let pcx = ((x as f64 + 0.5) * steps[k] / img.w as f64) as f32;
                    let pcy = ((y as f64 + 0.5) * steps[k] / img.h as f64) as f32;
                    let psx = (ms / img.w as f64) as f32;
                    let psy = (ms / img.h as f64) as f32;
                    let l = |j| at(&bbox, 4, a, j, pos);
                    let cx = pcx + l(0) * 0.1 * psx;
                    let cy = pcy + l(1) * 0.1 * psy;
                    let bw = psx * (l(2) * 0.2).exp();
                    let bh = psy * (l(3) * 0.2).exp();
                    let x1 = cx - bw / 2.0;
                    let y1 = cy - bh / 2.0;
                    let mut d: Det = [0.0; 15];
                    d[0] = x1 * iw;
                    d[1] = y1 * ih;
                    d[2] = (bw + x1) * iw;
                    d[3] = (bh + y1) * ih;
                    d[4] = score;
                    for i in 0..5 {
                        d[5 + 2 * i] = (pcx + at(&ldm, 10, a, 2 * i, pos) * 0.1 * psx) * iw;
                        d[6 + 2 * i] = (pcy + at(&ldm, 10, a, 2 * i + 1, pos) * 0.1 * psy) * ih;
                    }
                    dets.push(d);
                }
            }
        }
    }
    dets.retain(|d| d[4] > 0.97);
    dets.sort_by(|a, b| b[4].total_cmp(&a[4]));
    // torchvision.ops.nms, IoU threshold 0.4
    let area = |d: &Det| (d[2] - d[0]) * (d[3] - d[1]);
    let mut keep: Vec<Det> = vec![];
    let mut removed = vec![false; dets.len()];
    for i in 0..dets.len() {
        if removed[i] {
            continue;
        }
        let a = dets[i];
        keep.push(a);
        for j in i + 1..dets.len() {
            let b = &dets[j];
            let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
            let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            let inter = iw * ih;
            if inter / (area(&a) + area(b) - inter) > 0.4 {
                removed[j] = true;
            }
        }
    }
    Ok(keep)
}

// ------------------------------------------------------------------ ParseNet

#[derive(Clone, Copy, PartialEq)]
enum Scale {
    None,
    Down,
    Up,
}

fn conv_layer(p: &Params, pre: &str, x: Tensor<4>, scale: Scale, act: bool) -> Result<Tensor<4>> {
    let x = if scale == Scale::Up { nn::upsample_nearest(x, 2) } else { x };
    let x = nn::pad_reflect4(x, 1, 1, 1, 1);
    let mut x = nn::conv(p, &format!("{pre}.conv2d"), x, if scale == Scale::Down { 2 } else { 1 }, 0)?;
    if p.has(&format!("{pre}.norm.norm.running_mean")) {
        x = bn(p, &format!("{pre}.norm.norm"), x)?;
    }
    Ok(if act { nn::leaky(x, 0.2) } else { x })
}

fn res_block(p: &Params, pre: &str, x: Tensor<4>, scale: Scale) -> Result<Tensor<4>> {
    let idt = if p.has(&format!("{pre}.shortcut_func.conv2d.weight")) {
        conv_layer(p, &format!("{pre}.shortcut_func"), x.clone(), scale, false)?
    } else {
        x.clone()
    };
    let (s1, s2) = match scale {
        Scale::Down => (Scale::None, Scale::Down),
        Scale::Up => (Scale::Up, Scale::None),
        Scale::None => (Scale::None, Scale::None),
    };
    let r = conv_layer(p, &format!("{pre}.conv1"), x, s1, true)?;
    Ok(idt + conv_layer(p, &format!("{pre}.conv2"), r, s2, false)?)
}

/// Class index (0..19) of every pixel of a 512x512 face.
fn parsenet(p: &Params, face: &U8Image) -> Result<Vec<usize>> {
    let x = u8_tensor(face, true, &p.device, |_, v| (v as f32 / 255.0 - 0.5) / 0.5);
    let mut feat = conv_layer(p, "encoder.0", x, Scale::None, false)?;
    let mut i = 1;
    while p.has(&format!("encoder.{i}.conv1.conv2d.weight")) {
        feat = res_block(p, &format!("encoder.{i}"), feat, Scale::Down)?;
        i += 1;
    }
    let mut x = feat.clone();
    let mut i = 0;
    while p.has(&format!("body.{i}.conv1.conv2d.weight")) {
        x = res_block(p, &format!("body.{i}"), x, Scale::None)?;
        i += 1;
    }
    let mut x = feat + x;
    let mut i = 0;
    while p.has(&format!("decoder.{i}.conv1.conv2d.weight")) {
        x = res_block(p, &format!("decoder.{i}"), x, Scale::Up)?;
        i += 1;
    }
    let m = conv_layer(p, "out_mask_conv", x, Scale::None, false)?;
    let [_, c, h, w] = m.dims();
    let d = host(m)?;
    Ok((0..h * w)
        .map(|i| {
            let mut best = 0;
            for k in 1..c {
                if d[k * h * w + i] > d[best * h * w + i] {
                    best = k;
                }
            }
            best
        })
        .collect())
}

// ------------------------------------------------------------------ pipeline

/// `denormalize`: 8-bit BGR.
fn to_bgr_u8(img: &Image) -> U8Image {
    let (w, h, c) = (img.width, img.height, img.channels);
    let mut data = Vec::with_capacity(w * h * 3);
    for px in img.data.chunks_exact(c) {
        let q = |v: f32| (v * 255.0).round_ties_even().clamp(0.0, 255.0) as u8;
        if c == 1 {
            let v = q(px[0]);
            data.extend([v, v, v]);
        } else {
            data.extend([q(px[0]), q(px[1]), q(px[2])]);
        }
    }
    U8Image { w, h, c: 3, data }
}

pub struct FaceArgs<'a> {
    pub storage_dir: &'a Path,
    pub exec: &'a Exec,
    pub model: &'a ModelDescriptor,
    pub weight: f64,
    pub scale: usize,
}

/// `upscale` of `upscale_face.py`.
pub fn upscale_face(a: &FaceArgs, img: &Image, background: Option<&Image>, check: &dyn Fn() -> Result<()>) -> Result<Image> {
    let input = to_bgr_u8(img);
    let device = &a.exec.device;
    let h = helpers(&a.storage_dir.join("gfpgan/weights"), device)?;
    let dets = retinaface(&h.det, &input)?;
    let mut faces: Vec<(Affine, U8Image)> = vec![];
    for d in &dets {
        let eye = ((d[5] - d[7]).powi(2) + (d[6] - d[8]).powi(2)).sqrt();
        if eye < 5.0 {
            continue;
        }
        let lm: Vec<[f64; 2]> = (0..5).map(|i| [d[5 + 2 * i] as f64, d[6 + 2 * i] as f64]).collect();
        let m = cvwarp::estimate_affine_partial_lmeds(&lm, &FACE_TEMPLATE);
        let crop = cvwarp::warp_affine_u8(&input, &m, 512, 512, &[135, 133, 132]);
        faces.push((m, crop));
    }
    let dtype = a.exec.dtype(a.model);
    let p = a.model.params(device, dtype);
    let mut restored = vec![];
    for (_, crop) in &faces {
        check()?;
        let x = u8_tensor(crop, true, device, |_, v| (v as f32 / 255.0 - 0.5) / 0.5).cast(dtype);
        let y = a.model.net.forward_face(&p, x, a.weight)?;
        let [_, _, fh, fw] = y.dims();
        let d = host(y)?;
        let mut data = vec![0u8; fw * fh * 3];
        for oc in 0..3 {
            for i in 0..fw * fh {
                let v = (d[oc * fw * fh + i] + 1.0) / 2.0;
                data[i * 3 + (2 - oc)] = (255.0 * v).clamp(0.0, 255.0).round_ties_even() as u8;
            }
        }
        restored.push(U8Image { w: fw, h: fh, c: 3, data });
    }
    let (w_up, h_up) = (input.w * a.scale, input.h * a.scale);
    let base = match background {
        Some(b) => to_bgr_u8(b),
        None => input.clone(),
    };
    let up = cvwarp::resize_lanczos4_u8(&base, w_up, h_up);
    let mut out: Vec<f64> = up.data.iter().map(|&v| v as f64).collect();
    for ((m, _), face) in faces.iter().zip(&restored) {
        check()?;
        let mut inv = cvwarp::invert_affine(m);
        for r in inv.iter_mut() {
            for v in r.iter_mut() {
                *v *= a.scale as f64;
            }
        }
        if a.scale > 1 {
            inv[0][2] += 0.5 * a.scale as f64;
            inv[1][2] += 0.5 * a.scale as f64;
        }
        let pasted = cvwarp::warp_affine_u8(face, &inv, w_up, h_up, &[0, 0, 0]);
        let parse_in = if (face.w, face.h) == (512, 512) { face.clone() } else { bail!("face model output must be 512x512") };
        let classes = parsenet(&h.parse, &parse_in)?;
        const COLORMAP: [f64; 19] = [0., 255., 255., 255., 255., 255., 255., 255., 255., 255., 255., 255., 255., 255., 0., 255., 0., 0., 0.];
        let mut mask: Vec<f64> = classes.iter().map(|&c| COLORMAP[c]).collect();
        mask = cvwarp::gaussian_blur_f64(&mask, 512, 512, 101, 11.0);
        mask = cvwarp::gaussian_blur_f64(&mask, 512, 512, 101, 11.0);
        for y in 0..512 {
            for x in 0..512 {
                if !(10..502).contains(&y) || !(10..502).contains(&x) {
                    mask[y * 512 + x] = 0.0;
                }
            }
        }
        mask.iter_mut().for_each(|v| *v /= 255.0);
        let mask = cvwarp::warp_affine_f64(&mask, 512, 512, &inv, w_up, h_up);
        for (i, &mv) in mask.iter().enumerate() {
            for k in 0..3 {
                let o = &mut out[i * 3 + k];
                *o = mv * pasted.data[i * 3 + k] as f64 + (1.0 - mv) * *o;
            }
        }
    }
    let data: Vec<f32> = out.iter().map(|&v| ((v as u8) as f32 / 255.0).clamp(0.0, 1.0)).collect();
    Image::from_data(w_up, h_up, 3, data)
}
