//! Running an image model on an image: `pytorch_auto_split`,
//! `convenient_upscale` and `basic_upscale` from the Python backend.

use std::panic::AssertUnwindSafe;

use anyhow::{Result, anyhow, bail};
use burn::tensor::{DType, Device, Tensor, TensorCreationOptions, TensorData};

use super::model::ModelDescriptor;
use super::tiling::{TileOut, Tiler, auto_split};
use crate::image::Image;
use crate::nodes::standard::dimension::{Padding, copy_make_border, create_border};
use crate::ops::resize::{Filter, resize_image};

/// Device and precision for a run (`PyTorchSettings`).
#[derive(Clone)]
pub struct Exec {
    pub device: Device,
    pub fp16: bool,
    pub is_cpu: bool,
    pub budget_limit_gib: f64,
}

impl Exec {
    pub fn dtype(&self, model: &ModelDescriptor) -> DType {
        if self.fp16 && model.supports_half { DType::F16 } else { DType::F32 }
    }
}

/// HWC BGR(A) image -> NCHW RGB(A) tensor.
pub fn to_tensor(img: &Image, device: &Device, dtype: DType) -> Tensor<4> {
    let (w, h, c) = (img.width, img.height, img.channels);
    let mut data = vec![0f32; w * h * c];
    let order: Vec<usize> = match c {
        3 => vec![2, 1, 0],
        4 => vec![2, 1, 0, 3],
        _ => (0..c).collect(),
    };
    for (oc, ic) in order.iter().enumerate() {
        for i in 0..w * h {
            data[oc * w * h + i] = img.data[i * c + ic];
        }
    }
    Tensor::<4>::from_data(TensorData::new(data, [1, c, h, w]), TensorCreationOptions::new(device.clone()).with_dtype(dtype))
}

/// NCHW RGB(A) tensor -> HWC BGR(A) image.
pub fn from_tensor(t: Tensor<4>) -> Result<Image> {
    let [_, c, h, w] = t.dims();
    let data = t.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow!("{e:?}"))?;
    let order: Vec<usize> = match c {
        3 => vec![2, 1, 0],
        4 => vec![2, 1, 0, 3],
        _ => (0..c).collect(),
    };
    let mut out = vec![0f32; w * h * c];
    for (oc, ic) in order.iter().enumerate() {
        for i in 0..w * h {
            out[i * c + ic] = data[oc * w * h + i];
        }
    }
    Image::from_data(w, h, c, out)
}

fn is_oom(msg: &str) -> bool {
    let m = msg.to_lowercase();
    m.contains("out of memory") || m.contains("allocate") || m.contains("outofmemory") || m.contains("memory")
}

/// One forward pass on a tile, with the model's size requirements; an
/// allocation failure asks the tiler to split.
pub fn run_model(model: &ModelDescriptor, exec: &Exec, img: &Image) -> Result<TileOut> {
    let (w, h) = (img.width, img.height);
    let (pw, ph) = model.size_req.padding(w, h);
    let padded = if pw > 0 || ph > 0 {
        // np.pad(..., "reflect")
        copy_make_border(img, Padding { top: 0, left: 0, right: pw, bottom: ph }, Some(crate::ops::cv::reflect101), &[])
    } else {
        img.clone()
    };
    let dtype = exec.dtype(model);
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| -> Result<Image> {
        let p = model.params(&exec.device, dtype);
        let x = to_tensor(&padded, &exec.device, dtype);
        // spandrel's ImageModelDescriptor.__call__ guarantees [0, 1]
        let y = model.net.forward(&p, x)?.clamp(0.0, 1.0);
        from_tensor(y)
    }));
    let out = match r {
        Ok(Ok(o)) => o,
        Ok(Err(e)) if is_oom(&format!("{e:#}")) => return Ok(TileOut::Split),
        Ok(Err(e)) => return Err(e),
        Err(panic) => {
            let msg = panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            if is_oom(&msg) {
                return Ok(TileOut::Split);
            }
            bail!("The model crashed: {msg}");
        }
    };
    if pw == 0 && ph == 0 {
        return Ok(TileOut::Image(out));
    }
    let sw = out.width / (w + pw);
    let sh = out.height / (h + ph);
    Ok(TileOut::Image(out.crop(0, 0, out.width - pw * sw, out.height - ph * sh)))
}

/// The tiler for a tile size input, estimating from free memory for 0.
pub fn tiler(model: &ModelDescriptor, exec: &Exec, img: &Image, tile_size: i64) -> Tiler {
    if model.tiling == super::model::Tiling::Internal {
        return Tiler::NoTiling;
    }
    let t = Tiler::parse(tile_size, || {
        let mut model_bytes = model.param_bytes();
        let limit = (exec.budget_limit_gib * (1u64 << 30) as f64) as u64;
        if exec.is_cpu {
            let mut sys = sysinfo::System::new();
            sys.refresh_memory();
            let mut free = sys.available_memory();
            if limit > 0 {
                free = free.min(limit);
            }
            Tiler::MaxTileSize(super::tiling::estimate_tile_size(free * 8 / 10, model_bytes, img, 4))
        } else {
            let total = crate::gpu::vram_usage().first().map(|(_, t)| *t).unwrap_or(0);
            if total == 0 {
                return Tiler::MaxTileSize(1 << 31);
            }
            if exec.fp16 {
                model_bytes /= 2;
            }
            // 75% of the total memory, shared by parallel batch workers
            let mut total = total * 3 / 4 / crate::executor::parallel_workers() as u64;
            if limit > 0 {
                total = total.min(limit);
            }
            let elem = if exec.fp16 && model.supports_half { 2 } else { 4 };
            Tiler::MaxTileSize(super::tiling::estimate_tile_size(total * 8 / 10, model_bytes, img, elem))
        }
    });
    if exec.is_cpu { t } else { t.gpu_capped(tile_size, model.scale) }
}

fn denoise_and_flatten_alpha(img: &Image) -> Vec<f32> {
    img.data
        .chunks(img.channels)
        .map(|p| {
            let mn = p.iter().copied().fold(f32::INFINITY, f32::min);
            let mx = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mean = (p.iter().map(|v| *v as f64).sum::<f64>() / p.len() as f64) as f32;
            (mx * mean + mn * (1.0 - mean)).clamp(0.0, 1.0)
        })
        .collect()
}

fn with_alpha(rgb: &Image, alpha: &[f32]) -> Image {
    let mut o = Image::new(rgb.width, rgb.height, 4);
    for (i, p) in o.data.chunks_mut(4).enumerate() {
        p[..3].copy_from_slice(&rgb.data[i * 3..i * 3 + 3]);
        p[3] = alpha[i];
    }
    o
}

/// `convenient_upscale`: adapts the image's channels to the model's.
pub fn convenient_upscale(
    img: &Image,
    in_nc: usize,
    out_nc: usize,
    op: &mut dyn FnMut(&Image) -> Result<Image>,
    separate_alpha: bool,
    clip: bool,
) -> Result<Image> {
    let mut run = |i: &Image| -> Result<Image> {
        let mut r = op(i)?;
        if clip {
            r.data.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
        }
        Ok(r)
    };
    let c = img.channels;
    if in_nc != out_nc {
        return run(&img.with_channels(in_nc));
    }
    if c == in_nc {
        return run(img);
    }
    if c == 4 {
        let first = img.data[3];
        if img.data.chunks(4).all(|p| p[3] == first) {
            let rgb = run(&img.with_channels(3).with_channels(in_nc))?.with_channels(3);
            return Ok(with_alpha(&rgb, &vec![first; rgb.width * rgb.height]));
        }
        if separate_alpha {
            let rgb = run(&img.with_channels(3).with_channels(in_nc))?.with_channels(3);
            let alpha = run(&img.channel(3).with_channels(in_nc))?;
            return Ok(with_alpha(&rgb, &denoise_and_flatten_alpha(&alpha)));
        }
        let (mut black, mut white) = (img.with_channels(3), img.with_channels(3));
        for (i, p) in img.data.chunks(4).enumerate() {
            for k in 0..3 {
                black.data[i * 3 + k] = p[k] * p[3];
                white.data[i * 3 + k] = (p[k] - 1.0) * p[3] + 1.0;
            }
        }
        let bu = run(&black.with_channels(in_nc))?.with_channels(3);
        let wu = run(&white.with_channels(in_nc))?.with_channels(3);
        let mut cand = bu.clone();
        for (d, (b, w)) in cand.data.iter_mut().zip(bu.data.iter().zip(&wu.data)) {
            *d = 1.0 - (w - b);
        }
        return Ok(with_alpha(&bu, &denoise_and_flatten_alpha(&cand)));
    }
    Ok(run(&img.with_channels(in_nc))?.with_channels(c))
}

/// `basic_upscale` with `PAD_SIZE = 16`; `padding` is a PaddingType value.
#[allow(clippy::too_many_arguments)]
pub fn basic_upscale(
    img: &Image,
    op: &mut dyn FnMut(&Image) -> Result<Image>,
    in_nc: usize,
    out_nc: usize,
    natural_scale: usize,
    scale: usize,
    separate_alpha: bool,
    padding: i64,
    clip: bool,
) -> Result<Image> {
    let supports_custom = natural_scale != 1 && in_nc == out_nc;
    if !supports_custom && scale != natural_scale {
        bail!("Upscale info does not support custom scale: scale {natural_scale}, in {in_nc}, out {out_nc}; requested {scale}");
    }
    const PAD: usize = 16;
    let border = match padding {
        1 => Some(4), // REFLECT_MIRROR
        2 => Some(3), // WRAP
        3 => Some(1), // REPLICATE
        _ => None,
    };
    let mut img = match border {
        Some(b) => create_border(img, b, Padding::all(PAD), None)?,
        None => img.clone(),
    };
    let (ow, oh) = (img.width, img.height);
    let mut inner = |i: &Image| convenient_upscale(i, in_nc, out_nc, op, separate_alpha, clip);
    if scale == natural_scale {
        img = inner(&img)?;
    } else {
        let iters = 1.max(((scale as f64).ln() / (natural_scale as f64).ln()).ceil() as usize);
        for _ in 0..iters {
            img = inner(&img)?;
        }
        let (tw, th) = (ow * scale, oh * scale);
        if (img.width, img.height) != (tw, th) {
            img = resize_image(&img, tw, th, Some(Filter::Box), separate_alpha, false)?;
        }
    }
    if border.is_some() {
        let crop = PAD * scale;
        img = img.crop(crop, crop, img.width - 2 * crop, img.height - 2 * crop);
    }
    Ok(img)
}

/// `upscale()` of the PyTorch Upscale Image node for one image.
pub fn upscale_tiled(model: &ModelDescriptor, exec: &Exec, img: &Image, tile_size: i64, progress: &dyn Fn(f64)) -> Result<Image> {
    let t = tiler(model, exec, img, tile_size);
    auto_split(img, &mut |tile| run_model(model, exec, tile), t, progress)
}

/// `inpaint` of `inpaint.py` through spandrel's `MaskedImageModelDescriptor`.
pub fn inpaint(model: &ModelDescriptor, exec: &Exec, img: &Image, mask: &Image) -> Result<Image> {
    let (w, h) = (img.width, img.height);
    let (pw, ph) = model.size_req.padding(w, h);
    let pad = |i: &Image| {
        if pw > 0 || ph > 0 {
            copy_make_border(i, Padding { top: 0, left: 0, right: pw, bottom: ph }, Some(crate::ops::cv::reflect101), &[])
        } else {
            i.clone()
        }
    };
    let mut bin = mask.clone();
    bin.data.iter_mut().for_each(|v| *v = if *v > 0.5 { 1.0 } else { 0.0 });
    let dtype = exec.dtype(model);
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| -> Result<Image> {
        let p = model.params(&exec.device, dtype);
        let x = to_tensor(&pad(img), &exec.device, dtype);
        let m = to_tensor(&pad(&bin), &exec.device, dtype);
        from_tensor(model.net.forward_masked(&p, x, m)?.clamp(0.0, 1.0))
    }));
    let out = match r {
        Ok(o) => o?,
        Err(panic) => {
            let msg = panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            bail!("The model crashed: {msg}");
        }
    };
    Ok(if pw > 0 || ph > 0 { out.crop(0, 0, w, h) } else { out })
}
