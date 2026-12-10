//! chaiNNer_pytorch: PyTorch-format models (.pth/.ckpt/.pt/.safetensors)
//! run with Burn on the GPU (wgpu) or CPU.

use std::sync::Arc;

use anyhow::{Result, ensure};
use serde_json::{Value as Json, json};

use crate::ai::model::{ModelDescriptor, Tiling};
use crate::ai::upscale::{Exec, basic_upscale, upscale_tiled};
use crate::ai::{archs, device, statedict};
use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::nodes::standard::io::split_file_path;
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:pytorch:load_model", load_model);
    r.regular("chainner:pytorch:upscale_image", upscale_image);
    r.regular("chainner:pytorch:upscale_face", upscale_face);
    r.regular("chainner:pytorch:inpaint", inpaint);
    r.regular("chainner:pytorch:wavelet_color_fix", wavelet_color_fix);
    r.regular("chainner:pytorch:guided_upscale", guided_upscale);
    r.regular("chainner:pytorch:image_align_rife", align_image);
    r.regular("chainner:pytorch:model_dim", model_dim);
    r.regular("chainner:pytorch:interpolate_models", interpolate_models);
    r.regular("chainner:pytorch:save_model", save_model);
    r.generator("chainner:pytorch:load_models", load_models);
    r.regular("chainner:pytorch:convert_to_onnx", convert_to_onnx);
    r.regular("chainner:pytorch:convert_to_ncnn", convert_to_ncnn);
}

fn model_dim(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let m = model_arg(&a, 0)?;
    out([Value::Number(m.scale as f64), Value::Str(m.arch_name.into()), Value::Str(m.purpose.into())])
}

/// `perform_interp`: a*(1-t) + b*t per weight.
fn interp(a: &statedict::StateDict, b: &statedict::StateDict, amount: f64) -> Result<statedict::StateDict> {
    let amount_b = amount / 100.0;
    let amount_a = 1.0 - amount_b;
    let mut out = statedict::StateDict::default();
    for k in &a.keys {
        let (ta, tb) = (&a.map[k], b.map.get(k).ok_or_else(|| anyhow::anyhow!("These models are not compatible and able not able to be interpolated together"))?);
        ensure!(ta.shape == tb.shape, "These models are not compatible and able not able to be interpolated together");
        let mut t = ta.clone();
        for (d, (x, y)) in t.data.iter_mut().zip(ta.data.iter().zip(&tb.data)) {
            *d = ((amount_a * *x as f64) as f32 + (amount_b * *y as f64) as f32) as f32;
        }
        out.insert(k.clone(), t);
    }
    Ok(out)
}

/// `check_can_interp`: the 50% blend must load and turn a white image bright.
fn can_interp(a: &statedict::StateDict, b: &statedict::StateDict) -> bool {
    let mut ka = a.keys.clone();
    let mut kb = b.keys.clone();
    ka.sort();
    kb.sort();
    if ka != kb {
        return false;
    }
    let Ok(m) = interp(a, b, 50.0).and_then(archs::load) else { return false };
    let mut size = m.size_req.minimum.max(3);
    size += size % m.size_req.multiple_of;
    let mut img = crate::image::Image::new(size, size, m.in_nc);
    img.data.fill(1.0);
    let exec = Exec { device: device::cpu(), fp16: false, is_cpu: true, budget_limit_gib: 0.0 };
    match crate::ai::upscale::run_model(&m, &exec, &img) {
        Ok(crate::ai::tiling::TileOut::Image(o)) => o.data.iter().map(|v| *v as f64).sum::<f64>() / o.data.len() as f64 > 0.5,
        _ => false,
    }
}

fn interpolate_models(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let amount = a.f64(2)?;
    if amount == 0.0 {
        return out([Value::Opaque(a.opaque_arc(0)?), Value::Number(100.0), Value::Number(0.0)]);
    }
    if amount == 100.0 {
        return out([Value::Opaque(a.opaque_arc(1)?), Value::Number(0.0), Value::Number(100.0)]);
    }
    let (ma, mb) = (model_arg(&a, 0)?, model_arg(&a, 1)?);
    ensure!(can_interp(&ma.state, &mb.state), "These models are not compatible and not able to be interpolated together");
    let m = archs::load(interp(&ma.state, &mb.state, amount)?)?;
    out([Value::Opaque(Arc::new(m)), Value::Number(100.0 - amount), Value::Number(amount)])
}

fn save_model(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let m = model_arg(&a, 0)?;
    let dir = a.path(1)?;
    let name = a.str(2)?;
    let format = a.str(3)?;
    let full = dir.join(format!("{name}.{format}"));
    if let Some(p) = full.parent() {
        std::fs::create_dir_all(p)?;
    }
    match format.as_str() {
        "pth" => statedict::save_pth(&m.state, &full)?,
        "safetensors" => statedict::save_safetensors(&m.state, &full)?,
        f => anyhow::bail!("Unknown weight format: {f}"),
    }
    out([])
}

fn load_models(_: &Ctx, a: Args) -> Result<crate::node::Generated> {
    use crate::nodes::standard::batch::{list_glob, relpath};
    let dir = a.path(0)?;
    let fail_fast = a.bool(1)?;
    let files = list_glob(&dir, "**/*", &[".pt", ".pth", ".ckpt", ".safetensors"])?;
    let len = files.len();
    let root = dir.clone();
    let items = files.into_iter().enumerate().map(move |(i, path)| {
        let mut v = load_model_path(&path)?;
        let (Value::Path(d), Value::Str(n)) = (v.remove(1), v.remove(1)) else { unreachable!() };
        Ok(vec![v.remove(0), Value::Str(relpath(&d, &root)), Value::Str(n), Value::Number(i as f64)])
    });
    Ok(crate::node::Generated {
        outputs: vec![Value::None, Value::Path(dir), Value::None, Value::None, Value::None],
        expected_length: len,
        items: Box::new(items),
        fail_fast,
    })
}

/// `get_settings(context)` as an execution target.
pub fn exec(ctx: &Ctx) -> Exec {
    let use_cpu = ctx.setting_bool("use_cpu", false);
    let gpu_index: usize = ctx.setting_str("gpu_index", "0").parse().unwrap_or(0);
    Exec {
        device: if use_cpu { device::cpu() } else { device::gpu(gpu_index) },
        fp16: ctx.setting_bool("use_fp16", false) && !use_cpu,
        is_cpu: use_cpu,
        budget_limit_gib: ctx.setting_f64("budget_limit", 0.0),
    }
}

fn load_model(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    load_model_path(&a.path(0)?)
}

fn load_model_path(path: &std::path::Path) -> Result<Vec<Value>> {
    let path = path.to_path_buf();
    ensure!(path.exists(), "Model file at location {} does not exist", path.display());
    ensure!(path.is_file(), "Path {} is not a file", path.display());
    let base = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let model = statedict::load_file(&path)
        .and_then(archs::load)
        .map_err(|e| anyhow::anyhow!("Model {base} is unsupported by chaiNNer. Please try another. ({e:#})"))?;
    let (dir, name, _) = split_file_path(&path);
    out([Value::Opaque(Arc::new(model)), Value::Path(dir), Value::Str(name)])
}

pub fn model_arg(a: &Args, i: usize) -> Result<&ModelDescriptor> {
    a.opaque::<ModelDescriptor>(i)
}

/// `ModelInput.enforce` with a set of purposes.
pub fn purpose_arg<'a>(a: &'a Args, i: usize, purposes: &[&str], msg: &str) -> Result<&'a ModelDescriptor> {
    let m = model_arg(a, i)?;
    anyhow::ensure!(purposes.contains(&m.purpose), "{msg}");
    Ok(m)
}

fn upscale_image(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let model = purpose_arg(&a, 1, &["SR", "Restoration"], "Expected a Super-Resolution or Restoration model.")?;
    let use_custom = a.bool(2)?;
    let mut scale = a.usize(3)?;
    let tile = a.i64(4)?;
    let tile = if tile == -3 { a.i64(5)? } else { tile };
    let padding = a.i64(6)?;
    let separate_alpha = a.bool(7)?;
    let supports_custom = model.scale != 1 && model.in_nc == model.out_nc;
    if !use_custom || !supports_custom {
        scale = model.scale;
    }
    let exec = exec(ctx);
    let res = basic_upscale(
        &img,
        &mut |i| {
            ctx.check()?;
            upscale_tiled(model, &exec, i, tile, ctx.progress)
        },
        model.in_nc,
        model.out_nc,
        model.scale,
        scale,
        separate_alpha,
        padding,
        false,
    )?;
    out([Value::image(res)])
}

fn upscale_face(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let model = purpose_arg(&a, 1, &["FaceSR"], "Expected a Face Super-Resolution model.")?;
    let background = a.opt_image(2)?;
    let scale = a.usize(3)?;
    let weight = a.opt_f64(4)?.unwrap_or(0.7);
    let exec = exec(ctx);
    let fa = crate::ai::face::FaceArgs { storage_dir: ctx.storage_dir, exec: &exec, model, weight, scale };
    let res = crate::ai::face::upscale_face(&fa, &img, background.as_deref(), &|| ctx.check())
        .map_err(|e| anyhow::anyhow!("Failed to run Face Upscale. ({e:#})"))?;
    out([Value::image(res)])
}

fn inpaint(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let mask = a.image(1)?;
    let model = purpose_arg(&a, 2, &["Inpainting"], "Expected an Inpainting model.")?;
    ensure!((img.width, img.height) == (mask.width, mask.height), "Input image and mask must have the same resolution");
    let exec = exec(ctx);
    out([Value::image(crate::ai::upscale::inpaint(model, &exec, &img, &mask)?)])
}

fn wavelet_color_fix(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    use burn::tensor::Tensor;
    use burn::tensor::module::conv2d;
    use burn::tensor::ops::{ConvOptions, PadMode};
    let target = a.image(0)?;
    let source = a.image(1)?;
    let levels = a.usize(2)?;
    let src = crate::ops::resize::resize_image(&source, target.width, target.height, Some(crate::ops::resize::Filter::Box), false, false)?;
    let exec = exec(ctx);
    let dt = burn::tensor::DType::F32;
    let blur = |x: Tensor<4>, r: usize| {
        let k: Vec<f32> = [0.0625, 0.125, 0.0625, 0.125, 0.25, 0.125, 0.0625, 0.125, 0.0625].repeat(3);
        let k = Tensor::<4>::from_data(burn::tensor::TensorData::new(k, [3, 1, 3, 3]), burn::tensor::TensorCreationOptions::new(x.device()).with_dtype(dt));
        conv2d(x.pad((r, r, r, r), PadMode::Edge), k, None, ConvOptions::new([1, 1], [0, 0], [r, r], 3))
    };
    let decompose = |mut img: Tensor<4>| {
        let mut high = img.zeros_like();
        let mut low = img.clone();
        for i in 0..levels {
            low = blur(img.clone(), 1 << i);
            high = high + (img - low.clone());
            img = low.clone();
        }
        (high, low)
    };
    let (high, _) = decompose(crate::ai::upscale::to_tensor(&target, &exec.device, dt));
    let (_, low) = decompose(crate::ai::upscale::to_tensor(&src, &exec.device, dt));
    out([Value::image(crate::ai::upscale::from_tensor(high + low)?)])
}

fn guided_upscale(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    use crate::ai::pixtransform::{SplitMode, guided_upscale};
    let source = a.image(0)?;
    let guide = a.image(1)?;
    let iterations = (a.f64(2)? * 1000.0) as usize;
    let mode = if a.i64(3)? == 1 { SplitMode::Rgb } else { SplitMode::Lab };
    let exec = exec(ctx);
    out([Value::image(guided_upscale(&source, &guide, iterations, mode, &exec.device, &|| ctx.check())?)])
}

fn align_image(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    use crate::ai::upscale::{from_tensor, to_tensor};
    let clip = a.image(0)?;
    let reference = a.image(1)?;
    let mask = a.opt_image(2)?;
    let precision = a.i64(3)?;
    let wide = a.bool(4)?;
    let lq = a.bool(5)?;
    let exec = exec(ctx);
    let dt = burn::tensor::DType::F32;
    let fclip = to_tensor(&clip, &exec.device, dt);
    let fref = to_tensor(&reference, &exec.device, dt);
    let fmask = mask.map(|m| {
        let g = Image::from_data(m.width, m.height, 1, m.data.chunks(m.channels).map(|p| p[0]).collect()).unwrap();
        to_tensor(&g, &exec.device, dt)
    });
    let y = if wide {
        crate::ai::xfeat::align_wide(ctx.storage_dir, &exec.device, fclip, fref, fmask, precision, lq)?
    } else {
        crate::ai::rife::align(ctx.storage_dir, &exec.device, fclip, fref, fmask, precision, lq)?
    };
    out([Value::image(from_tensor(y)?)])
}

fn channel_name(c: usize) -> String {
    match c {
        1 => "GRAY".into(),
        3 => "RGB".into(),
        4 => "RGBA".into(),
        c => c.to_string(),
    }
}

/// `ModelOutput.get_broadcast_data/type`.
pub fn broadcast(m: &ModelDescriptor) -> (Json, Json) {
    let mut tags = vec![m.arch_name.to_string(), format!("{}🠚{}", channel_name(m.in_nc), channel_name(m.out_nc))];
    tags.extend(m.tags.iter().cloned());
    let tiling = match m.tiling {
        Tiling::Supported => "ModelTiling::Supported",
        Tiling::Discouraged => "ModelTiling::Discouraged",
        Tiling::Internal => "ModelTiling::Internal",
    };
    (
        json!({"tags": tags}),
        json!({"type": "named", "name": "PyTorchModel", "fields": {
            "scale": m.scale,
            "inputChannels": m.in_nc,
            "outputChannels": m.out_nc,
            "arch": {"type": "string-literal", "value": m.arch_name},
            "subType": {"type": "string-literal", "value": m.purpose},
            "size": {"type": "string-literal", "value": m.tags.join("x")},
            "tiling": tiling,
        }}),
    )
}

// ---------------------------------------------------------------- conversion

fn onnx_supported(m: &ModelDescriptor) -> bool {
    !matches!(m.arch_id, "SCUNet" | "SAFMN" | "CRAFT")
}

fn convert_to_onnx(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let m = model_arg(&a, 0)?;
    let fp16 = a.i64(1)? != 0;
    let opset = a.i64(2)?;
    let verify = a.i64(3)? != 0;
    ensure!(onnx_supported(m), "{} is not supported for ONNX conversion at this time.", m.arch_name);
    let ex = exec(ctx);
    if fp16 {
        ensure!(ex.fp16, "PyTorch fp16 mode must be supported and turned on in settings to convert model as fp16.");
        ensure!(m.supports_half, "This {} model does not support FP16. Please convert as FP32.", m.arch_name);
    }
    let bytes = crate::ai::export::to_onnx(m, &crate::ai::export::ExportOptions { fp16, opset, input_name: "input", output_name: "output" })?;
    let model = crate::nodes::onnx::load_bytes(bytes)?;
    ensure!(model.sub_type == "Generic");
    if verify {
        verify_models(m, &model, &ex, fp16, false)?;
    }
    out([Value::Opaque(Arc::new(model)), Value::Str(if fp16 { "fp16" } else { "fp32" }.into()), Value::Str(format!("opset{opset}"))])
}

/// `verify_models`: a 16px (+padding) random input through both, `assert_allclose(rtol=0.01, atol=0.001)`.
pub fn verify_models(m: &ModelDescriptor, onnx: &crate::nodes::onnx::OnnxModel, ex: &Exec, fp16: bool, clamp_onnx: bool) -> Result<()> {
    let (pw, ph) = m.size_req.padding(16, 16);
    let size = 16 + pw.max(ph);
    // an ONNX model exported for one input size is checked at that size
    let (w, h) = match (onnx.info.fixed_input_width, onnx.info.fixed_input_height) {
        (Some(w), Some(h)) => (w, h),
        _ => (size, size),
    };
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let data: Vec<f32> = (0..w * h * m.in_nc)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect();
    let img = Image::from_data(w, h, m.in_nc, data)?;
    let dtype = if fp16 { burn::tensor::DType::F16 } else { burn::tensor::DType::F32 };
    let p = m.params(&ex.device, dtype);
    let x = crate::ai::upscale::to_tensor(&img, &ex.device, dtype);
    let torch_out = crate::ai::upscale::from_tensor(m.net.forward(&p, x)?.clamp(0.0, 1.0))?;
    let dev = device::cpu();
    let session = onnx.session(&dev)?;
    let (t, shape) = crate::nodes::onnx::image_to_input(&img, false, &dev)?;
    let (y, ys) = session.run(t, shape, &|| Ok(()))?;
    let mut onnx_out = crate::nodes::onnx::output_to_image(y, &ys, false)?;
    if clamp_onnx {
        for v in onnx_out.data.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }
    }
    ensure!(
        torch_out.data.len() == onnx_out.data.len(),
        "\nNot equal to tolerance rtol=0.01, atol=0.001\n\n(shapes ({}, {}, {}), ({}, {}, {}) mismatch)",
        torch_out.height,
        torch_out.width,
        torch_out.channels,
        onnx_out.height,
        onnx_out.width,
        onnx_out.channels
    );
    let (mut bad, mut max_abs, mut max_rel) = (0usize, 0f64, 0f64);
    for (&a, &b) in torch_out.data.iter().zip(&onnx_out.data) {
        let d = (a as f64 - b as f64).abs();
        max_abs = max_abs.max(d);
        if b != 0.0 {
            max_rel = max_rel.max(d / (b as f64).abs());
        }
        if d > 0.001 + 0.01 * (b as f64).abs() {
            bad += 1;
        }
    }
    let n = torch_out.data.len();
    ensure!(
        bad == 0,
        "\nNot equal to tolerance rtol=0.01, atol=0.001\n\nMismatched elements: {bad} / {n} ({:.3}%)\nMax absolute difference: {max_abs:.8}\nMax relative difference: {max_rel:.8}",
        bad as f64 * 100.0 / n as f64
    );
    Ok(())
}

fn convert_to_ncnn(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let m = model_arg(&a, 0)?;
    let fp16 = a.i64(1)? != 0;
    ensure!(
        onnx_supported(m) && !matches!(m.arch_id, "HAT" | "DAT" | "OmniSR" | "SwinIR" | "Swin2SR" | "SCUNet" | "SPAN" | "SRFormer"),
        "{} is not supported for NCNN conversions at this time.",
        m.arch_name
    );
    // intermediate conversion to ONNX is always fp32
    let bytes = crate::ai::export::to_onnx(m, &crate::ai::export::ExportOptions { fp16: false, opset: 14, input_name: "data", output_name: "output" })?;
    let bytes = crate::onnx::optimize::optimize(&bytes).unwrap_or(bytes);
    let model = crate::nodes::ncnn::NcnnModel::new(crate::onnx::to_ncnn::convert(&bytes, fp16)?)?;
    out([Value::Opaque(Arc::new(model)), Value::Str(if fp16 { "fp16" } else { "fp32" }.into())])
}
