//! chaiNNer_pytorch: PyTorch-format models (.pth/.ckpt/.pt/.safetensors)
//! run with Burn on the GPU (wgpu) or CPU.

use std::sync::Arc;

use anyhow::{Result, ensure};
use serde_json::{Value as Json, json};

use crate::ai::model::{ModelDescriptor, Tiling};
use crate::ai::upscale::{Exec, basic_upscale, upscale_tiled};
use crate::ai::{archs, device, statedict};
use crate::node::{Ctx, Registry, out};
use crate::nodes::standard::io::split_file_path;
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:pytorch:load_model", load_model);
    r.regular("chainner:pytorch:upscale_image", upscale_image);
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
    let path = a.path(0)?;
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

fn upscale_image(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let model = model_arg(&a, 1)?;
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
            "scale": {"type": "numeric-literal", "value": m.scale},
            "inputChannels": {"type": "numeric-literal", "value": m.in_nc},
            "outputChannels": {"type": "numeric-literal", "value": m.out_nc},
            "arch": {"type": "string-literal", "value": m.arch_name},
            "subType": {"type": "string-literal", "value": m.purpose},
            "size": {"type": "string-literal", "value": m.tags.join("x")},
            "tiling": tiling,
        }}),
    )
}
