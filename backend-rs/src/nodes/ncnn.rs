//! The NCNN package (`packages/chaiNNer_ncnn`), running NCNN models on Burn.

use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow, ensure};
use burn::tensor::{DType, Device, Tensor, TensorCreationOptions, TensorData};
use serde_json::{Value as Json, json};

use crate::ai::device;
use crate::ai::tiling::{TileOut, Tiler, auto_split, estimate_tile_size};
use crate::ai::upscale::convenient_upscale;
use crate::image::Image;
use crate::ncnn::model::{Model, broadcast_data};
use crate::ncnn::optimizer::optimize;
use crate::ncnn::run::Net;
use crate::node::{Ctx, Registry, out};
use crate::nodes::standard::io::split_file_path;
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:ncnn:load_model", load_model);
    r.regular("chainner:ncnn:save_model", save_model);
    r.regular("chainner:ncnn:model_dim", model_dim);
    r.regular("chainner:ncnn:interpolate_models", interpolate_models);
    r.regular("chainner:ncnn:upscale_image", upscale_image);
    r.generator("chainner:ncnn:load_models", load_models);
    r.regular("chainner:ncnn:convert_to_onnx", convert_to_onnx);
}

/// An NCNN network as an export source: run on the capture device and exported like
/// the PyTorch archs (dynamic image sizes where the network allows them).
struct NcnnSource<'a> {
    m: &'a NcnnModel,
    output: String,
}

impl crate::ai::export::Source for NcnnSource<'_> {
    fn label(&self) -> String {
        "This NCNN model".into()
    }
    fn in_nc(&self) -> usize {
        self.m.in_nc.max(1) as usize
    }
    fn size_req(&self) -> crate::ai::model::SizeReq {
        crate::ai::model::SizeReq::default()
    }
    fn clamp(&self) -> bool {
        false
    }
    fn run(&self, dev: &Device, _dtype: DType, x: Tensor<4>, _names: &mut std::collections::HashMap<burn_ir::TensorId, String>) -> Result<Tensor<4>> {
        let net = Net::new(self.m.model.clone(), dev)?;
        net.run(x, &self.output, &|| Ok(()))
    }
}

fn convert_to_onnx(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let m = a.opaque::<NcnnModel>(0)?;
    let opset = a.i64(1)?;
    let output = m.model.layers.last().and_then(|l| l.outputs.first()).cloned().ok_or_else(|| anyhow!("empty NCNN model"))?;
    let src = NcnnSource { m, output };
    let bytes = crate::ai::export::to_onnx(&src, &crate::ai::export::ExportOptions { fp16: false, opset, input_name: "input", output_name: "output" })?;
    let model = crate::nodes::onnx::load_bytes(bytes)?;
    out([Value::Opaque(Arc::new(model)), Value::Str(format!("opset{opset}"))])
}

/// `NcnnModelWrapper`.
pub struct NcnnModel {
    pub model: Model,
    pub scale: i64,
    pub in_nc: i64,
    pub out_nc: i64,
    pub nf: i64,
    pub fp: &'static str,
    nets: Mutex<Vec<(Device, Arc<Net>)>>,
}

impl fmt::Debug for NcnnModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NcnnModel({} layers)", self.model.layers.len())
    }
}

impl NcnnModel {
    pub fn new(model: Model) -> Result<NcnnModel> {
        let (scale, in_nc, out_nc, nf, fp) = broadcast_data(&model)?;
        Ok(NcnnModel { model, scale, in_nc, out_nc, nf, fp, nets: Mutex::new(vec![]) })
    }

    fn net(&self, dev: &Device) -> Result<Arc<Net>> {
        let mut g = self.nets.lock().unwrap();
        if let Some((_, n)) = g.iter().find(|(d, _)| d == dev) {
            return Ok(n.clone());
        }
        let n = Arc::new(Net::new(self.model.clone(), dev)?);
        g.push((dev.clone(), n.clone()));
        Ok(n)
    }
}

/// `NcnnModelOutput.get_broadcast_data/type`.
pub fn broadcast(m: &NcnnModel) -> (Json, Json) {
    let name = |c: i64| match c {
        1 => "Gray".to_string(),
        3 => "RGB".to_string(),
        4 => "RGBA".to_string(),
        c => c.to_string(),
    };
    let tags = vec![format!("{}🠚{}", name(m.in_nc), name(m.out_nc)), format!("{}nf", m.nf), m.fp.to_string()];
    (
        json!({"tags": tags}),
        json!({"type": "named", "name": "NcnnNetwork", "fields": {
            "scale": m.scale, "inputChannels": m.in_nc, "outputChannels": m.out_nc, "nf": m.nf,
            "fp": {"type": "string-literal", "value": m.fp},
        }}),
    )
}

fn load_files(param: &Path, bin: &Path) -> Result<NcnnModel> {
    let p = std::fs::read(param).map_err(|e| anyhow!("Failed to read {}: {e}", param.display()))?;
    let b = std::fs::read(bin).map_err(|e| anyhow!("Failed to read {}: {e}", bin.display()))?;
    let mut m = Model::load(std::str::from_utf8(&p)?, &b)?;
    optimize(&mut m)?;
    NcnnModel::new(m)
}

fn load_model(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (param, bin) = (a.path(0)?, a.path(1)?);
    let m = load_files(&param, &bin)?;
    let (dir, name, _) = split_file_path(&param);
    out([Value::Opaque(Arc::new(m)), Value::Path(dir), Value::Str(name)])
}

fn load_models(_: &Ctx, a: Args) -> Result<crate::node::Generated> {
    use crate::nodes::standard::batch::{list_glob, relpath};
    let dir = a.path(0)?;
    let fail_fast = a.bool(1)?;
    let params = list_glob(&dir, "**/*", &[".param"])?;
    let bins = list_glob(&dir, "**/*", &[".bin"])?;
    ensure!(params.len() == bins.len(), "The number of param files and bin files are not the same. Please check your directory.");
    for (p, b) in params.iter().zip(&bins) {
        let (pn, bn) = (p.with_extension(""), b.with_extension(""));
        ensure!(pn == bn, "Param file {} does not match bin file {}. Please check your files.", pn.display(), bn.display());
    }
    let len = params.len();
    let root = dir.clone();
    let items = params.into_iter().zip(bins).enumerate().map(move |(i, (p, b))| {
        let m = load_files(&p, &b)?;
        let (d, n, _) = split_file_path(&p);
        Ok(vec![Value::Opaque(Arc::new(m)), Value::Str(relpath(&d, &root)), Value::Str(n), Value::Number(i as f64)])
    });
    Ok(crate::node::Generated {
        outputs: vec![Value::None, Value::Path(dir), Value::None, Value::None, Value::None],
        expected_length: len,
        items: Box::new(items),
        fail_fast,
    })
}

fn save_model(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let m = a.opaque::<NcnnModel>(0)?;
    let dir = a.path(1)?;
    let name = a.str(2)?;
    let bin = dir.join(format!("{name}.bin"));
    let param = dir.join(format!("{name}.param"));
    if let Some(p) = bin.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&bin, m.model.bin())?;
    std::fs::write(&param, m.model.write_param()?)?;
    out([])
}

fn model_dim(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    out([Value::Number(a.opaque::<NcnnModel>(0)?.scale as f64)])
}

fn interpolate_models(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let amount = a.f64(2)?;
    if amount == 0.0 {
        return out([Value::Opaque(a.opaque_arc(0)?), Value::Number(100.0), Value::Number(0.0)]);
    }
    if amount == 100.0 {
        return out([Value::Opaque(a.opaque_arc(1)?), Value::Number(0.0), Value::Number(100.0)]);
    }
    let (ma, mb) = (a.opaque::<NcnnModel>(0)?, a.opaque::<NcnnModel>(1)?);
    let m = NcnnModel::new(ma.model.interpolate(&mb.model, 1.0 - amount / 100.0)?)?;
    // check_will_upscale
    let fake = Image::from_data(3, 3, 3, vec![1.0; 27])?;
    let r = upscale(ctx, &fake, &m, -1, false)?;
    let mean = r.data.iter().map(|&v| v as f64).sum::<f64>() / r.data.len() as f64;
    ensure!(mean > 0.5, "These NCNN models are not compatible and not able to be interpolated together");
    out([Value::Opaque(Arc::new(m)), Value::Number(100.0 - amount), Value::Number(amount)])
}

fn upscale_image(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let model = a.opaque::<NcnnModel>(1)?;
    let tile = a.i64(2)?;
    let tile = if tile == -3 { a.i64(3)? } else { tile };
    let separate_alpha = a.bool(4).unwrap_or(false);
    out([Value::image(upscale(ctx, &img, model, tile, separate_alpha)?)])
}

/// One tile: RGB(A) image -> `to_uint8` / 255 -> net -> image (no clipping, like `np.array(mat_out)`).
fn run_tile(net: &Net, dev: &Device, img: &Image, input: &str, output: &str, check: &dyn Fn() -> Result<()>) -> Result<Image> {
    let _ = input;
    let (w, h, c) = (img.width, img.height, img.channels);
    let u8s = img.to_u8();
    let mut data = vec![0f32; w * h * c];
    for ch in 0..c {
        for i in 0..w * h {
            data[ch * w * h + i] = u8s[i * c + ch] as f32 * (1.0f32 / 255.0);
        }
    }
    let t = Tensor::<4>::from_data(TensorData::new(data, [1, c, h, w]), TensorCreationOptions::new(dev.clone()).with_dtype(DType::F32));
    let y = net.run(t, output, check)?;
    let [_, oc, oh, ow] = y.dims();
    let v = y.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow!("{e:?}"))?;
    let mut outv = vec![0f32; ow * oh * oc];
    for ch in 0..oc {
        for i in 0..ow * oh {
            outv[i * oc + ch] = v[ch * ow * oh + i];
        }
    }
    Image::from_data(ow, oh, oc, outv)
}

fn upscale(ctx: &Ctx, img: &Image, model: &NcnnModel, tile: i64, separate_alpha: bool) -> Result<Image> {
    let gpu: usize = ctx.setting_str("gpu_index", "0").parse().unwrap_or(0);
    let dev = device::gpu(gpu);
    let net = model.net(&dev)?;
    let input = model.model.layers.first().and_then(|l| l.outputs.first()).cloned().ok_or_else(|| anyhow!("empty NCNN model"))?;
    let output = model.model.layers.last().and_then(|l| l.outputs.first()).cloned().ok_or_else(|| anyhow!("empty NCNN model"))?;
    let budget_gib: f64 = ctx.setting_str("budget_limit", "0").parse().unwrap_or(0.0);
    let check = || ctx.check();
    let mut op = |i: &Image| -> Result<Image> {
        let mut rgb = i.clone();
        if rgb.channels >= 3 {
            rgb.swap_rb();
        }
        let tiler = Tiler::parse(tile, || {
            let mut budget = if budget_gib == 0.0 { 1u64 << 50 } else { (budget_gib * (1u64 << 30) as f64) as u64 };
            let total = crate::gpu::vram_usage().first().map(|(_, t)| *t).unwrap_or(0);
            if total > 0 {
                budget = budget.min(total * 8 / 10);
            }
            Tiler::MaxTileSize(estimate_tile_size(budget, model.model.bin_length as u64, &rgb, 4))
        })
        .gpu_capped(tile, model.scale.max(1) as usize);
        let mut f = |t: &Image| -> Result<TileOut> { Ok(TileOut::Image(run_tile(&net, &dev, t, &input, &output, &check)?)) };
        let mut r = auto_split(&rgb, &mut f, tiler, &|p| (ctx.progress)(p))?;
        if r.channels >= 3 {
            r.swap_rb();
        }
        Ok(r)
    };
    convenient_upscale(img, model.in_nc as usize, model.out_nc as usize, &mut op, separate_alpha, true)
}
