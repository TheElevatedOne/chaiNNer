//! The ONNX package (`packages/chaiNNer_onnx`), on the Burn interpreter in `crate::onnx`.

use std::fmt;
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow, bail, ensure};
use burn::tensor::{Device, Tensor};
use serde_json::{Value as Json, json};

use crate::ai::device;
use crate::ai::tiling::{TileOut, Tiler, auto_split};
use crate::ai::upscale::convenient_upscale;
use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::nodes::standard::io::split_file_path;
use crate::onnx::proto::{Dim, Model};
use crate::onnx::run::{R, Session};
use crate::value::{Args, Value};

pub mod rembg;

pub fn register(r: &mut Registry) {
    r.regular("chainner:onnx:load_model", load_model);
    r.regular("chainner:onnx:save_model", save_model);
    r.regular("chainner:onnx:model_info", model_info);
    r.regular("chainner:onnx:upscale_image", upscale_image);
    r.regular("chainner:onnx:rembg", rembg::remove_background);
    r.regular("chainner:onnx:optimize_model", optimize_model);
    r.regular("chainner:onnx:interpolate_models", interpolate_models);
    r.regular("chainner:onnx:convert_to_ncnn", convert_to_ncnn);
    r.regular("chainner:onnx:convert_to_pytorch", convert_to_pytorch);
    r.generator("chainner:onnx:load_models", load_models);
}

/// `SizeReq` of the ONNX package.
#[derive(Clone, Copy, Debug)]
pub struct SizeReq {
    pub minimum: usize,
    pub multiple_of: usize,
}

impl Default for SizeReq {
    fn default() -> Self {
        SizeReq { minimum: 1, multiple_of: 1 }
    }
}

impl SizeReq {
    fn padding(&self, w: usize, h: usize) -> (usize, usize) {
        let ceil = |x: usize| x.div_ceil(self.multiple_of) * self.multiple_of;
        (ceil(self.minimum.max(w)) - w, ceil(self.minimum.max(h)) - h)
    }
}

#[derive(Clone, Debug, Default)]
pub struct OnnxInfo {
    pub opset: i64,
    pub dtype: &'static str,
    pub scale_width: Option<usize>,
    pub scale_height: Option<usize>,
    pub fixed_input_width: Option<usize>,
    pub fixed_input_height: Option<usize>,
    pub input_channels: Option<usize>,
    pub output_channels: Option<usize>,
    pub size_req: SizeReq,
}

pub struct OnnxModel {
    pub bytes: Arc<Vec<u8>>,
    pub sub_type: &'static str,
    pub info: OnnxInfo,
    sessions: Mutex<Vec<(Device, Arc<Session>)>>,
}

impl fmt::Debug for OnnxModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "OnnxModel({}, {} bytes)", self.sub_type, self.bytes.len())
    }
}

impl OnnxModel {
    pub fn session(&self, dev: &Device) -> Result<Arc<Session>> {
        let mut g = self.sessions.lock().unwrap();
        if let Some((_, s)) = g.iter().find(|(d, _)| d == dev) {
            return Ok(s.clone());
        }
        let s = Arc::new(Session::new(Model::parse(&self.bytes)?, dev)?);
        g.push((dev.clone(), s.clone()));
        Ok(s)
    }
}

/// `parse_onnx_shape`: (BHWC?, channels, width, height).
pub fn parse_shape(shape: &[Dim]) -> (bool, usize, Option<usize>, Option<usize>) {
    let int = |d: &Dim| if let Dim::Fixed(v) = d { Some(*v as usize) } else { None };
    if let Some(c) = int(&shape[1])
        && c <= 4
    {
        return (false, c, int(&shape[3]), int(&shape[2]));
    }
    if let Some(c) = int(&shape[3])
        && c <= 4
    {
        return (true, c, int(&shape[2]), int(&shape[1]));
    }
    (false, 3, int(&shape[3]), int(&shape[2]))
}

fn find(hay: &[u8], pat: &str) -> bool {
    regex::bytes::Regex::new(&format!("(?s-u){pat}")).map(|r| r.is_match(hay)).unwrap_or(false)
}

/// Run the model on a zero image of the given size; output (h, w, c).
fn infer(m: &Model, bhwc: bool, b: usize, c: usize, w: usize, h: usize) -> Result<(usize, usize, usize)> {
    let dev = device::cpu();
    let shape = if bhwc { vec![b, h, w, c] } else { vec![b, c, h, w] };
    let mut p = [1usize; R];
    p[R - 4..].copy_from_slice(&shape);
    let s = Session::new(Model { all_inputs: m.all_inputs.clone(), opset: m.opset, nodes: m.nodes.clone(), inits: m.inits.clone(), inputs: m.inputs.clone(), outputs: m.outputs.clone() }, &dev)?;
    let (_, o) = s.run(Tensor::<R>::zeros(p, &dev), shape, &|| Ok(()))?;
    ensure!(o.len() == 4, "expected a 4-D output");
    Ok(if bhwc { (o[1], o[2], o[3]) } else { (o[2], o[3], o[1]) })
}

/// `load_onnx_model`.
pub fn load_bytes(bytes: Vec<u8>) -> Result<OnnxModel> {
    let m = Model::parse(&bytes)?;
    let dtype = m
        .inputs
        .iter()
        .chain(&m.outputs)
        .filter(|v| v.is_tensor)
        .find_map(|v| match v.elem_type {
            10 => Some("fp16"),
            1 => Some("fp32"),
            11 => Some("fp64"),
            16 => Some("bf16"),
            _ => None,
        })
        .unwrap_or("fp32");
    let mut info = OnnxInfo { opset: m.opset, dtype, ..Default::default() };
    let tail = |n: usize| &bytes[bytes.len().saturating_sub(n)..];
    let head = &bytes[..bytes.len().min(10000)];
    let mut sub_type = "Generic";
    if find(tail(1000), "1959.+1960.+1961.+1962.+1963.+1964.+1965")
        || find(tail(600), "1808.+1827.+1828.+2296.+1831.+1850.+1958")
        || find(head, "/stage1/rebnconvin/conv_s1/Conv.+/stage1/rebnconvin/relu_s1/Relu")
    {
        info.scale_width = Some(1);
        info.scale_height = Some(1);
        sub_type = "RemBg";
    } else if find(tail(1000), "output.+d1.+Concat_1876.+Concat_1896.+Concat_1916.+Concat_1936.+Concat_1956") {
        info.scale_width = Some(1);
        info.scale_height = Some(3);
        sub_type = "RemBg";
    } else {
        // ModelShapeInference; any failure leaves the info empty
        let i = m.inputs.first();
        let o = m.outputs.first();
        if let (Some(i), Some(o)) = (i, o)
            && i.is_tensor
            && o.is_tensor
            && let (Some(is), Some(os)) = (&i.shape, &o.shape)
            && is.len() == 4
            && os.len() == 4
        {
            let (bhwc, c, fw, fh) = parse_shape(is);
            info.fixed_input_width = fw;
            info.fixed_input_height = fh;
            info.input_channels = Some(c);
            let oc = if bhwc { &os[3] } else { &os[1] };
            info.output_channels = if let Dim::Fixed(v) = oc { Some(*v as usize) } else { None };
            let b = if let Dim::Fixed(v) = is[0] { v.max(1) as usize } else { 1 };
            let tried: Option<(SizeReq, (usize, usize, usize), usize, usize)> = if let (Some(w), Some(h)) = (fw, fh) {
                infer(&m, bhwc, b, c, w, h).ok().map(|o| (SizeReq::default(), o, w, h))
            } else {
                [16, 64, 256, 512].into_iter().find_map(|s| {
                    let (w, h) = (fw.unwrap_or(s), fh.unwrap_or(s));
                    infer(&m, bhwc, b, c, w, h).ok().map(|o| (SizeReq { minimum: s, multiple_of: s }, o, w, h))
                })
            };
            if let Some((req, (oh, ow, oc), w, h)) = tried {
                info.size_req = req;
                let sc = |i: usize, o: usize| (o % i == 0).then_some(o / i);
                info.scale_width = sc(w, ow);
                info.scale_height = sc(h, oh);
                info.output_channels = Some(oc);
            }
        }
    }
    Ok(OnnxModel { bytes: Arc::new(bytes), sub_type, info, sessions: Mutex::new(vec![]) })
}

fn channel_numbers(i: usize, o: usize) -> String {
    let name = |c: usize| match c {
        1 => "Gray".to_string(),
        3 => "RGB".to_string(),
        4 => "RGBA".to_string(),
        c => c.to_string(),
    };
    format!("{}🠚{}", name(i), name(o))
}

/// `OnnxModelOutput.get_broadcast_data/type`.
pub fn broadcast(m: &OnnxModel) -> (Json, Json) {
    let i = &m.info;
    let mut tags = vec![];
    if let (Some(a), Some(b)) = (i.input_channels, i.output_channels) {
        tags.push(channel_numbers(a, b));
    }
    tags.push(format!("opset{}", i.opset));
    tags.push(i.dtype.to_string());
    let mut fields = serde_json::Map::new();
    fields.insert("subType".into(), json!({"type": "string-literal", "value": m.sub_type}));
    for (k, v) in [("scaleWidth", i.scale_width), ("scaleHeight", i.scale_height), ("inputChannels", i.input_channels), ("outputChannels", i.output_channels)] {
        if let Some(v) = v {
            fields.insert(k.into(), json!(v));
        }
    }
    (json!({"tags": tags}), json!({"type": "named", "name": "OnnxModel", "fields": fields}))
}

fn load_path(path: &std::path::Path) -> Result<OnnxModel> {
    let bytes = std::fs::read(path).map_err(|e| anyhow!("Failed to read {}: {e}", path.display()))?;
    load_bytes(bytes)
}

fn load_model(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let path = a.path(0)?;
    let m = load_path(&path)?;
    let (dir, name, _) = split_file_path(&path);
    out([Value::Opaque(Arc::new(m)), Value::Path(dir), Value::Str(name)])
}

fn load_models(_: &Ctx, a: Args) -> Result<crate::node::Generated> {
    use crate::nodes::standard::batch::{list_glob, relpath};
    let dir = a.path(0)?;
    let fail_fast = a.bool(1)?;
    let files = list_glob(&dir, "**/*", &[".onnx"])?;
    let len = files.len();
    let root = dir.clone();
    let items = files.into_iter().enumerate().map(move |(i, path)| {
        let m = load_path(&path)?;
        let (d, n, _) = split_file_path(&path);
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
    let m = a.opaque::<OnnxModel>(0)?;
    let full = a.path(1)?.join(format!("{}.onnx", a.str(2)?));
    if let Some(p) = full.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&full, m.bytes.as_slice())?;
    out([])
}

fn model_info(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let m = a.opaque::<OnnxModel>(0)?;
    let i = &m.info;
    let scale = match (i.scale_width, i.scale_height) {
        (Some(w), Some(h)) if w == h => w,
        _ => 0,
    };
    out([Value::Number(scale as f64), Value::Str(m.sub_type.to_string())])
}

/// The execution device from the ONNX package settings.
pub fn onnx_device(ctx: &Ctx) -> Device {
    let gpu: usize = ctx.setting_str("gpu_index", "0").parse().unwrap_or(0);
    if ctx.setting_str("execution_provider", "") == "CPUExecutionProvider" { device::cpu() } else { device::gpu(gpu) }
}

/// Image (HWC, BGR) -> batched model input (RGB order), as Python's `onnx_auto_split` does.
pub fn image_to_input(img: &Image, bhwc: bool, dev: &Device) -> Result<(Tensor<R>, Vec<usize>)> {
    let (w, h, c) = (img.width, img.height, img.channels);
    let order: Vec<usize> = match c {
        3 => vec![2, 1, 0],
        4 => vec![2, 1, 0, 3],
        _ => (0..c).collect(),
    };
    let mut data = vec![0f32; w * h * c];
    let shape = if bhwc {
        for i in 0..w * h {
            for (oc, &ic) in order.iter().enumerate() {
                data[i * c + oc] = img.data[i * c + ic];
            }
        }
        vec![1, h, w, c]
    } else {
        for (oc, &ic) in order.iter().enumerate() {
            for i in 0..w * h {
                data[oc * w * h + i] = img.data[i * c + ic];
            }
        }
        vec![1, c, h, w]
    };
    let it = crate::onnx::run::Interp { dev };
    Ok((it.upload(&shape, data)?, shape))
}

/// Model output (4-D) -> image (HWC, BGR).
pub fn output_to_image(t: Tensor<R>, shape: &[usize], bhwc: bool) -> Result<Image> {
    ensure!(shape.len() >= 3, "unsupported output shape {shape:?}");
    let s = &shape[shape.len() - 3..];
    let (c, h, w) = if bhwc { (s[2], s[0], s[1]) } else { (s[0], s[1], s[2]) };
    let data = t.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow!("{e:?}"))?;
    let order: Vec<usize> = match c {
        3 => vec![2, 1, 0],
        4 => vec![2, 1, 0, 3],
        _ => (0..c).collect(),
    };
    let mut outv = vec![0f32; w * h * c];
    for (oc, &ic) in order.iter().enumerate() {
        for i in 0..w * h {
            outv[i * c + ic] = if bhwc { data[i * c + oc] } else { data[oc * w * h + i] };
        }
    }
    Image::from_data(w, h, c, outv)
}

fn reflect_pad(img: &Image, pw: usize, ph: usize) -> Image {
    let (w, h, c) = (img.width, img.height, img.channels);
    let refl = |i: usize, n: usize| -> usize {
        if n == 1 {
            return 0;
        }
        let p = 2 * (n - 1);
        let m = i % p;
        if m < n { m } else { p - m }
    };
    let (nw, nh) = (w + pw, h + ph);
    let mut o = Image::new(nw, nh, c);
    for y in 0..nh {
        for x in 0..nw {
            let (sx, sy) = (refl(x, w), refl(y, h));
            o.data[(y * nw + x) * c..][..c].copy_from_slice(&img.data[(sy * w + sx) * c..][..c]);
        }
    }
    o
}

/// One tile through the model (`onnx_auto_split.upscale`).
fn run_tile(session: &Session, dev: &Device, img: &Image, bhwc: bool, fp16: bool, req: SizeReq, check: &dyn Fn() -> Result<()>) -> Result<Image> {
    let mut lr = img.clone();
    if fp16 {
        lr.data.iter_mut().for_each(|v| *v = half::f16::from_f32(*v).to_f32());
    }
    let (pw, ph) = req.padding(lr.width, lr.height);
    let (w, h) = (lr.width, lr.height);
    if pw > 0 || ph > 0 {
        lr = reflect_pad(&lr, pw, ph);
    }
    let (t, shape) = image_to_input(&lr, bhwc, dev)?;
    let (y, ys) = session.run(t, shape, check)?;
    let mut o = output_to_image(y, &ys, bhwc)?;
    if pw > 0 || ph > 0 {
        let (sw, sh) = (o.width / (w + pw), o.height / (h + ph));
        o = o.crop(0, 0, o.width - pw * sw, o.height - ph * sh);
    }
    Ok(o)
}

fn upscale_image(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let model = a.opaque::<OnnxModel>(1)?;
    let tile = a.i64(2)?;
    let tile = if tile == -3 { a.i64(3)? } else { tile };
    let separate_alpha = a.bool(4).unwrap_or(false);
    out([Value::image(upscale(ctx, &img, model, tile, separate_alpha)?)])
}

fn optimize_model(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let m = a.opaque::<OnnxModel>(0)?;
    let bytes = crate::onnx::optimize::optimize(&m.bytes).unwrap_or_else(|_| m.bytes.to_vec());
    out([Value::Opaque(Arc::new(load_bytes(bytes)?))])
}

fn convert_to_ncnn(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let m = a.opaque::<OnnxModel>(0)?;
    let fp16 = a.i64(1)? != 0;
    let bytes = crate::onnx::optimize::optimize(&m.bytes).unwrap_or_else(|_| m.bytes.to_vec());
    let model = crate::nodes::ncnn::NcnnModel::new(crate::onnx::to_ncnn::convert(&bytes, fp16)?)?;
    out([Value::Opaque(Arc::new(model)), Value::Str(if fp16 { "fp16" } else { "fp32" }.to_string())])
}

/// ONNX → PyTorch: the state dict in the initializers, detected like a `.pth` file and
/// checked against the ONNX model.
fn convert_to_pytorch(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let m = a.opaque::<OnnxModel>(0)?;
    let sd = crate::onnx::to_pytorch::state_dict(&m.bytes)?;
    let model = crate::ai::archs::load(sd).map_err(|e| anyhow!("The ONNX model's weights don't match a supported PyTorch architecture: {e:#}"))?;
    let ex = crate::nodes::pytorch::exec(ctx);
    let ex = crate::ai::upscale::Exec { fp16: false, ..ex };
    crate::nodes::pytorch::verify_models(&model, m, &ex, false, true).map_err(|e| anyhow!("The recovered {} model doesn't give the same results as the ONNX model:{e:#}", model.arch_name))?;
    out([Value::Opaque(Arc::new(model))])
}

fn interpolate_models(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let amount = a.f64(2)?;
    if amount == 0.0 {
        return out([Value::Opaque(a.opaque_arc(0)?), Value::Number(100.0), Value::Number(0.0)]);
    }
    if amount == 100.0 {
        return out([Value::Opaque(a.opaque_arc(1)?), Value::Number(0.0), Value::Number(100.0)]);
    }
    let (ma, mb) = (a.opaque::<OnnxModel>(0)?, a.opaque::<OnnxModel>(1)?);
    use crate::onnx::optimize::{interpolate, optimize};
    let oa = optimize(&ma.bytes).unwrap_or_else(|_| ma.bytes.to_vec());
    let ob = optimize(&mb.bytes).unwrap_or_else(|_| mb.bytes.to_vec());
    let model = load_bytes(interpolate(&oa, &ob, amount)?)?;
    // check_will_upscale
    if model.sub_type == "Generic" {
        let fake = Image::from_data(3, 3, 3, vec![1.0; 27])?;
        let r = upscale(ctx, &fake, &model, -1, false)?;
        let mean = r.data.iter().map(|&v| v as f64).sum::<f64>() / r.data.len() as f64;
        ensure!(mean > 0.5, "These models are not compatible and not able to be interpolated together");
    }
    out([Value::Opaque(Arc::new(model)), Value::Number(100.0 - amount), Value::Number(amount)])
}

fn upscale(ctx: &Ctx, img: &Image, model: &OnnxModel, tile: i64, separate_alpha: bool) -> Result<Image> {
    let dev = onnx_device(ctx);
    let session = model.session(&dev)?;
    let m = &session.model;
    let ishape = m.inputs.first().and_then(|i| i.shape.clone()).ok_or_else(|| anyhow!("model input has no shape"))?;
    let oshape = m.outputs.first().and_then(|o| o.shape.clone()).ok_or_else(|| anyhow!("model output has no shape"))?;
    ensure!(ishape.len() == 4 && oshape.len() == 4, "Expected 4 dimensions");
    let (bhwc, in_nc, rw, rh) = parse_shape(&ishape);
    let (_, out_nc, _, _) = parse_shape(&oshape);
    let fp16 = m.inputs[0].elem_type == 10;
    let exact = match (rw, rh) {
        (Some(w), h) => Some((w, h.unwrap_or(w))),
        (None, Some(h)) => Some((h, h)),
        _ => None,
    };
    let use_req = exact.is_none() && model.info.scale_width.is_some() && model.info.scale_height.is_some();
    let req = if use_req { model.info.size_req } else { SizeReq::default() };
    let tiler = match exact {
        Some(s) => Tiler::ExactTileSize(s),
        None => {
            if tile == 0 {
                bail!("ONNX upscaling does not support automatic tile size estimation");
            }
            let scale = model.info.scale_width.max(model.info.scale_height).unwrap_or(4);
            Tiler::parse(tile, || Tiler::NoTiling).gpu_capped(tile, scale)
        }
    };
    let check = || ctx.check();
    let mut op = |i: &Image| -> Result<Image> {
        let mut f = |t: &Image| -> Result<TileOut> { Ok(TileOut::Image(run_tile(&session, &dev, t, bhwc, fp16, req, &check)?)) };
        auto_split(i, &mut f, tiler, &|p| (ctx.progress)(p))
    };
    convenient_upscale(img, in_nc, out_nc, &mut op, separate_alpha, true)
}
