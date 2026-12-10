//! NCNN models (`nodes/impl/ncnn/model.py`): param/bin parsing, param writing
//! byte-identical to the Python backend, weights, interpolation and the
//! broadcast data (scale, channels, fp mode).

use std::sync::LazyLock;

use anyhow::{Result, anyhow, bail, ensure};
use serde_json::Value as Json;

static SCHEMA: LazyLock<serde_json::Map<String, Json>> = LazyLock::new(|| {
    match serde_json::from_str(include_str!("../../schema/ncnn_param_schema.json")) {
        Ok(Json::Object(m)) => m,
        _ => panic!("schema/ncnn_param_schema.json"),
    }
});

pub const DTYPE_FP32: [u8; 4] = [0, 0, 0, 0];
pub const DTYPE_FP16: [u8; 4] = [0x47, 0x6b, 0x30, 0x01];

/// A param value: int, float or array (`-233xx=`).
#[derive(Clone, Debug)]
pub enum PV {
    I(i64),
    F(f64),
    L(Vec<PV>),
    /// A default that names another param (`kernel_h` defaults to `kernel_w`) or FLT_MAX.
    S(String),
}

impl PV {
    pub fn f(&self) -> f64 {
        match self {
            PV::I(i) => *i as f64,
            PV::F(f) => *f,
            PV::S(s) if s == "FLT_MAX" => f32::MAX as f64,
            PV::S(s) if s == "-FLT_MAX" => -(f32::MAX as f64),
            _ => 0.0,
        }
    }
    pub fn i(&self) -> i64 {
        match self {
            PV::I(i) => *i,
            PV::F(f) => *f as i64,
            _ => 0,
        }
    }
    pub fn list(&self) -> Vec<PV> {
        match self {
            PV::L(v) => v.clone(),
            _ => vec![],
        }
    }
    fn from_json(v: &Json) -> PV {
        match v {
            Json::Number(n) if n.is_i64() => PV::I(n.as_i64().unwrap()),
            Json::Number(n) => PV::F(n.as_f64().unwrap_or(0.0)),
            Json::String(s) => PV::S(s.clone()),
            Json::Array(a) => PV::L(a.iter().map(PV::from_json).collect()),
            _ => PV::I(0),
        }
    }
}

/// Python `==` between param values (numbers compare by value).
fn pv_eq(a: &PV, b: &PV) -> bool {
    match (a, b) {
        (PV::L(x), PV::L(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| pv_eq(p, q)),
        (PV::S(x), PV::S(y)) => x == y,
        (PV::L(_), _) | (_, PV::L(_)) | (PV::S(_), _) | (_, PV::S(_)) => false,
        _ => a.f() == b.f(),
    }
}

/// `np.format_float_scientific(v, 6, False, exp_digits=2)`.
fn fmt_float(v: f64) -> String {
    let s = format!("{v:.6e}");
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

fn fmt_pv(v: &PV) -> String {
    match v {
        PV::I(i) => i.to_string(),
        PV::F(f) => fmt_float(*f),
        PV::L(l) => l.iter().map(fmt_pv).collect::<Vec<_>>().join(","),
        PV::S(s) => s.clone(),
    }
}

fn schema_op(op: &str) -> Result<&'static serde_json::Map<String, Json>> {
    match SCHEMA.get(op) {
        Some(Json::Object(m)) => Ok(m),
        _ => bail!("Unknown NCNN layer type {op}"),
    }
}

/// The schema entries of an op except the trailing `weightOrder`.
fn schema_params(op: &str) -> Result<Vec<(i64, String, PV)>> {
    let m = schema_op(op)?;
    Ok(m.iter()
        .filter(|(k, _)| *k != "weightOrder")
        .map(|(k, v)| (k.parse().unwrap_or(0), v["paramPhase"].as_str().unwrap_or("").to_string(), PV::from_json(&v["defaultValue"])))
        .collect())
}

/// Whether `op` has param `pid` in the schema (Python raises KeyError otherwise).
pub fn has_param(op: &str, pid: i64) -> bool {
    schema_params(op).is_ok_and(|sp| sp.iter().any(|(k, _, _)| *k == pid))
}

#[derive(Clone, Debug, Default)]
pub struct Params {
    pub op: String,
    /// Set params, kept sorted by id when written.
    pub set: Vec<(i64, PV)>,
}

impl Params {
    /// `NcnnParamCollection.__getitem__`: the set value or the (resolved) default.
    pub fn get(&self, pid: i64) -> PV {
        if let Some((_, v)) = self.set.iter().find(|(k, _)| *k == pid) {
            return v.clone();
        }
        let Ok(sp) = schema_params(&self.op) else { return PV::I(0) };
        let Some((_, _, def)) = sp.iter().find(|(k, _, _)| *k == pid) else { return PV::I(0) };
        if let PV::S(name) = def
            && let Some((rk, _, _)) = sp.iter().find(|(_, phase, _)| phase == name)
            && *rk != pid
        {
            // defaults can chain (pad_bottom -> pad_top -> pad_left)
            return self.get(*rk);
        }
        def.clone() // FLT_MAX / -FLT_MAX stay strings
    }

    pub fn contains(&self, pid: i64) -> bool {
        self.set.iter().any(|(k, _)| *k == pid)
    }

    pub fn put(&mut self, pid: i64, v: PV) {
        match self.set.iter_mut().find(|(k, _)| *k == pid) {
            Some(e) => e.1 = v,
            None => self.set.push((pid, v)),
        }
    }

    /// `NcnnParamCollection.__str__`.
    fn to_param_string(&mut self) -> Result<String> {
        self.set.sort_by_key(|(k, _)| *k);
        let sp = schema_params(&self.op)?;
        let mut out = String::new();
        for (pid, v) in &self.set {
            let def = sp.iter().find(|(k, _, _)| k == pid).map(|(_, _, d)| d.clone()).ok_or_else(|| anyhow!("Op {} does not have param {pid}", self.op))?;
            if pv_eq(v, &def) {
                continue;
            }
            if let PV::S(name) = &def
                && !name.contains("FLT_MAX")
            {
                let (rk, _, rdef) = sp.iter().find(|(_, phase, _)| phase == name).ok_or_else(|| anyhow!("Op {} does not have param {name}", self.op))?;
                let rv = self.set.iter().find(|(k, _)| k == rk).map(|(_, v)| v.clone());
                // Python indexes param_dict[pid] here, which fails when the referenced param is unset
                let rv = rv.ok_or_else(|| anyhow!("param {rk} of {} is not set", self.op))?;
                if pv_eq(v, &rv) || pv_eq(v, rdef) {
                    continue;
                }
            }
            if let PV::L(_) = v {
                out += &format!(" -233{:02}=", pid);
            } else {
                out += &format!(" {pid}=");
            }
            out += &fmt_pv(v);
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct Weight {
    pub tag: Vec<u8>,
    pub fp16: bool,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Weight {
    pub fn f32(shape: Vec<usize>, data: Vec<f32>) -> Weight {
        Weight { tag: vec![], fp16: false, shape, data }
    }
    fn bytes(&self) -> Vec<u8> {
        let mut b = self.tag.clone();
        if self.fp16 {
            b.extend(self.data.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()));
        } else {
            b.extend(self.data.iter().flat_map(|v| v.to_le_bytes()));
        }
        b
    }
    /// Round values to the storage type (numpy computes fp16 arrays in fp16).
    pub fn round(&mut self) {
        if self.fp16 {
            self.data.iter_mut().for_each(|v| *v = half::f16::from_f32(*v).to_f32());
        }
    }
}

#[derive(Clone, Debug)]
pub struct Layer {
    pub op: String,
    pub name: String,
    pub num_inputs: usize,
    pub num_outputs: usize,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub params: Params,
    pub weights: Vec<(String, Weight)>,
}

impl Layer {
    pub fn new(op: &str, name: &str, num_inputs: usize, num_outputs: usize, inputs: Vec<String>, outputs: Vec<String>) -> Layer {
        Layer { op: op.into(), name: name.into(), num_inputs, num_outputs, inputs, outputs, params: Params { op: op.into(), set: vec![] }, weights: vec![] }
    }
    pub fn p(&self, pid: i64) -> PV {
        self.params.get(pid)
    }
    pub fn w(&self, name: &str) -> Option<&Weight> {
        self.weights.iter().find(|(k, _)| k == name).map(|(_, w)| w)
    }
    pub fn w_mut(&mut self, name: &str) -> Option<&mut Weight> {
        self.weights.iter_mut().find(|(k, _)| k == name).map(|(_, w)| w)
    }
    pub fn add_weight(&mut self, name: &str, w: Weight) {
        match self.weights.iter_mut().find(|(k, _)| k == name) {
            Some(e) => e.1 = w,
            None => self.weights.push((name.into(), w)),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Model {
    pub node_count: i64,
    pub blob_count: i64,
    pub layers: Vec<Layer>,
    pub bin_length: usize,
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        // like file.read: short reads at the end
        let end = (self.p + n).min(self.b.len());
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn floats(&mut self, n: usize, fp16: bool) -> Result<Vec<f32>> {
        let size = if fp16 { 2 } else { 4 };
        let s = self.take(n * size)?;
        ensure!(s.len() == n * size, "NCNN bin file is too short");
        Ok(if fp16 {
            s.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()
        } else {
            s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        })
    }
    fn tag(&mut self) -> Result<(Vec<u8>, bool)> {
        let t = self.take(4)?.to_vec();
        if t == DTYPE_FP32 {
            Ok((t, false))
        } else if t == DTYPE_FP16 {
            Ok((t, true))
        } else {
            bail!("Unsupported NCNN weight type tag {t:?}")
        }
    }
}

fn parse_value(s: &str) -> Result<PV> {
    Ok(if s.contains('.') || s.contains('e') { PV::F(s.parse()?) } else { PV::I(s.parse()?) })
}

impl Model {
    pub fn load(param: &str, bin: &[u8]) -> Result<Model> {
        let mut lines = param.lines();
        lines.next();
        let counts: Vec<i64> = lines.next().ok_or_else(|| anyhow!("NCNN param file is too short"))?.split_whitespace().map(|v| v.parse().unwrap_or(0)).collect();
        ensure!(counts.len() >= 2, "bad NCNN param header");
        let mut m = Model { node_count: counts[0], blob_count: counts[1], layers: vec![], bin_length: bin.len() };
        let mut r = Reader { b: bin, p: 0 };
        for line in lines {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.is_empty() {
                continue;
            }
            ensure!(parts.len() >= 4, "bad NCNN layer line: {line}");
            let (op, name) = (parts[0], parts[1]);
            let ni: usize = parts[2].parse()?;
            let no: usize = parts[3].parse()?;
            let ins: Vec<String> = parts[4..4 + ni].iter().map(|s| s.to_string()).collect();
            let outs: Vec<String> = parts[4 + ni..4 + ni + no].iter().map(|s| s.to_string()).collect();
            let mut layer = Layer::new(op, name, ni, no, ins, outs);
            let sp = schema_params(op)?;
            for ps in &parts[4 + ni + no..] {
                let (ks, vs) = ps.split_once('=').ok_or_else(|| anyhow!("bad NCNN param {ps}"))?;
                let mut k: i64 = ks.parse()?;
                let v = if k < 0 {
                    k = (k + 23300).abs();
                    PV::L(vs.split(',').map(parse_value).collect::<Result<_>>()?)
                } else {
                    parse_value(vs)?
                };
                ensure!(sp.iter().any(|(id, _, _)| *id == k), "Op {op} does not have param {k}");
                layer.params.put(k, v);
            }
            layer.weights = load_weights(&mut r, &layer)?;
            m.layers.push(layer);
        }
        Ok(m)
    }

    pub fn write_param(&self) -> Result<String> {
        let mut p = format!("7767517\n{} {}\n", self.node_count, self.blob_count);
        for l in &self.layers {
            if l.op == "ncnnfused" {
                continue;
            }
            p += &format!("{:<16} {:<24} {} {}", l.op, l.name, l.num_inputs, l.num_outputs);
            if !l.inputs.is_empty() {
                p += &format!(" {}", l.inputs.join(" "));
            }
            if !l.outputs.is_empty() {
                p += &format!(" {}", l.outputs.join(" "));
            }
            if !l.params.set.is_empty() {
                p += &l.params.clone().to_param_string()?;
            }
            p += "\n";
        }
        Ok(p)
    }

    pub fn bin(&self) -> Vec<u8> {
        self.layers.iter().filter(|l| l.op != "ncnnfused").flat_map(|l| l.weights.iter().flat_map(|(_, w)| w.bytes())).collect()
    }

    /// `NcnnModel.interpolate(model_b, alpha)`: `a * alpha + b * (1 - alpha)`.
    pub fn interpolate(&self, b: &Model, alpha: f64) -> Result<Model> {
        let mut out = self.clone();
        let la: Vec<usize> = (0..self.layers.len()).filter(|&i| !self.layers[i].weights.is_empty()).collect();
        let lb: Vec<usize> = (0..b.layers.len()).filter(|&i| !b.layers[i].weights.is_empty()).collect();
        ensure!(la.len() == lb.len(), "Models must have same number of layers containing weights");
        for (&ia, &ib) in la.iter().zip(&lb) {
            let (a, bl) = (&self.layers[ia], &b.layers[ib]);
            ensure!(a.weights.len() == bl.weights.len(), "All corresponding nodes must have same number of weights");
            let mut new = vec![];
            for (name, wa) in &a.weights {
                let wb = bl.w(name).ok_or_else(|| anyhow!("Weights in node {} and {} do not correspond", a.name, bl.name))?;
                ensure!(wa.shape == wb.shape, "Corresponding weights must have the same size and shape");
                ensure!(wa.tag.is_empty() == wb.tag.is_empty(), "Weights must either both have or both not have a quantize tag");
                let (mut wa, mut wb) = (wa.clone(), wb.clone());
                if wa.fp16 && !wb.fp16 {
                    wb.fp16 = true;
                    wb.tag = DTYPE_FP16.to_vec();
                    wb.round();
                } else if !wa.fp16 && wb.fp16 {
                    wa.fp16 = true;
                    wa.tag = DTYPE_FP16.to_vec();
                    wa.round();
                }
                let (fa, fb) = (alpha as f32, (1.0 - alpha) as f32);
                let mut c = Weight {
                    tag: wa.tag.clone(),
                    fp16: wa.fp16,
                    shape: wa.shape.clone(),
                    data: if wa.fp16 {
                        // numpy float16 arithmetic: each op rounds to fp16
                        let h = |v: f32| half::f16::from_f32(v).to_f32();
                        wa.data.iter().zip(&wb.data).map(|(&x, &y)| h(h(x * h(fa)) + h(y * h(fb)))).collect()
                    } else {
                        wa.data.iter().zip(&wb.data).map(|(&x, &y)| x * fa + y * fb).collect()
                    },
                };
                c.round();
                new.push((name.clone(), c));
            }
            out.layers[ia].weights = new;
        }
        Ok(out)
    }
}

fn load_weights(r: &mut Reader, l: &Layer) -> Result<Vec<(String, Weight)>> {
    let mut w = vec![];
    let p = |k: i64| l.p(k).i();
    match l.op.as_str() {
        "BatchNorm" => {
            let c = p(0) as usize;
            for name in ["slope", "mean", "variance", "bias"] {
                w.push((name.to_string(), Weight::f32(vec![c], r.floats(c, false)?)));
            }
        }
        "Convolution" | "ConvolutionDepthWise" | "Deconvolution" => {
            let (tag, fp16) = r.tag()?;
            let len = p(6) as usize;
            let nf = p(0) as usize;
            let (kw, kh) = (p(1) as usize, p(11) as usize);
            ensure!(nf > 0 && kw > 0 && kh > 0, "bad NCNN convolution params in {}", l.name);
            let shape = if l.op == "ConvolutionDepthWise" {
                let g = p(7) as usize;
                let ni = len / (nf / g) / kw / kh;
                vec![g, nf / g, ni / g, kh, kw]
            } else {
                vec![nf, len / nf / kw / kh, kh, kw]
            };
            let data = r.floats(len, fp16)?;
            w.push(("weight".to_string(), Weight { tag, fp16, shape, data }));
            if p(5) != 0 {
                w.push(("bias".to_string(), Weight::f32(vec![nf], r.floats(nf, false)?)));
            }
        }
        "InnerProduct" => {
            let (tag, fp16) = r.tag()?;
            let len = p(2) as usize;
            let no = p(0) as usize;
            let data = r.floats(len, fp16)?;
            w.push(("weight".to_string(), Weight { tag, fp16, shape: vec![len / no, no], data }));
            if p(1) == 1 {
                w.push(("bias".to_string(), Weight::f32(vec![no], r.floats(no, false)?)));
            }
        }
        "PReLU" => {
            let n = p(0) as usize;
            w.push(("slope".to_string(), Weight::f32(vec![n], r.floats(n, false)?)));
        }
        "Scale" => {
            let n = p(0);
            if n != -233 {
                let (tag, fp16) = r.tag()?;
                let n = n as usize;
                let data = r.floats(n, fp16)?;
                w.push(("weight".to_string(), Weight { tag, fp16, shape: vec![n], data }));
                if p(1) == 1 {
                    w.push(("bias".to_string(), Weight::f32(vec![n], r.floats(n, false)?)));
                }
            }
        }
        op => {
            if let Some(Json::Object(order)) = schema_op(op)?.get("weightOrder")
                && !order.is_empty()
            {
                bail!("Load weights not added for {op} yet, please report");
            }
        }
    }
    Ok(w)
}

/// `NcnnModelWrapper.get_broadcast_data`: (scale, in_nc, out_nc, nf, fp).
pub fn broadcast_data(m: &Model) -> Result<(i64, i64, i64, i64, &'static str)> {
    let mut scale = 1.0f64;
    let (mut in_nc, mut nf, mut fp) = (0, 0, "fp32");
    let mut pixel_shuffle = 1i64;
    let mut found = false;
    let mut current: Option<&Layer> = None;
    let nf_in = |l: &Layer| -> (i64, i64) {
        let nf = l.p(0).i();
        let (kw, kh) = (l.p(1).i(), l.p(11).i());
        let wds = l.p(6).i();
        let mut inc = if nf > 0 && kw > 0 && kh > 0 { wds / nf / kw / kh } else { 0 };
        // depthwise/grouped: the weights hold in/group channels per output (Python
        // reports in/group here, which breaks a grouped first layer)
        if l.op.ends_with("DepthWise") {
            inc *= l.p(7).i().max(1);
        }
        (nf, inc)
    };
    for (i, l) in m.layers.iter().enumerate() {
        match l.op.as_str() {
            "Interp" => match m.layers.get(i + 1) {
                Some(next) => {
                    if next.op != "BinaryOp" && !has_param(&next.op, 0) {
                        // Python's param lookup raises KeyError
                        bail!("{}", if SCHEMA.contains_key(&next.op) { "'0'".to_string() } else { format!("'{}'", next.op) });
                    }
                    if next.op != "BinaryOp" && next.p(0).f() != 0.0 {
                        scale *= l.p(1).f();
                    }
                }
                None => scale *= l.p(1).f(),
            },
            "PixelShuffle" => {
                scale *= l.p(0).i() as f64;
                pixel_shuffle *= l.p(0).i();
            }
            "Convolution" | "Convolution1D" | "ConvolutionDepthWise" => {
                if !found {
                    (nf, in_nc) = nf_in(l);
                    if l.w("weight").is_some_and(|w| w.fp16) {
                        fp = "fp16";
                    }
                    found = true;
                }
                scale /= l.p(3).i() as f64;
                current = Some(l);
            }
            "Deconvolution" | "DeconvolutionDepthWise" => {
                if !found {
                    (nf, in_nc) = nf_in(l);
                    found = true;
                }
                scale *= l.p(3).i() as f64;
                current = Some(l);
            }
            _ => {}
        }
    }
    let cur = current.ok_or_else(|| anyhow!("Cannot broadcast; model has no Convolution layers"))?;
    let out_nc = cur.p(0).i() / (pixel_shuffle * pixel_shuffle);
    Ok((scale as i64, in_nc, out_nc, nf, fp))
}
