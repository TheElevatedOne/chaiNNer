//! Model weights: PyTorch checkpoints (zip + restricted pickle, like
//! spandrel's RestrictedUnpickle), safetensors, and spandrel's
//! `canonicalize_state_dict`.

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};

/// A tensor of the state dict, converted to f32 (integer tensors too).
#[derive(Clone, Debug)]
pub struct RawTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl RawTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Keys in file order (Python dicts keep insertion order).
#[derive(Clone, Debug, Default)]
pub struct StateDict {
    pub keys: Vec<String>,
    pub map: HashMap<String, RawTensor>,
}

impl StateDict {
    pub fn insert(&mut self, k: String, v: RawTensor) {
        if !self.map.contains_key(&k) {
            self.keys.push(k.clone());
        }
        self.map.insert(k, v);
    }
    /// `sd[new] = sd.pop(old)` (moves the key to the end).
    pub fn rename(&mut self, old: &str, new: &str) {
        if let Some(t) = self.remove(old) {
            self.insert(new.to_string(), t);
        }
    }
    pub fn remove(&mut self, k: &str) -> Option<RawTensor> {
        let t = self.map.remove(k)?;
        self.keys.retain(|x| x != k);
        Some(t)
    }
    pub fn get(&self, k: &str) -> Option<&RawTensor> {
        self.map.get(k)
    }
    pub fn contains(&self, k: &str) -> bool {
        self.map.contains_key(k)
    }
    pub fn shape(&self, k: &str) -> Option<&[usize]> {
        self.map.get(k).map(|t| &t.shape[..])
    }
    pub fn len(&self) -> usize {
        self.keys.len()
    }
}

// ------------------------------------------------------------------ pickle

#[derive(Clone, Debug)]
enum Obj {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Obj>),
    List(Vec<Obj>),
    Dict(Vec<(Obj, Obj)>),
    Global(String, String),
    Mark,
    /// (storage dtype, key)
    Storage(String, String),
    Tensor(TensorRef),
    /// an object we do not interpret (kept so dicts with metadata still load)
    Other,
}

#[derive(Clone, Debug)]
struct TensorRef {
    dtype: String,
    key: String,
    offset: usize,
    shape: Vec<usize>,
    stride: Vec<usize>,
}

fn as_usizes(o: &Obj) -> Result<Vec<usize>> {
    match o {
        Obj::Tuple(v) | Obj::List(v) => v
            .iter()
            .map(|x| match x {
                Obj::Int(i) => Ok(*i as usize),
                _ => bail!("expected int"),
            })
            .collect(),
        _ => bail!("expected tuple"),
    }
}

const SAFE: &[(&str, &str)] = &[
    ("collections", "OrderedDict"),
    ("typing", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "BFloat16Storage"),
    ("torch", "FloatStorage"),
    ("torch", "HalfStorage"),
    ("torch", "IntStorage"),
    ("torch", "LongStorage"),
    ("torch", "DoubleStorage"),
    ("torch", "ByteStorage"),
    ("torch", "BoolStorage"),
    ("torch", "ShortStorage"),
    ("torch", "CharStorage"),
];

fn unpickle(data: &[u8]) -> Result<Obj> {
    unpickle_at(data, &mut 0)
}

/// Unpickles the pickle at `*start`, leaving `*start` after its STOP.
fn unpickle_at(data: &[u8], start: &mut usize) -> Result<Obj> {
    let mut stack: Vec<Obj> = Vec::new();
    let mut memo: HashMap<u32, Obj> = HashMap::new();
    let mut pos = *start;
    let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
        let s = data.get(*pos..*pos + n).ok_or_else(|| anyhow!("truncated pickle"))?;
        *pos += n;
        Ok(s)
    };
    let pop_mark = |stack: &mut Vec<Obj>| -> Result<Vec<Obj>> {
        let i = stack.iter().rposition(|o| matches!(o, Obj::Mark)).ok_or_else(|| anyhow!("pickle: no mark"))?;
        let items = stack.split_off(i + 1);
        stack.pop();
        Ok(items)
    };
    loop {
        let op = *take(&mut pos, 1)?.first().unwrap();
        match op {
            0x80 => {
                take(&mut pos, 1)?;
            } // PROTO
            0x95 => {
                take(&mut pos, 8)?;
            } // FRAME
            b'}' => stack.push(Obj::Dict(Vec::new())),
            b']' => stack.push(Obj::List(Vec::new())),
            b')' => stack.push(Obj::Tuple(Vec::new())),
            0x8f => stack.push(Obj::List(Vec::new())), // EMPTY_SET (as list)
            b'(' => stack.push(Obj::Mark),
            b'N' => stack.push(Obj::None),
            0x88 => stack.push(Obj::Bool(true)),
            0x89 => stack.push(Obj::Bool(false)),
            b'J' => {
                let b = take(&mut pos, 4)?;
                stack.push(Obj::Int(i32::from_le_bytes(b.try_into()?) as i64));
            }
            b'K' => {
                let b = take(&mut pos, 1)?[0];
                stack.push(Obj::Int(b as i64));
            }
            b'M' => {
                let b = take(&mut pos, 2)?;
                stack.push(Obj::Int(u16::from_le_bytes(b.try_into()?) as i64));
            }
            0x8a => {
                // LONG1
                let n = take(&mut pos, 1)?[0] as usize;
                let b = take(&mut pos, n)?;
                let mut v: i64 = 0;
                for (i, x) in b.iter().enumerate().take(8) {
                    v |= (*x as i64) << (8 * i);
                }
                if n > 0 && n < 8 && b[n - 1] & 0x80 != 0 {
                    v -= 1i64 << (8 * n);
                }
                stack.push(Obj::Int(v));
            }
            b'G' => {
                let b = take(&mut pos, 8)?;
                stack.push(Obj::Float(f64::from_be_bytes(b.try_into()?)));
            }
            b'X' => {
                let n = u32::from_le_bytes(take(&mut pos, 4)?.try_into()?) as usize;
                stack.push(Obj::Str(String::from_utf8_lossy(take(&mut pos, n)?).into_owned()));
            }
            0x8c => {
                let n = take(&mut pos, 1)?[0] as usize;
                stack.push(Obj::Str(String::from_utf8_lossy(take(&mut pos, n)?).into_owned()));
            }
            0x8d => {
                let n = u64::from_le_bytes(take(&mut pos, 8)?.try_into()?) as usize;
                stack.push(Obj::Str(String::from_utf8_lossy(take(&mut pos, n)?).into_owned()));
            }
            b'B' => {
                let n = u32::from_le_bytes(take(&mut pos, 4)?.try_into()?) as usize;
                stack.push(Obj::Bytes(take(&mut pos, n)?.to_vec()));
            }
            b'C' => {
                let n = take(&mut pos, 1)?[0] as usize;
                stack.push(Obj::Bytes(take(&mut pos, n)?.to_vec()));
            }
            b'c' => {
                // GLOBAL: "module\nname\n"
                let rest = &data[pos..];
                let a = rest.iter().position(|c| *c == b'\n').ok_or_else(|| anyhow!("bad GLOBAL"))?;
                let b = rest[a + 1..].iter().position(|c| *c == b'\n').ok_or_else(|| anyhow!("bad GLOBAL"))?;
                let m = String::from_utf8_lossy(&rest[..a]).into_owned();
                let n = String::from_utf8_lossy(&rest[a + 1..a + 1 + b]).into_owned();
                pos += a + b + 2;
                stack.push(global(m, n)?);
            }
            0x93 => {
                let n = stack.pop();
                let m = stack.pop();
                match (m, n) {
                    (Some(Obj::Str(m)), Some(Obj::Str(n))) => stack.push(global(m, n)?),
                    _ => bail!("bad STACK_GLOBAL"),
                }
            }
            b'q' => {
                let i = take(&mut pos, 1)?[0] as u32;
                memo.insert(i, stack.last().cloned().unwrap_or(Obj::None));
            }
            b'r' => {
                let i = u32::from_le_bytes(take(&mut pos, 4)?.try_into()?);
                memo.insert(i, stack.last().cloned().unwrap_or(Obj::None));
            }
            0x94 => {
                let i = memo.len() as u32;
                memo.insert(i, stack.last().cloned().unwrap_or(Obj::None));
            }
            b'h' => {
                let i = take(&mut pos, 1)?[0] as u32;
                stack.push(memo.get(&i).cloned().ok_or_else(|| anyhow!("bad memo"))?);
            }
            b'j' => {
                let i = u32::from_le_bytes(take(&mut pos, 4)?.try_into()?);
                stack.push(memo.get(&i).cloned().ok_or_else(|| anyhow!("bad memo"))?);
            }
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(Obj::Tuple(items));
            }
            0x85 | 0x86 | 0x87 => {
                let n = (op - 0x84) as usize;
                let items = stack.split_off(stack.len().saturating_sub(n));
                stack.push(Obj::Tuple(items));
            }
            b'l' => {
                let items = pop_mark(&mut stack)?;
                stack.push(Obj::List(items));
            }
            b'd' => {
                let items = pop_mark(&mut stack)?;
                stack.push(Obj::Dict(items.chunks(2).map(|c| (c[0].clone(), c[1].clone())).collect()));
            }
            b'a' => {
                let v = stack.pop().ok_or_else(|| anyhow!("stack"))?;
                if let Some(Obj::List(l)) = stack.last_mut() {
                    l.push(v);
                }
            }
            b'e' | 0x90 => {
                let items = pop_mark(&mut stack)?;
                if let Some(Obj::List(l)) = stack.last_mut() {
                    l.extend(items);
                }
            }
            b's' => {
                let v = stack.pop().ok_or_else(|| anyhow!("stack"))?;
                let k = stack.pop().ok_or_else(|| anyhow!("stack"))?;
                if let Some(Obj::Dict(d)) = stack.last_mut() {
                    d.push((k, v));
                }
            }
            b'u' => {
                let items = pop_mark(&mut stack)?;
                if let Some(Obj::Dict(d)) = stack.last_mut() {
                    for c in items.chunks(2) {
                        d.push((c[0].clone(), c[1].clone()));
                    }
                }
            }
            b'Q' => {
                // BINPERSID: ('storage', storage_type, key, location, numel)
                let pid = stack.pop().ok_or_else(|| anyhow!("stack"))?;
                match pid {
                    Obj::Tuple(v) if v.len() >= 3 => {
                        let dtype = match &v[1] {
                            Obj::Global(_, n) => n.clone(),
                            _ => "FloatStorage".into(),
                        };
                        let key = match &v[2] {
                            Obj::Str(s) => s.clone(),
                            _ => bail!("bad storage key"),
                        };
                        stack.push(Obj::Storage(dtype, key));
                    }
                    _ => bail!("unsupported persistent id"),
                }
            }
            b'R' => {
                let args = stack.pop().ok_or_else(|| anyhow!("stack"))?;
                let f = stack.pop().ok_or_else(|| anyhow!("stack"))?;
                stack.push(reduce(f, args)?);
            }
            0x81 => {
                // NEWOBJ
                let args = stack.pop().ok_or_else(|| anyhow!("stack"))?;
                let cls = stack.pop().ok_or_else(|| anyhow!("stack"))?;
                stack.push(reduce(cls, args)?);
            }
            b'b' => {
                // BUILD: state is ignored (OrderedDict / tensor metadata)
                stack.pop();
            }
            b'.' => {
                *start = pos;
                return stack.pop().ok_or_else(|| anyhow!("empty pickle"));
            }
            op => bail!("Unsupported pickle opcode 0x{op:02x}"),
        }
    }
}

fn global(m: String, n: String) -> Result<Obj> {
    if !SAFE.iter().any(|(a, b)| *a == m && *b == n) {
        bail!("Global '{m}.{n}' is forbidden");
    }
    Ok(Obj::Global(m, n))
}

fn reduce(f: Obj, args: Obj) -> Result<Obj> {
    let Obj::Global(m, n) = f else { return Ok(Obj::Other) };
    let Obj::Tuple(a) = args else { bail!("bad reduce args") };
    Ok(match (m.as_str(), n.as_str()) {
        ("collections" | "typing", "OrderedDict") => Obj::Dict(Vec::new()),
        ("torch._utils", "_rebuild_tensor_v2") => {
            let Obj::Storage(dtype, key) = &a[0] else { bail!("bad tensor storage") };
            let offset = match &a[1] {
                Obj::Int(i) => *i as usize,
                _ => 0,
            };
            Obj::Tensor(TensorRef { dtype: dtype.clone(), key: key.clone(), offset, shape: as_usizes(&a[2])?, stride: as_usizes(&a[3])? })
        }
        ("torch._utils", "_rebuild_parameter") => a.into_iter().next().unwrap_or(Obj::None),
        _ => Obj::Other,
    })
}

fn elem_size(dtype: &str) -> usize {
    match dtype {
        "DoubleStorage" | "LongStorage" => 8,
        "FloatStorage" | "IntStorage" => 4,
        "HalfStorage" | "BFloat16Storage" | "ShortStorage" => 2,
        _ => 1,
    }
}

fn decode(dtype: &str, b: &[u8]) -> f32 {
    match dtype {
        "FloatStorage" => f32::from_le_bytes(b.try_into().unwrap()),
        "DoubleStorage" => f64::from_le_bytes(b.try_into().unwrap()) as f32,
        "HalfStorage" => half::f16::from_le_bytes(b.try_into().unwrap()).to_f32(),
        "BFloat16Storage" => half::bf16::from_le_bytes(b.try_into().unwrap()).to_f32(),
        "LongStorage" => i64::from_le_bytes(b.try_into().unwrap()) as f32,
        "IntStorage" => i32::from_le_bytes(b.try_into().unwrap()) as f32,
        "ShortStorage" => i16::from_le_bytes(b.try_into().unwrap()) as f32,
        "CharStorage" => b[0] as i8 as f32,
        _ => b[0] as f32,
    }
}

fn materialize(t: &TensorRef, storage: &[u8]) -> Result<RawTensor> {
    let es = elem_size(&t.dtype);
    let numel: usize = t.shape.iter().product();
    let mut data = Vec::with_capacity(numel);
    let nd = t.shape.len();
    let mut idx = vec![0usize; nd];
    for _ in 0..numel {
        let off = t.offset + idx.iter().zip(&t.stride).map(|(i, s)| i * s).sum::<usize>();
        let b = storage.get(off * es..off * es + es).ok_or_else(|| anyhow!("tensor data out of range"))?;
        data.push(decode(&t.dtype, b));
        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < t.shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(RawTensor { shape: t.shape.clone(), data })
}

/// Nested dicts are flattened only by canonicalization; this converts the
/// unpickled root into (key, value) entries.
enum Val {
    Tensor(RawTensor),
    Dict(Vec<(String, Val)>),
    Other,
}

fn to_val(o: &Obj, storages: &dyn Fn(&str) -> Result<Vec<u8>>, cache: &mut BTreeMap<String, Vec<u8>>) -> Result<Val> {
    Ok(match o {
        Obj::Tensor(t) => {
            if !cache.contains_key(&t.key) {
                cache.insert(t.key.clone(), storages(&t.key)?);
            }
            Val::Tensor(materialize(t, &cache[&t.key])?)
        }
        Obj::Dict(d) => {
            let mut v = Vec::new();
            for (k, x) in d {
                let k = match k {
                    Obj::Str(s) => s.clone(),
                    Obj::Int(i) => i.to_string(),
                    _ => continue,
                };
                v.push((k, to_val(x, storages, cache)?));
            }
            Val::Dict(v)
        }
        _ => Val::Other,
    })
}

fn storage_dtypes(o: &Obj, out: &mut HashMap<String, String>) {
    match o {
        Obj::Tensor(t) => {
            out.insert(t.key.clone(), t.dtype.clone());
        }
        Obj::Dict(d) => d.iter().for_each(|(_, v)| storage_dtypes(v, out)),
        Obj::List(v) | Obj::Tuple(v) => v.iter().for_each(|x| storage_dtypes(x, out)),
        _ => {}
    }
}

/// The legacy (pre-1.6) `torch.save` format: magic number, protocol and
/// sys info pickles, the object pickle, the storage key list, then each
/// storage as a little-endian i64 element count and its raw bytes.
fn load_legacy_pth(data: &[u8]) -> Result<Val> {
    let mut pos = 0;
    let magic = unpickle_at(data, &mut pos)?;
    ensure!(matches!(magic, Obj::Int(_)), "not a PyTorch checkpoint");
    unpickle_at(data, &mut pos)?;
    unpickle_at(data, &mut pos)?;
    let root = unpickle_at(data, &mut pos)?;
    let keys = match unpickle_at(data, &mut pos)? {
        Obj::List(v) | Obj::Tuple(v) => v,
        _ => bail!("bad storage key list"),
    };
    let mut dtypes = HashMap::new();
    storage_dtypes(&root, &mut dtypes);
    let mut ranges = HashMap::new();
    for k in keys {
        let Obj::Str(k) = k else { bail!("bad storage key") };
        let n = data.get(pos..pos + 8).ok_or_else(|| anyhow!("truncated checkpoint"))?;
        let n = i64::from_le_bytes(n.try_into().unwrap()) as usize;
        pos += 8;
        let bytes = n * dtypes.get(&k).map(|d| elem_size(d)).unwrap_or(4);
        ensure!(pos + bytes <= data.len(), "truncated checkpoint");
        ranges.insert(k, pos..pos + bytes);
        pos += bytes;
    }
    let storages = |key: &str| -> Result<Vec<u8>> {
        let r = ranges.get(key).ok_or_else(|| anyhow!("missing storage {key}"))?;
        Ok(data[r.clone()].to_vec())
    };
    to_val(&root, &storages, &mut BTreeMap::new())
}

fn load_pth(path: &Path) -> Result<Val> {
    let file = std::fs::File::open(path)?;
    let mut zip = match zip::ZipArchive::new(file) {
        Ok(z) => z,
        Err(e) => {
            let data = std::fs::read(path)?;
            if data.first() == Some(&0x80) {
                return load_legacy_pth(&data);
            }
            return Err(anyhow::Error::new(e).context("Only zip-based PyTorch checkpoints (PyTorch 1.6+) are supported"));
        }
    };
    let names: Vec<String> = zip.file_names().map(String::from).collect();
    let pkl = names.iter().find(|n| n.ends_with("data.pkl")).ok_or_else(|| anyhow!("data.pkl not found in checkpoint"))?.clone();
    let prefix = pkl.trim_end_matches("data.pkl").to_string();
    let mut buf = Vec::new();
    zip.by_name(&pkl)?.read_to_end(&mut buf)?;
    let root = unpickle(&buf)?;
    let zip = std::cell::RefCell::new(zip);
    let storages = |key: &str| -> Result<Vec<u8>> {
        let mut z = zip.borrow_mut();
        let mut f = z.by_name(&format!("{prefix}data/{key}"))?;
        let mut b = Vec::new();
        f.read_to_end(&mut b)?;
        Ok(b)
    };
    to_val(&root, &storages, &mut BTreeMap::new())
}

fn load_safetensors(path: &Path) -> Result<Val> {
    let bytes = std::fs::read(path)?;
    let st = safetensors::SafeTensors::deserialize(&bytes)?;
    let mut entries = Vec::new();
    // safetensors stores keys sorted; keep that order
    let mut names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
    names.sort();
    for name in names {
        let t = st.tensor(&name)?;
        let dtype = match t.dtype() {
            safetensors::Dtype::F32 => "FloatStorage",
            safetensors::Dtype::F16 => "HalfStorage",
            safetensors::Dtype::BF16 => "BFloat16Storage",
            safetensors::Dtype::F64 => "DoubleStorage",
            safetensors::Dtype::I64 => "LongStorage",
            safetensors::Dtype::I32 => "IntStorage",
            safetensors::Dtype::I16 => "ShortStorage",
            safetensors::Dtype::I8 => "CharStorage",
            _ => "ByteStorage",
        };
        let es = elem_size(dtype);
        let data = t.data().chunks(es).map(|b| decode(dtype, b)).collect();
        entries.push((name, Val::Tensor(RawTensor { shape: t.shape().to_vec(), data })));
    }
    Ok(Val::Dict(entries))
}

/// spandrel's `canonicalize_state_dict`.
fn canonicalize(v: Val) -> Result<StateDict> {
    let Val::Dict(mut d) = v else { bail!("The model file does not contain a state dict") };
    for key in ["model_state_dict", "state_dict", "params_ema", "params-ema", "params", "model", "net"] {
        if let Some(i) = d.iter().position(|(k, v)| k == key && matches!(v, Val::Dict(_))) {
            let Val::Dict(inner) = d.swap_remove(i).1 else { unreachable!() };
            d = inner;
            break;
        }
    }
    if d.len() == 1 && matches!(d[0].1, Val::Dict(_)) {
        let Val::Dict(inner) = d.pop().unwrap().1 else { unreachable!() };
        d = inner;
    }
    for prefix in ["module.", "netG."] {
        if !d.is_empty() && d.iter().all(|(k, _)| k.starts_with(prefix)) {
            for (k, _) in d.iter_mut() {
                *k = k[prefix.len()..].to_string();
            }
        }
    }
    let mut sd = StateDict::default();
    for (k, v) in d {
        if let Val::Tensor(t) = v {
            sd.insert(k, t);
        }
    }
    Ok(sd)
}

/// `ModelLoader.load_state_dict_from_file`.
pub fn load_file(path: &Path) -> Result<StateDict> {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let v = match ext.as_str() {
        "pth" | "ckpt" | "pt" => load_pth(path)?,
        "safetensors" => load_safetensors(path)?,
        e => bail!("Unsupported model file extension .{e}. Please try a supported model type."),
    };
    canonicalize(v)
}

// ------------------------------------------------------------------ saving

fn pickle_str(out: &mut Vec<u8>, s: &str) {
    out.push(b'X');
    out.extend((s.len() as u32).to_le_bytes());
    out.extend(s.as_bytes());
}

fn pickle_int(out: &mut Vec<u8>, v: usize) {
    if v < 256 {
        out.extend([b'K', v as u8]);
    } else if v < 65536 {
        out.push(b'M');
        out.extend((v as u16).to_le_bytes());
    } else {
        out.push(b'J');
        out.extend((v as i32).to_le_bytes());
    }
}

fn pickle_tuple(out: &mut Vec<u8>, v: &[usize]) {
    out.push(b'(');
    for x in v {
        pickle_int(out, *x);
    }
    out.push(b't');
}

/// `torch.save(state_dict, path)` (zip format, float32 tensors).
pub fn save_pth(sd: &StateDict, path: &Path) -> Result<()> {
    use std::io::Write;
    let mut p = vec![0x80, 2];
    p.extend(b"ccollections\nOrderedDict\nq\x00)R");
    p.push(b'(');
    for (i, k) in sd.keys.iter().enumerate() {
        let t = &sd.map[k];
        pickle_str(&mut p, k);
        p.extend(b"ctorch._utils\n_rebuild_tensor_v2\n(");
        // persistent id ('storage', torch.FloatStorage, key, 'cpu', numel)
        p.push(b'(');
        pickle_str(&mut p, "storage");
        p.extend(b"ctorch\nFloatStorage\n");
        pickle_str(&mut p, &i.to_string());
        pickle_str(&mut p, "cpu");
        pickle_int(&mut p, t.numel());
        p.extend(b"tQ");
        pickle_int(&mut p, 0);
        pickle_tuple(&mut p, &t.shape);
        let mut stride = vec![1usize; t.shape.len()];
        for d in (0..t.shape.len().saturating_sub(1)).rev() {
            stride[d] = stride[d + 1] * t.shape[d + 1];
        }
        pickle_tuple(&mut p, &stride);
        p.push(0x89); // False
        p.extend(b"ccollections\nOrderedDict\n)R");
        p.extend(b"tR");
    }
    p.extend(b"u.");
    let file = std::fs::File::create(path)?;
    let mut zip = zip::ZipWriter::new(file);
    let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored).with_alignment(64);
    let root = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "archive".into());
    zip.start_file(format!("{root}/data.pkl"), opts)?;
    zip.write_all(&p)?;
    zip.start_file(format!("{root}/byteorder"), opts)?;
    zip.write_all(b"little")?;
    for (i, k) in sd.keys.iter().enumerate() {
        zip.start_file(format!("{root}/data/{i}"), opts)?;
        let bytes: Vec<u8> = sd.map[k].data.iter().flat_map(|v| v.to_le_bytes()).collect();
        zip.write_all(&bytes)?;
    }
    zip.start_file(format!("{root}/version"), opts)?;
    zip.write_all(b"3\n")?;
    zip.finish()?;
    Ok(())
}

/// `safetensors.torch.save_file(state_dict, path)` (float32).
pub fn save_safetensors(sd: &StateDict, path: &Path) -> Result<()> {
    let bufs: Vec<(String, Vec<u8>, Vec<usize>)> =
        sd.keys.iter().map(|k| (k.clone(), sd.map[k].data.iter().flat_map(|v| v.to_le_bytes()).collect(), sd.map[k].shape.clone())).collect();
    let views: Vec<(String, safetensors::tensor::TensorView)> = bufs
        .iter()
        .map(|(k, b, s)| Ok((k.clone(), safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), b)?)))
        .collect::<Result<_>>()?;
    safetensors::tensor::serialize_to_file(views, None, path)?;
    Ok(())
}
