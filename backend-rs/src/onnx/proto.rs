//! A lossless protobuf message tree and typed views of the ONNX messages the
//! backend needs. Unknown fields are kept, so a parsed model re-encodes to
//! the same bytes and edits (initializer weights) touch nothing else.

use anyhow::{Result, bail};

#[derive(Clone, Debug)]
pub enum Field {
    Varint(u64),
    Fixed64(u64),
    Bytes(Vec<u8>),
    Fixed32(u32),
}

#[derive(Clone, Debug, Default)]
pub struct Msg {
    pub fields: Vec<(u32, Field)>,
}

fn read_varint(b: &[u8], p: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let Some(&byte) = b.get(*p) else { bail!("truncated varint") };
        *p += 1;
        v |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(v);
        }
        shift += 7;
        if shift > 63 {
            bail!("varint too long");
        }
    }
}

fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

impl Msg {
    pub fn parse(b: &[u8]) -> Result<Msg> {
        let mut p = 0;
        let mut fields = vec![];
        while p < b.len() {
            let key = read_varint(b, &mut p)?;
            let (num, wt) = ((key >> 3) as u32, key & 7);
            let f = match wt {
                0 => Field::Varint(read_varint(b, &mut p)?),
                1 => {
                    let Some(s) = b.get(p..p + 8) else { bail!("truncated fixed64") };
                    p += 8;
                    Field::Fixed64(u64::from_le_bytes(s.try_into().unwrap()))
                }
                2 => {
                    let n = read_varint(b, &mut p)? as usize;
                    let Some(s) = b.get(p..p + n) else { bail!("truncated field {num}") };
                    p += n;
                    Field::Bytes(s.to_vec())
                }
                5 => {
                    let Some(s) = b.get(p..p + 4) else { bail!("truncated fixed32") };
                    p += 4;
                    Field::Fixed32(u32::from_le_bytes(s.try_into().unwrap()))
                }
                _ => bail!("unsupported wire type {wt}"),
            };
            fields.push((num, f));
        }
        Ok(Msg { fields })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = vec![];
        for (num, f) in &self.fields {
            let wt = match f {
                Field::Varint(_) => 0,
                Field::Fixed64(_) => 1,
                Field::Bytes(_) => 2,
                Field::Fixed32(_) => 5,
            };
            write_varint(&mut out, ((*num as u64) << 3) | wt);
            match f {
                Field::Varint(v) => write_varint(&mut out, *v),
                Field::Fixed64(v) => out.extend_from_slice(&v.to_le_bytes()),
                Field::Bytes(b) => {
                    write_varint(&mut out, b.len() as u64);
                    out.extend_from_slice(b);
                }
                Field::Fixed32(v) => out.extend_from_slice(&v.to_le_bytes()),
            }
        }
        out
    }

    fn all(&self, n: u32) -> impl Iterator<Item = &Field> {
        self.fields.iter().filter(move |(k, _)| *k == n).map(|(_, f)| f)
    }

    pub fn bytes(&self, n: u32) -> Option<&[u8]> {
        self.all(n).filter_map(|f| if let Field::Bytes(b) = f { Some(b.as_slice()) } else { None }).last()
    }

    pub fn str(&self, n: u32) -> String {
        self.bytes(n).map(|b| String::from_utf8_lossy(b).into_owned()).unwrap_or_default()
    }

    pub fn strs(&self, n: u32) -> Vec<String> {
        self.all(n).filter_map(|f| if let Field::Bytes(b) = f { Some(String::from_utf8_lossy(b).into_owned()) } else { None }).collect()
    }

    pub fn int(&self, n: u32) -> Option<i64> {
        self.all(n).filter_map(|f| if let Field::Varint(v) = f { Some(*v as i64) } else { None }).last()
    }

    pub fn has(&self, n: u32) -> bool {
        self.all(n).next().is_some()
    }

    /// Repeated varint field, packed or not.
    pub fn ints(&self, n: u32) -> Result<Vec<i64>> {
        let mut v = vec![];
        for f in self.all(n) {
            match f {
                Field::Varint(x) => v.push(*x as i64),
                Field::Bytes(b) => {
                    let mut p = 0;
                    while p < b.len() {
                        v.push(read_varint(b, &mut p)? as i64);
                    }
                }
                _ => bail!("bad repeated int field {n}"),
            }
        }
        Ok(v)
    }

    pub fn float(&self, n: u32) -> Option<f32> {
        self.all(n).filter_map(|f| if let Field::Fixed32(v) = f { Some(f32::from_bits(*v)) } else { None }).last()
    }

    pub fn floats(&self, n: u32) -> Vec<f32> {
        let mut v = vec![];
        for f in self.all(n) {
            match f {
                Field::Fixed32(x) => v.push(f32::from_bits(*x)),
                Field::Bytes(b) => v.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()))),
                _ => {}
            }
        }
        v
    }

    pub fn doubles(&self, n: u32) -> Vec<f64> {
        let mut v = vec![];
        for f in self.all(n) {
            match f {
                Field::Fixed64(x) => v.push(f64::from_bits(*x)),
                Field::Bytes(b) => v.extend(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()))),
                _ => {}
            }
        }
        v
    }

    pub fn msg(&self, n: u32) -> Result<Option<Msg>> {
        self.bytes(n).map(Msg::parse).transpose()
    }

    pub fn msgs(&self, n: u32) -> Result<Vec<Msg>> {
        self.all(n).filter_map(|f| if let Field::Bytes(b) = f { Some(Msg::parse(b)) } else { None }).collect()
    }

    /// Replace the payload of the `i`-th occurrence of field `n`.
    pub fn set_nth_bytes(&mut self, n: u32, i: usize, b: Vec<u8>) {
        if let Some((_, f)) = self.fields.iter_mut().filter(|(k, _)| *k == n).nth(i) {
            *f = Field::Bytes(b);
        }
    }

    pub fn remove(&mut self, n: u32) {
        self.fields.retain(|(k, _)| *k != n);
    }

    pub fn push_bytes(&mut self, n: u32, b: Vec<u8>) {
        self.fields.push((n, Field::Bytes(b)));
    }

    pub fn push_int(&mut self, n: u32, v: i64) {
        self.fields.push((n, Field::Varint(v as u64)));
    }
}

// ---- ONNX field numbers ----
pub mod f {
    pub const MODEL_OPSET: u32 = 8;
    pub const MODEL_GRAPH: u32 = 7;
    pub const OPSET_DOMAIN: u32 = 1;
    pub const OPSET_VERSION: u32 = 2;
    pub const GRAPH_NODE: u32 = 1;
    pub const GRAPH_INIT: u32 = 5;
    pub const GRAPH_INPUT: u32 = 11;
    pub const GRAPH_OUTPUT: u32 = 12;
    pub const NODE_INPUT: u32 = 1;
    pub const NODE_OUTPUT: u32 = 2;
    pub const NODE_NAME: u32 = 3;
    pub const NODE_OP: u32 = 4;
    pub const NODE_ATTR: u32 = 5;
    pub const NODE_DOMAIN: u32 = 7;
    pub const TENSOR_DIMS: u32 = 1;
    pub const TENSOR_TYPE: u32 = 2;
    pub const TENSOR_FLOAT: u32 = 4;
    pub const TENSOR_INT32: u32 = 5;
    pub const TENSOR_INT64: u32 = 7;
    pub const TENSOR_NAME: u32 = 8;
    pub const TENSOR_RAW: u32 = 9;
    pub const TENSOR_DOUBLE: u32 = 10;
    pub const TENSOR_EXTERNAL: u32 = 13;
}

/// ONNX `TensorProto.DataType`.
pub mod dt {
    pub const FLOAT: i64 = 1;
    pub const UINT8: i64 = 2;
    pub const INT8: i64 = 3;
    pub const UINT16: i64 = 4;
    pub const INT16: i64 = 5;
    pub const INT32: i64 = 6;
    pub const INT64: i64 = 7;
    pub const BOOL: i64 = 9;
    pub const FLOAT16: i64 = 10;
    pub const DOUBLE: i64 = 11;
    pub const UINT32: i64 = 12;
    pub const UINT64: i64 = 13;
    pub const BFLOAT16: i64 = 16;
}

/// Decoded tensor contents.
#[derive(Clone, Debug)]
pub enum Data {
    F(Vec<f32>),
    I(Vec<i64>),
}

#[derive(Clone, Debug)]
pub struct TensorP {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: i64,
    pub data: Data,
    /// Byte length of `raw_data` (0 when the values are in the typed fields).
    pub raw_len: usize,
}

impl TensorP {
    pub fn parse(m: &Msg) -> Result<TensorP> {
        if m.has(f::TENSOR_EXTERNAL) {
            bail!("ONNX models with external data are not supported");
        }
        let dims: Vec<usize> = m.ints(f::TENSOR_DIMS)?.into_iter().map(|d| d.max(0) as usize).collect();
        let dtype = m.int(f::TENSOR_TYPE).unwrap_or(dt::FLOAT);
        let n: usize = dims.iter().product();
        let raw = m.bytes(f::TENSOR_RAW);
        let data = match dtype {
            dt::FLOAT => Data::F(match raw {
                Some(b) => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
                None => m.floats(f::TENSOR_FLOAT),
            }),
            dt::FLOAT16 | dt::BFLOAT16 => {
                let bits: Vec<u16> = match raw {
                    Some(b) => b.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect(),
                    None => m.ints(f::TENSOR_INT32)?.into_iter().map(|v| v as u16).collect(),
                };
                Data::F(
                    bits.into_iter()
                        .map(|b| if dtype == dt::FLOAT16 { half::f16::from_bits(b).to_f32() } else { half::bf16::from_bits(b).to_f32() })
                        .collect(),
                )
            }
            dt::DOUBLE => Data::F(match raw {
                Some(b) => b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
                None => m.doubles(f::TENSOR_DOUBLE).into_iter().map(|v| v as f32).collect(),
            }),
            dt::INT64 | dt::UINT64 => Data::I(match raw {
                Some(b) => b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
                None => m.ints(f::TENSOR_INT64)?,
            }),
            dt::INT32 | dt::UINT32 | dt::INT16 | dt::UINT16 | dt::INT8 | dt::UINT8 | dt::BOOL => {
                let size = match dtype {
                    dt::INT32 | dt::UINT32 => 4,
                    dt::INT16 | dt::UINT16 => 2,
                    _ => 1,
                };
                Data::I(match raw {
                    Some(b) => b
                        .chunks_exact(size)
                        .map(|c| match (dtype, size) {
                            (dt::INT32, _) => i32::from_le_bytes(c.try_into().unwrap()) as i64,
                            (dt::UINT32, _) => u32::from_le_bytes(c.try_into().unwrap()) as i64,
                            (dt::INT16, _) => i16::from_le_bytes(c.try_into().unwrap()) as i64,
                            (_, 2) => u16::from_le_bytes(c.try_into().unwrap()) as i64,
                            (dt::INT8, _) => c[0] as i8 as i64,
                            _ => c[0] as i64,
                        })
                        .collect(),
                    None => m.ints(f::TENSOR_INT32)?,
                })
            }
            other => bail!("unsupported tensor data type {other}"),
        };
        let len = match &data {
            Data::F(v) => v.len(),
            Data::I(v) => v.len(),
        };
        if len != n {
            bail!("tensor {} has {len} values, expected {n}", m.str(f::TENSOR_NAME));
        }
        Ok(TensorP { name: m.str(f::TENSOR_NAME), dims, dtype, data, raw_len: raw.map_or(0, |b| b.len()) })
    }

    pub fn is_float(&self) -> bool {
        matches!(self.dtype, dt::FLOAT | dt::FLOAT16 | dt::BFLOAT16 | dt::DOUBLE)
    }
}

#[derive(Clone, Debug)]
pub enum Attr {
    Float(f32),
    Int(i64),
    Str(String),
    Tensor(TensorP),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Strs(Vec<String>),
    Other,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub op: String,
    pub domain: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Vec<(String, Attr)>,
}

impl Node {
    fn parse(m: &Msg) -> Result<Node> {
        let mut attrs = vec![];
        for a in m.msgs(f::NODE_ATTR)? {
            // AttributeProto: name 1, f 2, i 3, s 4, t 5, floats 7, ints 8, strings 9, type 20
            let ty = a.int(20).unwrap_or(0);
            let v = match ty {
                1 => Attr::Float(a.float(2).unwrap_or(0.0)),
                2 => Attr::Int(a.int(3).unwrap_or(0)),
                3 => Attr::Str(a.str(4)),
                4 => Attr::Tensor(TensorP::parse(&a.msg(5)?.unwrap_or_default())?),
                6 => Attr::Floats(a.floats(7)),
                7 => Attr::Ints(a.ints(8)?),
                8 => Attr::Strs(a.strs(9)),
                _ => Attr::Other,
            };
            attrs.push((a.str(1), v));
        }
        Ok(Node {
            name: m.str(f::NODE_NAME),
            op: m.str(f::NODE_OP),
            domain: m.str(f::NODE_DOMAIN),
            inputs: m.strs(f::NODE_INPUT),
            outputs: m.strs(f::NODE_OUTPUT),
            attrs,
        })
    }

    pub fn attr(&self, k: &str) -> Option<&Attr> {
        self.attrs.iter().find(|(n, _)| n == k).map(|(_, v)| v)
    }

    pub fn int(&self, k: &str, d: i64) -> i64 {
        match self.attr(k) {
            Some(Attr::Int(v)) => *v,
            _ => d,
        }
    }

    pub fn float(&self, k: &str, d: f32) -> f32 {
        match self.attr(k) {
            Some(Attr::Float(v)) => *v,
            _ => d,
        }
    }

    pub fn ints(&self, k: &str) -> Option<Vec<i64>> {
        match self.attr(k) {
            Some(Attr::Ints(v)) => Some(v.clone()),
            _ => None,
        }
    }

    pub fn floats(&self, k: &str) -> Option<Vec<f32>> {
        match self.attr(k) {
            Some(Attr::Floats(v)) => Some(v.clone()),
            _ => None,
        }
    }

    pub fn str(&self, k: &str, d: &str) -> String {
        match self.attr(k) {
            Some(Attr::Str(v)) => v.clone(),
            _ => d.to_string(),
        }
    }

    /// The i-th input name, `None` when absent or empty (optional input).
    pub fn input(&self, i: usize) -> Option<&str> {
        self.inputs.get(i).map(|s| s.as_str()).filter(|s| !s.is_empty())
    }
}

/// A tensor shape dimension: fixed value or a symbolic/unknown one.
#[derive(Clone, Debug, PartialEq)]
pub enum Dim {
    Fixed(i64),
    Sym(String),
}

#[derive(Clone, Debug)]
pub struct ValueInfo {
    pub name: String,
    pub is_tensor: bool,
    pub elem_type: i64,
    pub shape: Option<Vec<Dim>>,
}

impl ValueInfo {
    fn parse(m: &Msg) -> Result<ValueInfo> {
        // ValueInfoProto: name 1, type 2; TypeProto: tensor_type 1; Tensor: elem_type 1, shape 2;
        // TensorShapeProto: dim 1; Dimension: dim_value 1, dim_param 2
        let ty = m.msg(2)?;
        let tensor = match &ty {
            Some(t) => t.msg(1)?,
            None => None,
        };
        let mut shape = None;
        let mut elem_type = 0;
        if let Some(t) = &tensor {
            elem_type = t.int(1).unwrap_or(0);
            if let Some(s) = t.msg(2)? {
                let dims = s
                    .msgs(1)?
                    .iter()
                    .map(|d| if d.has(2) { Dim::Sym(d.str(2)) } else { Dim::Fixed(d.int(1).unwrap_or(0)) })
                    .collect();
                shape = Some(dims);
            }
        }
        Ok(ValueInfo { name: m.str(1), is_tensor: tensor.is_some(), elem_type, shape })
    }
}

/// A parsed ONNX model (graph only; the bytes are kept by the caller).
#[derive(Debug)]
pub struct Model {
    /// Graph input names including initializers listed as inputs.
    pub all_inputs: Vec<String>,
    pub opset: i64,
    pub nodes: Vec<Node>,
    pub inits: Vec<TensorP>,
    pub inputs: Vec<ValueInfo>,
    pub outputs: Vec<ValueInfo>,
}

impl Model {
    pub fn parse(bytes: &[u8]) -> Result<Model> {
        let m = Msg::parse(bytes)?;
        let mut opset = -1;
        for o in m.msgs(f::MODEL_OPSET)? {
            if o.str(f::OPSET_DOMAIN).is_empty() {
                opset = o.int(f::OPSET_VERSION).unwrap_or(-1);
            }
        }
        let Some(g) = m.msg(f::MODEL_GRAPH)? else { bail!("ONNX model has no graph") };
        let inits = g.msgs(f::GRAPH_INIT)?.iter().map(TensorP::parse).collect::<Result<Vec<_>>>()?;
        let names: std::collections::HashSet<&str> = inits.iter().map(|t| t.name.as_str()).collect();
        let inputs: Vec<ValueInfo> = g.msgs(f::GRAPH_INPUT)?.iter().map(ValueInfo::parse).collect::<Result<Vec<_>>>()?;
        // old exporters list initializers as graph inputs too
        let all_inputs = inputs.iter().map(|i| i.name.clone()).collect();
        let inputs = inputs.into_iter().filter(|i| !names.contains(i.name.as_str())).collect();
        Ok(Model {
            all_inputs,
            opset,
            nodes: g.msgs(f::GRAPH_NODE)?.iter().map(Node::parse).collect::<Result<Vec<_>>>()?,
            inits,
            inputs,
            outputs: g.msgs(f::GRAPH_OUTPUT)?.iter().map(ValueInfo::parse).collect::<Result<Vec<_>>>()?,
        })
    }
}
