//! ONNX -> NCNN conversion: a port of `nodes/impl/onnx/onnx_to_ncnn.py`
//! (itself a port of ncnn's onnx2ncnn), including its quirks, so converted
//! models match the Python backend's.
//!
//! Not ported: the LSTM/GRU/RNN and MultiHeadAttention fusions. They only
//! produce layers that the Python converter then refuses ("not implemented").

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use anyhow::{Result, anyhow, bail, ensure};

use super::proto::{Attr, Data, Model as OnnxModel, Node, TensorP, dt};
use crate::ncnn::model::{DTYPE_FP16, DTYPE_FP32, Layer, Model, PV, Weight, has_param};
use crate::ncnn::optimizer;

const NOOP: &str = "noop_reducedncnn";
const F64MAX: f64 = f64::MAX;

/// A weight (TensorProto); shared when Python aliases two names to one proto.
#[derive(Clone, Debug)]
struct Wt {
    dims: Vec<i64>,
    dtype: i64,
    data: Data,
    raw_len: usize,
}

type W = Rc<RefCell<Wt>>;

impl Wt {
    fn from(t: &TensorP) -> Wt {
        Wt { dims: t.dims.iter().map(|&d| d as i64).collect(), dtype: t.dtype, data: t.data.clone(), raw_len: t.raw_len }
    }
    fn empty() -> Wt {
        Wt { dims: vec![], dtype: 0, data: Data::F(vec![]), raw_len: 0 }
    }
    fn len(&self) -> usize {
        match &self.data {
            Data::F(v) => v.len(),
            Data::I(v) => v.len(),
        }
    }
    /// `get_tensor_proto_data_size(tp, tp.data_type)`.
    fn size(&self) -> i64 {
        if self.raw_len > 0 {
            (if self.dtype == dt::FLOAT16 { self.raw_len / 2 } else { self.raw_len / 4 }) as i64
        } else if self.dtype == dt::FLOAT {
            self.len() as i64
        } else {
            0
        }
    }
    fn f32s(&self) -> Vec<f32> {
        match &self.data {
            Data::F(v) => v.clone(),
            Data::I(v) => v.iter().map(|&x| x as f32).collect(),
        }
    }
    /// `get_node_attr_from_input_f`.
    fn first(&self) -> Result<PV> {
        let idx = || anyhow!("index 0 is out of bounds for axis 0 with size 0");
        Ok(match (self.dtype, &self.data) {
            (dt::FLOAT | dt::FLOAT16 | dt::DOUBLE, Data::F(v)) => PV::F(*v.first().ok_or_else(idx)? as f64),
            (dt::INT32 | dt::INT64, Data::I(v)) => PV::I(*v.first().ok_or_else(idx)?),
            (t, _) => bail!("Unknown data type {t}"),
        })
    }
    /// `get_node_attr_from_input_ai` (iterates the first axis, so multi-dim int64 tensors fail).
    fn ai(&self) -> Result<Vec<i64>> {
        match (self.dtype, &self.data) {
            (dt::INT64, Data::I(v)) if v.len() > 1 && self.dims.len() >= 2 && self.dims[1..].iter().product::<i64>() > 1 => {
                bail!("The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()")
            }
            (dt::INT32 | dt::INT64, Data::I(v)) => Ok(v.clone()),
            _ => Ok(vec![]),
        }
    }
    /// `get_node_attr_from_input_af`.
    fn af(&self) -> Vec<f32> {
        match (self.dtype, &self.data) {
            (dt::FLOAT | dt::FLOAT16 | dt::DOUBLE, Data::F(v)) => v.clone(),
            _ => vec![],
        }
    }
    /// `onph.to_array` + `NcnnLayer.add_weight` (fp16 when tagged so, else fp32).
    fn weight(&self, tag: &[u8]) -> Weight {
        let mut w = Weight { tag: tag.to_vec(), fp16: tag == DTYPE_FP16, shape: self.dims.iter().map(|&d| d.max(0) as usize).collect(), data: self.f32s() };
        w.round();
        w
    }
}

/// Reverse the axes of row-major data (numpy `.T`).
fn reverse_axes(data: &[f32], dims: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let n = dims.len();
    let rdims: Vec<usize> = dims.iter().rev().copied().collect();
    let mut strides = vec![1usize; n];
    for k in (0..n.saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * dims[k + 1];
    }
    let mut out = vec![0f32; data.len()];
    let mut idx = vec![0usize; n];
    for o in out.iter_mut() {
        // idx is the index in the reversed array; source index is reversed idx
        let src: usize = (0..n).map(|k| idx[k] * strides[n - 1 - k]).sum();
        *o = data[src];
        for k in (0..n).rev() {
            idx[k] += 1;
            if idx[k] < rdims[k] {
                break;
            }
            idx[k] = 0;
        }
    }
    (out, rdims)
}

// `get_node_attr_*`: by name, whatever the attribute's type (other fields read as defaults)
fn ga<'a>(n: &'a Node, k: &str) -> Option<&'a Attr> {
    n.attrs.iter().find(|(name, _)| name == k).map(|(_, a)| a)
}
fn ga_i(n: &Node, k: &str, d: i64) -> i64 {
    match ga(n, k) {
        Some(Attr::Int(v)) => *v,
        Some(_) => 0,
        None => d,
    }
}
fn ga_f(n: &Node, k: &str, d: f64) -> f64 {
    match ga(n, k) {
        Some(Attr::Float(v)) => *v as f64,
        Some(_) => 0.0,
        None => d,
    }
}
fn ga_s(n: &Node, k: &str) -> String {
    match ga(n, k) {
        Some(Attr::Str(s)) => s.clone(),
        _ => String::new(),
    }
}
fn ga_ai(n: &Node, k: &str) -> Vec<i64> {
    match ga(n, k) {
        Some(Attr::Ints(v)) => v.clone(),
        _ => vec![],
    }
}
fn ga_af(n: &Node, k: &str) -> Vec<f32> {
    match ga(n, k) {
        Some(Attr::Floats(v)) => v.clone(),
        _ => vec![],
    }
}
fn inp(n: &Node, k: usize) -> String {
    n.inputs.get(k).cloned().unwrap_or_default()
}
fn out(n: &Node, k: usize) -> String {
    n.outputs.get(k).cloned().unwrap_or_default()
}

/// numpy array repr of an int64 array (`[1 2 3]`).
fn np_repr(v: &[i64]) -> String {
    format!("[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "))
}

/// Python `repr(float)`.
fn py_float(v: f64) -> String {
    if v.is_finite() && v == v.trunc() && v.abs() < 1e16 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

struct Conv {
    nodes: Vec<Node>,
    /// `mutable_graph_nodes`: indices into `nodes`, reordered by the topological sort.
    order: Vec<usize>,
    w: HashMap<String, W>,
    producers: HashSet<String>,
    refs: HashMap<String, i64>,
    blobs: HashSet<String>,
}

impl Conv {
    fn nc(&self) -> usize {
        self.order.len()
    }
    fn n(&self, i: usize) -> &Node {
        &self.nodes[self.order[i]]
    }
    fn nm(&mut self, i: usize) -> &mut Node {
        let k = self.order[i];
        &mut self.nodes[k]
    }
    fn r(&self, name: &str) -> i64 {
        self.refs.get(name).copied().unwrap_or(0)
    }
    fn dec(&mut self, name: &str, by: i64) {
        *self.refs.entry(name.to_string()).or_insert(0) -= by;
    }
    fn bpop(&mut self, name: &str) {
        self.blobs.remove(name);
    }
    fn has_w(&self, name: &str) -> bool {
        self.w.contains_key(name)
    }
    fn wt(&self, name: &str) -> Result<Wt> {
        self.w.get(name).map(|w| w.borrow().clone()).ok_or_else(|| anyhow!("'{name}'"))
    }
    /// Shape from the `shape` attribute or a constant second input; `None` = Python `continue`.
    fn shape_of(&self, n: &Node) -> Result<Option<Vec<i64>>> {
        Ok(if n.inputs.len() == 1 {
            Some(ga_ai(n, "shape"))
        } else if !self.has_w(&inp(n, 1)) {
            None
        } else {
            Some(self.wt(&inp(n, 1))?.ai()?)
        })
    }
    /// A scalar constant (no dims, one value).
    fn scalar(&self, name: &str) -> Result<Option<PV>> {
        let Some(w) = self.w.get(name) else { return Ok(None) };
        let w = w.borrow();
        if !w.dims.is_empty() || w.size() != 1 {
            return Ok(None);
        }
        Ok(Some(w.first()?))
    }
    /// Clip min/max: attributes (opset < 11) or constant inputs (KeyError when not constant).
    fn clip_range(&self, n: &Node) -> Result<(f64, f64)> {
        if n.inputs.len() == 1 {
            return Ok((ga_f(n, "min", -F64MAX), ga_f(n, "max", F64MAX)));
        }
        let get = |k: usize| -> Result<f64> {
            let name = n.inputs.get(k).ok_or_else(|| anyhow!("list index out of range"))?;
            Ok(self.wt(name)?.first()?.f())
        };
        Ok((get(1)?, get(2)?))
    }

    fn fuse_weight_reshape(&mut self, red: &mut i64) -> Result<()> {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "Reshape" || !self.has_w(&node.inputs[0]) {
                continue;
            }
            let src = self.w[&node.inputs[0]].clone();
            self.w.insert(node.outputs[0].clone(), src.clone());
            let shape = match node.inputs.len() {
                1 => ga_ai(&node, "shape"),
                2 => self.wt(&node.inputs[1])?.ai()?,
                _ => vec![],
            };
            src.borrow_mut().dims = shape;
            self.nm(i).op = NOOP.into();
            self.dec(&node.inputs[0], 1);
            if node.inputs.len() == 2 {
                self.dec(&node.inputs[1], 1);
            }
            *red += 1;
        }
        Ok(())
    }

    fn fuse_weight_transpose(&mut self, red: &mut i64) {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "Transpose" || !self.has_w(&node.inputs[0]) || self.w[&node.inputs[0]].borrow().dims.len() != 2 {
                continue;
            }
            let perm = ga_ai(&node, "perm");
            if perm.len() != 2 || perm[0] != 1 || perm[1] != 0 {
                continue;
            }
            let b = self.w[&node.inputs[0]].clone();
            self.w.insert(node.outputs[0].clone(), b.clone());
            {
                let mut b = b.borrow_mut();
                let (h, w) = (b.dims[0].max(0) as usize, b.dims[1].max(0) as usize);
                b.data = match &b.data {
                    Data::F(v) => Data::F((0..w * h).map(|k| v[(k % h) * w + k / h]).collect()),
                    Data::I(v) => Data::I((0..w * h).map(|k| v[(k % h) * w + k / h]).collect()),
                };
                b.dims.swap(0, 1);
            }
            // sic: the Python marks it "noop_reducednccn", which conversion later rejects
            self.nm(i).op = "noop_reducednccn".into();
            self.dec(&node.inputs[0], 1);
            *red += 1;
        }
    }

    /// The node after `j`, skipping one Constant (`None` when out of range).
    fn skip_const(&self, j: usize) -> Option<usize> {
        if self.n(j).op == "Constant" {
            if j + 1 >= self.nc() {
                return None;
            }
            return Some(j + 1);
        }
        Some(j)
    }

    fn fuse_shufflechannel(&mut self, red: &mut i64) -> Result<()> {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "Reshape" || self.r(&node.outputs[0]) != 1 {
                continue;
            }
            let Some(shape) = self.shape_of(&node)? else { continue };
            if !(shape.len() == 5 || shape.len() == 3) || (shape.len() == 5 && shape[0] != 1) || i + 2 >= self.nc() {
                continue;
            }
            let node2 = self.n(i + 1).clone();
            let Some(j3) = self.skip_const(i + 2) else { continue };
            let node3 = self.n(j3).clone();
            if node2.op != "Transpose" || node3.op != "Reshape" || self.r(&node2.outputs[0]) != 1 {
                continue;
            }
            let perm = ga_ai(&node2, "perm");
            if !(perm.len() == 5 || perm.len() == 3) || (perm.len() == 5 && perm != [0, 2, 1, 3, 4]) || (perm.len() == 3 && perm != [1, 0, 2]) {
                continue;
            }
            let Some(shape3) = self.shape_of(&node3)? else { continue };
            if !(shape3.len() == 4 || shape3.len() == 5) {
                continue;
            }
            if shape3.len() == 4 && (shape3[0] != 1 || (shape3[1] != -1 && shape3[1] != shape[1] * shape[2])) {
                continue;
            }
            if shape3.len() == 5 && (shape3[0] != shape[1] || shape3[2] != shape[0] || shape3[3] * shape3[4] != shape[2]) {
                continue;
            }
            self.nm(i).op = NOOP.into();
            self.nm(i + 1).op = NOOP.into();
            if node.inputs.len() == 2 {
                self.dec(&node.inputs[1], 1);
            }
            self.dec(&node.outputs[0], 1);
            self.dec(&node2.outputs[0], 1);
            if node3.inputs.len() == 2 {
                self.dec(&node3.inputs[1], 1);
            }
            self.bpop(&node.outputs[0]);
            self.bpop(&node2.outputs[0]);
            let n3 = self.nm(j3);
            n3.op = "ShuffleChannel".into();
            n3.inputs[0] = node.inputs[0].clone();
            n3.attrs.push(("group".into(), Attr::Int(shape[1])));
            n3.attrs.push(("reverse".into(), Attr::Int((shape.len() == 3) as i64)));
            *red += 2;
        }
        Ok(())
    }

    fn fuse_hardswish(&mut self, red: &mut i64) -> Result<()> {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "Add" || self.r(&node.outputs[0]) != 1 || i + 3 >= self.nc() || !self.has_w(&inp(&node, 1)) {
                continue;
            }
            let Some(three) = self.scalar(&node.inputs[1])? else { continue };
            if three.f() != 3.0 {
                continue;
            }
            let (node2, node3) = (self.n(i + 1).clone(), self.n(i + 2).clone());
            let mut j4 = i + 3;
            if self.n(j4).op == "Constant" {
                if i + 4 >= self.nc() {
                    continue;
                }
                j4 = i + 4;
            }
            let node4 = self.n(j4).clone();
            if node2.op != "Clip" || node3.op != "Mul" || !(node4.op == "Div" || node4.op == "Mul") {
                continue;
            }
            if self.r(&node2.outputs[0]) != 1 {
                continue;
            }
            let (lo, hi) = self.clip_range(&node2)?;
            if lo != 0.0 || hi != 6.0 || self.r(&node3.outputs[0]) != 1 {
                continue;
            }
            if inp(&node3, 0) != node.inputs[0] || inp(&node3, 1) != node2.outputs[0] || !self.has_w(&inp(&node4, 1)) {
                continue;
            }
            let Some(six) = self.scalar(&node4.inputs[1])? else { continue };
            if (node4.op == "Div" && six.f() != 6.0) || (node4.op == "Mul" && six.f() != 1.0 / 6.0) {
                continue;
            }
            for k in [i, i + 1, i + 2] {
                self.nm(k).op = NOOP.into();
            }
            self.dec(&node.inputs[0], 1);
            self.dec(&node.inputs[1], 1);
            self.dec(&node.outputs[0], 1);
            if node2.inputs.len() == 3 {
                self.dec(&node2.inputs[1], 1);
                self.dec(&node2.inputs[2], 1);
            }
            self.dec(&node2.outputs[0], 1);
            self.dec(&node3.outputs[0], 1);
            self.dec(&node4.inputs[1], 1);
            self.bpop(&node.outputs[0]);
            self.bpop(&node2.outputs[0]);
            self.bpop(&node3.outputs[0]);
            let n4 = self.nm(j4);
            n4.op = "HardSwish".into();
            n4.inputs = vec![node.inputs[0].clone()];
            n4.attrs.push(("alpha".into(), Attr::Float((1.0f64 / 6.0) as f32)));
            n4.attrs.push(("beta".into(), Attr::Float(0.5)));
            *red += 3;
        }
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "HardSigmoid" || self.r(&node.outputs[0]) != 1 {
                continue;
            }
            let (alpha, beta) = (ga_f(&node, "alpha", 0.2), ga_f(&node, "beta", 0.5));
            if i + 1 >= self.nc() {
                continue;
            }
            let node2 = self.n(i + 1).clone();
            if node2.op != "Mul" || inp(&node2, 0) != node.inputs[0] || inp(&node2, 1) != node.outputs[0] {
                continue;
            }
            self.nm(i).op = NOOP.into();
            self.dec(&node.inputs[0], 1);
            self.dec(&node.outputs[0], 1);
            self.bpop(&node.outputs[0]);
            let n2 = self.nm(i + 1);
            n2.op = "HardSwish".into();
            n2.inputs = vec![node.inputs[0].clone()];
            n2.attrs.push(("alpha".into(), Attr::Float(alpha as f32)));
            n2.attrs.push(("beta".into(), Attr::Float(beta as f32)));
            *red += 1;
        }
        Ok(())
    }

    fn fuse_swish(&mut self, red: &mut i64) {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "Sigmoid" || self.r(&node.outputs[0]) != 1 || i + 1 >= self.nc() {
                continue;
            }
            let node2 = self.n(i + 1).clone();
            if node2.op != "Mul" || inp(&node2, 0) != node.inputs[0] || inp(&node2, 1) != node.outputs[0] {
                continue;
            }
            self.nm(i).op = NOOP.into();
            self.dec(&node.inputs[0], 1);
            self.dec(&node.outputs[0], 1);
            self.bpop(&node.outputs[0]);
            let n2 = self.nm(i + 1);
            n2.op = "Swish".into();
            n2.inputs = vec![node.inputs[0].clone()];
            *red += 1;
        }
    }

    fn fuse_batchnorm1d_squeeze_unsqueeze(&mut self, red: &mut i64) {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "Unsqueeze" || self.r(&node.outputs[0]) != 1 || i + 2 >= self.nc() {
                continue;
            }
            let (node2, node3) = (self.n(i + 1).clone(), self.n(i + 2).clone());
            if node2.op != "BatchNormalization" || node3.op != "Squeeze" || self.r(&node2.outputs[0]) != 1 {
                continue;
            }
            if inp(&node2, 0) != node.outputs[0] || inp(&node3, 0) != node2.outputs[0] {
                continue;
            }
            self.nm(i).op = NOOP.into();
            self.nm(i + 2).op = NOOP.into();
            self.dec(&node.outputs[0], 1);
            self.dec(&node2.outputs[0], 1);
            self.bpop(&node.outputs[0]);
            self.bpop(&node2.outputs[0]);
            let n2 = self.nm(i + 1);
            n2.inputs[0] = node.inputs[0].clone();
            n2.outputs[0] = node3.outputs[0].clone();
            *red += 2;
        }
    }

    fn fuse_unsqueeze_prelu(&mut self, red: &mut i64) {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "Unsqueeze" || !self.has_w(&inp(&node, 0)) || self.w[&node.inputs[0]].borrow().dims.len() != 1 {
                continue;
            }
            if self.r(&node.outputs[0]) != 1 || ga_ai(&node, "axes") != [1, 2] || i + 1 >= self.nc() {
                continue;
            }
            let node2 = self.n(i + 1).clone();
            if node2.op != "PRelu" || inp(&node2, 1) != node.outputs[0] {
                continue;
            }
            self.nm(i).op = NOOP.into();
            self.dec(&node.outputs[0], 1);
            self.bpop(&node.outputs[0]);
            self.nm(i + 1).inputs[1] = node.inputs[0].clone();
            *red += 1;
        }
    }

    fn fuse_normalize(&mut self, red: &mut i64) -> Result<()> {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "ReduceL2" || self.r(&node.outputs[0]) != 1 {
                continue;
            }
            if ga_ai(&node, "axes") != [1] || i + 3 >= self.nc() {
                continue;
            }
            let node2 = self.n(i + 1).clone();
            let mut j3 = i + 2;
            let mut j4 = i + 3;
            let has_shape = self.n(j3).op == "Shape";
            let shape_node = if has_shape {
                if i + 4 >= self.nc() {
                    continue;
                }
                let s = self.n(j3).clone();
                j3 = i + 3;
                j4 = i + 4;
                Some(s)
            } else {
                None
            };
            let (node3, node4) = (self.n(j3).clone(), self.n(j4).clone());
            if node2.op != "Clip" || node3.op != "Expand" || node4.op != "Div" {
                continue;
            }
            if self.r(&node2.outputs[0]) != 1 || self.r(&node3.outputs[0]) != 1 {
                continue;
            }
            if inp(&node2, 0) != node.outputs[0] || inp(&node3, 0) != node2.outputs[0] || inp(&node4, 0) != node.inputs[0] || inp(&node4, 1) != node3.outputs[0] {
                continue;
            }
            if let Some(s) = &shape_node
                && (inp(s, 0) != node.inputs[0] || inp(&node3, 1) != s.outputs[0])
            {
                continue;
            }
            let clip_min = if node2.inputs.len() == 1 { ga_f(&node2, "min", -F64MAX) } else { self.wt(&node2.inputs[1])?.first()?.f() };
            self.nm(i).op = NOOP.into();
            self.nm(i + 1).op = NOOP.into();
            if has_shape {
                self.nm(i + 2).op = NOOP.into();
            }
            self.nm(j3).op = NOOP.into();
            self.dec(&node.inputs[0], if has_shape { 2 } else { 1 });
            self.dec(&node.outputs[0], 1);
            self.dec(&node2.outputs[0], 1);
            if let Some(s) = &shape_node {
                self.dec(&s.outputs[0], 1);
            }
            self.dec(&node3.outputs[0], 1);
            if node3.inputs.len() == 2 {
                self.dec(&node3.inputs[1], 1);
            }
            self.bpop(&node.outputs[0]);
            self.bpop(&node2.outputs[0]);
            if let Some(s) = &shape_node {
                self.bpop(&s.outputs[0]);
            }
            self.bpop(&node3.outputs[0]);
            let n4 = self.nm(j4);
            n4.op = "Normalize".into();
            n4.inputs = vec![node.inputs[0].clone()];
            n4.attrs.push(("eps".into(), Attr::Float(clip_min as f32)));
            *red += if has_shape { 4 } else { 3 };
        }
        Ok(())
    }

    fn fuse_groupnorm(&mut self, red: &mut i64) -> Result<()> {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "Reshape" || self.r(&node.outputs[0]) != 1 {
                continue;
            }
            let Some(shape) = self.shape_of(&node)? else { continue };
            if shape.len() != 3 || shape[0] != 0 || shape[2] != -1 || i + 4 >= self.nc() {
                continue;
            }
            let groups = shape[1];
            let ns: Vec<Node> = (1..5).map(|k| self.n(i + k).clone()).collect();
            let (node2, node3, node4, node5) = (&ns[0], &ns[1], &ns[2], &ns[3]);
            if node2.op != "InstanceNormalization" || node3.op != "Reshape" || node4.op != "Mul" || node5.op != "Add" {
                continue;
            }
            if self.r(&node2.outputs[0]) != 1 || self.r(&node3.outputs[0]) != 1 || self.r(&node4.outputs[0]) != 1 {
                continue;
            }
            if inp(node2, 0) != node.outputs[0] || inp(node3, 0) != node2.outputs[0] || inp(node4, 0) != node3.outputs[0] || inp(node5, 0) != node4.outputs[0] {
                continue;
            }
            let s = self.wt(&inp(node2, 1))?.af();
            let b = self.wt(&inp(node2, 2))?.af();
            if s.len() as i64 != groups || b.len() as i64 != groups {
                continue;
            }
            if s.iter().any(|&v| v != 1.0) || b.iter().any(|&v| v != 0.0) {
                continue;
            }
            let Some(shape2) = self.shape_of(node3)? else { continue };
            if shape2.len() != 4 || shape2[0] != 1 {
                continue;
            }
            let channels = shape2[1];
            let affine_s = self.wt(&inp(node4, 1))?.af();
            let affine_b = self.wt(&inp(node5, 1))?.af();
            if channels != affine_s.len() as i64 && channels != affine_b.len() as i64 {
                continue;
            }
            for k in 0..4 {
                self.nm(i + k).op = NOOP.into();
            }
            if node.inputs.len() == 2 {
                self.dec(&node.inputs[1], 1);
            }
            self.dec(&node.outputs[0], 1);
            self.dec(&node2.inputs[1], 1);
            self.dec(&node2.inputs[2], 1);
            self.dec(&node2.outputs[0], 1);
            if node3.inputs.len() == 2 {
                self.dec(&node3.inputs[1], 1);
            }
            self.dec(&node3.outputs[0], 1);
            self.dec(&node4.outputs[0], 1);
            for n in [&node, node2, node3, node4] {
                self.bpop(&n.outputs[0]);
            }
            let eps = ga_f(node2, "epsilon", 0.00001);
            let (scale, bias) = (node4.inputs[1].clone(), node5.inputs[1].clone());
            let n5 = self.nm(i + 4);
            n5.op = "GroupNorm".into();
            n5.inputs = vec![node.inputs[0].clone(), scale, bias];
            n5.attrs.push(("groups".into(), Attr::Int(groups)));
            n5.attrs.push(("channels".into(), Attr::Int(channels)));
            n5.attrs.push(("epsilon".into(), Attr::Float(eps as f32)));
            n5.attrs.push(("affine".into(), Attr::Int(1)));
            *red += 4;
        }
        Ok(())
    }

    fn fuse_layernorm(&mut self, red: &mut i64) -> Result<()> {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "ReduceMean" || self.r(&node.outputs[0]) != 1 {
                continue;
            }
            let axes = ga_ai(&node, "axes");
            if !(axes.len() == 1 || axes.len() == 2) || (axes.len() == 1 && axes[0] != -1) || (axes.len() == 2 && (axes[0] != -2 || axes[1] != -1)) {
                continue;
            }
            if i + 6 >= self.nc() {
                continue;
            }
            let ns: Vec<Node> = (1..7).map(|k| self.n(i + k).clone()).collect();
            let (n2, n3, n4, n5, n6, n7) = (&ns[0], &ns[1], &ns[2], &ns[3], &ns[4], &ns[5]);
            if n2.op != "Sub" || n3.op != "Pow" {
                continue;
            }
            if self.r(&n2.outputs[0]) != 2 || self.r(&n3.outputs[0]) != 1 || self.r(&n4.outputs[0]) != 1 || self.r(&n5.outputs[0]) != 1 || self.r(&n6.outputs[0]) != 1 {
                continue;
            }
            if inp(n2, 0) != node.outputs[0]
                || inp(n2, 1) != node.outputs[0]
                || inp(n3, 0) != n2.outputs[0]
                || inp(n4, 0) != n3.outputs[0]
                || inp(n5, 0) != n4.outputs[0]
                || inp(n6, 0) != n5.outputs[0]
                || inp(n7, 0) != n2.outputs[0]
                || inp(n7, 1) != n6.outputs[0]
            {
                continue;
            }
            if !self.has_w(&inp(n3, 1)) {
                continue;
            }
            let Some(two) = self.scalar(&n3.inputs[1])? else { continue };
            if two.f() != 2.0 {
                continue;
            }
            let axes4 = ga_ai(n4, "axes");
            if axes4.len() != axes.len() {
                continue;
            }
            // sic: Python indexes axes[4] here
            ensure!(axes.len() != 1, "index 4 is out of bounds for axis 0 with size 1");
            if axes4[0] != -2 || axes4[1] != -1 {
                continue;
            }
            if !self.has_w(&inp(n5, 1)) {
                continue;
            }
            let Some(eps) = self.scalar(&n5.inputs[1])? else { continue };
            let eps = eps.f();
            let mut affine = 0;
            if i + 8 < self.nc() {
                let (n8, n9) = (self.n(i + 7).clone(), self.n(i + 8).clone());
                if n8.op == "Mul" && n9.op == "Add" && self.r(&n7.outputs[0]) == 1 && self.r(&n8.outputs[0]) == 1 && inp(&n8, 0) == n7.outputs[0] && inp(&n9, 0) == n8.outputs[0] {
                    let s = self.wt(&inp(&n8, 1))?.af();
                    let b = self.wt(&inp(&n9, 1))?.af();
                    if s.len() == b.len() {
                        affine = 1;
                    }
                }
            }
            for k in 0..6 {
                self.nm(i + k).op = NOOP.into();
            }
            for (n, k) in [(n2, 0), (n2, 1), (n3, 0), (n3, 1), (n4, 0), (n5, 0), (n5, 1), (n6, 0), (n7, 0), (n7, 1)] {
                self.dec(&inp(n, k), 1);
            }
            for n in [&node, n2, n3, n4, n5, n6] {
                self.bpop(&n.outputs[0]);
            }
            let attrs = [("epsilon".to_string(), Attr::Float(eps as f32)), ("affine".to_string(), Attr::Int(affine))];
            if affine == 0 {
                let m7 = self.nm(i + 6);
                m7.op = "LayerNorm".into();
                m7.inputs = vec![node.inputs[0].clone()];
                m7.attrs.extend(attrs);
                *red += 6;
            } else {
                let (n8, n9) = (self.n(i + 7).clone(), self.n(i + 8).clone());
                self.nm(i + 6).op = NOOP.into();
                self.nm(i + 7).op = NOOP.into();
                self.dec(&inp(&n8, 0), 1);
                self.dec(&inp(&n9, 0), 1);
                self.bpop(&n7.outputs[0]);
                self.bpop(&n8.outputs[0]);
                let m9 = self.nm(i + 8);
                m9.op = "LayerNorm".into();
                m9.inputs = vec![node.inputs[0].clone(), inp(&n8, 1), inp(&n9, 1)];
                m9.attrs.extend(attrs);
                *red += 8;
            }
        }
        Ok(())
    }

    fn fuse_flatten(&mut self, red: &mut i64) -> Result<()> {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "Shape" || self.r(&node.outputs[0]) != 1 || i + 6 >= self.nc() {
                continue;
            }
            let ns: Vec<Node> = (1..7).map(|k| self.n(i + k).clone()).collect();
            let (n2, n3, n4, n5, n6, n7) = (&ns[0], &ns[1], &ns[2], &ns[3], &ns[4], &ns[5]);
            if n2.op != "Gather" || n3.op != "Constant" || n4.op != "Unsqueeze" || n5.op != "Unsqueeze" || n6.op != "Concat" || n7.op != "Reshape" {
                continue;
            }
            if self.r(&n2.outputs[0]) != 1 || self.r(&n4.outputs[0]) != 1 || self.r(&n5.outputs[0]) != 1 || self.r(&n6.outputs[0]) != 1 {
                continue;
            }
            if inp(n2, 0) != node.outputs[0]
                || inp(n4, 0) != n2.outputs[0]
                || inp(n5, 0) != n3.outputs[0]
                || inp(n6, 0) != n4.outputs[0]
                || inp(n6, 1) != n5.outputs[0]
                || inp(n7, 0) != node.inputs[0]
                || inp(n7, 1) != n6.outputs[0]
            {
                continue;
            }
            if ga_i(n2, "axis", 0) != 0 || !self.has_w(&inp(n2, 1)) {
                continue;
            }
            if self.w[&n2.inputs[1]].borrow().ai()? != [0] || ga_ai(n4, "axes") != [0] || ga_ai(n5, "axes") != [0] || !self.has_w(&inp(n5, 0)) {
                continue;
            }
            if self.w[&n5.inputs[0]].borrow().ai()? != [-1] || ga_i(n6, "axis", 0) != 0 {
                continue;
            }
            for k in [0, 1, 3, 4, 5] {
                self.nm(i + k).op = NOOP.into();
            }
            for name in [&node.inputs[0], &node.outputs[0], &n2.inputs[1], &n2.outputs[0], &n4.outputs[0], &n5.inputs[0], &n5.outputs[0], &node.outputs[0]] {
                self.dec(name, 1);
            }
            for n in [&node, n2, n4, n5, n6] {
                self.bpop(&n.outputs[0]);
            }
            let m7 = self.nm(i + 6);
            m7.op = "Flatten".into();
            m7.inputs = vec![node.inputs[0].clone()];
            *red += 5;
        }
        Ok(())
    }

    /// PixelShuffle (`reorg == false`) and Reorg fusions: Reshape - Transpose - Reshape.
    fn fuse_shuffle6(&mut self, red: &mut i64, reorg: bool) -> Result<()> {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "Reshape" || self.r(&node.outputs[0]) != 1 {
                continue;
            }
            let Some(s) = self.shape_of(&node)? else { continue };
            if s.len() != 6 || (s[0] != 1 && s[0] != -1) || (if reorg { s[3] != s[5] } else { s[2] != s[3] }) || i + 2 >= self.nc() {
                continue;
            }
            let node2 = self.n(i + 1).clone();
            let Some(j3) = self.skip_const(i + 2) else { continue };
            let node3 = self.n(j3).clone();
            if node2.op != "Transpose" || node3.op != "Reshape" || self.r(&node2.outputs[0]) != 1 {
                continue;
            }
            let want: [i64; 6] = if reorg { [0, 1, 3, 5, 2, 4] } else { [0, 1, 4, 2, 5, 3] };
            if ga_ai(&node2, "perm") != want {
                continue;
            }
            let Some(s3) = self.shape_of(&node3)? else { continue };
            let ok = s3.len() == 4
                && (s3[0] == 1 || s3[0] == -1)
                && if reorg { s3[1] == s[1] * s[3] * s[5] && s3[2] == s[2] && s3[3] == s[4] } else { s3[1] == s[1] && s3[2] == s[2] * s[4] && s3[3] == s[3] * s[5] };
            if !ok {
                continue;
            }
            self.nm(i).op = NOOP.into();
            self.nm(i + 1).op = NOOP.into();
            if node.inputs.len() == 2 {
                self.dec(&node.inputs[1], 1);
            }
            self.dec(&node.outputs[0], 1);
            self.dec(&node2.outputs[0], 1);
            if node3.inputs.len() == 2 {
                self.dec(&node3.inputs[1], 1);
            }
            self.bpop(&node.outputs[0]);
            self.bpop(&node2.outputs[0]);
            let m3 = self.nm(j3);
            m3.inputs[0] = node.inputs[0].clone();
            if reorg {
                m3.op = "Reorg".into();
                m3.attrs.push(("stride".into(), Attr::Int(s[3])));
            } else {
                m3.op = "PixelShuffle".into();
                m3.attrs.push(("scale_factor".into(), Attr::Int(s[2])));
            }
            *red += 2;
        }
        Ok(())
    }

    fn fuse_expand_broadcast(&mut self, red: &mut i64) {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "Expand" || self.r(&node.outputs[0]) != 1 || i + 1 >= self.nc() {
                continue;
            }
            let node2 = self.n(i + 1).clone();
            if !matches!(node2.op.as_str(), "Add" | "Sub" | "Mul" | "Div" | "Min" | "Max") {
                continue;
            }
            if inp(&node2, 1) != node.outputs[0] && inp(&node2, 0) != node.outputs[0] {
                continue;
            }
            self.nm(i).op = NOOP.into();
            self.dec(&node.outputs[0], 1);
            if node.inputs.len() == 2 {
                self.dec(&node.inputs[1], 1);
            }
            self.bpop(&node.outputs[0]);
            let m2 = self.nm(i + 1);
            if m2.inputs[0] == node.outputs[0] {
                m2.inputs[0] = node.inputs[0].clone();
            } else {
                m2.inputs[1] = node.inputs[0].clone();
            }
            *red += 1;
        }
    }

    fn fuse_binaryop_with_scalar(&mut self) -> Result<()> {
        const OPS: [&str; 7] = ["Add", "Sub", "Mul", "Div", "Min", "Max", "Pow"];
        for first in [true, false] {
            let k = if first { 0 } else { 1 };
            for i in 0..self.nc() {
                let node = self.n(i).clone();
                if !OPS.contains(&node.op.as_str()) {
                    continue;
                }
                let name = node.inputs.get(k).cloned().ok_or_else(|| anyhow!("list index out of range"))?;
                let Some(b) = self.scalar(&name)? else { continue };
                self.dec(&name, 1);
                let other = node.inputs.get(1 - k).cloned().ok_or_else(|| anyhow!("list index out of range"))?;
                let m = self.nm(i);
                if first {
                    if m.op == "Sub" {
                        m.op = "RSub".into();
                    } else if m.op == "Div" {
                        m.op = "RDiv".into();
                    }
                }
                m.inputs = vec![other];
                m.attrs.push(("with_scalar".into(), Attr::Int(1)));
                m.attrs.push(("b".into(), Attr::Float(b.f() as f32)));
            }
        }
        Ok(())
    }

    fn fuse_rewrite_gather(&mut self) -> Result<()> {
        for i in 0..self.nc() {
            let node = self.n(i).clone();
            if node.op != "Gather" {
                continue;
            }
            let indices = self.wt(&inp(&node, 1))?.ai()?;
            if indices.len() != 1 {
                continue;
            }
            self.dec(&node.inputs[1], 1);
            let axis = ga_i(&node, "axis", 1);
            let m = self.nm(i);
            m.inputs = vec![node.inputs[0].clone()];
            m.op = "Crop".into();
            // sic: set_node_attr_ai stores the values as floats, so they read back empty
            m.attrs = vec![
                ("starts".into(), Attr::Floats(vec![indices[0] as f32])),
                ("ends".into(), Attr::Floats(vec![(indices[0] + 1) as f32])),
                ("axis".into(), Attr::Floats(vec![axis as f32])),
            ];
        }
        Ok(())
    }
}

fn put(l: &mut Layer, pid: i64, v: PV) -> Result<()> {
    ensure!(has_param(&l.op, pid), "Op {} does not have param {pid}, please report", l.op);
    l.params.put(pid, v);
    Ok(())
}

fn ints(v: &[i64]) -> PV {
    PV::L(v.iter().map(|&x| PV::I(x)).collect())
}

/// `[n, *values]` with axes shifted past the batch dim (`a - 1 if a > 0 else a`).
fn axes_list(axes: &[i64]) -> PV {
    let mut v = vec![axes.len() as i64];
    v.extend(axes.iter().map(|&a| if a > 0 { a - 1 } else { a }));
    ints(&v)
}

/// Python's `assert np.all(axes != 0 and axes <= hi and axes >= lo)` (ambiguous for >1 axes).
fn check_axes_and(axes: &[i64], hi: i64, lo: i64, what: &str) -> Result<()> {
    ensure!(axes.len() <= 1, "The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()");
    ensure!(axes.iter().all(|&a| a != 0 && a <= hi && a >= lo), "Unsupported {what} axes {}", np_repr(axes));
    Ok(())
}

/// Convert ONNX model bytes (already optimized) to an NCNN model.
pub fn convert(bytes: &[u8], is_fp16: bool) -> Result<Model> {
    let om = OnnxModel::parse(bytes)?;
    let mut c = Conv {
        order: (0..om.nodes.len()).collect(),
        nodes: om.nodes.clone(),
        w: om.inits.iter().map(|t| (t.name.clone(), Rc::new(RefCell::new(Wt::from(t))))).collect(),
        producers: om.all_inputs.iter().cloned().collect(),
        refs: HashMap::new(),
        blobs: HashSet::new(),
    };
    let nc = c.nc();
    let qtag: &[u8] = if is_fp16 { &DTYPE_FP16 } else { &DTYPE_FP32 };

    // topological sort of the working list (sic: swap index counts from i + 1)
    let mut i = 0;
    let mut guard = 0usize;
    while i < nc {
        guard += 1;
        ensure!(guard < nc * nc + 1000, "ONNX graph could not be sorted");
        let node = c.n(i).clone();
        let missing = node.inputs.iter().find(|n| !n.is_empty() && !c.producers.contains(*n) && !c.w.contains_key(*n)).cloned();
        let Some(missing) = missing else {
            for o in node.outputs.iter().filter(|o| !o.is_empty()) {
                c.producers.insert(o.clone());
            }
            i += 1;
            continue;
        };
        let k = (0..nc).find(|&k| c.n(k).outputs.contains(&missing)).ok_or_else(|| anyhow!("Cannot find node that produces {missing}, which is required by node {i} ({}).", node.name))?;
        let j = k + i + 1;
        ensure!(j < nc, "list index out of range");
        c.order.swap(i, j);
    }

    for k in 0..nc {
        let node = &mut c.nodes[k];
        if node.name.is_empty() {
            node.name = out(node, 0);
        }
        let node = node.clone();
        if node.op == "Constant" {
            let t = match ga(&node, "value") {
                Some(Attr::Tensor(t)) => Wt::from(t),
                _ => Wt::empty(),
            };
            c.w.insert(out(&node, 0), Rc::new(RefCell::new(t)));
        }
        for n in &node.inputs {
            c.blobs.insert(n.clone());
            *c.refs.entry(n.clone()).or_insert(0) += 1;
        }
        if node.op == "Dropout" {
            c.blobs.insert(out(&node, 0));
            c.refs.insert(out(&node, 0), 0);
            continue;
        }
        for o in &node.outputs {
            c.blobs.insert(o.clone());
            c.refs.insert(o.clone(), 0);
        }
    }
    let mut input_node_count = 0;
    for n in &om.all_inputs {
        if !c.w.contains_key(n) {
            c.blobs.insert(n.clone());
            input_node_count += 1;
        }
    }

    let mut red = 0i64;
    c.fuse_weight_reshape(&mut red)?;
    c.fuse_weight_transpose(&mut red);
    c.fuse_shufflechannel(&mut red)?;
    // fuse_shufflechannel_split and fuse_hardsigmoid never fire in Python (their checks always `continue`)
    c.fuse_hardswish(&mut red)?;
    c.fuse_swish(&mut red);
    c.fuse_batchnorm1d_squeeze_unsqueeze(&mut red);
    c.fuse_unsqueeze_prelu(&mut red);
    c.fuse_normalize(&mut red)?;
    c.fuse_groupnorm(&mut red)?;
    c.fuse_layernorm(&mut red)?;
    c.fuse_flatten(&mut red)?;
    c.fuse_shuffle6(&mut red, false)?;
    c.fuse_shuffle6(&mut red, true)?;
    c.fuse_expand_broadcast(&mut red);
    c.fuse_binaryop_with_scalar()?;
    c.fuse_rewrite_gather()?;

    // weights consumed as layer parameters are not blobs
    for k in 0..nc {
        let node = c.nodes[k].clone();
        let n = node.inputs.len();
        let i = |k: usize| inp(&node, k);
        let mut decs: Vec<String> = vec![];
        match node.op.as_str() {
            "BatchNormalization" => decs.extend((1..5).map(i)),
            "BiasGelu" => decs.push(i(1)),
            "Clip" if n == 3 => decs.extend([i(1), i(2)]),
            "Conv" | "ConvTranspose" => {
                decs.push(i(1));
                if n == 3 {
                    decs.push(i(2));
                }
            }
            "EmbedLayerNormalization" => decs.extend((1..7).map(i)),
            "Gemm" => {
                if ga_f(&node, "alpha", 1.0) == 1.0 && ga_f(&node, "beta", 1.0) == 1.0 && ga_i(&node, "transA", 0) == 0 && ga_i(&node, "transB", 0) == 1 {
                    decs.extend([i(1), i(2)]);
                }
            }
            "GroupNorm" | "LayerNorm" if ga_i(&node, "affine", 1) != 0 => decs.extend([i(1), i(2)]),
            "GRU" | "LSTM" | "RNN" => decs.extend(node.inputs.iter().cloned()),
            "InstanceNormalization" => decs.extend([i(1), i(2)]),
            "MatMul" if c.w.get(&i(1)).is_some_and(|w| w.borrow().dims.len() == 2) => decs.push(i(1)),
            "MultiHeadAttention" => {
                if n == 5 {
                    decs.extend((1..5).map(i));
                } else {
                    decs.extend((3..11).map(i));
                }
            }
            "Pad" | "Reshape" | "Upsample" | "adaptive_avg_pool2d" | "adaptive_max_pool2d" if n >= 2 => decs.push(i(1)),
            "PRelu" => decs.push(i(1)),
            "Resize" => {
                decs.push(i(1));
                if n != 2 {
                    decs.push(i(2));
                    if n >= 4 {
                        decs.push(i(3));
                    }
                }
            }
            "SkipLayerNormalization" => decs.extend((2..5).map(i)),
            "Slice" if n >= 2 => {
                decs.extend([i(1), i(2)]);
                if n >= 4 {
                    decs.push(i(3));
                }
                if n >= 5 {
                    decs.push(i(4));
                }
            }
            _ => {}
        }
        for d in decs {
            c.dec(&d, 1);
        }
    }

    let mut zero_ref = 0i64;
    let names: Vec<String> = c.w.keys().cloned().collect();
    for n in &names {
        c.blobs.insert(n.clone());
        let r = *c.refs.get(n).ok_or_else(|| anyhow!("KeyError: '{n}'"))?;
        if r == 0 {
            zero_ref += 1;
        }
    }
    let const_count = c.nodes.iter().filter(|n| n.op == "Constant").count() as i64;
    c.blobs.remove("");
    c.refs.remove("");
    let mut split_layers = 0i64;
    let mut split_blobs = 0i64;
    let mut split_ref: HashMap<String, i64> = HashMap::new();
    for (k, &v) in &c.refs {
        if v > 1 {
            split_layers += 1;
            split_blobs += v;
            split_ref.insert(k.clone(), v);
        }
    }
    let mut m = Model {
        node_count: nc as i64 - const_count + c.w.len() as i64 - zero_ref - red + input_node_count + split_layers,
        blob_count: c.blobs.len() as i64 - zero_ref + split_blobs,
        layers: vec![],
        bin_length: 0,
    };
    let split = |name: &str, lname: String, count: i64| -> Layer {
        Layer::new("Split", &lname, 1, count as usize, vec![name.to_string()], (0..count).map(|j| format!("{name}_splitncnn_{j}")).collect())
    };
    for (i, name) in om.all_inputs.iter().enumerate() {
        if !c.w.contains_key(name) {
            m.layers.push(Layer::new("Input", name, 0, 1, vec![], vec![name.clone()]));
            let r = c.r(name);
            if r > 1 {
                m.layers.push(split(name, format!("splitncnn_input{i}"), r));
            }
        }
    }

    let mut internal_split = 0;
    for k in 0..nc {
        let node = c.nodes[k].clone();
        let op = node.op.as_str();
        if op == NOOP {
            continue;
        }
        let name = if node.name.is_empty() { out(&node, 0) } else { node.name.clone() };
        let is_dead_weight = |n: &str| c.w.contains_key(n) && c.r(n) == 0;
        let input_size = node.inputs.iter().filter(|n| !n.is_empty() && !is_dead_weight(n)).count();
        let mut output_size = node.outputs.len();
        let lop = match op {
            "Abs" | "Acos" | "Asin" | "Atan" | "Ceil" | "Cos" | "Exp" | "Floor" | "Log" | "Neg" | "Reciprocal" | "Sin" | "Sqrt" | "Tan" | "Tanh" => "UnaryOp",
            "Add" | "Div" | "Max" | "Min" | "Mul" | "Pow" | "RDiv" | "RSub" | "Sub" => "BinaryOp",
            "AveragePool" | "MaxPool" => {
                if ga_ai(&node, "kernel_shape").len() == 1 {
                    "Pooling1D"
                } else {
                    "Pooling"
                }
            }
            "BatchNormalization" => "BatchNorm",
            "BiasGelu" => "BiasGelu",
            "Clip" => "Clip",
            "Concat" => "Concat",
            "Constant" => continue,
            "Conv" => {
                if ga_ai(&node, "kernel_shape").len() == 1 {
                    "Convolution1D"
                } else if ga_i(&node, "group", 1) > 1 {
                    "ConvolutionDepthWise"
                } else {
                    "Convolution"
                }
            }
            "ConvTranspose" => {
                if ga_i(&node, "group", 1) > 1 {
                    "DeconvolutionDepthWise"
                } else {
                    "Deconvolution"
                }
            }
            "Crop" | "Slice" => "Crop",
            "DepthToSpace" | "PixelShuffle" => "PixelShuffle",
            "Dropout" => {
                output_size = 1;
                "Dropout"
            }
            "Elu" => "ELU",
            "EmbedLayerNormalization" => "EmbedLayerNormalization",
            "Flatten" => "Flatten",
            "Gelu" => "GELU",
            "Gemm" => {
                if ga_f(&node, "alpha", 1.0) == 1.0 && ga_f(&node, "beta", 1.0) == 1.0 && ga_i(&node, "transA", 0) == 0 && ga_i(&node, "transB", 0) == 1 {
                    "InnerProduct"
                } else {
                    "Gemm"
                }
            }
            "GlobalAveragePool" | "GlobalMaxPool" | "adaptive_avg_pool2d" | "adaptive_max_pool2d" => "Pooling",
            "GroupNorm" => "GroupNorm",
            "GRU" => "GRU",
            "HardSigmoid" => "HardSigmoid",
            "HardSwish" => "HardSwish",
            "ImageScaler" => "Scale",
            "InstanceNormalization" => "InstanceNorm",
            "LayerNorm" => "LayerNorm",
            "LeakyRelu" | "Relu" => "ReLU",
            "LRN" => "LRN",
            "LSTM" => "LSTM",
            "MatMul" => {
                if c.w.get(&inp(&node, 1)).is_some_and(|w| w.borrow().dims.len() == 2) {
                    "InnerProduct"
                } else {
                    "Gemm"
                }
            }
            "MultiHeadAttention" => "MultiHeadAttention",
            "Normalize" => "Normalize",
            "Pad" => "Padding",
            "PRelu" => "PReLU",
            "ReduceMax" | "ReduceMin" | "ReduceMean" | "ReduceProd" | "ReduceSum" | "ReduceSumSquare" | "ReduceL1" | "ReduceL2" | "ReduceLogSum" | "ReduceLogSumExp" => "Reduction",
            "Reorg" => "Reorg",
            "Reshape" => "Reshape",
            "RNN" => "RNN",
            "ShuffleChannel" => "ShuffleChannel",
            "Sigmoid" => "Sigmoid",
            "SkipLayerNormalization" => "SkipLayerNormalization",
            "Softmax" => "Softmax",
            "Softplus" => "Softplus",
            "Split" => "Slice",
            "Squeeze" => "Squeeze",
            "Sum" => "Eltwise",
            "Swish" => "Swish",
            "Transpose" => "Permute",
            "Upsample" | "Resize" => "Interp",
            "Unsqueeze" => "ExpandDims",
            _ => bail!("{op} not currently supported by NCNN."),
        };
        let mut l = Layer::new(lop, &name, input_size, output_size, vec![], vec![]);
        for n in &node.inputs {
            if n.is_empty() || is_dead_weight(n) {
                continue;
            }
            let mut n = n.clone();
            if let Some(r) = split_ref.get_mut(&n) {
                *r -= 1;
                n = format!("{n}_splitncnn_{r}");
            }
            l.inputs.push(n);
        }
        for o in 0..output_size {
            l.outputs.push(out(&node, o));
        }
        let wt = |n: &str| c.wt(n);
        let unary = |l: &mut Layer, v: i64| put(l, 0, PV::I(v));
        match op {
            "Abs" => unary(&mut l, 0)?,
            "Acos" => unary(&mut l, 13)?,
            _ if lop == "BinaryOp" => {
                let t = match op {
                    "Add" => 0,
                    "Div" => 3,
                    "Max" => 4,
                    "Min" => 5,
                    "Mul" => 2,
                    "Pow" => 6,
                    "RDiv" => 8,
                    "RSub" => 7,
                    _ => 1,
                };
                put(&mut l, 0, PV::I(t))?;
                let ws = ga_i(&node, "with_scalar", 0);
                let b = ga_f(&node, "b", 0.0);
                if ws != 0 {
                    put(&mut l, 1, PV::I(ws))?;
                    put(&mut l, 2, PV::F(b))?;
                }
            }
            "Asin" => unary(&mut l, 12)?,
            "Atan" => unary(&mut l, 14)?,
            "AveragePool" | "MaxPool" => {
                let auto_pad = ga_s(&node, "auto_pad");
                let ceil = ga_i(&node, "ceil_mode", 0);
                let (ks, st, pads) = (ga_ai(&node, "kernel_shape"), ga_ai(&node, "strides"), ga_ai(&node, "pads"));
                let pool = (op == "AveragePool") as i64;
                let pad_mode = if ceil == 1 {
                    0
                } else if auto_pad == "SAME_UPPER" {
                    2
                } else if auto_pad == "SAME_LOWER" {
                    3
                } else {
                    1
                };
                put(&mut l, 0, PV::I(pool))?;
                pair(&mut l, &ks, 1, 11)?;
                pair(&mut l, &st, 2, 12)?;
                match pads.len() {
                    1 => put(&mut l, 3, PV::I(pads[0]))?,
                    2 => {
                        put(&mut l, 3, PV::I(pads[1]))?;
                        put(&mut l, 13, PV::I(pads[0]))?;
                    }
                    4 => {
                        put(&mut l, 3, PV::I(pads[1]))?;
                        put(&mut l, 13, PV::I(pads[0]))?;
                        put(&mut l, 14, PV::I(pads[3]))?;
                        put(&mut l, 15, PV::I(pads[2]))?;
                    }
                    _ => {}
                }
                put(&mut l, 5, PV::I(pad_mode))?;
                if pool != 0 {
                    put(&mut l, 6, PV::I(ga_i(&node, "count_include_pad", 0)))?;
                }
            }
            "BatchNormalization" => {
                let eps = ga_f(&node, "epsilon", 0.00001);
                let (scale, b, mean, var) = (wt(&inp(&node, 1))?, wt(&inp(&node, 2))?, wt(&inp(&node, 3))?, wt(&inp(&node, 4))?);
                let channels = scale.size();
                put(&mut l, 0, PV::I(channels))?;
                l.add_weight("slope", scale.weight(&[]));
                l.add_weight("mean", mean.weight(&[]));
                let v = var.f32s();
                ensure!(channels as usize <= v.len(), "index out of bounds");
                let ve: Vec<f32> = (0..channels as usize).map(|k| (v[k] as f64 + eps) as f32).collect();
                l.add_weight("variance", Weight::f32(vec![ve.len()], ve));
                l.add_weight("bias", b.weight(&[]));
            }
            "BiasGelu" => {
                let b = wt(&inp(&node, 1))?;
                put(&mut l, 0, PV::I(b.size()))?;
                l.add_weight("bias", b.weight(&[]));
            }
            "Ceil" => unary(&mut l, 3)?,
            "Clip" => {
                let (lo, hi) = if node.inputs.len() == 1 {
                    (PV::F(ga_f(&node, "min", -F64MAX)), PV::F(ga_f(&node, "max", F64MAX)))
                } else {
                    let g = |k: usize, d: f64| -> Result<PV> {
                        let n = node.inputs.get(k).ok_or_else(|| anyhow!("list index out of range"))?;
                        if c.w.contains_key(n) { wt(n)?.first() } else { Ok(PV::F(d)) }
                    };
                    (g(1, -F64MAX)?, g(2, F64MAX)?)
                };
                put(&mut l, 0, lo)?;
                put(&mut l, 1, hi)?;
            }
            "Concat" => {
                let axis = ga_i(&node, "axis", 1);
                put(&mut l, 0, PV::I(if axis > 0 { axis - 1 } else { axis }))?;
            }
            "Conv" | "ConvTranspose" => {
                let w = wt(&inp(&node, 1))?;
                let has_bias = (node.inputs.len() == 3) as i64;
                let auto_pad = ga_s(&node, "auto_pad");
                let (ks, dil, st, pads) = (ga_ai(&node, "kernel_shape"), ga_ai(&node, "dilations"), ga_ai(&node, "strides"), ga_ai(&node, "pads"));
                let group = ga_i(&node, "group", 1);
                let dim = |k: usize| w.dims.get(k).copied().ok_or_else(|| anyhow!("index out of range"));
                let num_filter = if op == "Conv" { dim(0)? } else { dim(1)? * group };
                put(&mut l, 0, PV::I(num_filter))?;
                pair(&mut l, &ks, 1, 11)?;
                pair(&mut l, &dil, 2, 12)?;
                pair(&mut l, &st, 3, 13)?;
                if auto_pad == "SAME_UPPER" {
                    put(&mut l, 4, PV::I(-233))?;
                } else if auto_pad == "SAME_LOWER" {
                    put(&mut l, 4, PV::I(-234))?;
                } else {
                    match pads.len() {
                        1 => put(&mut l, 4, PV::I(pads[0]))?,
                        2 => {
                            put(&mut l, 4, PV::I(pads[1]))?;
                            put(&mut l, 14, PV::I(pads[0]))?;
                        }
                        4 => {
                            put(&mut l, 4, PV::I(pads[1]))?;
                            put(&mut l, 14, PV::I(pads[0]))?;
                            put(&mut l, 15, PV::I(pads[3]))?;
                            put(&mut l, 16, PV::I(pads[2]))?;
                        }
                        _ => {}
                    }
                }
                if op == "Conv" {
                    put(&mut l, 5, PV::I(has_bias))?;
                    put(&mut l, 6, PV::I(w.size()))?;
                    if group > 1 {
                        put(&mut l, 7, PV::I(group))?;
                    }
                    l.add_weight("weight", w.weight(qtag));
                } else {
                    let op_ = ga_ai(&node, "output_padding");
                    let os = ga_ai(&node, "output_shape");
                    pair(&mut l, &op_, 18, 19)?;
                    // sic: `elif output_shape == 2` compares the array, so only one value is ever used
                    ensure!(os.len() <= 1 || os.len() == 0, "The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()");
                    if os.len() == 1 {
                        put(&mut l, 20, PV::I(os[0]))?;
                    }
                    put(&mut l, 5, PV::I(has_bias))?;
                    put(&mut l, 6, PV::I(w.size()))?;
                    if group > 1 {
                        put(&mut l, 7, PV::I(group))?;
                    }
                    // weight.swapaxes(0, 1)
                    let mut ww = w.weight(qtag);
                    ensure!(ww.shape.len() >= 2, "axis2: axis 1 is out of bounds");
                    let (a, b) = (ww.shape[0], ww.shape[1]);
                    let rest: usize = ww.shape[2..].iter().product();
                    let mut d = vec![0f32; ww.data.len()];
                    for x in 0..a {
                        for y in 0..b {
                            let (src, dst) = ((x * b + y) * rest, (y * a + x) * rest);
                            d[dst..dst + rest].copy_from_slice(&ww.data[src..src + rest]);
                        }
                    }
                    ww.data = d;
                    ww.shape.swap(0, 1);
                    l.add_weight("weight", ww);
                }
                if has_bias != 0 {
                    l.add_weight("bias", wt(&inp(&node, 2))?.weight(&[]));
                }
            }
            "Cos" => unary(&mut l, 10)?,
            "Crop" => {
                put(&mut l, 9, axes_raw(&ga_ai(&node, "starts")))?;
                put(&mut l, 10, axes_raw(&ga_ai(&node, "ends")))?;
                put(&mut l, 11, axes_raw(&ga_ai(&node, "axis")))?;
            }
            "DepthToSpace" => {
                put(&mut l, 0, PV::I(ga_i(&node, "blocksize", 1)))?;
                match ga_s(&node, "mode").as_str() {
                    "CRD" => put(&mut l, 1, PV::I(0))?,
                    "DCR" => put(&mut l, 1, PV::I(1))?,
                    _ => {}
                }
            }
            "Dropout" => {}
            "Elu" => put(&mut l, 0, PV::F(ga_f(&node, "alpha", 1.0)))?,
            "EmbedLayerNormalization" => {
                let (words, positions, w, b) = (wt(&inp(&node, 2))?, wt(&inp(&node, 3))?, wt(&inp(&node, 5))?, wt(&inp(&node, 6))?);
                put(&mut l, 0, PV::I(b.size()))?;
                put(&mut l, 1, PV::I(words.size()))?;
                put(&mut l, 2, PV::I(positions.size()))?;
                l.add_weight("words", words.weight(&DTYPE_FP32));
                l.add_weight("positions", positions.weight(&DTYPE_FP32));
                l.add_weight("weight", w.weight(qtag));
                l.add_weight("bias", b.weight(&[]));
            }
            "Exp" => unary(&mut l, 7)?,
            "Flatten" => {
                let axis = ga_i(&node, "axis", 1);
                ensure!(axis == 1, "Unsupported Flatten axis {axis}.");
            }
            "Floor" => unary(&mut l, 2)?,
            "Gelu" => put(&mut l, 0, PV::I(1))?,
            "Gemm" => {
                let (alpha, beta) = (ga_f(&node, "alpha", 1.0), ga_f(&node, "beta", 1.0));
                let (ta, tb) = (ga_i(&node, "transA", 0), ga_i(&node, "transB", 0));
                if alpha == 1.0 && beta == 1.0 && ta == 0 && tb == 1 {
                    let (b, cc) = (wt(&inp(&node, 1))?, wt(&inp(&node, 2))?);
                    put(&mut l, 0, PV::I(cc.size()))?;
                    put(&mut l, 1, PV::I(1))?;
                    put(&mut l, 2, PV::I(b.size()))?;
                    l.add_weight("B", b.weight(qtag));
                    l.add_weight("C", cc.weight(&[]));
                } else {
                    put(&mut l, 0, PV::F(alpha))?;
                    put(&mut l, 1, PV::F(beta))?;
                    put(&mut l, 2, PV::I(ta))?;
                    put(&mut l, 3, PV::I(tb))?;
                }
            }
            "GlobalAveragePool" | "GlobalMaxPool" => {
                put(&mut l, 0, PV::I((op == "GlobalAveragePool") as i64))?;
                put(&mut l, 4, PV::I(1))?;
            }
            "adaptive_avg_pool2d" | "adaptive_max_pool2d" => {
                let os = wt(&inp(&node, 1))?.ai()?;
                put(&mut l, 0, PV::I((op == "adaptive_avg_pool2d") as i64))?;
                put(&mut l, 7, PV::I(1))?;
                if os.len() == 1 {
                    put(&mut l, 8, PV::I(os[0]))?;
                } else if os.len() == 2 {
                    put(&mut l, 8, PV::I(os[1]))?;
                    put(&mut l, 18, PV::I(os[0]))?;
                }
            }
            "GroupNorm" => {
                let groups = ga_i(&node, "groups", 1);
                let channels = ga_i(&node, "channels", 1);
                let eps = ga_f(&node, "epsilon", 0.00001);
                let mut affine = ga_i(&node, "affine", 1);
                if affine != 0 {
                    let (s, b) = (wt(&inp(&node, 1))?.af(), wt(&inp(&node, 2))?.af());
                    let ch = (channels.max(0) as usize).min(s.len());
                    let chb = (channels.max(0) as usize).min(b.len());
                    affine = if s.len() == 1 && s[0] == 1.0 && b.len() == 1 && b[0] == 0.0 {
                        0
                    } else {
                        (s[..ch].iter().any(|&v| v != 1.0) || b[..chb].iter().any(|&v| v != 0.0)) as i64
                    };
                }
                put(&mut l, 0, PV::I(groups))?;
                put(&mut l, 1, PV::I(channels))?;
                put(&mut l, 2, PV::F(eps))?;
                put(&mut l, 3, PV::I(affine))?;
                if affine != 0 {
                    l.add_weight("scale", wt(&inp(&node, 1))?.weight(&[]));
                    l.add_weight("bias", wt(&inp(&node, 2))?.weight(&[]));
                }
            }
            "GRU" => bail!("GRU not implemented yet, please report issue with model used"),
            "HardSigmoid" => {
                put(&mut l, 0, PV::F(ga_f(&node, "alpha", 0.2)))?;
                put(&mut l, 1, PV::F(ga_f(&node, "beta", 0.5)))?;
            }
            "ImageScaler" => {
                let bias = ga_af(&node, "bias");
                let scale = ga_f(&node, "scale", 1.0) as f32;
                put(&mut l, 0, PV::I(bias.len() as i64))?;
                put(&mut l, 1, PV::I(1))?;
                l.add_weight("scale", Weight::f32(vec![3], vec![scale; 3]));
                l.add_weight("bias", Weight::f32(vec![bias.len()], bias));
            }
            "InstanceNormalization" => {
                let eps = ga_f(&node, "epsilon", 0.00001);
                let (s, b) = (wt(&inp(&node, 1))?.af(), wt(&inp(&node, 2))?.af());
                let channels = s.len();
                let affine = (s.iter().any(|&v| v != 1.0) || b[..channels.min(b.len())].iter().any(|&v| v != 0.0)) as i64;
                put(&mut l, 0, PV::I(channels as i64))?;
                put(&mut l, 1, PV::F(eps))?;
                put(&mut l, 2, PV::I(affine))?;
                if affine != 0 {
                    l.add_weight("scale", wt(&inp(&node, 1))?.weight(&[]));
                    l.add_weight("bias", wt(&inp(&node, 2))?.weight(&[]));
                }
            }
            "LayerNorm" => {
                let eps = ga_f(&node, "epsilon", 0.00001);
                let mut affine = ga_i(&node, "affine", 1);
                if affine != 0 {
                    let (s, b) = (wt(&inp(&node, 1))?.af(), wt(&inp(&node, 2))?.af());
                    let n = s.len();
                    affine = (s.iter().any(|&v| v != 1.0) || b[..n.min(b.len())].iter().any(|&v| v != 0.0)) as i64;
                    if affine != 0 {
                        put(&mut l, 0, PV::I(n as i64))?;
                    }
                }
                put(&mut l, 1, PV::F(eps))?;
                put(&mut l, 2, PV::I(affine))?;
                if affine != 0 {
                    l.add_weight("scale", wt(&inp(&node, 1))?.weight(&[]));
                    l.add_weight("bias", wt(&inp(&node, 2))?.weight(&[]));
                }
            }
            "LeakyRelu" => put(&mut l, 0, PV::F(ga_f(&node, "alpha", 0.01)))?,
            "Log" => unary(&mut l, 8)?,
            "LRN" => {
                put(&mut l, 0, PV::I(0))?;
                put(&mut l, 1, PV::I(ga_i(&node, "size", 1)))?;
                put(&mut l, 2, PV::F(ga_f(&node, "alpha", 1.0)))?;
                put(&mut l, 3, PV::F(ga_f(&node, "beta", 0.5)))?;
                put(&mut l, 4, PV::F(ga_f(&node, "bias", 1.0)))?;
            }
            "LSTM" => bail!("LSTM not implemented yet, please report issue with model used"),
            "MatMul" => {
                if let Some(b) = c.w.get(&inp(&node, 1)) {
                    let b = b.borrow().clone();
                    put(&mut l, 0, PV::I(*b.dims.last().ok_or_else(|| anyhow!("index -1 is out of bounds"))?))?;
                    put(&mut l, 1, PV::I(0))?;
                    put(&mut l, 2, PV::I(b.size()))?;
                    let ww = b.weight(&DTYPE_FP32);
                    let (d, s) = reverse_axes(&ww.data, &ww.shape);
                    l.add_weight("bias", Weight { tag: DTYPE_FP32.to_vec(), fp16: false, shape: s, data: d });
                }
            }
            "MultiHeadAttention" => bail!("MultiHeadAttention not implemented, please report issue with model used"),
            "Neg" => unary(&mut l, 1)?,
            "Normalize" => {
                put(&mut l, 1, PV::I(1))?;
                put(&mut l, 2, PV::F(ga_f(&node, "eps", 0.0)))?;
                put(&mut l, 3, PV::I(1))?;
                put(&mut l, 9, PV::I(1))?;
                l.add_weight("scale", Weight::f32(vec![], vec![1.0]));
            }
            "Pad" => {
                let mode = ga_s(&node, "mode");
                let value = ga_f(&node, "value", 0.0);
                let pads = if node.inputs.len() == 1 { ga_ai(&node, "pads") } else { wt(&inp(&node, 1))?.ai()? };
                let ptype = match mode.as_str() {
                    "edge" => 1,
                    "reflect" => 2,
                    _ => 0,
                };
                let p = |k: usize| pads.get(k).copied().ok_or_else(|| anyhow!("index {k} is out of bounds for axis 0 with size {}", pads.len()));
                let (mut top, mut bottom, mut front, mut behind) = (0, 0, 0, 0);
                let (left, right);
                if pads.len() == 8 {
                    (top, bottom, left, right, front, behind) = (p(2)?, p(6)?, p(3)?, p(7)?, p(1)?, p(5)?);
                } else if pads.len() == 6 {
                    (top, bottom, left, right) = (p(1)?, p(4)?, p(2)?, p(5)?);
                } else {
                    (left, right) = (p(1)?, p(3)?);
                }
                for (k, v) in [(0, top), (1, bottom), (2, left), (3, right), (4, ptype), (5, value.trunc() as i64), (7, front), (8, behind)] {
                    put(&mut l, k, PV::I(v))?;
                }
            }
            "PixelShuffle" => put(&mut l, 0, PV::I(ga_i(&node, "scale_factor", 1)))?,
            "PRelu" => {
                let s = wt(&inp(&node, 1))?;
                put(&mut l, 0, PV::I(s.size()))?;
                l.add_weight("slope", s.weight(&[]));
            }
            "Reciprocal" => unary(&mut l, 15)?,
            _ if lop == "Reduction" => {
                let t = match op {
                    "ReduceSum" => 0,
                    "ReduceSumSquare" => 2,
                    "ReduceMean" => 3,
                    "ReduceMax" => 4,
                    "ReduceMin" => 5,
                    "ReduceProd" => 6,
                    "ReduceL1" => 7,
                    "ReduceL2" => 8,
                    "ReduceLogSum" => 9,
                    _ => 10,
                };
                put(&mut l, 0, PV::I(t))?;
                let axes = ga_ai(&node, "axes");
                let keepdims = ga_i(&node, "keepdims", 1);
                if !axes.is_empty() {
                    put(&mut l, 1, PV::I(0))?;
                    for &a in &axes {
                        ensure!(!(a == 0 || a > 4 || a < -3), "Unsupported axis {a} in Reduction");
                    }
                    put(&mut l, 3, axes_list(&axes))?;
                } else {
                    put(&mut l, 1, PV::I(1))?;
                }
                put(&mut l, 4, PV::I(keepdims))?;
                put(&mut l, 5, PV::I(1))?;
            }
            "Reorg" => put(&mut l, 0, PV::I(ga_i(&node, "stride", 1)))?,
            "Reshape" => {
                let s = if node.inputs.len() == 1 { ga_ai(&node, "shape") } else { wt(&inp(&node, 1))?.ai()? };
                match s.len() {
                    1 => put(&mut l, 0, PV::I(s[0]))?,
                    2 => put(&mut l, 0, PV::I(s[1]))?,
                    3 => {
                        put(&mut l, 0, PV::I(s[2]))?;
                        put(&mut l, 1, PV::I(s[1]))?;
                    }
                    4 => {
                        put(&mut l, 0, PV::I(s[3]))?;
                        put(&mut l, 1, PV::I(s[2]))?;
                        put(&mut l, 2, PV::I(s[1]))?;
                    }
                    5 => {
                        put(&mut l, 0, PV::I(s[3] * s[3]))?;
                        put(&mut l, 1, PV::I(s[2]))?;
                        put(&mut l, 2, PV::I(s[1]))?;
                    }
                    _ => {}
                }
            }
            "Resize" => {
                let mode = ga_s(&node, "mode");
                let align = ga_s(&node, "coordinate_transformation_mode");
                let (scales, sizes) = if node.inputs.len() == 2 {
                    (wt(&inp(&node, 1))?.af(), vec![])
                } else {
                    let sc = wt(&inp(&node, 2))?.af();
                    let sz = if node.inputs.len() >= 4 { wt(&inp(&node, 3))?.ai()? } else { vec![] };
                    (sc, sz)
                };
                let rt = match mode.as_str() {
                    "linear" => 2,
                    "cubic" => 3,
                    _ => 1,
                };
                ensure!(!(scales.is_empty() && sizes.is_empty()), "Unsupported Resize scales and sizes are all empty.");
                let (hs, ws) = match scales.len() {
                    2 => (1.0, scales[1] as f64),
                    3 => (scales[1] as f64, scales[2] as f64),
                    4 => {
                        ensure!(scales[1] == 1.0, "Unsupported Resize scales {scales:?}.");
                        (scales[2] as f64, scales[3] as f64)
                    }
                    _ => (1.0, 1.0),
                };
                let (oh, ow) = match sizes.len() {
                    2 => (0, sizes[1]),
                    3 => (sizes[1], sizes[2]),
                    4 => (sizes[2], sizes[3]),
                    _ => (0, 0),
                };
                put(&mut l, 0, PV::I(rt))?;
                put(&mut l, 1, PV::F(hs))?;
                put(&mut l, 2, PV::F(ws))?;
                put(&mut l, 3, PV::I(oh))?;
                put(&mut l, 4, PV::I(ow))?;
                put(&mut l, 6, PV::I((align == "align_corners") as i64))?;
            }
            "RNN" => {
                let (w, r, b) = (wt(&inp(&node, 1))?, wt(&inp(&node, 2))?, wt(&inp(&node, 3))?);
                let dir = match ga_s(&node, "direction").as_str() {
                    "reverse" => 1,
                    "bidirectional" => 2,
                    _ => 0,
                };
                put(&mut l, 0, PV::I(ga_i(&node, "hidden_size", 0)))?;
                put(&mut l, 1, PV::I(w.size()))?;
                put(&mut l, 2, PV::I(dir))?;
                l.add_weight("weight", w.weight(qtag));
                // np.sum(B, 1)
                let bw = b.weight(&[]);
                ensure!(bw.shape.len() >= 2, "axis 1 is out of bounds");
                let (d0, d1) = (bw.shape[0], bw.shape[1]);
                let rest: usize = bw.shape[2..].iter().product();
                let mut sum = vec![0f32; d0 * rest];
                for x in 0..d0 {
                    for y in 0..d1 {
                        for z in 0..rest {
                            sum[x * rest + z] += bw.data[(x * d1 + y) * rest + z];
                        }
                    }
                }
                let mut shape = vec![d0];
                shape.extend(&bw.shape[2..]);
                let mut sw = Weight { tag: qtag.to_vec(), fp16: is_fp16, shape, data: sum };
                sw.round();
                l.add_weight("bias", sw);
                l.add_weight("R", r.weight(qtag));
            }
            "ShuffleChannel" => {
                put(&mut l, 0, PV::I(ga_i(&node, "group", 1)))?;
                put(&mut l, 1, PV::I(ga_i(&node, "reverse", 0)))?;
            }
            "Sigmoid" | "Swish" => {}
            "Sin" => unary(&mut l, 9)?,
            "SkipLayerNormalization" => {
                let (w, b, b2) = (wt(&inp(&node, 2))?, wt(&inp(&node, 3))?, wt(&inp(&node, 4))?);
                put(&mut l, 0, PV::I(b.size()))?;
                l.add_weight("weight", w.weight(qtag));
                l.add_weight("bias1", b.weight(&DTYPE_FP32));
                l.add_weight("bias2", b2.weight(&DTYPE_FP32));
            }
            "Slice" => {
                let (starts, ends, axes, steps) = if node.inputs.len() == 1 {
                    (ga_ai(&node, "starts"), ga_ai(&node, "ends"), ga_ai(&node, "axes"), ga_ai(&node, "steps"))
                } else {
                    let ax = if node.inputs.len() >= 4 { wt(&inp(&node, 3))?.ai()? } else { vec![] };
                    let st = if node.inputs.len() >= 5 { wt(&inp(&node, 4))?.ai()? } else { vec![] };
                    (wt(&inp(&node, 1))?.ai()?, wt(&inp(&node, 2))?.ai()?, ax, st)
                };
                ensure!(steps.iter().all(|&s| s != 1), "Unsupported Slice step {}", np_repr(&steps));
                put(&mut l, 9, axes_raw(&starts))?;
                put(&mut l, 10, axes_raw(&ends))?;
                if !axes.is_empty() {
                    check_axes_and(&axes, 3, -3, "Slice")?;
                    put(&mut l, 11, axes_list(&axes))?;
                }
            }
            "Softmax" => {
                put(&mut l, 0, PV::I(ga_i(&node, "axis", 1) - 1))?;
                put(&mut l, 1, PV::I(1))?;
            }
            "Split" => {
                let axis = ga_i(&node, "axis", 0);
                let splits = ga_ai(&node, "split");
                ensure!(axis >= 1, "Unsupported axis {axis} in Split");
                let mut v = vec![output_size as i64];
                if !splits.is_empty() {
                    v.extend(&splits[..splits.len() - 1]);
                    v.push(-233);
                } else {
                    v.extend(std::iter::repeat_n(-233, output_size));
                }
                put(&mut l, 0, ints(&v))?;
                put(&mut l, 1, PV::I(axis - 1))?;
            }
            "Sqrt" => unary(&mut l, 5)?,
            "Squeeze" => {
                let axes = ga_ai(&node, "axes");
                if !axes.is_empty() {
                    check_axes_and(&axes, 4, -3, "Squeeze")?;
                    put(&mut l, 3, axes_list(&axes))?;
                } else {
                    put(&mut l, 0, PV::I(1))?;
                    put(&mut l, 1, PV::I(1))?;
                    put(&mut l, 2, PV::I(1))?;
                }
            }
            "Sum" => put(&mut l, 0, PV::I(1))?,
            "Tan" => unary(&mut l, 11)?,
            "Tanh" => unary(&mut l, 16)?,
            "Transpose" => {
                let p = ga_ai(&node, "perm");
                let t = match p.len() {
                    3 => {
                        if (p[1] == 1 && p[2] == 2) || (p[0] == 1 && p[1] == 0 && p[2] == 2) {
                            Some(0)
                        } else if (p[1] == 2 && p[2] == 1) || (p[0] == 2 && p[1] == 0 && p[2] == 1) {
                            Some(1)
                        } else {
                            None
                        }
                    }
                    4 => match (p[1], p[2], p[3]) {
                        (1, 2, 3) => Some(0),
                        (1, 3, 2) => Some(1),
                        (2, 1, 3) => Some(2),
                        (2, 3, 1) => Some(3),
                        (3, 1, 2) => Some(4),
                        (3, 2, 1) => Some(5),
                        _ => None,
                    },
                    5 => Some(match (p[1], p[2], p[3], p[4]) {
                        (1, 2, 3, 4) => 0,
                        (1, 3, 4, 2) => 1,
                        (2, 1, 3, 4) => 2,
                        (2, 3, 4, 1) => 3,
                        (3, 4, 1, 2) => 4,
                        (3, 4, 2, 1) => 5,
                        _ => bail!("Unsupported Transpose type {}", np_repr(&p)),
                    }),
                    _ => None,
                };
                if let Some(t) = t {
                    put(&mut l, 0, PV::I(t))?;
                }
            }
            "Upsample" => {
                let mode = ga_s(&node, "mode");
                let align = ga_s(&node, "coordinate_transformation_mode");
                let scales = if node.inputs.len() == 1 { ga_af(&node, "scales") } else { wt(&inp(&node, 1))?.af() };
                let rt = match mode.as_str() {
                    "bilinear" | "linear" => 2,
                    "trilinear" => bail!("Upsample does not support trilinear mode"),
                    _ => 1,
                };
                let (hs, ws) = match scales.len() {
                    2 => (1.0, scales[1] as f64),
                    3 => (scales[1] as f64, scales[2] as f64),
                    4 => {
                        ensure!(scales[1] == 1.0, "Unsupported Upsample scales {scales:?}");
                        (scales[2] as f64, scales[3] as f64)
                    }
                    _ => bail!("Unsupported Upsample scales {scales:?}"),
                };
                put(&mut l, 0, PV::I(rt))?;
                put(&mut l, 1, PV::F(hs))?;
                put(&mut l, 2, PV::F(ws))?;
                put(&mut l, 6, PV::I((align == "align_corners") as i64))?;
            }
            "Unsqueeze" => {
                let axes = ga_ai(&node, "axes");
                ensure!(axes.iter().all(|&a| a != 0 && a <= 4 && a >= -4), "Unsupported axes {} in Unsqueeze", np_repr(&axes));
                put(&mut l, 3, axes_list(&axes))?;
            }
            _ => {
                if let Some((an, a)) = node.attrs.first() {
                    let v = match a {
                        Attr::Float(f) => py_float(*f as f64),
                        Attr::Int(i) => i.to_string(),
                        Attr::Str(s) => format!("b'{s}'"),
                        Attr::Tensor(_) => "4".into(),
                        Attr::Floats(_) => "6".into(),
                        Attr::Ints(_) => "7".into(),
                        Attr::Strs(_) => "8".into(),
                        Attr::Other => "0".into(),
                    };
                    bail!("Op {op} does not exist yet; {an}={v}");
                }
            }
        }
        m.layers.push(l);
        for o in 0..output_size {
            let on = out(&node, o);
            if let Some(&r) = c.refs.get(&on)
                && r > 1
            {
                m.layers.push(split(&on, format!("splitncnn_{internal_split}"), r));
                internal_split += 1;
            }
        }
    }
    m.bin_length = m.bin().len();
    optimizer::optimize(&mut m)?;
    Ok(m)
}

/// Kernel/stride/dilation pairs: one value -> `a`, two values -> (`a` = w, `b` = h).
fn pair(l: &mut Layer, v: &[i64], a: i64, b: i64) -> Result<()> {
    match v.len() {
        1 => put(l, a, PV::I(v[0])),
        2 => {
            put(l, a, PV::I(v[1]))?;
            put(l, b, PV::I(v[0]))
        }
        _ => Ok(()),
    }
}

/// `[n, *values]` without shifting.
fn axes_raw(v: &[i64]) -> PV {
    let mut o = vec![v.len() as i64];
    o.extend(v);
    ints(&o)
}
