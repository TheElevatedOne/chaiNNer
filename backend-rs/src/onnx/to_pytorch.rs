//! ONNX → PyTorch: rebuild a state dict from an ONNX model's initializers.
//!
//! Exports from PyTorch keep the parameters' state-dict names (`body.0.weight`), and
//! chaiNNer's exports record parameters stored in another shape in the
//! `chainner_state_dict` metadata (and the state-dict tensors the graph doesn't hold
//! as unused initializers). Parameters torch left unnamed are named after their node's
//! module scope. The architecture is then detected from the state dict like for a `.pth` file.

use std::collections::HashMap;

use anyhow::{Result, bail};

use super::proto::{Data, Model, Msg};
use crate::ai::statedict::{RawTensor, StateDict};

const MODEL_METADATA: u32 = 14;

fn is_param_name(n: &str) -> bool {
    !n.is_empty() && !n.starts_with('/') && !n.contains(':') && !n.contains('/')
}

/// The state dict stored in an ONNX model (see the module docs).
pub fn state_dict(bytes: &[u8]) -> Result<StateDict> {
    let model = Model::parse(bytes)?;
    // chaiNNer's alias metadata: {"initializer": ["key", [shape]]}
    let mut alias: HashMap<String, (String, Vec<usize>, bool)> = HashMap::new();
    let raw = Msg::parse(bytes)?;
    for e in raw.msgs(MODEL_METADATA)? {
        if e.str(1) == crate::ai::export::STATE_DICT_META
            && let Ok(serde_json::Value::Object(m)) = serde_json::from_str::<serde_json::Value>(&e.str(2))
        {
            for (init, v) in m {
                if let (Some(k), Some(shape)) = (v.get(0).and_then(|k| k.as_str()), v.get(1).and_then(|s| s.as_array())) {
                    let t = v.get(2).and_then(|t| t.as_str()) == Some("T");
                    alias.insert(init, (k.to_string(), shape.iter().filter_map(|d| d.as_u64().map(|d| d as usize)).collect(), t));
                }
            }
        }
    }
    let floats = |d: &Data| -> Vec<f32> {
        match d {
            Data::F(v) => v.clone(),
            Data::I(v) => v.iter().map(|&x| x as f32).collect(),
        }
    };
    let mut sd = StateDict::default();
    let inits: HashMap<&str, _> = model.inits.iter().map(|t| (t.name.as_str(), t)).collect();
    for t in &model.inits {
        if !t.is_float() {
            continue;
        }
        if let Some((k, shape, tr)) = alias.get(&t.name) {
            let v = floats(&t.data);
            let v = if *tr && t.dims.len() == 2 { transpose(&v, t.dims[0], t.dims[1]) } else { v };
            sd.insert(k.clone(), RawTensor { shape: shape.clone(), data: v });
        } else if is_param_name(&t.name) {
            sd.insert(t.name.clone(), RawTensor { shape: t.dims.clone(), data: floats(&t.data) });
        }
    }
    // torch.onnx leaves some parameters unnamed (`onnx::PRelu_46`, a MatMul's Wᵀ), but
    // names the node after its module scope (`/body.1/PRelu`, `/blocks.0/attn/qkv/MatMul`)
    for n in &model.nodes {
        let param = match (n.op.as_str(), n.inputs.len()) {
            ("PRelu", 2) => Some((1, "weight", false)),
            ("MatMul", 2) => Some((1, "weight", true)),
            ("Conv" | "ConvTranspose", 2..) => Some((1, "weight", false)),
            _ => None,
        };
        let Some((idx, what, tr)) = param else { continue };
        let Some(w) = inits.get(n.inputs[idx].as_str()) else { continue };
        if !w.is_float() || is_param_name(&w.name) || alias.contains_key(&w.name) {
            continue;
        }
        let scope: Vec<&str> = n.name.trim_start_matches('/').split('/').collect();
        if scope.len() < 2 {
            continue;
        }
        let key = format!("{}.{what}", scope[..scope.len() - 1].join("."));
        if sd.contains(&key) {
            continue;
        }
        let v = floats(&w.data);
        let (shape, v) = match (tr, w.dims.len()) {
            (true, 2) => (vec![w.dims[1], w.dims[0]], transpose(&v, w.dims[0], w.dims[1])),
            (true, _) => continue,
            // PReLU slopes are stored as [C, 1, 1]
            _ if n.op == "PRelu" => (vec![v.len()], v),
            _ => (w.dims.clone(), v),
        };
        sd.insert(key, RawTensor { shape, data: v });
    }
    if sd.keys.is_empty() {
        bail!("The ONNX model has no named weights, so its PyTorch architecture can't be recovered (only models exported from PyTorch can be converted back).");
    }
    Ok(sd)
}

fn transpose(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0f32; v.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = v[r * cols + c];
        }
    }
    t
}
