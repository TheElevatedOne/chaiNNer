//! A semantics-preserving subset of onnxoptimizer's fuse-and-elimination
//! passes, on the lossless protobuf tree: constants to initializers, identity
//! and dropout elimination, BatchNormalization folded into Conv, dead nodes and
//! unused initializers removed. The result computes the same function as
//! onnxoptimizer's output, but the graph is not byte-identical to it.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, anyhow};

use super::proto::{Data, Field, Msg, TensorP, dt, f};

/// Encode a float tensor as a TensorProto (raw data).
pub fn float_tensor(name: &str, dims: &[usize], v: &[f32]) -> Msg {
    let mut m = Msg::default();
    for &d in dims {
        m.push_int(f::TENSOR_DIMS, d as i64);
    }
    m.push_int(f::TENSOR_TYPE, dt::FLOAT);
    m.push_bytes(f::TENSOR_NAME, name.as_bytes().to_vec());
    m.push_bytes(f::TENSOR_RAW, v.iter().flat_map(|x| x.to_le_bytes()).collect());
    m
}

fn set_strs(m: &mut Msg, n: u32, v: &[String]) {
    // keep the position of the first occurrence
    let pos = m.fields.iter().position(|(k, _)| *k == n).unwrap_or(m.fields.len());
    m.remove(n);
    for (i, s) in v.iter().enumerate() {
        m.fields.insert((pos + i).min(m.fields.len()), (n, Field::Bytes(s.as_bytes().to_vec())));
    }
}

fn attr_tensor(node: &Msg) -> Result<Option<Msg>> {
    for a in node.msgs(f::NODE_ATTR)? {
        let name = a.str(1);
        match name.as_str() {
            "value" => return a.msg(5),
            "value_float" => return Ok(Some(float_tensor("", &[], &[a.float(2).unwrap_or(0.0)]))),
            "value_floats" => {
                let v = a.floats(7);
                return Ok(Some(float_tensor("", &[v.len()], &v)));
            }
            "value_int" | "value_ints" => {
                let v = if name == "value_int" { vec![a.int(3).unwrap_or(0)] } else { a.ints(8)? };
                let mut m = Msg::default();
                if name == "value_ints" {
                    m.push_int(f::TENSOR_DIMS, v.len() as i64);
                }
                m.push_int(f::TENSOR_TYPE, dt::INT64);
                m.push_bytes(f::TENSOR_RAW, v.iter().flat_map(|x| x.to_le_bytes()).collect());
                return Ok(Some(m));
            }
            _ => {}
        }
    }
    Ok(None)
}

pub fn optimize(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut model = Msg::parse(bytes)?;
    let mut g = model.msg(f::MODEL_GRAPH)?.ok_or_else(|| anyhow!("ONNX model has no graph"))?;
    let mut nodes = g.msgs(f::GRAPH_NODE)?;
    let mut inits = g.msgs(f::GRAPH_INIT)?;
    let outputs: HashSet<String> = g.msgs(f::GRAPH_OUTPUT)?.iter().map(|o| o.str(1)).collect();

    // extract_constant_to_initializer
    let mut keep = vec![];
    for n in nodes {
        if n.str(f::NODE_OP) == "Constant" && n.str(f::NODE_DOMAIN).is_empty() {
            let out = n.strs(f::NODE_OUTPUT).into_iter().next().unwrap_or_default();
            if let Some(mut t) = attr_tensor(&n)?
                && !outputs.contains(&out)
            {
                t.remove(f::TENSOR_NAME);
                t.push_bytes(f::TENSOR_NAME, out.into_bytes());
                inits.push(t);
                continue;
            }
        }
        keep.push(n);
    }
    nodes = keep;

    // eliminate_identity / eliminate_nop_dropout: rename uses of the output to the input
    let mut rename: HashMap<String, String> = HashMap::new();
    let mut keep = vec![];
    for n in nodes {
        let op = n.str(f::NODE_OP);
        let outs = n.strs(f::NODE_OUTPUT);
        let ins = n.strs(f::NODE_INPUT);
        let dropout_ok = op == "Dropout" && (outs.len() < 2 || outs[1].is_empty());
        if (op == "Identity" || dropout_ok) && !outputs.contains(&outs[0]) && !ins.is_empty() {
            let src = rename.get(&ins[0]).cloned().unwrap_or(ins[0].clone());
            rename.insert(outs[0].clone(), src);
            continue;
        }
        keep.push(n);
    }
    nodes = keep;
    for n in nodes.iter_mut() {
        let ins: Vec<String> = n.strs(f::NODE_INPUT).into_iter().map(|i| rename.get(&i).cloned().unwrap_or(i)).collect();
        set_strs(n, f::NODE_INPUT, &ins);
    }

    // fuse_bn_into_conv
    let users = |nodes: &[Msg], name: &str| nodes.iter().filter(|n| n.strs(f::NODE_INPUT).iter().any(|i| i == name)).count();
    let init_index: HashMap<String, usize> = inits.iter().enumerate().map(|(i, t)| (t.str(f::TENSOR_NAME), i)).collect();
    let get_f = |inits: &[Msg], name: &str| -> Option<(Vec<usize>, Vec<f32>)> {
        let t = TensorP::parse(&inits[*init_index.get(name)?]).ok()?;
        match t.data {
            Data::F(v) if t.dtype == dt::FLOAT => Some((t.dims, v)),
            _ => None,
        }
    };
    let mut i = 0;
    while i < nodes.len() {
        let n = &nodes[i];
        if n.str(f::NODE_OP) == "BatchNormalization" && n.strs(f::NODE_OUTPUT).len() == 1 {
            let bin = n.strs(f::NODE_INPUT);
            if let Some(ci) = nodes.iter().position(|c| c.str(f::NODE_OP) == "Conv" && c.strs(f::NODE_OUTPUT).first() == Some(&bin[0]))
                && users(&nodes, &bin[0]) == 1
                && !outputs.contains(&bin[0])
            {
                let eps = n.msgs(f::NODE_ATTR)?.iter().find(|a| a.str(1) == "epsilon").and_then(|a| a.float(2)).unwrap_or(1e-5);
                let cin = nodes[ci].strs(f::NODE_INPUT);
                let params: Option<Vec<(Vec<usize>, Vec<f32>)>> = bin[1..5].iter().map(|k| get_f(&inits, k)).collect();
                let w = get_f(&inits, &cin[1]);
                let b = cin.get(2).filter(|s| !s.is_empty()).map(|k| get_f(&inits, k));
                if let (Some(p), Some((wd, wv)), true) = (params, w, !matches!(b, Some(None))) {
                    let (scale, bias, mean, var) = (&p[0].1, &p[1].1, &p[2].1, &p[3].1);
                    let oc = wd[0];
                    let per = wv.len() / oc;
                    let mut nw = wv.clone();
                    let mut nb = vec![0f32; oc];
                    let ob = b.flatten().map(|x| x.1).unwrap_or(vec![0.0; oc]);
                    for o in 0..oc {
                        let s = scale[o] / (var[o] + eps).sqrt();
                        for k in 0..per {
                            nw[o * per + k] = wv[o * per + k] * s;
                        }
                        nb[o] = (ob[o] - mean[o]) * s + bias[o];
                    }
                    let out = n.strs(f::NODE_OUTPUT)[0].clone();
                    let (wn, bn) = (format!("{}_bnfused_w", cin[1]), format!("{out}_bnfused_b"));
                    inits.push(float_tensor(&wn, &wd, &nw));
                    inits.push(float_tensor(&bn, &[oc], &nb));
                    let conv = &mut nodes[ci];
                    set_strs(conv, f::NODE_INPUT, &[cin[0].clone(), wn, bn]);
                    set_strs(conv, f::NODE_OUTPUT, &[out]);
                    nodes.remove(i);
                    continue;
                }
            }
        }
        i += 1;
    }

    // eliminate_deadend
    loop {
        let used: HashSet<String> = nodes.iter().flat_map(|n| n.strs(f::NODE_INPUT)).collect();
        let before = nodes.len();
        nodes.retain(|n| n.strs(f::NODE_OUTPUT).iter().any(|o| !o.is_empty() && (used.contains(o) || outputs.contains(o))));
        if nodes.len() == before {
            break;
        }
    }

    // eliminate_unused_initializer (also from the graph inputs) and duplicates by name
    let used: HashSet<String> = nodes.iter().flat_map(|n| n.strs(f::NODE_INPUT)).chain(outputs.iter().cloned()).collect();
    let mut seen = HashSet::new();
    inits.retain(|t| {
        let n = t.str(f::TENSOR_NAME);
        used.contains(&n) && seen.insert(n)
    });
    let init_names: HashSet<String> = inits.iter().map(|t| t.str(f::TENSOR_NAME)).collect();
    let all_inits: HashSet<String> = g.msgs(f::GRAPH_INIT)?.iter().map(|t| t.str(f::TENSOR_NAME)).collect();
    let inputs: Vec<Msg> = g.msgs(f::GRAPH_INPUT)?.into_iter().filter(|i| !all_inits.contains(&i.str(1)) || init_names.contains(&i.str(1))).collect();

    // rebuild the graph: nodes, initializers and inputs replaced, everything else kept in order
    let mut fields = vec![];
    let mut placed = (false, false, false);
    for (k, v) in g.fields.drain(..) {
        match k {
            f::GRAPH_NODE if !placed.0 => {
                placed.0 = true;
                fields.extend(nodes.iter().map(|n| (f::GRAPH_NODE, Field::Bytes(n.encode()))));
            }
            f::GRAPH_INIT if !placed.1 => {
                placed.1 = true;
                fields.extend(inits.iter().map(|t| (f::GRAPH_INIT, Field::Bytes(t.encode()))));
            }
            f::GRAPH_INPUT if !placed.2 => {
                placed.2 = true;
                fields.extend(inputs.iter().map(|t| (f::GRAPH_INPUT, Field::Bytes(t.encode()))));
            }
            f::GRAPH_NODE | f::GRAPH_INIT | f::GRAPH_INPUT => {}
            _ => fields.push((k, v)),
        }
    }
    if !placed.1 {
        fields.extend(inits.iter().map(|t| (f::GRAPH_INIT, Field::Bytes(t.encode()))));
    }
    g.fields = fields;
    let gpos = model.fields.iter().position(|(k, _)| *k == f::MODEL_GRAPH).unwrap_or(0);
    model.fields[gpos] = (f::MODEL_GRAPH, Field::Bytes(g.encode()));
    Ok(model.encode())
}

/// Interpolate the initializers of two (optimized) models: `a * (1 - t) + b * t`,
/// written into model B. Initializers are paired in order, like Python's `zip`.
pub fn interpolate(a: &[u8], b: &[u8], amount: f64) -> Result<Vec<u8>> {
    let amount_b = (amount / 100.0) as f32;
    let amount_a = (1.0 - amount / 100.0) as f32;
    let ma = Msg::parse(a)?;
    let mut mb = Msg::parse(b)?;
    let ga = ma.msg(f::MODEL_GRAPH)?.ok_or_else(|| anyhow!("ONNX model has no graph"))?;
    let mut gb = mb.msg(f::MODEL_GRAPH)?.ok_or_else(|| anyhow!("ONNX model has no graph"))?;
    let (ia, ib) = (ga.msgs(f::GRAPH_INIT)?, gb.msgs(f::GRAPH_INIT)?);
    anyhow::ensure!(ia.len() == ib.len(), "Models must have same number of weights");
    for (k, (ta, tb)) in ia.iter().zip(&ib).enumerate() {
        let (pa, pb) = (TensorP::parse(ta)?, TensorP::parse(tb)?);
        anyhow::ensure!(pa.dims == pb.dims, "Weights must have same size and shape");
        let new = match (&pa.data, &pb.data) {
            (Data::F(x), Data::F(y)) => {
                let v: Vec<f32> = x.iter().zip(y).map(|(&p, &q)| p * amount_a + q * amount_b).collect();
                if pa.dtype == dt::FLOAT {
                    float_tensor(&pb.name, &pb.dims, &v)
                } else if pa.dtype == dt::FLOAT16 {
                    let mut m = Msg::default();
                    for &d in &pb.dims {
                        m.push_int(f::TENSOR_DIMS, d as i64);
                    }
                    m.push_int(f::TENSOR_TYPE, dt::FLOAT16);
                    m.push_bytes(f::TENSOR_NAME, pb.name.as_bytes().to_vec());
                    m.push_bytes(f::TENSOR_RAW, v.iter().flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes()).collect());
                    m
                } else {
                    tb.clone()
                }
            }
            (Data::I(x), Data::I(y)) if x != y => {
                let v: Vec<i64> = x.iter().zip(y).map(|(&p, &q)| (p as f64 * amount_a as f64 + q as f64 * amount_b as f64) as i64).collect();
                let mut m = Msg::default();
                for &d in &pb.dims {
                    m.push_int(f::TENSOR_DIMS, d as i64);
                }
                m.push_int(f::TENSOR_TYPE, dt::INT64);
                m.push_bytes(f::TENSOR_NAME, pb.name.as_bytes().to_vec());
                m.push_bytes(f::TENSOR_RAW, v.iter().flat_map(|x| x.to_le_bytes()).collect());
                m
            }
            _ => tb.clone(),
        };
        gb.set_nth_bytes(f::GRAPH_INIT, k, new.encode());
    }
    let gpos = mb.fields.iter().position(|(k, _)| *k == f::MODEL_GRAPH).unwrap_or(0);
    mb.fields[gpos] = (f::MODEL_GRAPH, Field::Bytes(gb.encode()));
    Ok(mb.encode())
}
