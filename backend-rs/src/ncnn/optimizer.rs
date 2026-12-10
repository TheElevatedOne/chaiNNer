//! `nodes/impl/ncnn/optimizer.py`: the layer fusions/eliminations applied when an
//! NCNN model is loaded, ported pass by pass (including their quirks).

use anyhow::{Result, bail};

use super::model::{Layer, Model, PV, Weight};

const ADD: i64 = 0;
const SUB: i64 = 1;
const MUL: i64 = 2;
const DIV: i64 = 3;
const MAX: i64 = 4;
const MIN: i64 = 5;
const RSUB: i64 = 7;
const RDIV: i64 = 8;

/// Index of the first layer after `i` matching `pred`, or `None` (Python's for/else `j == len`).
fn find_after(m: &Model, i: usize, pred: impl Fn(&Layer) -> bool) -> Option<usize> {
    (i + 1..m.layers.len()).find(|&j| pred(&m.layers[j]))
}

/// Scale a conv-like weight per output channel (axis 0), as Python's
/// `weight * transpose(broadcast_to(b, weight.shape[::-1]), (3, 2, 1, 0))`,
/// which only works for 4-D weights.
fn scale_out(w: &mut Weight, b: &[f32]) -> Result<()> {
    if w.shape.len() != 4 || w.shape[0] != b.len() {
        bail!("operands could not be broadcast together (weight shape {:?})", w.shape);
    }
    let per = w.data.len() / w.shape[0];
    let r = |v: f32| if w.fp16 { half::f16::from_f32(v).to_f32() } else { v };
    let bb: Vec<f32> = b.iter().map(|&v| r(v)).collect();
    for (k, v) in w.data.iter_mut().enumerate() {
        *v *= bb[k / per];
    }
    w.round();
    Ok(())
}

fn fuse_batchnorm_scale(m: &mut Model) {
    for i in 0..m.layers.len() {
        if m.layers[i].op != "BatchNorm" {
            continue;
        }
        let out = m.layers[i].outputs[0].clone();
        let Some(j) = find_after(m, i, |l| l.op == "Scale" && l.inputs.len() == 1 && l.inputs[0] == out) else { continue };
        let scale = m.layers[j].clone();
        let Some(sw) = scale.w("scale").map(|w| w.data.clone()) else { continue };
        let l = &mut m.layers[i];
        if let Some(s) = l.w_mut("slope") {
            s.data.iter_mut().zip(&sw).for_each(|(a, b)| *a *= b);
        }
        let mut bias: Vec<f32> = l.w("bias").map(|w| w.data.iter().zip(&sw).map(|(a, b)| a * b).collect()).unwrap_or_default();
        if scale.p(1).i() != 0
            && let Some(sb) = scale.w("bias")
        {
            bias.iter_mut().zip(&sb.data).for_each(|(a, b)| *a += b);
        }
        if let Some(b) = l.w_mut("bias") {
            b.data = bias;
        }
        l.outputs[0] = scale.outputs[0].clone();
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[j].op = "ncnnfused".into();
    }
}

fn fuse_x_batchnorm(m: &mut Model) -> Result<()> {
    for i in 0..m.layers.len() {
        if !matches!(m.layers[i].op.as_str(), "Convolution" | "ConvolutionDepthWise" | "Deconvolution" | "DeconvolutionDepthWise" | "InnerProduct") {
            continue;
        }
        let out = m.layers[i].outputs[0].clone();
        let Some(j) = find_after(m, i, |l| l.op == "BatchNorm" && l.inputs.len() == 1 && l.inputs[0] == out) else { continue };
        let bn = m.layers[j].clone();
        let channels = bn.p(0).i() as usize;
        let eps = bn.p(1).f() as f32;
        let g = |k: &str| bn.w(k).map(|w| w.data.clone()).unwrap_or(vec![0.0; channels]);
        let (slope, mean, var, bbias) = (g("slope"), g("mean"), g("variance"), g("bias"));
        let sq: Vec<f32> = var.iter().map(|v| (v + eps).sqrt()).collect();
        let a: Vec<f32> = (0..channels).map(|c| bbias[c] - slope[c] * mean[c] / sq[c]).collect();
        let b: Vec<f32> = (0..channels).map(|c| slope[c] / sq[c]).collect();
        let l = &mut m.layers[i];
        let bias_term = if l.op == "InnerProduct" { 1 } else { 5 };
        if l.p(bias_term).i() == 0 {
            l.params.put(bias_term, PV::I(1));
            l.add_weight("bias", Weight::f32(vec![channels], vec![0.0; channels]));
        }
        if let Some(w) = l.w_mut("weight") {
            scale_out(w, &b)?;
        }
        if let Some(bw) = l.w_mut("bias") {
            for c in 0..channels.min(bw.data.len()) {
                bw.data[c] = bw.data[c] * b[c] + a[c];
            }
        }
        m.layers[i].outputs[0] = m.layers[j].outputs[0].clone();
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[j].op = "ncnnfused".into();
    }
    Ok(())
}

/// MemoryData producing `name` before index `j`.
fn memorydata_before(m: &Model, j: usize, name: &str) -> Option<usize> {
    (0..j).find(|&k| m.layers[k].op == "MemoryData" && m.layers[k].outputs[0] == name)
}

fn fuse_x_mul(m: &mut Model) -> Result<()> {
    for i in 0..m.layers.len() {
        if !matches!(m.layers[i].op.as_str(), "Convolution" | "ConvolutionDepthWise" | "Deconvolution") {
            continue;
        }
        let out = m.layers[i].outputs[0].clone();
        let Some(j) = find_after(m, i, |l| l.op == "BinaryOp" && l.num_inputs == 2 && l.inputs[0] == out) else { continue };
        let bop = m.layers[j].clone();
        if bop.p(0).i() != MUL || bop.p(1).i() != 0 {
            continue;
        }
        let Some(k) = memorydata_before(m, j, &bop.inputs[1]) else { continue };
        let md = m.layers[k].clone();
        let channels = m.layers[i].p(0).i();
        if md.p(0).i() != channels || md.p(1).i() != 0 || md.p(2).i() != 0 {
            continue;
        }
        let data = md.w("data").map(|w| w.data.clone()).unwrap_or_default();
        let l = &mut m.layers[i];
        if let Some(w) = l.w_mut("weight") {
            scale_out(w, &data)?;
        }
        if let Some(b) = l.w_mut("bias") {
            b.data.iter_mut().zip(&data).for_each(|(a, d)| *a *= d);
        }
        m.layers[i].outputs[0] = m.layers[j].outputs[0].clone();
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[j].op = "ncnnfused".into();
    }
    Ok(())
}

fn fuse_x_add(m: &mut Model) {
    for i in 0..m.layers.len() {
        if !matches!(m.layers[i].op.as_str(), "Convolution" | "ConvolutionDepthWise" | "Deconvolution" | "InnerProduct") {
            continue;
        }
        let out = m.layers[i].outputs[0].clone();
        let Some(j) = find_after(m, i, |l| l.op == "BinaryOp" && l.num_inputs == 2 && l.inputs[0] == out) else { continue };
        let bop = m.layers[j].clone();
        if bop.p(0).i() != ADD || bop.p(1).i() != 0 {
            continue;
        }
        let Some(k) = memorydata_before(m, j, &bop.inputs[1]) else { continue };
        let md = m.layers[k].clone();
        let channels = m.layers[i].p(0).i();
        let (w, h, c) = (md.p(0).i(), md.p(1).i(), md.p(2).i());
        if !(w == channels && h == 0 && c == 0) || (w == 1 && h == 1 && c == channels) {
            continue;
        }
        let bias: Vec<f32> = md.w("data").map(|w| w.data.clone()).unwrap_or_default();
        let l = &mut m.layers[i];
        let bias_term = if l.op == "InnerProduct" { 1 } else { 5 };
        if l.p(bias_term).i() == 0 {
            l.params.put(bias_term, PV::I(1));
            l.add_weight("bias", Weight::f32(vec![channels as usize], bias));
        } else if let Some(b) = l.w_mut("bias") {
            b.data.iter_mut().zip(&bias).for_each(|(a, d)| *a += d);
        }
        m.layers[i].outputs[0] = m.layers[j].outputs[0].clone();
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[j].op = "ncnnfused".into();
    }
}

fn fuse_innerproduct_dropout(m: &mut Model) {
    for i in 0..m.layers.len() {
        if m.layers[i].op != "InnerProduct" {
            continue;
        }
        let out = m.layers[i].outputs[0].clone();
        let Some(j) = find_after(m, i, |l| l.op == "Dropout" && l.num_inputs == 1 && l.inputs[0] == out) else { continue };
        let scale = m.layers[j].p(0).f() as f32;
        let l = &mut m.layers[i];
        if scale != 1.0 {
            if let Some(w) = l.w_mut("weight") {
                w.data.iter_mut().for_each(|v| *v *= scale);
                w.round();
            }
            if l.p(1).i() == 1
                && let Some(b) = l.w_mut("bias")
            {
                b.data.iter_mut().for_each(|v| *v *= scale);
            }
        }
        m.layers[i].outputs[0] = m.layers[j].outputs[0].clone();
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[j].op = "ncnnfused".into();
    }
}

fn fuse_x_activation(m: &mut Model) {
    for i in 0..m.layers.len() {
        let op = m.layers[i].op.clone();
        if !matches!(op.as_str(), "Convolution" | "Convolution1D" | "ConvolutionDepthWise" | "Deconvolution" | "DeconvolutionDepthWise" | "InnerProduct") {
            continue;
        }
        let out = m.layers[i].outputs[0].clone();
        let Some(j) = find_after(m, i, |l| {
            // Python lists "Hardswish" (never matches "HardSwish") in the first check
            if !matches!(l.op.as_str(), "ReLU" | "Clip" | "Sigmoid" | "Mish" | "Hardswish") {
                return false;
            }
            if (l.op == "Mish" && matches!(op.as_str(), "Deconvolution" | "DeconvolutionDepthWise"))
                || (l.op == "HardSwish" && matches!(op.as_str(), "Convolution1D" | "Deconvolution" | "DeconvolutionDepthWise"))
            {
                return false;
            }
            l.num_inputs == 1 && l.inputs[0] == out
        }) else {
            continue;
        };
        let act = m.layers[j].clone();
        let l = &mut m.layers[i];
        match act.op.as_str() {
            "ReLU" => {
                if act.p(0).f() == 0.0 {
                    l.params.put(9, PV::I(1));
                } else {
                    l.params.put(9, PV::I(2));
                    l.params.put(10, PV::L(vec![PV::I(1), PV::F(act.p(0).f())]));
                }
            }
            "Clip" => {
                l.params.put(9, PV::I(3));
                l.params.put(10, PV::L(vec![PV::I(2), PV::F(act.p(0).f()), PV::F(act.p(1).f())]));
            }
            "Sigmoid" => l.params.put(9, PV::I(4)),
            "Mish" => l.params.put(9, PV::I(5)),
            _ => {}
        }
        m.layers[i].outputs[0] = m.layers[j].outputs[0].clone();
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[j].op = "ncnnfused".into();
    }
}

fn first_data(l: &Layer) -> f64 {
    l.w("data").and_then(|w| w.data.first()).copied().unwrap_or(0.0) as f64
}

fn fuse_memorydata_binaryop(m: &mut Model) {
    for i in 0..m.layers.len() {
        if m.layers[i].op != "MemoryData" {
            continue;
        }
        let out = m.layers[i].outputs[0].clone();
        let Some(j) = find_after(m, i, |l| l.op == "BinaryOp" && l.num_inputs == 2 && (l.inputs[0] == out || l.inputs[1] == out)) else { continue };
        let md = m.layers[i].clone();
        if md.p(0).i() != 1 || md.p(1).i() != 0 || md.p(2).i() != 0 {
            continue;
        }
        let b = &mut m.layers[j];
        let mut idx = 1;
        if b.inputs[0] == out {
            match b.p(0).i() {
                ADD => idx = 0,
                SUB => {
                    b.params.put(0, PV::I(RSUB));
                    idx = 0;
                }
                DIV => {
                    b.params.put(0, PV::I(RDIV));
                    idx = 0;
                }
                _ => continue,
            }
        }
        b.params.put(1, PV::I(1));
        b.params.put(2, PV::F(first_data(&md)));
        b.inputs.remove(idx);
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[i].op = "ncnnfused".into();
    }
    // MemoryData - Split - BinaryOp
    let mut i: i64 = 0;
    while (i as usize) < m.layers.len() {
        let iu = i as usize;
        if m.layers[iu].op != "MemoryData" {
            let out = m.layers[iu].outputs.first().cloned().unwrap_or_default();
            let Some(j0) = find_after(m, iu, |l| l.op == "Split" && l.num_inputs == 1 && l.inputs[0] == out) else {
                i += 1;
                continue;
            };
            let mut found: Option<(usize, usize)> = None;
            for j1 in iu + 1..m.layers.len() {
                let l = &m.layers[j1];
                if l.op != "BinaryOp" || l.num_inputs != 2 {
                    continue;
                }
                if let Some(k) = (0..m.layers[j0].num_outputs).find(|&k| l.inputs[0] == m.layers[j0].outputs[k] || l.inputs[1] == m.layers[j0].outputs[k]) {
                    found = Some((j1, k));
                    break;
                }
            }
            let Some((j1, k)) = found else {
                i += 1;
                continue;
            };
            let me = m.layers[iu].clone();
            if me.p(0).i() != 1 || me.p(1).i() != 0 || me.p(2).i() != 0 {
                i += 1;
                continue;
            }
            let split_out = m.layers[j0].outputs[k].clone();
            let b = &mut m.layers[j1];
            let mut idx = 1;
            if b.inputs[0] == split_out {
                match b.p(0).i() {
                    ADD | MUL | MAX | MIN => idx = 0,
                    SUB => {
                        b.params.put(0, PV::I(RSUB));
                        idx = 0;
                    }
                    DIV => {
                        b.params.put(0, PV::I(RDIV));
                        idx = 0;
                    }
                    _ => {
                        i += 1;
                        continue;
                    }
                }
            }
            b.params.put(1, PV::I(1));
            b.params.put(2, PV::F(first_data(&me)));
            b.inputs.remove(idx);
            b.num_inputs -= 1;
            let s = &mut m.layers[j0];
            s.outputs.remove(k);
            s.num_outputs -= 1;
            if s.num_outputs == 0 {
                m.node_count -= 2;
                m.blob_count -= 2;
                m.layers[j0].op = "ncnnfused".into();
                m.layers[iu].op = "ncnnfused".into();
            }
            i -= 1;
        }
        i += 1;
    }
}

fn fuse_binaryop_eltwise(m: &mut Model) {
    for i in 0..m.layers.len() {
        let l = m.layers[i].clone();
        if l.op != "BinaryOp" || l.num_inputs != 2 || l.p(0).i() != ADD || l.p(1).i() != 0 {
            continue;
        }
        let find = |inp: &str| (0..i).find(|&j| {
            let o = &m.layers[j];
            o.op == "BinaryOp" && o.num_inputs == 1 && o.p(0).i() == MUL && o.outputs[0] == inp
        });
        let (j0, j1) = (find(&l.inputs[0]).unwrap_or(i), find(&l.inputs[1]).unwrap_or(i));
        if j0 == i && j1 == i {
            continue;
        }
        let (b0, b1) = (m.layers[j0].clone(), m.layers[j1].clone());
        let mut e = Layer::new("Eltwise", &l.name, l.num_inputs, l.num_outputs, l.inputs.clone(), l.outputs.clone());
        e.params.put(0, PV::I(1));
        if j0 != i && j1 != i {
            e.params.put(1, PV::L(vec![PV::I(2), PV::F(b0.p(2).f()), PV::F(b1.p(2).f())]));
            e.inputs[0] = b0.inputs[0].clone();
            e.inputs[1] = b1.inputs[0].clone();
            m.node_count -= 2;
            m.blob_count -= 2;
            m.layers[j0].op = "ncnnfused".into();
            m.layers[j1].op = "ncnnfused".into();
        } else if j0 != i {
            e.params.put(1, PV::L(vec![PV::I(2), PV::F(b0.p(2).f()), PV::F(1.0)]));
            e.inputs[0] = b0.inputs[0].clone();
            m.node_count -= 1;
            m.blob_count -= 1;
            m.layers[j0].op = "ncnnfused".into();
        } else {
            e.params.put(1, PV::L(vec![PV::I(2), PV::F(1.0), PV::F(b1.p(2).f())]));
            e.inputs[1] = b1.inputs[0].clone();
            m.node_count -= 1;
            m.blob_count -= 1;
            m.layers[j1].op = "ncnnfused".into();
        }
        m.layers[i] = e;
    }
}

/// The nearest earlier non-fused layer with an output named `name`: (layer, output index).
fn producer(m: &Model, i: usize, name: &str) -> Option<(usize, usize)> {
    (0..i).rev().filter(|&j| m.layers[j].op != "ncnnfused").find_map(|j| (0..m.layers[j].num_outputs).find(|&k| m.layers[j].outputs.get(k).is_some_and(|o| o == name)).map(|k| (j, k)))
}

fn eliminate_dropout(m: &mut Model) {
    for i in 0..m.layers.len() {
        if m.layers[i].op != "Dropout" || m.layers[i].p(0).f() != 1.0 {
            continue;
        }
        let inp = m.layers[i].inputs[0].clone();
        let Some(j) = (0..i).rev().find(|&j| m.layers[j].op != "ncnnfused" && m.layers[j].num_outputs == 1 && m.layers[j].outputs[0] == inp) else { continue };
        m.layers[j].outputs[0] = m.layers[i].outputs[0].clone();
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[i].op = "ncnnfused".into();
    }
}

fn eliminate_pooling1x1(m: &mut Model) {
    for i in 0..m.layers.len() {
        let l = &m.layers[i];
        if l.op != "Pooling" {
            continue;
        }
        let p = |k: i64| l.p(k).i();
        if p(3) != 0 || p(13) != 0 || p(14) != 0 || p(15) != 0 || p(1) != 1 || p(11) != 1 || p(2) != 1 || p(12) != 1 || p(4) != 0 {
            continue;
        }
        let Some((j, k)) = producer(m, i, &l.inputs[0]) else { continue };
        m.layers[j].outputs[k] = m.layers[i].outputs[0].clone();
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[i].op = "ncnnfused".into();
    }
}

fn eliminate_noop(m: &mut Model) {
    for i in 0..m.layers.len() {
        if m.layers[i].op != "Noop" {
            continue;
        }
        if m.layers[i].num_inputs == 0 {
            m.layers[i].op = "ncnnfused".into();
            continue;
        }
        let Some((j, k)) = producer(m, i, &m.layers[i].inputs[0].clone()) else { continue };
        m.layers[j].outputs[k] = m.layers[i].outputs[0].clone();
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[i].op = "ncnnfused".into();
    }
}

fn eliminate_split(m: &mut Model) {
    let refs: Vec<String> = m.layers.iter().flat_map(|l| l.inputs.clone()).collect();
    for i in 0..m.layers.len() {
        if m.layers[i].op != "Split" {
            continue;
        }
        let l = &m.layers[i];
        let real: Vec<usize> = (0..l.num_outputs).filter(|&j| refs.contains(&l.outputs[j])).collect();
        if real.len() > 1 {
            continue;
        }
        // Python: index -1 when no output is referenced
        let idx = real.last().copied().unwrap_or(l.outputs.len() - 1);
        let Some((j, k)) = producer(m, i, &l.inputs[0]) else { continue };
        m.layers[j].outputs[k] = m.layers[i].outputs[idx].clone();
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[i].op = "ncnnfused".into();
    }
}

/// Python's version never removes anything: its loop variable always ends below `len(layers)`.
fn eliminate_orphaned_memorydata(_m: &mut Model) {}

fn eliminate_after_pooling(m: &mut Model, what: &str) {
    for i in 0..m.layers.len() {
        if m.layers[i].op != "Pooling" || m.layers[i].p(4).i() == 0 {
            continue;
        }
        let out = m.layers[i].outputs[0].clone();
        let Some(j) = find_after(m, i, |l| l.op == what && l.num_inputs == 1 && l.inputs[0] == out) else { continue };
        if what == "Reshape" {
            let r = &m.layers[j];
            if r.p(1).i() != -233 || r.p(2).i() != -233 || r.p(3).i() != 0 {
                continue;
            }
        }
        m.layers[i].outputs[0] = m.layers[j].outputs[0].clone();
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[j].op = "ncnnfused".into();
    }
}

fn eliminate_flatten_after_innerproduct(m: &mut Model) {
    for i in 0..m.layers.len() {
        if m.layers[i].op != "InnerProduct" {
            continue;
        }
        let out = m.layers[i].outputs[0].clone();
        let Some(j) = find_after(m, i, |l| l.op == "Flatten" && l.num_inputs == 1 && l.inputs[0] == out) else { continue };
        m.layers[i].outputs[0] = m.layers[j].outputs[0].clone();
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[j].op = "ncnnfused".into();
    }
}

fn eliminate_reshape_before_binaryop(m: &mut Model) {
    for i in 0..m.layers.len() {
        let l = &m.layers[i];
        if l.op != "Reshape" || l.p(0).i() != 1 || l.p(1).i() != 1 || l.p(3).i() != 1 {
            continue;
        }
        let out = l.outputs[0].clone();
        let inp = l.inputs[0].clone();
        let Some(j) = find_after(m, i, |b| b.op == "BinaryOp" && b.num_inputs == 2 && (b.inputs[0] == out || b.inputs[1] == out)) else { continue };
        let b = &mut m.layers[j];
        for k in 0..2 {
            if b.inputs[k] == out {
                b.inputs[k] = inp.clone();
            }
        }
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[i].op = "ncnnfused".into();
    }
}

fn replace_reduction_with_global_pooling(m: &mut Model) {
    for i in 0..m.layers.len() {
        let l = &m.layers[i];
        if l.op != "Reduction" || l.p(0).i() != 3 || l.p(1).i() != 0 || l.p(2).i() != 1 {
            continue;
        }
        let axes = l.p(3).list();
        if axes.len() != 1 || !matches!(axes[0].i(), 2 | 3) {
            continue;
        }
        let out = l.outputs[0].clone();
        let Some(j) = find_after(m, i, |r| r.op == "Reduction" && r.num_inputs == 1 && r.inputs[0] == out) else { continue };
        let r2 = m.layers[j].clone();
        if r2.p(0).i() != 3 || r2.p(1).i() != 0 || r2.p(2).i() != 1 {
            continue;
        }
        // Python re-reads the first layer's axes here
        if axes[0].i() != 2 {
            continue;
        }
        let mut pooling = Layer::new("Pooling", &r2.name, r2.num_inputs, r2.num_outputs, r2.inputs.clone(), r2.outputs.clone());
        pooling.params.put(0, PV::I(1));
        pooling.params.put(4, PV::I(1));
        pooling.inputs[0] = m.layers[i].inputs[0].clone();
        m.layers[j] = pooling;
        m.node_count -= 1;
        m.blob_count -= 1;
        m.layers[i].op = "ncnnfused".into();
    }
}

fn replace_prelu_with_leaky_relu(m: &mut Model) {
    for i in 0..m.layers.len() {
        let l = &m.layers[i];
        if l.op != "PReLU" || l.p(0).i() != 1 {
            continue;
        }
        let mut r = Layer::new("ReLU", &l.name, l.num_inputs, l.num_outputs, l.inputs.clone(), l.outputs.clone());
        r.params.put(0, PV::F(l.w("slope").and_then(|w| w.data.first()).copied().unwrap_or(0.0) as f64));
        m.layers[i] = r;
    }
}

fn conv_to_innerproduct(c: &Layer) -> Layer {
    let mut ip = Layer::new("InnerProduct", &c.name, c.num_inputs, c.num_outputs, c.inputs.clone(), c.outputs.clone());
    ip.params.put(0, PV::I(c.p(0).i()));
    ip.params.put(1, PV::I(c.p(5).i()));
    ip.params.put(2, PV::I(c.p(6).i()));
    ip.params.put(8, PV::I(c.p(8).i()));
    ip.params.put(9, PV::I(c.p(9).i()));
    ip.params.put(10, c.p(10));
    if let Some(w) = c.w("weight") {
        ip.add_weight("weight", w.clone());
    }
    if let Some(b) = c.w("bias") {
        ip.add_weight("bias", b.clone());
    }
    ip
}

fn replace_convolution_with_innerproduct(m: &mut Model) {
    for i in 0..m.layers.len() {
        if m.layers[i].op != "Pooling" || m.layers[i].p(4).i() == 0 {
            continue;
        }
        let out = m.layers[i].outputs[0].clone();
        let Some(j) = find_after(m, i, |l| l.op == "Convolution" && l.num_inputs == 1 && l.inputs[0] == out) else { continue };
        m.layers[j] = conv_to_innerproduct(&m.layers[j]);
    }
    loop {
        let mut replaced = false;
        for i in 0..m.layers.len() {
            if m.layers[i].op != "InnerProduct" {
                continue;
            }
            let out = m.layers[i].outputs[0].clone();
            let Some(j) = find_after(m, i, |l| l.op == "Convolution" && l.num_inputs == 1 && l.inputs[0] == out) else { continue };
            m.layers[j] = conv_to_innerproduct(&m.layers[j]);
            replaced = true;
        }
        if !replaced {
            break;
        }
    }
}

/// `NcnnOptimizer.optimize`.
pub fn optimize(m: &mut Model) -> Result<()> {
    fuse_batchnorm_scale(m);
    fuse_x_batchnorm(m)?;
    fuse_x_mul(m)?;
    fuse_x_add(m);
    fuse_innerproduct_dropout(m);
    replace_reduction_with_global_pooling(m);
    replace_prelu_with_leaky_relu(m);
    fuse_x_activation(m);
    fuse_memorydata_binaryop(m);
    fuse_binaryop_eltwise(m);
    eliminate_dropout(m);
    eliminate_pooling1x1(m);
    eliminate_noop(m);
    eliminate_split(m);
    eliminate_after_pooling(m, "Flatten");
    eliminate_after_pooling(m, "Reshape");
    eliminate_reshape_before_binaryop(m);
    replace_convolution_with_innerproduct(m);
    eliminate_flatten_after_innerproduct(m);
    eliminate_orphaned_memorydata(m);
    Ok(())
}
