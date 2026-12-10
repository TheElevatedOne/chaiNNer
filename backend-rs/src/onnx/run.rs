//! ONNX graph interpreter on Burn. Small integer/shape values are computed on
//! the CPU; float tensors live on the device as rank-8 tensors padded with
//! leading 1s, with their logical shape tracked separately.

use std::collections::HashMap;

use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::tensor::activation::{gelu, log_softmax, relu, sigmoid, softmax};
use burn::tensor::module::{avg_pool2d, conv_transpose1d, conv_transpose2d, conv1d, conv2d, max_pool2d};
use burn::tensor::ops::{AvgPoolOptions, ConvOptions, ConvTransposeOptions, MaxPoolOptions};
use burn::tensor::{DType, Device, Int, Tensor, TensorCreationOptions, TensorData};

use super::proto::{Attr, Data, Model, Node, TensorP, dt};

pub const R: usize = 8;

#[derive(Clone, Debug)]
pub struct CpuT {
    pub shape: Vec<usize>,
    pub data: Data,
}

#[derive(Clone)]
pub enum Val {
    Cpu(CpuT),
    Gpu { shape: Vec<usize>, t: Tensor<R>, int: bool },
}

impl Val {
    pub fn shape(&self) -> &[usize] {
        match self {
            Val::Cpu(c) => &c.shape,
            Val::Gpu { shape, .. } => shape,
        }
    }
    fn is_int(&self) -> bool {
        match self {
            Val::Cpu(c) => matches!(c.data, Data::I(_)),
            Val::Gpu { int, .. } => *int,
        }
    }
}

fn numel(s: &[usize]) -> usize {
    s.iter().product()
}

fn phys(s: &[usize]) -> Result<[usize; R]> {
    ensure!(s.len() <= R, "tensors with rank {} are not supported", s.len());
    let mut p = [1; R];
    p[R - s.len()..].copy_from_slice(s);
    Ok(p)
}

/// Normalize a possibly negative axis of a rank-`r` tensor.
fn axis(a: i64, r: usize) -> Result<usize> {
    let v = if a < 0 { a + r as i64 } else { a };
    ensure!(v >= 0 && (v as usize) < r.max(1), "axis {a} out of range for rank {r}");
    Ok(v as usize)
}

fn pa(ax: usize, r: usize) -> usize {
    R - r + ax
}

fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let r = a.len().max(b.len());
    let mut out = vec![0; r];
    for i in 0..r {
        let x = if i + a.len() >= r { a[i + a.len() - r] } else { 1 };
        let y = if i + b.len() >= r { b[i + b.len() - r] } else { 1 };
        out[i] = if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            bail!("cannot broadcast {a:?} with {b:?}")
        };
    }
    Ok(out)
}

/// Index into a broadcast operand of shape `s` for the flat output index `i` of shape `o`.
fn bidx(i: usize, o: &[usize], s: &[usize]) -> usize {
    let mut rem = i;
    let mut idx = 0;
    let mut stride = 1;
    let off = o.len() - s.len();
    for d in (0..o.len()).rev() {
        let c = rem % o[d];
        rem /= o[d];
        if d >= off {
            let sd = s[d - off];
            if sd != 1 {
                idx += c * stride;
            }
            stride *= sd;
        }
    }
    idx
}

fn cpu_i(shape: Vec<usize>, v: Vec<i64>) -> Val {
    Val::Cpu(CpuT { shape, data: Data::I(v) })
}

fn cpu_f(shape: Vec<usize>, v: Vec<f32>) -> Val {
    Val::Cpu(CpuT { shape, data: Data::F(v) })
}

pub struct Interp<'a> {
    pub dev: &'a Device,
}

impl Interp<'_> {
    fn opts(&self) -> TensorCreationOptions {
        TensorCreationOptions::new(self.dev.clone()).with_dtype(DType::F32)
    }

    pub fn upload(&self, shape: &[usize], v: Vec<f32>) -> Result<Tensor<R>> {
        Ok(Tensor::<R>::from_data(TensorData::new(v, phys(shape)?), self.opts()))
    }

    /// The value as a device tensor (uploading CPU data).
    pub fn gpu(&self, v: &Val) -> Result<Tensor<R>> {
        match v {
            Val::Gpu { t, .. } => Ok(t.clone()),
            Val::Cpu(c) => {
                let f = match &c.data {
                    Data::F(x) => x.clone(),
                    Data::I(x) => x.iter().map(|&i| i as f32).collect(),
                };
                self.upload(&c.shape, f)
            }
        }
    }

    /// The value on the CPU (reading device data back).
    pub fn cpu(&self, v: &Val) -> Result<CpuT> {
        match v {
            Val::Cpu(c) => Ok(c.clone()),
            Val::Gpu { shape, t, int } => {
                let f = t.clone().into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow!("{e:?}"))?;
                let data = if *int { Data::I(f.into_iter().map(|x| x as i64).collect()) } else { Data::F(f) };
                Ok(CpuT { shape: shape.clone(), data })
            }
        }
    }

    fn ints(&self, v: &Val) -> Result<Vec<i64>> {
        Ok(match self.cpu(v)?.data {
            Data::I(x) => x,
            Data::F(x) => x.into_iter().map(|f| f as i64).collect(),
        })
    }

    fn floats(&self, v: &Val) -> Result<Vec<f32>> {
        Ok(match self.cpu(v)?.data {
            Data::F(x) => x,
            Data::I(x) => x.into_iter().map(|i| i as f32).collect(),
        })
    }

    fn g(&self, shape: Vec<usize>, t: Tensor<R>) -> Val {
        Val::Gpu { shape, t, int: false }
    }

    fn reshape_g(&self, v: &Val, shape: Vec<usize>) -> Result<Val> {
        ensure!(numel(v.shape()) == numel(&shape), "cannot reshape {:?} to {shape:?}", v.shape());
        Ok(match v {
            Val::Cpu(c) => Val::Cpu(CpuT { shape, data: c.data.clone() }),
            Val::Gpu { t, int, .. } => Val::Gpu { t: t.clone().reshape(phys(&shape)?), shape, int: *int },
        })
    }

    /// Run one node.
    pub fn exec(&self, n: &Node, ins: &[Option<Val>], opset: i64) -> Result<Vec<Val>> {
        let inp = |i: usize| -> Result<&Val> { ins.get(i).and_then(|v| v.as_ref()).ok_or_else(|| anyhow!("{} is missing input {i}", n.op)) };
        let opt = |i: usize| ins.get(i).and_then(|v| v.as_ref());
        let any_gpu = ins.iter().flatten().any(|v| matches!(v, Val::Gpu { .. }));
        let one = |v: Val| Ok(vec![v]);
        match n.op.as_str() {
            "Identity" | "Dropout" => one(inp(0)?.clone()),
            "Constant" => one(constant(n)?),
            // ---- unary ----
            "Relu" | "Sigmoid" | "Tanh" | "Exp" | "Log" | "Sqrt" | "Abs" | "Neg" | "Floor" | "Ceil" | "Round" | "Erf" | "Sin" | "Cos" | "Reciprocal"
            | "Softplus" | "LeakyRelu" | "Elu" | "HardSigmoid" | "HardSwish" | "Gelu" | "Sign" | "Not" | "Mish" | "Selu" | "Celu" | "ThresholdedRelu"
            | "Softsign" | "Tan" | "Atan" => {
                let v = inp(0)?;
                if !any_gpu && (v.is_int() || numel(v.shape()) <= 64) {
                    return one(self.unary_cpu(n, v)?);
                }
                let x = self.gpu(v)?;
                let alpha = n.float("alpha", 0.0) as f64;
                let y = match n.op.as_str() {
                    "Relu" => relu(x),
                    "Sigmoid" => sigmoid(x),
                    "Tanh" => x.tanh(),
                    "Exp" => x.exp(),
                    "Log" => x.log(),
                    "Sqrt" => x.sqrt(),
                    "Abs" => x.abs(),
                    "Neg" => x.neg(),
                    "Floor" => x.floor(),
                    "Ceil" => x.ceil(),
                    "Round" => x.round(),
                    "Erf" => x.erf(),
                    "Sin" => x.sin(),
                    "Cos" => x.cos(),
                    "Tan" => x.tan(),
                    "Atan" => x.atan(),
                    "Reciprocal" => x.recip(),
                    "Softplus" => (x.exp() + 1.0).log(),
                    "Softsign" => x.clone() / (x.abs() + 1.0),
                    "LeakyRelu" => {
                        let a = n.float("alpha", 0.01) as f64;
                        let m = x.clone().lower_elem(0.0);
                        x.clone().mask_where(m, x * a)
                    }
                    "Elu" => {
                        let a = n.float("alpha", 1.0) as f64;
                        let m = x.clone().lower_elem(0.0);
                        x.clone().mask_where(m, (x.exp() - 1.0) * a)
                    }
                    "Celu" => {
                        let a = n.float("alpha", 1.0) as f64;
                        relu(x.clone()) + ((x / a).exp() - 1.0).clamp_max(0.0) * a
                    }
                    "Selu" => {
                        let a = n.float("alpha", 1.673_263_2) as f64;
                        let gm = n.float("gamma", 1.050_701) as f64;
                        let m = x.clone().lower_equal_elem(0.0);
                        (x.clone().mask_where(m, (x.exp() - 1.0) * a)) * gm
                    }
                    "ThresholdedRelu" => {
                        let a = n.float("alpha", 1.0) as f64;
                        let m = x.clone().lower_equal_elem(a);
                        x.mask_fill(m, 0.0)
                    }
                    "HardSigmoid" => {
                        let a = n.float("alpha", 0.2) as f64;
                        let b = n.float("beta", 0.5) as f64;
                        (x * a + b).clamp(0.0, 1.0)
                    }
                    "HardSwish" => x.clone() * (x / 6.0 + 0.5).clamp(0.0, 1.0),
                    "Mish" => x.clone() * (x.exp() + 1.0).log().tanh(),
                    "Gelu" => {
                        if n.str("approximate", "none") == "tanh" {
                            let c = (2.0f64 / std::f64::consts::PI).sqrt();
                            x.clone() * ((x.clone() + x.powi_scalar(3) * 0.044715) * c).tanh().add_scalar(1.0) * 0.5
                        } else {
                            gelu(x)
                        }
                    }
                    "Sign" => x.sign(),
                    "Not" => x.equal_elem(0.0).float(),
                    _ => unreachable!(),
                };
                let _ = alpha;
                let int = n.op == "Not" || (v.is_int() && matches!(n.op.as_str(), "Abs" | "Neg" | "Sign"));
                one(Val::Gpu { shape: v.shape().to_vec(), t: y, int })
            }
            "Clip" => {
                let v = inp(0)?;
                let (lo, hi) = if opset >= 11 {
                    (opt(1).map(|x| self.floats(x)).transpose()?.map(|x| x[0]), opt(2).map(|x| self.floats(x)).transpose()?.map(|x| x[0]))
                } else {
                    (Some(n.float("min", f32::MIN)), Some(n.float("max", f32::MAX)))
                };
                if !any_gpu && v.is_int() {
                    let c = self.cpu(v)?;
                    let Data::I(d) = c.data else { unreachable!() };
                    let d = d.into_iter().map(|x| x.max(lo.map(|l| l as i64).unwrap_or(i64::MIN)).min(hi.map(|h| h as i64).unwrap_or(i64::MAX))).collect();
                    return one(cpu_i(c.shape, d));
                }
                let mut x = self.gpu(v)?;
                if let Some(l) = lo {
                    x = x.clamp_min(l as f64);
                }
                if let Some(h) = hi {
                    x = x.clamp_max(h as f64);
                }
                one(Val::Gpu { shape: v.shape().to_vec(), t: x, int: v.is_int() })
            }
            // ---- binary / variadic ----
            "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Mod" | "Equal" | "Less" | "Greater" | "LessOrEqual" | "GreaterOrEqual" | "And" | "Or" | "Xor"
            | "BitShift" => {
                let (a, b) = (inp(0)?, inp(1)?);
                self.binary(&n.op, a, b, n.int("fmod", 0) != 0, any_gpu || numel(a.shape()).max(numel(b.shape())) > 4096)
            }
            "Min" | "Max" | "Sum" | "Mean" => {
                let vals: Vec<&Val> = ins.iter().flatten().collect();
                let op = match n.op.as_str() {
                    "Min" => "Min",
                    "Max" => "Max",
                    _ => "Add",
                };
                let mut acc = vals[0].clone();
                for v in &vals[1..] {
                    acc = self.binary(op, &acc, v, false, any_gpu)?.remove(0);
                }
                if n.op == "Mean" {
                    let c = cpu_f(vec![], vec![vals.len() as f32]);
                    acc = self.binary("Div", &acc, &c, false, any_gpu)?.remove(0);
                }
                one(acc)
            }
            "PRelu" => {
                let (x, s) = (inp(0)?, inp(1)?);
                let shape = broadcast(x.shape(), s.shape())?;
                let (xt, st) = (self.gpu(x)?, self.gpu(s)?);
                let m = xt.clone().lower_elem(0.0);
                let neg = xt.clone() * st;
                let y = xt.expand(phys(&shape)?).mask_where(m.expand(phys(&shape)?), neg);
                one(self.g(shape, y))
            }
            "Where" => {
                let (c, a, b) = (inp(0)?, inp(1)?, inp(2)?);
                let shape = broadcast(&broadcast(c.shape(), a.shape())?, b.shape())?;
                if !any_gpu {
                    let (cc, ac, bc) = (self.ints(c)?, self.cpu(a)?, self.cpu(b)?);
                    let pick = |i: usize| cc[bidx(i, &shape, c.shape())] != 0;
                    let n_out = numel(&shape);
                    return one(match (ac.data, bc.data) {
                        (Data::I(x), Data::I(y)) => cpu_i(shape.clone(), (0..n_out).map(|i| if pick(i) { x[bidx(i, &shape, a.shape())] } else { y[bidx(i, &shape, b.shape())] }).collect()),
                        (x, y) => {
                            let f = |d: Data| match d {
                                Data::F(v) => v,
                                Data::I(v) => v.into_iter().map(|i| i as f32).collect(),
                            };
                            let (x, y) = (f(x), f(y));
                            cpu_f(shape.clone(), (0..n_out).map(|i| if pick(i) { x[bidx(i, &shape, a.shape())] } else { y[bidx(i, &shape, b.shape())] }).collect())
                        }
                    });
                }
                let p = phys(&shape)?;
                let m = self.gpu(c)?.not_equal_elem(0.0).expand(p);
                let y = self.gpu(b)?.expand(p).mask_where(m, self.gpu(a)?.expand(p));
                one(Val::Gpu { shape, t: y, int: a.is_int() && b.is_int() })
            }
            // ---- shape ops ----
            "Shape" => {
                let s = inp(0)?.shape();
                let r = s.len() as i64;
                let cl = |v: i64| (if v < 0 { v + r } else { v }).clamp(0, r) as usize;
                let (st, en) = (cl(n.int("start", 0)), cl(n.int("end", r)));
                let v: Vec<i64> = s[st..en.max(st)].iter().map(|&d| d as i64).collect();
                one(cpu_i(vec![v.len()], v))
            }
            "Size" => one(cpu_i(vec![], vec![numel(inp(0)?.shape()) as i64])),
            "Reshape" => {
                let v = inp(0)?;
                let spec = if opset >= 5 { self.ints(inp(1)?)? } else { n.ints("shape").unwrap_or_default() };
                let allowzero = n.int("allowzero", 0) != 0;
                let mut shape: Vec<i64> = spec.iter().enumerate().map(|(i, &d)| if d == 0 && !allowzero { v.shape().get(i).copied().unwrap_or(0) as i64 } else { d }).collect();
                if let Some(p) = shape.iter().position(|&d| d == -1) {
                    let known: i64 = shape.iter().filter(|&&d| d != -1).product();
                    shape[p] = if known == 0 { 0 } else { numel(v.shape()) as i64 / known };
                }
                one(self.reshape_g(v, shape.into_iter().map(|d| d as usize).collect())?)
            }
            "Flatten" => {
                let v = inp(0)?;
                let r = v.shape().len();
                let a = if r == 0 { 0 } else { axis(n.int("axis", 1), r + 1)? };
                let s = vec![numel(&v.shape()[..a]), numel(&v.shape()[a..])];
                one(self.reshape_g(v, s)?)
            }
            "Squeeze" => {
                let v = inp(0)?;
                let axes = if opset >= 13 { opt(1).map(|a| self.ints(a)).transpose()? } else { n.ints("axes") };
                let r = v.shape().len();
                let axes: Vec<usize> = match axes {
                    Some(a) => a.iter().map(|&x| axis(x, r)).collect::<Result<_>>()?,
                    None => (0..r).filter(|&i| v.shape()[i] == 1).collect(),
                };
                let s = v.shape().iter().enumerate().filter(|(i, _)| !axes.contains(i)).map(|(_, &d)| d).collect();
                one(self.reshape_g(v, s)?)
            }
            "Unsqueeze" => {
                let v = inp(0)?;
                let axes = if opset >= 13 { self.ints(inp(1)?)? } else { n.ints("axes").unwrap_or_default() };
                let r = v.shape().len() + axes.len();
                let mut axes: Vec<usize> = axes.iter().map(|&x| axis(x, r)).collect::<Result<_>>()?;
                axes.sort();
                let mut s = v.shape().to_vec();
                for a in axes {
                    s.insert(a, 1);
                }
                one(self.reshape_g(v, s)?)
            }
            "Transpose" => {
                let v = inp(0)?;
                let r = v.shape().len();
                let perm: Vec<usize> = match n.ints("perm") {
                    Some(p) => p.iter().map(|&x| x as usize).collect(),
                    None => (0..r).rev().collect(),
                };
                let shape: Vec<usize> = perm.iter().map(|&p| v.shape()[p]).collect();
                if let Val::Cpu(c) = v {
                    let mut strides = vec![1; r];
                    for i in (0..r.saturating_sub(1)).rev() {
                        strides[i] = strides[i + 1] * c.shape[i + 1];
                    }
                    let idx: Vec<usize> = (0..numel(&shape))
                        .map(|mut i| {
                            let mut src = 0;
                            for d in (0..r).rev() {
                                let cdim = i % shape[d];
                                i /= shape[d];
                                src += cdim * strides[perm[d]];
                            }
                            src
                        })
                        .collect();
                    return one(Val::Cpu(CpuT { shape, data: gather_flat(&c.data, &idx) }));
                }
                let mut pp: [usize; R] = std::array::from_fn(|i| i);
                for (i, &p) in perm.iter().enumerate() {
                    pp[R - r + i] = R - r + p;
                }
                let Val::Gpu { t, int, .. } = v else { unreachable!() };
                one(Val::Gpu { shape, t: t.clone().permute(pp), int: *int })
            }
            "Concat" => {
                let vals: Vec<&Val> = ins.iter().flatten().filter(|v| numel(v.shape()) > 0 || v.shape().len() > 1).collect();
                let vals = if vals.is_empty() { ins.iter().flatten().take(1).collect() } else { vals };
                let r = vals[0].shape().len();
                let a = axis(n.int("axis", 0), r)?;
                let mut shape = vals[0].shape().to_vec();
                shape[a] = vals.iter().map(|v| v.shape()[a]).sum();
                if !vals.iter().any(|v| matches!(v, Val::Gpu { .. })) {
                    // CPU concat
                    let outer = numel(&shape[..a]);
                    let all_int = vals.iter().all(|v| v.is_int());
                    let parts: Vec<CpuT> = vals.iter().map(|v| self.cpu(v)).collect::<Result<_>>()?;
                    let mut fo = vec![];
                    let mut io = vec![];
                    for o in 0..outer {
                        for p in &parts {
                            let inner = numel(&p.shape[a..]);
                            match &p.data {
                                Data::I(x) if all_int => io.extend_from_slice(&x[o * inner..(o + 1) * inner]),
                                Data::I(x) => fo.extend(x[o * inner..(o + 1) * inner].iter().map(|&i| i as f32)),
                                Data::F(x) => fo.extend_from_slice(&x[o * inner..(o + 1) * inner]),
                            }
                        }
                    }
                    return one(if all_int { cpu_i(shape, io) } else { cpu_f(shape, fo) });
                }
                let ts = vals.iter().map(|v| self.gpu(v)).collect::<Result<Vec<_>>>()?;
                one(Val::Gpu { shape, t: Tensor::cat(ts, pa(a, r)), int: vals.iter().all(|v| v.is_int()) })
            }
            "Split" => {
                let v = inp(0)?;
                let r = v.shape().len();
                let a = axis(n.int("axis", 0), r)?;
                let dim = v.shape()[a];
                let sizes: Vec<usize> = match if opset >= 13 { opt(1).map(|s| self.ints(s)).transpose()? } else { n.ints("split") } {
                    Some(s) => s.into_iter().map(|x| x as usize).collect(),
                    None => {
                        let k = n.outputs.len();
                        let each = dim.div_ceil(k);
                        (0..k).map(|i| each.min(dim.saturating_sub(i * each))).collect()
                    }
                };
                let mut out = vec![];
                let mut start = 0;
                for s in sizes {
                    out.push(self.narrow(v, a, start, s)?);
                    start += s;
                }
                Ok(out)
            }
            "Slice" => {
                let v = inp(0)?;
                let r = v.shape().len();
                let (starts, ends, axes, steps) = if opset >= 10 {
                    (
                        self.ints(inp(1)?)?,
                        self.ints(inp(2)?)?,
                        opt(3).map(|x| self.ints(x)).transpose()?,
                        opt(4).map(|x| self.ints(x)).transpose()?,
                    )
                } else {
                    (n.ints("starts").unwrap_or_default(), n.ints("ends").unwrap_or_default(), n.ints("axes"), None)
                };
                let axes = axes.unwrap_or_else(|| (0..starts.len() as i64).collect());
                let mut out = v.clone();
                for (i, &ax) in axes.iter().enumerate() {
                    let a = axis(ax, r)?;
                    let d = out.shape()[a] as i64;
                    let step = steps.as_ref().map(|s| s[i]).unwrap_or(1);
                    ensure!(step != 0, "Slice step 0");
                    let norm = |x: i64| if x < 0 { x + d } else { x };
                    let (s, e) = (norm(starts[i]), norm(ends[i]));
                    let idx: Vec<i64> = if step > 0 {
                        let (s, e) = (s.clamp(0, d), e.clamp(0, d));
                        (s..e).step_by(step as usize).collect()
                    } else {
                        let (s, e) = (s.clamp(-1, d - 1), e.clamp(-1, d - 1));
                        let mut v = vec![];
                        let mut k = s;
                        while k > e {
                            v.push(k);
                            k += step;
                        }
                        v
                    };
                    out = if step == 1 { self.narrow(&out, a, idx.first().copied().unwrap_or(0) as usize, idx.len())? } else { self.take(&out, a, &idx)? };
                }
                one(out)
            }
            "Gather" => {
                let (v, iv) = (inp(0)?, inp(1)?);
                let r = v.shape().len();
                let a = axis(n.int("axis", 0), r)?;
                let d = v.shape()[a] as i64;
                let idx: Vec<i64> = self.ints(iv)?.into_iter().map(|i| if i < 0 { i + d } else { i }).collect();
                let g = self.take(v, a, &idx)?;
                let mut shape = v.shape()[..a].to_vec();
                shape.extend_from_slice(iv.shape());
                shape.extend_from_slice(&v.shape()[a + 1..]);
                one(self.reshape_g(&g, shape)?)
            }
            "Expand" => {
                let v = inp(0)?;
                let target: Vec<usize> = self.ints(inp(1)?)?.into_iter().map(|d| d as usize).collect();
                let shape = broadcast(v.shape(), &target)?;
                if let Val::Cpu(c) = v {
                    let idx: Vec<usize> = (0..numel(&shape)).map(|i| bidx(i, &shape, &c.shape)).collect();
                    return one(Val::Cpu(CpuT { shape, data: gather_flat(&c.data, &idx) }));
                }
                let t = self.gpu(v)?.expand(phys(&shape)?);
                one(Val::Gpu { shape, t, int: v.is_int() })
            }
            "Tile" => {
                let v = inp(0)?;
                let reps = self.ints(inp(1)?)?;
                let r = v.shape().len();
                let mut t = self.gpu(v)?;
                let mut shape = v.shape().to_vec();
                for (i, &k) in reps.iter().enumerate() {
                    if k != 1 {
                        t = t.repeat_dim(pa(i, r), k as usize);
                        shape[i] *= k as usize;
                    }
                }
                one(Val::Gpu { shape, t, int: v.is_int() })
            }
            "ConstantOfShape" => {
                let shape: Vec<usize> = self.ints(inp(0)?)?.into_iter().map(|d| d as usize).collect();
                let k = shape.iter().product();
                one(match n.attr("value") {
                    Some(Attr::Tensor(t)) => match &t.data {
                        Data::I(x) => cpu_i(shape, vec![x.first().copied().unwrap_or(0); k]),
                        Data::F(x) => {
                            let v = x.first().copied().unwrap_or(0.0);
                            if k > 4096 { self.g(shape.clone(), Tensor::<R>::full(phys(&shape)?, v, self.opts())) } else { cpu_f(shape, vec![v; k]) }
                        }
                    },
                    _ => if k > 4096 { self.g(shape.clone(), Tensor::<R>::zeros(phys(&shape)?, self.opts())) } else { cpu_f(shape, vec![0.0; k]) },
                })
            }
            "Range" => {
                let (s, l, d) = (self.cpu(inp(0)?)?, self.cpu(inp(1)?)?, self.cpu(inp(2)?)?);
                match (&s.data, &l.data, &d.data) {
                    (Data::I(s), Data::I(l), Data::I(d)) => {
                        let (s, l, d) = (s[0], l[0], d[0]);
                        let k = (((l - s) as f64) / d as f64).ceil().max(0.0) as i64;
                        one(cpu_i(vec![k as usize], (0..k).map(|i| s + i * d).collect()))
                    }
                    _ => {
                        let (s, l, d) = (self.floats(inp(0)?)?[0], self.floats(inp(1)?)?[0], self.floats(inp(2)?)?[0]);
                        let k = ((l - s) / d).ceil().max(0.0) as usize;
                        one(cpu_f(vec![k], (0..k).map(|i| s + i as f32 * d).collect()))
                    }
                }
            }
            "Cast" | "CastLike" => {
                let v = inp(0)?;
                let to = if n.op == "Cast" {
                    n.int("to", dt::FLOAT)
                } else if inp(1)?.is_int() {
                    dt::INT64
                } else {
                    dt::FLOAT
                };
                let to_int = !matches!(to, dt::FLOAT | dt::FLOAT16 | dt::DOUBLE | dt::BFLOAT16);
                match v {
                    Val::Cpu(c) => one(match (&c.data, to_int) {
                        (Data::F(x), true) => cpu_i(c.shape.clone(), x.iter().map(|&f| if to == dt::BOOL { (f != 0.0) as i64 } else { f as i64 }).collect()),
                        (Data::I(x), false) => cpu_f(c.shape.clone(), x.iter().map(|&i| i as f32).collect()),
                        (Data::I(x), true) if to == dt::BOOL => cpu_i(c.shape.clone(), x.iter().map(|&i| (i != 0) as i64).collect()),
                        _ => v.clone(),
                    }),
                    Val::Gpu { shape, t, .. } => {
                        let t = if to == dt::BOOL {
                            t.clone().not_equal_elem(0.0).float()
                        } else if to_int {
                            // truncation toward zero
                            let m = t.clone().lower_elem(0.0);
                            t.clone().floor().mask_where(m, t.clone().ceil())
                        } else {
                            t.clone()
                        };
                        one(Val::Gpu { shape: shape.clone(), t, int: to_int })
                    }
                }
            }
            // ---- reductions ----
            "ReduceMean" | "ReduceSum" | "ReduceMax" | "ReduceMin" | "ReduceProd" | "ReduceL2" | "ReduceL1" | "ReduceSumSquare" | "ReduceLogSumExp" => {
                let v = inp(0)?;
                let r = v.shape().len();
                let axes_in = if (n.op == "ReduceSum" && opset >= 13) || opset >= 18 { opt(1).map(|a| self.ints(a)).transpose()? } else { n.ints("axes") };
                let keep = n.int("keepdims", 1) != 0;
                let axes: Vec<usize> = match axes_in {
                    Some(a) if !a.is_empty() => a.iter().map(|&x| axis(x, r)).collect::<Result<_>>()?,
                    _ if n.int("noop_with_empty_axes", 0) != 0 => return one(v.clone()),
                    _ => (0..r).collect(),
                };
                if !any_gpu && numel(v.shape()) <= 4096 {
                    return one(self.reduce_cpu(&n.op, v, &axes, keep)?);
                }
                let mut t = self.gpu(v)?;
                match n.op.as_str() {
                    "ReduceL2" | "ReduceSumSquare" => t = t.powi_scalar(2),
                    "ReduceL1" => t = t.abs(),
                    _ => {}
                }
                let lse_max = if n.op == "ReduceLogSumExp" {
                    let mut m = t.clone();
                    for &a in &axes {
                        m = m.max_dim(pa(a, r));
                    }
                    t = (t - m.clone()).exp();
                    Some(m)
                } else {
                    None
                };
                for &a in &axes {
                    let d = pa(a, r);
                    t = match n.op.as_str() {
                        "ReduceMean" => t.mean_dim(d),
                        "ReduceMax" => t.max_dim(d),
                        "ReduceMin" => t.min_dim(d),
                        "ReduceProd" => t.prod_dim(d),
                        _ => t.sum_dim(d),
                    };
                }
                if n.op == "ReduceL2" {
                    t = t.sqrt();
                }
                if let Some(m) = lse_max {
                    t = t.log() + m;
                }
                let mut shape = v.shape().to_vec();
                for &a in &axes {
                    shape[a] = 1;
                }
                let out = Val::Gpu { shape: shape.clone(), t, int: v.is_int() };
                let fin: Vec<usize> = if keep { shape } else { v.shape().iter().enumerate().filter(|(i, _)| !axes.contains(i)).map(|(_, &d)| d).collect() };
                one(self.reshape_g(&out, fin)?)
            }
            "ArgMax" | "ArgMin" => {
                let v = inp(0)?;
                let r = v.shape().len();
                let a = axis(n.int("axis", 0), r)?;
                let t = self.gpu(v)?;
                let idx = if n.op == "ArgMax" { t.argmax(pa(a, r)) } else { t.argmin(pa(a, r)) };
                let mut shape = v.shape().to_vec();
                shape[a] = 1;
                let out = Val::Gpu { shape: shape.clone(), t: idx.float(), int: true };
                if n.int("keepdims", 1) == 0 {
                    shape.remove(a);
                }
                one(self.reshape_g(&out, shape)?)
            }
            "Softmax" | "LogSoftmax" => {
                let v = inp(0)?;
                let r = v.shape().len();
                let default = if opset >= 13 { -1 } else { 1 };
                let a = axis(n.int("axis", default), r)?;
                let t = self.gpu(v)?;
                let f = |t: Tensor<R>, d: usize| if n.op == "Softmax" { softmax(t, d) } else { log_softmax(t, d) };
                if opset >= 13 || a == r - 1 {
                    return one(self.g(v.shape().to_vec(), f(t, pa(a, r))));
                }
                // opset < 13: softmax over the flattened trailing dims
                let s2 = vec![numel(&v.shape()[..a]), numel(&v.shape()[a..])];
                let y = f(t.reshape(phys(&s2)?), R - 1).reshape(phys(v.shape())?);
                one(self.g(v.shape().to_vec(), y))
            }
            // ---- nn ----
            "Conv" => one(self.conv(n, inp(0)?, inp(1)?, opt(2))?),
            "ConvTranspose" => one(self.conv_t(n, inp(0)?, inp(1)?, opt(2))?),
            "MatMul" => one(self.matmul(inp(0)?, inp(1)?)?),
            "Gemm" => {
                let (mut a, mut b) = (inp(0)?.clone(), inp(1)?.clone());
                if n.int("transA", 0) != 0 {
                    a = self.transpose2(&a)?;
                }
                if n.int("transB", 0) != 0 {
                    b = self.transpose2(&b)?;
                }
                let y = self.matmul(&a, &b)?;
                let (alpha, beta) = (n.float("alpha", 1.0) as f64, n.float("beta", 1.0) as f64);
                let mut t = self.gpu(&y)? * alpha;
                let mut shape = y.shape().to_vec();
                if let Some(c) = opt(2) {
                    shape = broadcast(&shape, c.shape())?;
                    t = t + self.gpu(c)? * beta;
                }
                one(self.g(shape, t))
            }
            "BatchNormalization" => {
                let x = inp(0)?;
                let c = x.shape()[1];
                let r = x.shape().len();
                let p = |i: usize| -> Result<Tensor<R>> {
                    let mut s = vec![1; r];
                    s[1] = c;
                    Ok(self.gpu(inp(i)?)?.reshape(phys(&s)?))
                };
                let eps = n.float("epsilon", 1e-5) as f64;
                let y = (self.gpu(x)? - p(3)?) / (p(4)? + eps).sqrt() * p(1)? + p(2)?;
                one(self.g(x.shape().to_vec(), y))
            }
            "InstanceNormalization" => {
                let x = inp(0)?;
                let s = x.shape().to_vec();
                let (b, c) = (s[0], s[1]);
                let eps = n.float("epsilon", 1e-5) as f64;
                let t = self.gpu(x)?.reshape(phys(&[b, c, numel(&s[2..])])?);
                let mean = t.clone().mean_dim(R - 1);
                let d = t - mean;
                let var = d.clone().powi_scalar(2).mean_dim(R - 1);
                let y = (d / (var + eps).sqrt()).reshape(phys(&s)?);
                let mut ps = vec![1; s.len()];
                ps[1] = c;
                let y = y * self.gpu(inp(1)?)?.reshape(phys(&ps)?) + self.gpu(inp(2)?)?.reshape(phys(&ps)?);
                one(self.g(s, y))
            }
            "LayerNormalization" => {
                let x = inp(0)?;
                let s = x.shape().to_vec();
                let a = axis(n.int("axis", -1), s.len())?;
                let eps = n.float("epsilon", 1e-5) as f64;
                let t = self.gpu(x)?.reshape(phys(&[numel(&s[..a]), numel(&s[a..])])?);
                let mean = t.clone().mean_dim(R - 1);
                let d = t - mean;
                let var = d.clone().powi_scalar(2).mean_dim(R - 1);
                let mut y = (d / (var + eps).sqrt()).reshape(phys(&s)?);
                y = y * self.gpu(inp(1)?)?;
                if let Some(b) = opt(2) {
                    y = y + self.gpu(b)?;
                }
                one(self.g(s, y))
            }
            "GroupNormalization" => {
                let x = inp(0)?;
                let s = x.shape().to_vec();
                let (b, c) = (s[0], s[1]);
                let gr = n.int("num_groups", 1) as usize;
                let eps = n.float("epsilon", 1e-5) as f64;
                let t = self.gpu(x)?.reshape(phys(&[b, gr, numel(&s[1..]) / gr])?);
                let mean = t.clone().mean_dim(R - 1);
                let d = t - mean;
                let var = d.clone().powi_scalar(2).mean_dim(R - 1);
                let y = (d / (var + eps).sqrt()).reshape(phys(&s)?);
                let mut ps = vec![1; s.len()];
                ps[1] = c;
                let (sc, bi) = (self.gpu(inp(1)?)?, self.gpu(inp(2)?)?);
                let (sc, bi) = if numel(inp(1)?.shape()) == c { (sc.reshape(phys(&ps)?), bi.reshape(phys(&ps)?)) } else { bail!("GroupNormalization with per-group scale is not supported") };
                one(self.g(s, y * sc + bi))
            }
            "GlobalAveragePool" | "GlobalMaxPool" => {
                let x = inp(0)?;
                let s = x.shape().to_vec();
                let mut t = self.gpu(x)?;
                for a in 2..s.len() {
                    t = if n.op == "GlobalAveragePool" { t.mean_dim(pa(a, s.len())) } else { t.max_dim(pa(a, s.len())) };
                }
                let mut o = s.clone();
                for d in o.iter_mut().skip(2) {
                    *d = 1;
                }
                one(self.g(o, t))
            }
            "MaxPool" | "AveragePool" => one(self.pool(n, inp(0)?)?),
            "DepthToSpace" | "SpaceToDepth" => {
                let x = inp(0)?;
                let s = x.shape().to_vec();
                ensure!(s.len() == 4, "{} expects 4-D input", n.op);
                let bs = n.int("blocksize", 2) as usize;
                let (b, c, h, w) = (s[0], s[1], s[2], s[3]);
                let t = self.gpu(x)?;
                let y = if n.op == "DepthToSpace" {
                    let oc = c / (bs * bs);
                    let t6 = if n.str("mode", "DCR") == "CRD" {
                        t.reshape(phys(&[b, oc, bs, bs, h, w])?).permute(perm6([0, 1, 4, 2, 5, 3]))
                    } else {
                        t.reshape(phys(&[b, bs, bs, oc, h, w])?).permute(perm6([0, 3, 4, 1, 5, 2]))
                    };
                    (t6.reshape(phys(&[b, oc, h * bs, w * bs])?), vec![b, oc, h * bs, w * bs])
                } else {
                    let t6 = t.reshape(phys(&[b, c, h / bs, bs, w / bs, bs])?).permute(perm6([0, 3, 5, 1, 2, 4]));
                    (t6.reshape(phys(&[b, c * bs * bs, h / bs, w / bs])?), vec![b, c * bs * bs, h / bs, w / bs])
                };
                one(self.g(y.1, y.0))
            }
            "Pad" => one(self.pad(n, inp(0)?, opt(1), opt(2), opt(3), opset)?),
            "Resize" | "Upsample" => one(self.resize(n, ins, opset)?),
            "Einsum" => one(self.einsum(n, ins)?),
            "CumSum" => {
                let x = inp(0)?;
                let r = x.shape().len();
                let a = axis(self.ints(inp(1)?)?[0], r)?;
                ensure!(n.int("exclusive", 0) == 0 && n.int("reverse", 0) == 0, "CumSum exclusive/reverse is not supported");
                let t = self.gpu(x)?.cumsum(pa(a, r));
                one(Val::Gpu { shape: x.shape().to_vec(), t, int: x.is_int() })
            }
            "Trilu" => {
                let x = inp(0)?;
                let s = x.shape().to_vec();
                let k = opt(1).map(|v| self.ints(v)).transpose()?.map(|v| v[0]).unwrap_or(0);
                let upper = n.int("upper", 1) != 0;
                let (h, w) = (s[s.len() - 2], s[s.len() - 1]);
                let mask: Vec<f32> = (0..h * w)
                    .map(|i| {
                        let (r, c) = ((i / w) as i64, (i % w) as i64);
                        (if upper { c - r >= k } else { c - r <= k }) as i32 as f32
                    })
                    .collect();
                let m = self.upload(&[h, w], mask)?;
                one(Val::Gpu { shape: s, t: self.gpu(x)? * m, int: x.is_int() })
            }
            "DynamicQuantizeLinear" => {
                // on the CPU: GPU f32 division is not correctly rounded, and one level off changes the next layer
                let x = inp(0)?;
                let v = self.floats(x)?;
                let mn = v.iter().fold(0f32, |a, &b| a.min(b));
                let mx = v.iter().fold(0f32, |a, &b| a.max(b));
                let scale = (mx - mn) / 255.0;
                let (scale, zp) = if scale == 0.0 { (1.0, 0.0) } else { (scale, (0.0 - mn / scale).clamp(0.0, 255.0).round_ties_even()) };
                let q: Vec<f32> = v.iter().map(|&f| ((f / scale).round_ties_even() + zp).clamp(0.0, 255.0)).collect();
                let t = self.upload(x.shape(), q)?;
                Ok(vec![Val::Gpu { shape: x.shape().to_vec(), t, int: true }, cpu_f(vec![], vec![if mx == mn { 1.0 } else { scale }]), cpu_i(vec![], vec![zp as i64])])
            }
            "QuantizeLinear" => {
                let (x, sc) = (inp(0)?, inp(1)?);
                let r = x.shape().len();
                let zp = opt(2);
                // int8 zero points (dtype is not tracked): treat any negative one as signed
                let signed = zp.is_some_and(|z| self.ints(z).map(|v| v.iter().any(|&q| q < 0)).unwrap_or(false));
                let (lo, hi) = if signed { (-128.0, 127.0) } else { (0.0, 255.0) };
                let a = axis(n.int("axis", 1), r.max(1))?;
                let bshape = |v: &Val| -> Vec<usize> {
                    if numel(v.shape()) <= 1 {
                        vec![1; r]
                    } else {
                        let mut s = vec![1; r];
                        s[a] = numel(v.shape());
                        s
                    }
                };
                let st = self.gpu(sc)?.reshape(phys(&bshape(sc))?);
                let mut y = (self.gpu(x)? / st).round();
                if let Some(z) = zp {
                    y = y + self.gpu(z)?.reshape(phys(&bshape(z))?);
                }
                one(Val::Gpu { shape: x.shape().to_vec(), t: y.clamp(lo, hi), int: true })
            }
            "DequantizeLinear" => {
                let (x, sc) = (inp(0)?, inp(1)?);
                let r = x.shape().len();
                let a = axis(n.int("axis", 1), r.max(1))?;
                let bshape = |v: &Val| -> Vec<usize> {
                    if numel(v.shape()) <= 1 {
                        vec![1; r]
                    } else {
                        let mut s = vec![1; r];
                        s[a] = numel(v.shape());
                        s
                    }
                };
                let mut t = self.gpu(x)?;
                if let Some(z) = opt(2) {
                    t = t - self.gpu(z)?.reshape(phys(&bshape(z))?);
                }
                one(self.g(x.shape().to_vec(), t * self.gpu(sc)?.reshape(phys(&bshape(sc))?)))
            }
            "ConvInteger" | "MatMulInteger" => {
                let (x, w) = (inp(0)?, inp(1)?);
                let shift = |v: &Val, z: Option<&Val>, wz: bool| -> Result<Val> {
                    let mut t = self.gpu(v)?;
                    if let Some(z) = z {
                        let zs = if wz && numel(z.shape()) > 1 {
                            // per output channel zero point
                            let mut s = vec![1; v.shape().len()];
                            if n.op == "ConvInteger" { s[0] = numel(z.shape()) } else { *s.last_mut().unwrap() = numel(z.shape()) }
                            s
                        } else {
                            vec![]
                        };
                        let zt = self.gpu(z)?;
                        t = t - if zs.is_empty() { zt } else { zt.reshape(phys(&zs)?) };
                    }
                    Ok(self.g(v.shape().to_vec(), t))
                };
                let (xs, ws) = (shift(x, opt(2), false)?, shift(w, opt(3), true)?);
                // exact integer result in f32: split x into 4-bit halves so no partial sum exceeds 2^24
                let xt = self.gpu(&xs)?;
                let hi = (xt.clone() / 16.0).floor();
                let lo = xt - hi.clone() * 16.0;
                let f = |t: Tensor<R>| -> Result<Val> {
                    let v = self.g(xs.shape().to_vec(), t);
                    if n.op == "ConvInteger" { self.conv(n, &v, &ws, None) } else { self.matmul(&v, &ws) }
                };
                let (yh, yl) = (f(hi)?, f(lo)?);
                let shape = yh.shape().to_vec();
                one(Val::Gpu { shape, t: self.gpu(&yh)? * 16.0 + self.gpu(&yl)?, int: true })
            }
            "ScatterND" => {
                let (x, iv, u) = (inp(0)?, inp(1)?, inp(2)?);
                ensure!(n.str("reduction", "none") == "none", "ScatterND reduction is not supported");
                let xs = x.shape().to_vec();
                let is = iv.shape().to_vec();
                let k = *is.last().ok_or_else(|| anyhow!("ScatterND indices must have rank >= 1"))?;
                let rows = numel(&xs[..k]);
                let inner = numel(&xs[k..]);
                let idx = self.ints(iv)?;
                let lin: Vec<i64> = idx
                    .chunks(k.max(1))
                    .map(|c| {
                        let mut l = 0i64;
                        for (d, &v) in c.iter().enumerate() {
                            let v = if v < 0 { v + xs[d] as i64 } else { v };
                            l = l * xs[d] as i64 + v;
                        }
                        l
                    })
                    .collect();
                if !any_gpu {
                    let (xc, uc) = (self.cpu(x)?, self.cpu(u)?);
                    let mut data = xc.data.clone();
                    for (j, &l) in lin.iter().enumerate() {
                        for q in 0..inner {
                            let (dst, src) = (l as usize * inner + q, j * inner + q);
                            match (&mut data, &uc.data) {
                                (Data::F(d), Data::F(s)) => d[dst] = s[src],
                                (Data::I(d), Data::I(s)) => d[dst] = s[src],
                                (Data::F(d), Data::I(s)) => d[dst] = s[src] as f32,
                                (Data::I(d), Data::F(s)) => d[dst] = s[src] as i64,
                            }
                        }
                    }
                    return one(Val::Cpu(CpuT { shape: xs, data }));
                }
                let flat = self.gpu(x)?.reshape(phys(&[rows, inner])?);
                let it = Tensor::<1, Int>::from_data(TensorData::new(lin.clone(), [lin.len()]), self.dev);
                let upd = self.gpu(u)?.reshape(phys(&[lin.len(), inner])?);
                let y = flat.select_assign(R - 2, it, upd, burn::tensor::IndexingUpdateOp::Assign).reshape(phys(&xs)?);
                one(Val::Gpu { shape: xs, t: y, int: x.is_int() })
            }
            other => bail!("Unsupported ONNX operator: {other}"),
        }
    }

    fn unary_cpu(&self, n: &Node, v: &Val) -> Result<Val> {
        let c = self.cpu(v)?;
        Ok(match c.data {
            Data::I(x) => cpu_i(
                c.shape,
                x.into_iter()
                    .map(|i| match n.op.as_str() {
                        "Abs" => i.abs(),
                        "Neg" => -i,
                        "Sign" => i.signum(),
                        "Not" => (i == 0) as i64,
                        "Relu" => i.max(0),
                        _ => i,
                    })
                    .collect(),
            ),
            Data::F(x) => {
                let a = n.float("alpha", 0.01);
                cpu_f(
                    c.shape,
                    x.into_iter()
                        .map(|f| match n.op.as_str() {
                            "Relu" => f.max(0.0),
                            "Sigmoid" => 1.0 / (1.0 + (-f).exp()),
                            "Tanh" => f.tanh(),
                            "Exp" => f.exp(),
                            "Log" => f.ln(),
                            "Sqrt" => f.sqrt(),
                            "Abs" => f.abs(),
                            "Neg" => -f,
                            "Floor" => f.floor(),
                            "Ceil" => f.ceil(),
                            "Round" => f.round_ties_even(),
                            "Sin" => f.sin(),
                            "Cos" => f.cos(),
                            "Reciprocal" => 1.0 / f,
                            "LeakyRelu" => {
                                if f < 0.0 {
                                    f * a
                                } else {
                                    f
                                }
                            }
                            "Sign" => f.signum() * (f != 0.0) as i32 as f32,
                            "Not" => (f == 0.0) as i32 as f32,
                            _ => f,
                        })
                        .collect(),
                )
            }
        })
    }

    fn binary(&self, op: &str, a: &Val, b: &Val, fmod: bool, on_gpu: bool) -> Result<Vec<Val>> {
        let shape = broadcast(a.shape(), b.shape())?;
        let cmp = matches!(op, "Equal" | "Less" | "Greater" | "LessOrEqual" | "GreaterOrEqual" | "And" | "Or" | "Xor");
        let int = a.is_int() && b.is_int();
        if !on_gpu {
            let (ac, bc) = (self.cpu(a)?, self.cpu(b)?);
            let k = numel(&shape);
            if let (Data::I(x), Data::I(y), false) = (&ac.data, &bc.data, cmp) {
                let v = (0..k)
                    .map(|i| {
                        let (p, q) = (x[bidx(i, &shape, &ac.shape)], y[bidx(i, &shape, &bc.shape)]);
                        match op {
                            "Add" => p + q,
                            "Sub" => p - q,
                            "Mul" => p * q,
                            "Div" => {
                                if q == 0 {
                                    0
                                } else {
                                    p / q
                                }
                            }
                            "Pow" => p.pow(q.max(0) as u32),
                            "Mod" => {
                                if q == 0 {
                                    0
                                } else if fmod {
                                    p % q
                                } else {
                                    p.rem_euclid(q) * q.signum().max(0) + if q < 0 { -((-p).rem_euclid(-q)) } else { 0 }
                                }
                            }
                            "Min" => p.min(q),
                            "Max" => p.max(q),
                            _ => 0,
                        }
                    })
                    .collect();
                return Ok(vec![cpu_i(shape, v)]);
            }
            let f = |d: &Data| -> Vec<f64> {
                match d {
                    Data::F(v) => v.iter().map(|&x| x as f64).collect(),
                    Data::I(v) => v.iter().map(|&x| x as f64).collect(),
                }
            };
            let (x, y) = (f(&ac.data), f(&bc.data));
            let vals: Vec<f64> = (0..k)
                .map(|i| {
                    let (p, q) = (x[bidx(i, &shape, &ac.shape)], y[bidx(i, &shape, &bc.shape)]);
                    let bl = |c: bool| c as i32 as f64;
                    match op {
                        "Add" => (p as f32 + q as f32) as f64,
                        "Sub" => (p as f32 - q as f32) as f64,
                        "Mul" => (p as f32 * q as f32) as f64,
                        "Div" => (p as f32 / q as f32) as f64,
                        "Pow" => (p as f32).powf(q as f32) as f64,
                        "Mod" => {
                            if fmod {
                                p % q
                            } else {
                                p - q * (p / q).floor()
                            }
                        }
                        "Min" => p.min(q),
                        "Max" => p.max(q),
                        "Equal" => bl(p == q),
                        "Less" => bl(p < q),
                        "Greater" => bl(p > q),
                        "LessOrEqual" => bl(p <= q),
                        "GreaterOrEqual" => bl(p >= q),
                        "And" => bl(p != 0.0 && q != 0.0),
                        "Or" => bl(p != 0.0 || q != 0.0),
                        "Xor" => bl((p != 0.0) != (q != 0.0)),
                        _ => 0.0,
                    }
                })
                .collect();
            return Ok(vec![if cmp { cpu_i(shape, vals.into_iter().map(|v| v as i64).collect()) } else { cpu_f(shape, vals.into_iter().map(|v| v as f32).collect()) }]);
        }
        let p = phys(&shape)?;
        let (x, y) = (self.gpu(a)?, self.gpu(b)?);
        let t = match op {
            "Add" => x + y,
            "Sub" => x - y,
            "Mul" => x * y,
            "Div" => {
                if int {
                    let q = x / y;
                    let m = q.clone().lower_elem(0.0);
                    q.clone().floor().mask_where(m, q.ceil())
                } else {
                    x / y
                }
            }
            "Pow" => {
                if let Val::Cpu(c) = b
                    && numel(&c.shape) == 1
                {
                    let e = self.floats(b)?[0];
                    if e == 2.0 { x.powi_scalar(2).expand(p) } else if e == 0.5 { x.sqrt().expand(p) } else { x.powf_scalar(e as f64).expand(p) }
                } else {
                    x.expand(p).powf(y.expand(p))
                }
            }
            "Mod" => {
                if fmod {
                    x.expand(p).fmod(y.expand(p))
                } else {
                    x.expand(p).remainder(y.expand(p))
                }
            }
            "Min" => x.expand(p).min_pair(y.expand(p)),
            "Max" => x.expand(p).max_pair(y.expand(p)),
            "Equal" => x.expand(p).equal(y.expand(p)).float(),
            "Less" => x.expand(p).lower(y.expand(p)).float(),
            "Greater" => x.expand(p).greater(y.expand(p)).float(),
            "LessOrEqual" => x.expand(p).lower_equal(y.expand(p)).float(),
            "GreaterOrEqual" => x.expand(p).greater_equal(y.expand(p)).float(),
            "And" => (x * y).not_equal_elem(0.0).float().expand(p),
            "Or" => (x.abs() + y.abs()).not_equal_elem(0.0).float().expand(p),
            "Xor" => (x.not_equal_elem(0.0).float() - y.not_equal_elem(0.0).float()).not_equal_elem(0.0).float().expand(p),
            _ => bail!("unsupported binary op {op}"),
        };
        Ok(vec![Val::Gpu { shape, t, int: int || cmp }])
    }

    fn reduce_cpu(&self, op: &str, v: &Val, axes: &[usize], keep: bool) -> Result<Val> {
        let c = self.cpu(v)?;
        let s = &c.shape;
        let mut os = s.clone();
        for &a in axes {
            os[a] = 1;
        }
        let x: Vec<f64> = match &c.data {
            Data::F(v) => v.iter().map(|&f| f as f64).collect(),
            Data::I(v) => v.iter().map(|&i| i as f64).collect(),
        };
        let k = numel(&os);
        let init = match op {
            "ReduceMax" => f64::NEG_INFINITY,
            "ReduceMin" => f64::INFINITY,
            "ReduceProd" => 1.0,
            _ => 0.0,
        };
        let mut acc = vec![init; k];
        let mut cnt = vec![0usize; k];
        for (i, &val) in x.iter().enumerate() {
            let o = {
                let mut rem = i;
                let mut idx = 0;
                let mut stride = 1;
                for d in (0..s.len()).rev() {
                    let cd = rem % s[d];
                    rem /= s[d];
                    if os[d] != 1 {
                        idx += cd * stride;
                    }
                    stride *= os[d];
                }
                idx
            };
            cnt[o] += 1;
            acc[o] = match op {
                "ReduceMax" => acc[o].max(val),
                "ReduceMin" => acc[o].min(val),
                "ReduceProd" => acc[o] * val,
                "ReduceL1" => acc[o] + val.abs(),
                "ReduceL2" | "ReduceSumSquare" => acc[o] + val * val,
                "ReduceLogSumExp" => acc[o] + val.exp(),
                _ => acc[o] + val,
            };
        }
        for (o, a) in acc.iter_mut().enumerate() {
            match op {
                "ReduceMean" => *a /= cnt[o].max(1) as f64,
                "ReduceL2" => *a = a.sqrt(),
                "ReduceLogSumExp" => *a = a.ln(),
                _ => {}
            }
        }
        let fin: Vec<usize> = if keep { os } else { s.iter().enumerate().filter(|(i, _)| !axes.contains(i)).map(|(_, &d)| d).collect() };
        Ok(match c.data {
            Data::I(_) if op != "ReduceMean" => cpu_i(fin, acc.into_iter().map(|v| v as i64).collect()),
            _ => cpu_f(fin, acc.into_iter().map(|v| v as f32).collect()),
        })
    }

    fn narrow(&self, v: &Val, a: usize, start: usize, len: usize) -> Result<Val> {
        let r = v.shape().len();
        let mut shape = v.shape().to_vec();
        shape[a] = len;
        Ok(match v {
            Val::Cpu(c) => {
                let idx: Vec<i64> = (start as i64..(start + len) as i64).collect();
                return self.take(&Val::Cpu(c.clone()), a, &idx);
            }
            Val::Gpu { t, int, .. } => Val::Gpu { t: t.clone().narrow(pa(a, r), start, len), shape, int: *int },
        })
    }

    /// Select indices along an axis (keeps the axis, length = idx.len()).
    fn take(&self, v: &Val, a: usize, idx: &[i64]) -> Result<Val> {
        let r = v.shape().len();
        let mut shape = v.shape().to_vec();
        let d = shape[a];
        ensure!(idx.iter().all(|&i| i >= 0 && (i as usize) < d), "index out of range for axis of size {d}");
        shape[a] = idx.len();
        match v {
            Val::Cpu(c) => {
                let outer = numel(&c.shape[..a]);
                let inner = numel(&c.shape[a + 1..]);
                let mut flat = Vec::with_capacity(outer * idx.len() * inner);
                for o in 0..outer {
                    for &i in idx {
                        for k in 0..inner {
                            flat.push((o * d + i as usize) * inner + k);
                        }
                    }
                }
                Ok(Val::Cpu(CpuT { shape, data: gather_flat(&c.data, &flat) }))
            }
            Val::Gpu { t, int, .. } => {
                let it = Tensor::<1, Int>::from_data(TensorData::new(idx.to_vec(), [idx.len()]), self.dev);
                Ok(Val::Gpu { t: t.clone().select(pa(a, r), it), shape, int: *int })
            }
        }
    }

    fn transpose2(&self, v: &Val) -> Result<Val> {
        let s = v.shape();
        ensure!(s.len() == 2, "Gemm expects 2-D inputs");
        Ok(Val::Gpu { shape: vec![s[1], s[0]], t: self.gpu(v)?.swap_dims(R - 2, R - 1), int: false })
    }

    fn matmul(&self, a: &Val, b: &Val) -> Result<Val> {
        let (mut sa, mut sb) = (a.shape().to_vec(), b.shape().to_vec());
        let (va, vb) = (sa.len() == 1, sb.len() == 1);
        if va {
            sa.insert(0, 1);
        }
        if vb {
            sb.push(1);
        }
        ensure!(sa[sa.len() - 1] == sb[sb.len() - 2], "MatMul shape mismatch {sa:?} x {sb:?}");
        let batch = broadcast(&sa[..sa.len() - 2], &sb[..sb.len() - 2])?;
        let mut fa = batch.clone();
        fa.extend_from_slice(&sa[sa.len() - 2..]);
        let mut fb = batch.clone();
        fb.extend_from_slice(&sb[sb.len() - 2..]);
        let ta = self.gpu(a)?.reshape(phys(&sa)?).expand(phys(&fa)?);
        let tb = self.gpu(b)?.reshape(phys(&sb)?).expand(phys(&fb)?);
        let t = ta.matmul(tb);
        let mut shape = batch;
        if !va {
            shape.push(sa[sa.len() - 2]);
        }
        if !vb {
            shape.push(sb[sb.len() - 1]);
        }
        Ok(self.g(shape.clone(), t.reshape(phys(&shape)?)))
    }

    /// (pads begin, pads end) per spatial dim, resolving auto_pad.
    fn conv_pads(&self, n: &Node, input: &[usize], k: &[usize], strides: &[usize], dil: &[usize]) -> Vec<(usize, usize)> {
        let sp = input.len();
        let auto = n.str("auto_pad", "NOTSET");
        if auto == "SAME_UPPER" || auto == "SAME_LOWER" {
            return (0..sp)
                .map(|i| {
                    let out = input[i].div_ceil(strides[i]);
                    let total = ((out - 1) * strides[i] + (k[i] - 1) * dil[i] + 1).saturating_sub(input[i]);
                    let small = total / 2;
                    if auto == "SAME_UPPER" { (small, total - small) } else { (total - small, small) }
                })
                .collect();
        }
        if auto == "VALID" {
            return vec![(0, 0); sp];
        }
        let p = n.ints("pads").unwrap_or_else(|| vec![0; 2 * sp]);
        (0..sp).map(|i| (p[i] as usize, p[i + sp] as usize)).collect()
    }

    fn conv(&self, n: &Node, x: &Val, w: &Val, b: Option<&Val>) -> Result<Val> {
        let xs = x.shape().to_vec();
        let ws = w.shape().to_vec();
        let sp = xs.len() - 2;
        ensure!(sp == 1 || sp == 2, "only 1-D and 2-D Conv are supported");
        let strides: Vec<usize> = n.ints("strides").map(|v| v.iter().map(|&x| x as usize).collect()).unwrap_or(vec![1; sp]);
        let dil: Vec<usize> = n.ints("dilations").map(|v| v.iter().map(|&x| x as usize).collect()).unwrap_or(vec![1; sp]);
        let groups = n.int("group", 1) as usize;
        let pads = self.conv_pads(n, &xs[2..], &ws[2..], &strides, &dil);
        let bias = b.map(|b| self.gpu(b).map(|t| t.reshape([numel(b.shape())]))).transpose()?;
        let xt = self.gpu(x)?;
        let wt = self.gpu(w)?;
        if sp == 2 {
            let x4 = xt.reshape([xs[0], xs[1], xs[2], xs[3]]);
            let w4 = wt.reshape([ws[0], ws[1], ws[2], ws[3]]);
            let mut o = ConvOptions::new([strides[0], strides[1]], [0, 0], [dil[0], dil[1]], groups);
            o.padding = [pads[0], pads[1]];
            let y = conv2d(x4, w4, bias, o);
            let s = y.dims().to_vec();
            return Ok(self.g(s.clone(), y.reshape(phys(&s)?)));
        }
        let x3 = xt.reshape([xs[0], xs[1], xs[2]]);
        let w3 = wt.reshape([ws[0], ws[1], ws[2]]);
        let mut o = ConvOptions::new([strides[0]], [0], [dil[0]], groups);
        o.padding = [pads[0]];
        let y = conv1d(x3, w3, bias, o);
        let s = y.dims().to_vec();
        Ok(self.g(s.clone(), y.reshape(phys(&s)?)))
    }

    fn conv_t(&self, n: &Node, x: &Val, w: &Val, b: Option<&Val>) -> Result<Val> {
        let xs = x.shape().to_vec();
        let ws = w.shape().to_vec();
        let sp = xs.len() - 2;
        ensure!(sp == 1 || sp == 2, "only 1-D and 2-D ConvTranspose are supported");
        let strides: Vec<usize> = n.ints("strides").map(|v| v.iter().map(|&x| x as usize).collect()).unwrap_or(vec![1; sp]);
        let dil: Vec<usize> = n.ints("dilations").map(|v| v.iter().map(|&x| x as usize).collect()).unwrap_or(vec![1; sp]);
        let outp: Vec<usize> = n.ints("output_padding").map(|v| v.iter().map(|&x| x as usize).collect()).unwrap_or(vec![0; sp]);
        let groups = n.int("group", 1) as usize;
        let k = &ws[2..];
        let full: Vec<usize> = (0..sp).map(|i| (xs[2 + i] - 1) * strides[i] + (k[i] - 1) * dil[i] + 1 + outp[i]).collect();
        let pads: Vec<(usize, usize)> = match (n.ints("output_shape"), n.str("auto_pad", "NOTSET").as_str()) {
            (Some(os), _) => (0..sp)
                .map(|i| {
                    let total = full[i] - os[os.len() - sp + i] as usize;
                    (total / 2, total - total / 2)
                })
                .collect(),
            (None, "SAME_UPPER" | "SAME_LOWER") => (0..sp)
                .map(|i| {
                    let total = full[i] - xs[2 + i] * strides[i];
                    let small = total / 2;
                    if n.str("auto_pad", "") == "SAME_UPPER" { (small, total - small) } else { (total - small, small) }
                })
                .collect(),
            _ => {
                let p = n.ints("pads").unwrap_or_else(|| vec![0; 2 * sp]);
                (0..sp).map(|i| (p[i] as usize, p[i + sp] as usize)).collect()
            }
        };
        let bias = b.map(|b| self.gpu(b).map(|t| t.reshape([numel(b.shape())]))).transpose()?;
        let (xt, wt) = (self.gpu(x)?, self.gpu(w)?);
        if sp == 2 {
            let x4 = xt.reshape([xs[0], xs[1], xs[2], xs[3]]);
            let w4 = wt.reshape([ws[0], ws[1], ws[2], ws[3]]);
            let sym = pads.iter().all(|p| p.0 == p.1) && (0..2).all(|i| outp[i] < strides[i].max(dil[i]));
            let y = if sym {
                conv_transpose2d(x4, w4, bias, ConvTransposeOptions::new([strides[0], strides[1]], [pads[0].0, pads[1].0], [outp[0], outp[1]], [dil[0], dil[1]], groups))
            } else {
                let y = conv_transpose2d(x4, w4, bias, ConvTransposeOptions::new([strides[0], strides[1]], [0, 0], [outp[0], outp[1]], [dil[0], dil[1]], groups));
                let [bb, c, h, ww] = y.dims();
                y.slice([0..bb, 0..c, pads[0].0..h - pads[0].1, pads[1].0..ww - pads[1].1])
            };
            let s = y.dims().to_vec();
            return Ok(self.g(s.clone(), y.reshape(phys(&s)?)));
        }
        let x3 = xt.reshape([xs[0], xs[1], xs[2]]);
        let w3 = wt.reshape([ws[0], ws[1], ws[2]]);
        let y = conv_transpose1d(x3, w3, bias, ConvTransposeOptions::new([strides[0]], [0], [outp[0]], [dil[0]], groups));
        let [bb, c, l] = y.dims();
        let y = y.slice([0..bb, 0..c, pads[0].0..l - pads[0].1]);
        let s = y.dims().to_vec();
        Ok(self.g(s.clone(), y.reshape(phys(&s)?)))
    }

    fn pool(&self, n: &Node, x: &Val) -> Result<Val> {
        let xs = x.shape().to_vec();
        ensure!(xs.len() == 4, "only 2-D pooling is supported");
        let k: Vec<usize> = n.ints("kernel_shape").ok_or_else(|| anyhow!("pool without kernel_shape"))?.iter().map(|&v| v as usize).collect();
        let strides: Vec<usize> = n.ints("strides").map(|v| v.iter().map(|&x| x as usize).collect()).unwrap_or(vec![1; 2]);
        let dil: Vec<usize> = n.ints("dilations").map(|v| v.iter().map(|&x| x as usize).collect()).unwrap_or(vec![1; 2]);
        let pads = self.conv_pads(n, &xs[2..], &k, &strides, &dil);
        let ceil = n.int("ceil_mode", 0) != 0;
        let x4 = self.gpu(x)?.reshape([xs[0], xs[1], xs[2], xs[3]]);
        let y = if n.op == "MaxPool" {
            max_pool2d(
                x4,
                MaxPoolOptions::new([k[0], k[1]]).with_stride([strides[0], strides[1]]).with_padding_pairs([pads[0], pads[1]]).with_dilation([dil[0], dil[1]]).with_ceil_mode(ceil),
            )
        } else {
            avg_pool2d(
                x4,
                AvgPoolOptions::new([k[0], k[1]])
                    .with_stride([strides[0], strides[1]])
                    .with_padding_pairs([pads[0], pads[1]])
                    .with_count_include_pad(n.int("count_include_pad", 0) != 0)
                    .with_ceil_mode(ceil),
            )
        };
        let s = y.dims().to_vec();
        Ok(self.g(s.clone(), y.reshape(phys(&s)?)))
    }

    fn pad(&self, n: &Node, x: &Val, pads: Option<&Val>, cval: Option<&Val>, axes: Option<&Val>, opset: i64) -> Result<Val> {
        let s = x.shape().to_vec();
        let r = s.len();
        let raw = if opset >= 11 { self.ints(pads.ok_or_else(|| anyhow!("Pad without pads"))?)? } else { n.ints("pads").unwrap_or_default() };
        let axes: Vec<usize> = match axes {
            Some(a) => self.ints(a)?.iter().map(|&v| axis(v, r)).collect::<Result<_>>()?,
            None => (0..r).collect(),
        };
        let k = axes.len();
        let mut p = vec![(0i64, 0i64); r];
        for (i, &a) in axes.iter().enumerate() {
            p[a] = (raw[i], raw[i + k]);
        }
        let value = if opset >= 11 { cval.map(|c| self.floats(c)).transpose()?.map(|v| v[0]).unwrap_or(0.0) } else { n.float("value", 0.0) };
        let mode = n.str("mode", "constant");
        let mut t = self.gpu(x)?;
        let mut shape = s.clone();
        // negative pads crop
        for a in 0..r {
            let (b, e) = p[a];
            if b < 0 || e < 0 {
                let (cb, ce) = ((-b).max(0) as usize, (-e).max(0) as usize);
                t = t.narrow(pa(a, r), cb, shape[a] - cb - ce);
                shape[a] -= cb + ce;
                p[a] = (b.max(0), e.max(0));
            }
        }
        for a in 0..r {
            let (b, e) = (p[a].0 as usize, p[a].1 as usize);
            if b == 0 && e == 0 {
                continue;
            }
            let d = pa(a, r);
            let len = shape[a];
            let piece = |t: &Tensor<R>, idx: Vec<i64>| -> Tensor<R> {
                let n = idx.len();
                t.clone().select(d, Tensor::<1, Int>::from_data(TensorData::new(idx, [n]), self.dev))
            };
            let (before, after) = match mode.as_str() {
                "constant" => {
                    let mut pb = t.dims();
                    pb[d] = b;
                    let mut pe = t.dims();
                    pe[d] = e;
                    (Tensor::<R>::full(pb, value, self.opts()), Tensor::<R>::full(pe, value, self.opts()))
                }
                "reflect" => {
                    ensure!(b < len && e < len, "reflect padding larger than the input");
                    (piece(&t, (1..=b as i64).rev().collect()), piece(&t, (0..e as i64).map(|i| len as i64 - 2 - i).collect()))
                }
                "edge" => (piece(&t, vec![0; b]), piece(&t, vec![len as i64 - 1; e])),
                "wrap" => (piece(&t, (0..b as i64).map(|i| (len as i64 - b as i64 + i).rem_euclid(len as i64)).collect()), piece(&t, (0..e as i64).map(|i| i % len as i64).collect())),
                m => bail!("unsupported Pad mode {m}"),
            };
            let mut parts = vec![];
            if b > 0 {
                parts.push(before);
            }
            parts.push(t);
            if e > 0 {
                parts.push(after);
            }
            t = Tensor::cat(parts, d);
            shape[a] += b + e;
        }
        Ok(Val::Gpu { shape, t, int: x.is_int() })
    }

    /// `Resize` (opset 10+) and `Upsample`, with ONNX Runtime's coordinate math.
    fn resize(&self, n: &Node, ins: &[Option<Val>], opset: i64) -> Result<Val> {
        let x = ins[0].as_ref().ok_or_else(|| anyhow!("Resize without input"))?;
        let s = x.shape().to_vec();
        let r = s.len();
        let get = |i: usize| ins.get(i).and_then(|v| v.as_ref()).filter(|v| numel(v.shape()) > 0);
        let (scales, sizes): (Option<Vec<f32>>, Option<Vec<usize>>) = if n.op == "Upsample" {
            let sc = if opset >= 9 { self.floats(get(1).ok_or_else(|| anyhow!("Upsample without scales"))?)? } else { n.floats("scales").unwrap_or_default() };
            (Some(sc), None)
        } else if opset >= 11 {
            (get(2).map(|v| self.floats(v)).transpose()?, get(3).map(|v| self.ints(v).map(|x| x.into_iter().map(|d| d as usize).collect())).transpose()?)
        } else {
            (Some(self.floats(get(1).ok_or_else(|| anyhow!("Resize without scales"))?)?), None)
        };
        let axes: Vec<usize> = match n.ints("axes") {
            Some(a) => a.iter().map(|&v| axis(v, r)).collect::<Result<_>>()?,
            None => (0..r).collect(),
        };
        let mut out = s.clone();
        let mut scale = vec![1f32; r];
        for (i, &a) in axes.iter().enumerate() {
            if let Some(sz) = &sizes {
                out[a] = sz[i];
                scale[a] = sz[i] as f32 / s[a] as f32;
            } else if let Some(sc) = &scales {
                scale[a] = sc[i];
                out[a] = (s[a] as f32 * sc[i]).floor() as usize;
            }
        }
        let mode = n.str("mode", "nearest");
        let legacy = n.op == "Upsample" || opset < 11;
        let ctm = if legacy { "asymmetric".to_string() } else { n.str("coordinate_transformation_mode", "half_pixel") };
        let nearest_mode = if legacy { "floor".to_string() } else { n.str("nearest_mode", "round_prefer_floor") };
        let a_coef = n.float("cubic_coeff_a", -0.75);
        let exclude = n.int("exclude_outside", 0) != 0;
        let mut t = self.gpu(x)?;
        let changed: Vec<usize> = (0..r).filter(|&a| !(out[a] == s[a] && scale[a] == 1.0)).collect();
        if (mode == "linear" || mode == "bilinear") && r == 4 && changed == [2, 3] && numel(&out) <= 1 << 26 {
            // ONNX Runtime's UpsampleBilinear, evaluated in the same order
            let taps = |a: usize| -> (Vec<i64>, Vec<i64>, Vec<f32>, Vec<f32>) {
                let (inn, on, sc) = (s[a], out[a], scale[a]);
                let last = inn as f32 - 1.0;
                let (mut i1, mut i2, mut d1, mut d2) = (vec![], vec![], vec![], vec![]);
                for o in 0..on {
                    let x = orig_coord(&ctm, o, inn, on, sc).clamp(0.0, last);
                    let x1 = (x as i64).min(inn as i64 - 1);
                    let x2 = (x1 + 1).min(inn as i64 - 1);
                    let (mut a1, mut a2) = ((x - x1 as f32).abs(), (x - x2 as f32).abs());
                    if x1 == x2 {
                        a1 = 0.5;
                        a2 = 0.5;
                    }
                    i1.push(x1);
                    i2.push(x2);
                    d1.push(a1);
                    d2.push(a2);
                }
                (i1, i2, d1, d2)
            };
            let (y1, y2, dy1, dy2) = taps(2);
            let (x1, x2, dx1, dx2) = taps(3);
            let (oh, ow) = (out[2], out[3]);
            let (planes, ih, iw) = (s[0] * s[1], s[2], s[3]);
            // on the CPU: GPU compilers may contract multiply-adds, which changes the last bit
            let xv = self.floats(&Val::Gpu { shape: s.clone(), t, int: false })?;
            let mut yv = vec![0f32; planes * oh * ow];
            for p in 0..planes {
                let src = &xv[p * ih * iw..(p + 1) * ih * iw];
                let dst = &mut yv[p * oh * ow..(p + 1) * oh * ow];
                for oy in 0..oh {
                    let (r1, r2) = (y1[oy] as usize * iw, y2[oy] as usize * iw);
                    for ox in 0..ow {
                        let (c1, c2) = (x1[ox] as usize, x2[ox] as usize);
                        dst[oy * ow + ox] = dx2[ox] * dy2[oy] * src[r1 + c1] + dx1[ox] * dy2[oy] * src[r1 + c2] + dx2[ox] * dy1[oy] * src[r2 + c1] + dx1[ox] * dy1[oy] * src[r2 + c2];
                    }
                }
            }
            let y = self.upload(&out, yv)?;
            return Ok(self.g(out, y));
        }
        for a in 0..r {
            if out[a] == s[a] && scale[a] == 1.0 {
                continue;
            }
            let (inn, on, sc) = (s[a], out[a], scale[a]);
            let orig = |o: usize| orig_coord(&ctm, o, inn, on, sc);
            let d = pa(a, r);
            let idx_t = |v: Vec<i64>| {
                let k = v.len();
                Tensor::<1, Int>::from_data(TensorData::new(v, [k]), self.dev)
            };
            let wshape = |k: usize| {
                let mut p = [1usize; R];
                p[d] = k;
                p
            };
            let last = (inn - 1) as i64;
            t = match mode.as_str() {
                "nearest" => {
                    let idx: Vec<i64> = (0..on)
                        .map(|o| {
                            let x = orig(o);
                            let v = match nearest_mode.as_str() {
                                "floor" => x.floor(),
                                "ceil" => x.ceil(),
                                "round_prefer_ceil" => (x + 0.5).floor(),
                                _ => {
                                    if x == x.floor() + 0.5 {
                                        x.floor()
                                    } else {
                                        x.round()
                                    }
                                }
                            };
                            (v as i64).clamp(0, last)
                        })
                        .collect();
                    t.select(d, idx_t(idx))
                }
                "linear" | "bilinear" => {
                    let (mut i0, mut i1, mut w) = (vec![], vec![], vec![]);
                    for o in 0..on {
                        let x = orig(o).clamp(0.0, last as f32);
                        let f = x.floor();
                        let a0 = f as i64;
                        i0.push(a0);
                        i1.push((a0 + 1).min(last));
                        w.push(x - f);
                    }
                    let wt = self.upload(&[on], w)?.reshape(wshape(on));
                    let lo = t.clone().select(d, idx_t(i0));
                    let hi = t.select(d, idx_t(i1));
                    lo.clone() + (hi - lo) * wt
                }
                "cubic" => {
                    let cc = |x: f32| -> f32 {
                        let x = x.abs();
                        if x <= 1.0 {
                            ((a_coef + 2.0) * x - (a_coef + 3.0)) * x * x + 1.0
                        } else if x < 2.0 {
                            ((a_coef * x - 5.0 * a_coef) * x + 8.0 * a_coef) * x - 4.0 * a_coef
                        } else {
                            0.0
                        }
                    };
                    let mut idx = vec![vec![]; 4];
                    let mut wts = vec![vec![]; 4];
                    for o in 0..on {
                        let x = orig(o);
                        let f = x.floor();
                        let frac = x - f;
                        let mut ws = [cc(frac + 1.0), cc(frac), cc(1.0 - frac), cc(2.0 - frac)];
                        let base = f as i64 - 1;
                        if exclude {
                            let mut sum = 0.0;
                            for (j, wj) in ws.iter_mut().enumerate() {
                                let p = base + j as i64;
                                if p < 0 || p > last {
                                    *wj = 0.0;
                                }
                                sum += *wj;
                            }
                            for wj in ws.iter_mut() {
                                *wj /= sum;
                            }
                        }
                        for j in 0..4 {
                            idx[j].push((base + j as i64).clamp(0, last));
                            wts[j].push(ws[j]);
                        }
                    }
                    let mut acc: Option<Tensor<R>> = None;
                    for j in 0..4 {
                        let wt = self.upload(&[on], std::mem::take(&mut wts[j]))?.reshape(wshape(on));
                        let v = t.clone().select(d, idx_t(std::mem::take(&mut idx[j]))) * wt;
                        acc = Some(match acc {
                            Some(a) => a + v,
                            None => v,
                        });
                    }
                    acc.unwrap()
                }
                m => bail!("unsupported Resize mode {m}"),
            };
        }
        Ok(self.g(out, t))
    }

    /// Einsum for the explicit two-operand forms found in exported attention code.
    fn einsum(&self, n: &Node, ins: &[Option<Val>]) -> Result<Val> {
        let eq = n.str("equation", "").replace(' ', "");
        let (lhs, rhs) = eq.split_once("->").ok_or_else(|| anyhow!("implicit Einsum output is not supported"))?;
        let terms: Vec<&str> = lhs.split(',').collect();
        ensure!(terms.len() == 2 && !eq.contains("..."), "unsupported Einsum equation {eq}");
        let (a, b) = (ins[0].as_ref().unwrap(), ins[1].as_ref().unwrap());
        let (ta, tb) = (terms[0].as_bytes(), terms[1].as_bytes());
        let out = rhs.as_bytes();
        let mut dims: HashMap<u8, usize> = HashMap::new();
        for (t, v) in [(ta, a), (tb, b)] {
            for (i, &c) in t.iter().enumerate() {
                dims.insert(c, v.shape()[i]);
            }
        }
        let batch: Vec<u8> = out.iter().copied().filter(|c| ta.contains(c) && tb.contains(c)).collect();
        let m: Vec<u8> = out.iter().copied().filter(|c| ta.contains(c) && !tb.contains(c)).collect();
        let nn: Vec<u8> = out.iter().copied().filter(|c| tb.contains(c) && !ta.contains(c)).collect();
        let k: Vec<u8> = ta.iter().copied().filter(|c| tb.contains(c) && !out.contains(c)).collect();
        let prod = |v: &[u8]| v.iter().map(|c| dims[c]).product::<usize>();
        let arrange = |v: &Val, t: &[u8], order: Vec<u8>, shape: Vec<usize>| -> Result<Tensor<R>> {
            let r = t.len();
            let mut pp: [usize; R] = std::array::from_fn(|i| i);
            for (i, c) in order.iter().enumerate() {
                pp[R - r + i] = R - r + t.iter().position(|x| x == c).ok_or_else(|| anyhow!("bad Einsum"))?;
            }
            Ok(self.gpu(v)?.permute(pp).reshape(phys(&shape)?))
        };
        let ord_a = [batch.clone(), m.clone(), k.clone()].concat();
        let ord_b = [batch.clone(), k.clone(), nn.clone()].concat();
        ensure!(ord_a.len() == ta.len() && ord_b.len() == tb.len(), "unsupported Einsum equation {eq}");
        let xa = arrange(a, ta, ord_a, vec![prod(&batch), prod(&m), prod(&k)])?;
        let xb = arrange(b, tb, ord_b, vec![prod(&batch), prod(&k), prod(&nn)])?;
        let y = xa.matmul(xb);
        let cur: Vec<u8> = [batch.clone(), m, nn].concat();
        let cur_shape: Vec<usize> = cur.iter().map(|c| dims[c]).collect();
        let y = y.reshape(phys(&cur_shape)?);
        let r = cur.len();
        let mut pp: [usize; R] = std::array::from_fn(|i| i);
        for (i, c) in out.iter().enumerate() {
            pp[R - r + i] = R - r + cur.iter().position(|x| x == c).unwrap();
        }
        let shape: Vec<usize> = out.iter().map(|c| dims[c]).collect();
        Ok(self.g(shape, y.permute(pp)))
    }
}

/// Resize: the input coordinate of output index `o` along one axis.
fn orig_coord(ctm: &str, o: usize, inn: usize, on: usize, sc: f32) -> f32 {
    let o = o as f32;
    match ctm {
        "half_pixel" => (o + 0.5) / sc - 0.5,
        "pytorch_half_pixel" => {
            if on > 1 {
                (o + 0.5) / sc - 0.5
            } else {
                0.0
            }
        }
        "align_corners" => {
            if on == 1 {
                0.0
            } else {
                o * (inn as f32 - 1.0) / (on as f32 - 1.0)
            }
        }
        "tf_half_pixel_for_nn" => (o + 0.5) / sc,
        "half_pixel_symmetric" => {
            let adj = on as f32 / (sc * inn as f32);
            let center = inn as f32 / 2.0;
            let offset = center * (1.0 - adj);
            offset + (o + 0.5) / sc - 0.5
        }
        _ => o / sc,
    }
}

fn perm6(p: [usize; 6]) -> [usize; R] {
    let mut o: [usize; R] = std::array::from_fn(|i| i);
    for (i, &v) in p.iter().enumerate() {
        o[R - 6 + i] = R - 6 + v;
    }
    o
}

fn gather_flat(d: &Data, idx: &[usize]) -> Data {
    match d {
        Data::F(v) => Data::F(idx.iter().map(|&i| v[i]).collect()),
        Data::I(v) => Data::I(idx.iter().map(|&i| v[i]).collect()),
    }
}

fn constant(n: &Node) -> Result<Val> {
    Ok(match n.attrs.first().map(|(k, v)| (k.as_str(), v)) {
        Some(("value", Attr::Tensor(t))) => tensor_val(t),
        Some(("value_float", Attr::Float(f))) => cpu_f(vec![], vec![*f]),
        Some(("value_floats", Attr::Floats(f))) => cpu_f(vec![f.len()], f.clone()),
        Some(("value_int", Attr::Int(i))) => cpu_i(vec![], vec![*i]),
        Some(("value_ints", Attr::Ints(i))) => cpu_i(vec![i.len()], i.clone()),
        _ => bail!("unsupported Constant node {}", n.name),
    })
}

pub fn tensor_val(t: &TensorP) -> Val {
    Val::Cpu(CpuT { shape: t.dims.clone(), data: t.data.clone() })
}

/// A loaded graph ready to run.
pub struct Session {
    pub model: Model,
    consts: HashMap<String, Val>,
    last_use: HashMap<String, usize>,
    dev: Device,
}

impl Session {
    pub fn new(model: Model, dev: &Device) -> Result<Session> {
        let it = Interp { dev };
        let mut consts = HashMap::new();
        for t in &model.inits {
            let v = tensor_val(t);
            // weights go to the device once; small values stay on the CPU for shape math
            let v = if t.is_float() && numel(&t.dims) > 64 { Val::Gpu { shape: t.dims.clone(), t: it.gpu(&v)?, int: false } } else { v };
            consts.insert(t.name.clone(), v);
        }
        let mut last_use = HashMap::new();
        for (i, nd) in model.nodes.iter().enumerate() {
            for name in &nd.inputs {
                last_use.insert(name.clone(), i);
            }
        }
        Ok(Session { model, consts, last_use, dev: dev.clone() })
    }

    /// Run with one input tensor (logical shape `shape`); returns the first output.
    pub fn run(&self, input: Tensor<R>, shape: Vec<usize>, check: &dyn Fn() -> Result<()>) -> Result<(Tensor<R>, Vec<usize>)> {
        let it = Interp { dev: &self.dev };
        let mut vals: HashMap<String, Val> = HashMap::new();
        let in_name = &self.model.inputs.first().ok_or_else(|| anyhow!("model has no inputs"))?.name;
        vals.insert(in_name.clone(), Val::Gpu { shape, t: input, int: false });
        let outputs: Vec<&str> = self.model.outputs.iter().map(|o| o.name.as_str()).collect();
        let opset = self.model.opset;
        for (i, nd) in self.model.nodes.iter().enumerate() {
            if i % 64 == 0 {
                check()?;
            }
            let ins: Vec<Option<Val>> = nd
                .inputs
                .iter()
                .map(|name| if name.is_empty() { None } else { vals.get(name).or_else(|| self.consts.get(name)).cloned() })
                .collect();
            for (k, name) in nd.inputs.iter().enumerate() {
                if !name.is_empty() && ins[k].is_none() {
                    bail!("ONNX node {} ({}) uses unknown value {name}", nd.name, nd.op);
                }
            }
            if !nd.domain.is_empty() && nd.domain != "ai.onnx" {
                bail!("Unsupported ONNX operator domain {} ({})", nd.domain, nd.op);
            }
            let outs = it.exec(nd, &ins, opset).with_context(|| format!("ONNX node {} ({})", nd.name, nd.op))?;
            // debugging aid: dump every node output as raw f32 files into this directory
            if let Ok(d) = std::env::var("CHAINNER_DEBUG_ONNX_DUMP") {
                for (name, v) in nd.outputs.iter().zip(&outs) {
                    if let Ok(c) = it.cpu(v) {
                        let f: Vec<f32> = match c.data {
                            Data::F(x) => x,
                            Data::I(x) => x.into_iter().map(|i| i as f32).collect(),
                        };
                        let safe: String = name.chars().map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' }).collect();
                        let _ = std::fs::write(format!("{d}/v_{i:04}_{safe}.f32"), f.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
                    }
                }
            }
            for (name, v) in nd.outputs.iter().zip(outs) {
                if !name.is_empty() {
                    vals.insert(name.clone(), v);
                }
            }
            // free values that are no longer needed
            for name in &nd.inputs {
                if self.last_use.get(name) == Some(&i) && !outputs.contains(&name.as_str()) {
                    vals.remove(name);
                }
            }
        }
        let out = vals.remove(outputs[0]).or_else(|| self.consts.get(outputs[0]).cloned()).ok_or_else(|| anyhow!("model output was not computed"))?;
        let shape = out.shape().to_vec();
        Ok((it.gpu(&out)?, shape))
    }
}
