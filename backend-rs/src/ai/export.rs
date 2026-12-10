//! Graph export of the Rust archs (PyTorch "Convert To ONNX"): the forward pass is
//! recorded on Burn's capture device and the burn-ir operations are mapped to ONNX.
//!
//! Burn records concrete shapes, so the model is traced at several input sizes and
//! every size-dependent value (reshape targets, slice bounds, pads, resize sizes) is
//! fitted as `(a·H + b·W + c) / d` and computed from the input's shape in the graph.
//! Archs that only generalize on multiples of some `Q` (internal window padding) get
//! a pad-to-`Q` prologue and a crop epilogue. When nothing generalizes (e.g. attention
//! masks built on the host), the model is exported for one fixed input size.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, anyhow, bail, ensure};
use burn::tensor::{DType, Device, Tensor, TensorCreationOptions, TensorData};
use burn_capture::{CaptureBackend, CapturedGraph};
use burn_ir::{
    ActivationOperationIr, BaseOperationIr, BoolOperationIr, FloatOperationIr, IntOperationIr, ModuleOperationIr, NumericOperationIr, OperationIr, PadModeIr, ScalarIr,
    TensorId, TensorIr,
};

use super::model::{ModelDescriptor, SizeReq};
use crate::onnx::proto::{Field, Msg};

/// Something whose forward pass can be recorded: a PyTorch-type model, an NCNN network.
pub trait Source {
    fn label(&self) -> String;
    fn in_nc(&self) -> usize;
    fn size_req(&self) -> SizeReq;
    /// Clamp the output to [0, 1] (spandrel's ImageModelDescriptor does).
    fn clamp(&self) -> bool;
    /// Run the forward pass on `dev` (create the weights there); `names` gets the
    /// state-dict key of every parameter tensor, for naming ONNX initializers.
    fn run(&self, dev: &Device, dtype: DType, x: Tensor<4>, names: &mut HashMap<TensorId, String>) -> Result<Tensor<4>>;
    /// State-dict shapes by key.
    fn param_shapes(&self) -> HashMap<String, Vec<usize>> {
        HashMap::new()
    }
    /// State-dict keys in order.
    fn param_keys(&self) -> Vec<String> {
        vec![]
    }
    /// A state-dict tensor (shape, values).
    fn param_data(&self, _k: &str) -> Option<(Vec<usize>, Vec<f32>)> {
        None
    }
}

impl Source for ModelDescriptor {
    fn label(&self) -> String {
        self.arch_name.to_string()
    }
    fn in_nc(&self) -> usize {
        self.in_nc
    }
    fn size_req(&self) -> SizeReq {
        self.size_req
    }
    fn clamp(&self) -> bool {
        true
    }
    fn run(&self, dev: &Device, dtype: DType, x: Tensor<4>, names: &mut HashMap<TensorId, String>) -> Result<Tensor<4>> {
        let params = self.fresh_params(dev, dtype);
        for (k, t) in params.tensors() {
            if let Ok(p) = t.clone().try_into_primitive::<CaptureBackend>() {
                names.insert(p.id(), k.clone());
            }
        }
        self.net.forward(&params, x)
    }
    fn param_shapes(&self) -> HashMap<String, Vec<usize>> {
        self.state.keys.iter().map(|k| (k.clone(), self.state.map[k].shape.clone())).collect()
    }
    fn param_keys(&self) -> Vec<String> {
        self.state.keys.clone()
    }
    fn param_data(&self, k: &str) -> Option<(Vec<usize>, Vec<f32>)> {
        self.state.get(k).map(|t| (t.shape.clone(), t.data.clone()))
    }
}

/// Record the forward pass of `src` on a `[1, in_nc, h, w]` input.
pub fn trace(src: &dyn Source, h: usize, w: usize, dtype: DType) -> Result<(CapturedGraph, HashMap<TensorId, String>)> {
    let dev = Device::capture();
    let mut err = None;
    let mut names = HashMap::new();
    let g = dev
        .capture_scope(|scope| {
            let n = src.in_nc() * h * w;
            let x = Tensor::<4>::from_data(TensorData::new(vec![0.5f32; n], [1, src.in_nc(), h, w]), TensorCreationOptions::new(dev.clone()).with_dtype(dtype));
            let xid = x.clone().try_into_primitive::<CaptureBackend>().map(|t| t.id());
            let y = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| src.run(&dev, dtype, x, &mut names)));
            let y = match y {
                Ok(y) => y,
                Err(p) => Err(anyhow!("{}", p.downcast_ref::<String>().cloned().or(p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())),
            };
            match (xid, y) {
                (Ok(xid), Ok(y)) => match y.try_into_primitive::<CaptureBackend>() {
                    Ok(t) => scope.complete([xid], [t.id()]),
                    Err(e) => {
                        err = Some(anyhow!("{e:?}"));
                        scope.complete([], [])
                    }
                },
                (Err(e), _) => {
                    err = Some(anyhow!("{e:?}"));
                    scope.complete([], [])
                }
                (_, Err(e)) => {
                    err = Some(e);
                    scope.complete([], [])
                }
            }
        })
        .map_err(|e| anyhow!("graph capture failed: {e}"));
    if let Some(e) = err {
        if format!("{e:#}").contains("has no concrete value") {
            bail!("the model makes decisions based on the image's content while it runs, which a fixed ONNX graph can't express");
        }
        return Err(e);
    }
    Ok((g?, names))
}

/// Debug: op histogram of a trace.
pub fn summary(g: &CapturedGraph) -> String {
    let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
    for op in &g.graph.operations {
        let s = format!("{op:?}").replace("F32, ", "").replace("F16, ", "").replace("I64, ", "").replace("I32, ", "");
        let key: String = s.split(['{', ' ', ')']).next().unwrap_or("").to_string();
        *counts.entry(key).or_default() += 1;
    }
    format!("{} ops, {} values: {:?}", g.graph.operations.len(), g.values.len(), counts)
}

// ------------------------------------------------------------------ lowering

/// One operation in a backend-neutral form. `ints` may depend on the input size.
#[derive(Clone, Debug)]
struct L {
    kind: String,
    ins: Vec<TensorId>,
    outs: Vec<TensorId>,
    ints: Vec<i64>,
    fixed: String,
    floats: Vec<f64>,
}

fn sc(s: &ScalarIr) -> f64 {
    match s {
        ScalarIr::Float(v) => *v,
        ScalarIr::Int(v) => *v as f64,
        ScalarIr::UInt(v) => *v as f64,
        ScalarIr::Bool(v) => *v as u8 as f64,
    }
}

fn lk(kind: &str, ins: &[&TensorIr], outs: &[&TensorIr]) -> L {
    L { kind: kind.into(), ins: ins.iter().map(|t| t.id).collect(), outs: outs.iter().map(|t| t.id).collect(), ints: vec![], fixed: String::new(), floats: vec![] }
}

fn lower_numeric(n: &NumericOperationIr) -> Result<Option<L>> {
    use NumericOperationIr as N;
    Ok(Some(match n {
        N::Add(o) => lk("Add", &[&o.lhs, &o.rhs], &[&o.out]),
        N::Sub(o) => lk("Sub", &[&o.lhs, &o.rhs], &[&o.out]),
        N::Mul(o) => lk("Mul", &[&o.lhs, &o.rhs], &[&o.out]),
        N::Div(o) => lk("Div", &[&o.lhs, &o.rhs], &[&o.out]),
        N::Rem(o) => lk("Rem", &[&o.lhs, &o.rhs], &[&o.out]),
        N::Powi(o) => lk("Pow", &[&o.lhs, &o.rhs], &[&o.out]),
        N::Greater(o) => lk("Greater", &[&o.lhs, &o.rhs], &[&o.out]),
        N::GreaterEqual(o) => lk("GreaterOrEqual", &[&o.lhs, &o.rhs], &[&o.out]),
        N::Lower(o) => lk("Less", &[&o.lhs, &o.rhs], &[&o.out]),
        N::LowerEqual(o) => lk("LessOrEqual", &[&o.lhs, &o.rhs], &[&o.out]),
        N::AddScalar(o) | N::SubScalar(o) | N::MulScalar(o) | N::DivScalar(o) | N::RemScalar(o) | N::PowiScalar(o) | N::GreaterElem(o) | N::GreaterEqualElem(o) | N::LowerElem(o) | N::LowerEqualElem(o) | N::ClampMin(o) | N::ClampMax(o) => {
            let kind = match n {
                N::AddScalar(_) => "AddS",
                N::SubScalar(_) => "SubS",
                N::MulScalar(_) => "MulS",
                N::DivScalar(_) => "DivS",
                N::RemScalar(_) => "RemS",
                N::PowiScalar(_) => "PowS",
                N::GreaterElem(_) => "GreaterS",
                N::GreaterEqualElem(_) => "GreaterOrEqualS",
                N::LowerElem(_) => "LessS",
                N::LowerEqualElem(_) => "LessOrEqualS",
                N::ClampMin(_) => "ClampMin",
                _ => "ClampMax",
            };
            let mut l = lk(kind, &[&o.lhs], &[&o.out]);
            l.floats = vec![sc(&o.rhs)];
            l
        }
        N::Abs(o) => lk("Abs", &[&o.input], &[&o.out]),
        N::Neg(o) => lk("Neg", &[&o.input], &[&o.out]),
        N::Sign(o) => lk("Sign", &[&o.input], &[&o.out]),
        N::Clamp(o) => {
            let mut l = lk("Clamp", &[&o.tensor], &[&o.out]);
            l.floats = vec![sc(&o.min), sc(&o.max)];
            l
        }
        N::MeanDim(o) | N::SumDim(o) | N::MaxDim(o) | N::MinDim(o) | N::ProdDim(o) | N::ArgMax(o) | N::ArgMin(o) => {
            let kind = match n {
                N::MeanDim(_) => "ReduceMean",
                N::SumDim(_) => "ReduceSum",
                N::MaxDim(_) => "ReduceMax",
                N::MinDim(_) => "ReduceMin",
                N::ProdDim(_) => "ReduceProd",
                N::ArgMax(_) => "ArgMax",
                _ => "ArgMin",
            };
            let mut l = lk(kind, &[&o.input], &[&o.out]);
            l.fixed = o.axis.to_string();
            l
        }
        N::SumDims(o) => {
            let mut l = lk("ReduceSum", &[&o.input], &[&o.out]);
            l.fixed = o.axes.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(",");
            l
        }
        N::Mean(o) | N::Sum(o) | N::Max(o) | N::Min(o) | N::Prod(o) => {
            let kind = match n {
                N::Mean(_) => "ReduceMean",
                N::Sum(_) => "ReduceSum",
                N::Max(_) => "ReduceMax",
                N::Min(_) => "ReduceMin",
                _ => "ReduceProd",
            };
            let mut l = lk(kind, &[&o.input], &[&o.out]);
            l.fixed = "all".into();
            l
        }
        N::MaxDimWithIndices(o) | N::MinDimWithIndices(o) => {
            let mut l = lk(if matches!(n, N::MaxDimWithIndices(_)) { "MaxWithIdx" } else { "MinWithIdx" }, &[&o.tensor], &[&o.out, &o.out_indices]);
            l.fixed = o.dim.to_string();
            l
        }
        N::CumSum(o) => {
            let mut l = lk("CumSum", &[&o.input], &[&o.out]);
            l.fixed = o.axis.to_string();
            l
        }
        N::Pad(o) => {
            let mut l = lk("Pad", &[&o.input], &[&o.out]);
            for (a, _) in &o.padding {
                l.ints.push(*a as i64);
            }
            for (_, b) in &o.padding {
                l.ints.push(*b as i64);
            }
            match &o.mode {
                PadModeIr::Constant(v) => {
                    l.fixed = "constant".into();
                    l.floats = vec![sc(v)];
                }
                PadModeIr::Reflect => l.fixed = "reflect".into(),
                PadModeIr::Edge => l.fixed = "edge".into(),
            }
            l
        }
        N::Full(o) => {
            let mut l = lk("Full", &[], &[&o.out]);
            l.floats = vec![sc(&o.value)];
            l
        }
        other => bail!("unsupported operation {}", name_of(&format!("{other:?}"))),
    }))
}

fn name_of(s: &str) -> String {
    s.split(['(', ' ', '{']).next().unwrap_or("").to_string()
}

fn lower_base(b: &BaseOperationIr, kind_prefix: &str) -> Result<Option<L>> {
    use BaseOperationIr as B;
    let _ = kind_prefix;
    Ok(Some(match b {
        B::Reshape(o) => lk("Reshape", &[&o.input], &[&o.out]),
        B::Expand(o) => lk("Expand", &[&o.input], &[&o.out]),
        B::SwapDims(o) => {
            let n = o.input.shape.num_dims();
            let mut perm: Vec<usize> = (0..n).collect();
            perm.swap(o.dim1, o.dim2);
            let mut l = lk("Transpose", &[&o.input], &[&o.out]);
            l.fixed = format!("{perm:?}");
            l
        }
        B::Permute(o) => {
            let mut l = lk("Transpose", &[&o.input], &[&o.out]);
            l.fixed = format!("{:?}", o.axes);
            l
        }
        B::Flip(o) => {
            let mut l = lk("Flip", &[&o.input], &[&o.out]);
            l.fixed = format!("{:?}", o.axes);
            l
        }
        B::Slice(o) => {
            let mut l = lk("Slice", &[&o.tensor], &[&o.out]);
            let mut steps = vec![];
            for (d, r) in o.ranges.iter().enumerate() {
                ensure!(r.step > 0, "slices with negative steps are not supported");
                let dim = o.tensor.shape[d] as i64;
                let s = if r.start < 0 { r.start as i64 + dim } else { r.start as i64 };
                let len = o.out.shape[d] as i64;
                l.ints.push(s);
                l.ints.push(s + len * r.step as i64 - (r.step as i64 - 1).min(len.max(1) * r.step as i64));
                steps.push(r.step);
            }
            l.fixed = format!("{steps:?}");
            l
        }
        B::Select(o) => {
            let mut l = lk("Gather", &[&o.tensor, &o.indices], &[&o.out]);
            l.fixed = o.dim.to_string();
            l
        }
        B::Gather(o) => {
            let mut l = lk("GatherElements", &[&o.tensor, &o.indices], &[&o.out]);
            l.fixed = o.dim.to_string();
            l
        }
        B::MaskWhere(o) => lk("Where", &[&o.mask, &o.value, &o.tensor], &[&o.out]),
        B::MaskFill(o) => {
            let mut l = lk("MaskFill", &[&o.mask, &o.tensor], &[&o.out]);
            l.floats = vec![sc(&o.value)];
            l
        }
        B::Equal(o) => lk("Equal", &[&o.lhs, &o.rhs], &[&o.out]),
        B::NotEqual(o) => lk("NotEqual", &[&o.lhs, &o.rhs], &[&o.out]),
        B::EqualElem(o) | B::NotEqualElem(o) => {
            let mut l = lk(if matches!(b, B::EqualElem(_)) { "EqualS" } else { "NotEqualS" }, &[&o.lhs], &[&o.out]);
            l.floats = vec![sc(&o.rhs)];
            l
        }
        B::RepeatDim(o) => {
            let mut l = lk("RepeatDim", &[&o.tensor], &[&o.out]);
            l.fixed = format!("{},{}", o.dim, o.times);
            l
        }
        B::Cat(o) => {
            let ins: Vec<&TensorIr> = o.tensors.iter().collect();
            let mut l = lk("Concat", &ins, &[&o.out]);
            l.fixed = o.dim.to_string();
            l
        }
        B::Cast(o) => lk("Cast", &[&o.input], &[&o.out]),
        B::Zeros(o) | B::Empty(o) => {
            let mut l = lk("Full", &[], &[&o.out]);
            l.floats = vec![0.0];
            l
        }
        B::Ones(o) => {
            let mut l = lk("Full", &[], &[&o.out]);
            l.floats = vec![1.0];
            l
        }
        other => bail!("unsupported operation {}", name_of(&format!("{other:?}"))),
    }))
}

fn lower(op: &OperationIr) -> Result<Option<L>> {
    use ActivationOperationIr as A;
    use FloatOperationIr as F;
    use ModuleOperationIr as M;
    Ok(match op {
        OperationIr::Drop(_) => None,
        OperationIr::Init(i) => Some(lk("Init", &[], &[&i.out])),
        OperationIr::BaseFloat(b) | OperationIr::BaseInt(b) | OperationIr::BaseBool(b) => lower_base(b, "")?,
        OperationIr::NumericFloat(_, n) | OperationIr::NumericInt(_, n) => lower_numeric(n)?,
        OperationIr::Bool(b) => Some(match b {
            BoolOperationIr::IntoFloat(o) | BoolOperationIr::IntoInt(o) => lk("Cast", &[&o.input], &[&o.out]),
            BoolOperationIr::Not(o) => lk("Not", &[&o.input], &[&o.out]),
            BoolOperationIr::And(o) => lk("And", &[&o.lhs, &o.rhs], &[&o.out]),
            BoolOperationIr::Or(o) => lk("Or", &[&o.lhs, &o.rhs], &[&o.out]),
            BoolOperationIr::Xor(o) => lk("Xor", &[&o.lhs, &o.rhs], &[&o.out]),
        }),
        OperationIr::Int(i) => Some(match i {
            IntOperationIr::IntoFloat(o) => lk("Cast", &[&o.input], &[&o.out]),
            IntOperationIr::Matmul(o) => lk("MatMul", &[&o.lhs, &o.rhs], &[&o.out]),
            other => bail!("unsupported operation {}", name_of(&format!("{other:?}"))),
        }),
        OperationIr::Float(_, f) => Some(match f {
            F::Exp(o) => lk("Exp", &[&o.input], &[&o.out]),
            F::Log(o) => lk("Log", &[&o.input], &[&o.out]),
            F::Log1p(o) => lk("Log1p", &[&o.input], &[&o.out]),
            F::Erf(o) => lk("Erf", &[&o.input], &[&o.out]),
            F::Sqrt(o) => lk("Sqrt", &[&o.input], &[&o.out]),
            F::Cos(o) => lk("Cos", &[&o.input], &[&o.out]),
            F::Sin(o) => lk("Sin", &[&o.input], &[&o.out]),
            F::Tan(o) => lk("Tan", &[&o.input], &[&o.out]),
            F::Tanh(o) => lk("Tanh", &[&o.input], &[&o.out]),
            F::Cosh(o) => lk("Cosh", &[&o.input], &[&o.out]),
            F::Sinh(o) => lk("Sinh", &[&o.input], &[&o.out]),
            F::ArcCos(o) => lk("Acos", &[&o.input], &[&o.out]),
            F::ArcSin(o) => lk("Asin", &[&o.input], &[&o.out]),
            F::ArcTan(o) => lk("Atan", &[&o.input], &[&o.out]),
            F::Round(o) => lk("Round", &[&o.input], &[&o.out]),
            F::Floor(o) => lk("Floor", &[&o.input], &[&o.out]),
            F::Ceil(o) => lk("Ceil", &[&o.input], &[&o.out]),
            F::Recip(o) => lk("Reciprocal", &[&o.input], &[&o.out]),
            F::IsNan(o) => lk("IsNaN", &[&o.input], &[&o.out]),
            F::IntoInt(o) => lk("Cast", &[&o.input], &[&o.out]),
            F::Matmul(o) => lk("MatMul", &[&o.lhs, &o.rhs], &[&o.out]),
            F::Powf(o) => lk("Pow", &[&o.lhs, &o.rhs], &[&o.out]),
            F::PowfScalar(o) => {
                let mut l = lk("PowS", &[&o.lhs], &[&o.out]);
                l.floats = vec![sc(&o.rhs)];
                l
            }
            F::GridSample2d(o) => {
                let mut l = lk("GridSample", &[&o.tensor, &o.grid], &[&o.out]);
                l.fixed = format!("{:?},{:?},{}", o.options.mode, o.options.padding_mode, o.options.align_corners);
                l
            }
            other => bail!("unsupported operation {}", name_of(&format!("{other:?}"))),
        }),
        OperationIr::Activation(a) => Some(match a {
            A::Relu(o) => lk("Relu", &[&o.input], &[&o.out]),
            A::Gelu(o) => lk("Gelu", &[&o.input], &[&o.out]),
            A::Sigmoid(o) => lk("Sigmoid", &[&o.input], &[&o.out]),
            A::LogSigmoid(o) => lk("LogSigmoid", &[&o.input], &[&o.out]),
            A::LeakyRelu(o) => {
                let mut l = lk("LeakyRelu", &[&o.lhs], &[&o.out]);
                l.floats = vec![sc(&o.rhs)];
                l
            }
            A::PRelu(o) => lk("PRelu", &[&o.lhs, &o.rhs], &[&o.out]),
            A::HardSigmoid(o) => {
                let mut l = lk("HardSigmoid", &[&o.tensor], &[&o.out]);
                l.floats = vec![sc(&o.alpha), sc(&o.beta)];
                l
            }
            A::Softmax(o) | A::LogSoftmax(o) | A::Softmin(o) => {
                let mut l = lk(
                    match a {
                        A::Softmax(_) => "Softmax",
                        A::LogSoftmax(_) => "LogSoftmax",
                        _ => "Softmin",
                    },
                    &[&o.input],
                    &[&o.out],
                );
                l.fixed = o.axis.to_string();
                l
            }
            other => bail!("unsupported operation {}", name_of(&format!("{other:?}"))),
        }),
        OperationIr::Module(m) => Some(match m {
            M::Conv2d(o) => {
                let mut ins = vec![&o.x, &o.weight];
                if let Some(b) = &o.bias {
                    ins.push(b);
                }
                let mut l = lk("Conv", &ins, &[&o.out]);
                let p = o.options.padding;
                l.fixed = format!("{:?};{:?};{:?};{}", o.options.stride, [p[0].0, p[1].0, p[0].1, p[1].1], o.options.dilation, o.options.groups);
                l
            }
            M::Conv1d(o) => {
                let mut ins = vec![&o.x, &o.weight];
                if let Some(b) = &o.bias {
                    ins.push(b);
                }
                let mut l = lk("Conv", &ins, &[&o.out]);
                let p = o.options.padding;
                l.fixed = format!("{:?};{:?};{:?};{}", o.options.stride, [p[0].0, p[0].1], o.options.dilation, o.options.groups);
                l
            }
            M::ConvTranspose2d(o) => {
                let mut ins = vec![&o.x, &o.weight];
                if let Some(b) = &o.bias {
                    ins.push(b);
                }
                let mut l = lk("ConvTranspose", &ins, &[&o.out]);
                let (p, op) = (o.options.padding, o.options.padding_out);
                l.fixed = format!("{:?};{:?};{:?};{};{:?}", o.options.stride, [p[0], p[1], p[0], p[1]], o.options.dilation, o.options.groups, op);
                l
            }
            M::AvgPool2d(o) => {
                let mut l = lk("AveragePool", &[&o.x], &[&o.out]);
                let p = o.padding;
                l.fixed = format!("{:?};{:?};{:?};{};{}", o.kernel_size, o.stride, [p[0], p[1], p[0], p[1]], o.count_include_pad as u8, o.ceil_mode as u8);
                l
            }
            M::MaxPool2d(o) => {
                let mut l = lk("MaxPool", &[&o.x], &[&o.out]);
                let p = o.padding;
                l.fixed = format!("{:?};{:?};{:?};{:?};{}", o.kernel_size, o.stride, [p[0], p[1], p[0], p[1]], o.dilation, o.ceil_mode as u8);
                l
            }
            M::AdaptiveAvgPool2d(o) => {
                let mut l = lk("AdaptiveAvgPool", &[&o.x], &[&o.out]);
                l.ints = vec![o.output_size[0] as i64, o.output_size[1] as i64];
                l
            }
            M::Interpolate(o) => {
                let mut l = lk("Resize", &[&o.x], &[&o.out]);
                l.fixed = format!("{:?},{}", o.options.mode, o.options.align_corners);
                l
            }
            M::BatchNorm(o) => {
                let mut l = lk("BatchNormalization", &[&o.x, &o.gamma, &o.beta, &o.mean, &o.variance], &[&o.out]);
                l.floats = vec![sc(&o.epsilon)];
                l
            }
            M::Linear(o) => {
                let mut ins = vec![&o.x, &o.weight];
                if let Some(b) = &o.bias {
                    ins.push(b);
                }
                lk("Linear", &ins, &[&o.out])
            }
            M::Unfold4d(o) => {
                let mut l = lk("Unfold4d", &[&o.x], &[&o.out]);
                l.fixed = format!("{:?};{:?};{:?};{:?}", o.kernel_size, o.options.stride, o.options.padding, o.options.dilation);
                l
            }
            other => bail!("unsupported operation {}", name_of(&format!("{other:?}"))),
        }),
        other => bail!("unsupported operation {}", name_of(&format!("{other:?}"))),
    })
}

/// A lowered trace with canonical tensor indices (by first use).
struct Lowered {
    ops: Vec<L>,
    /// per canonical tensor: shape and dtype
    shapes: Vec<Vec<usize>>,
    dtypes: Vec<DType>,
    /// canonical index -> constant data
    values: HashMap<usize, TensorData>,
    output: usize,
    /// canonical index -> state-dict key (parameters)
    names: HashMap<usize, String>,
}

fn lower_trace((g, pnames): &(CapturedGraph, HashMap<TensorId, String>)) -> Result<Lowered> {
    let mut idx: HashMap<TensorId, usize> = HashMap::new();
    let mut shapes = vec![];
    let mut dtypes = vec![];
    let mut meta: HashMap<TensorId, (Vec<usize>, DType)> = HashMap::new();
    for op in &g.graph.operations {
        for t in op.nodes() {
            meta.entry(t.id).or_insert((t.shape.to_vec(), t.dtype));
        }
    }
    let mut id_of = |id: TensorId, idx: &mut HashMap<TensorId, usize>| -> Result<usize> {
        if let Some(&i) = idx.get(&id) {
            return Ok(i);
        }
        let (s, d) = meta.get(&id).cloned().ok_or_else(|| anyhow!("unknown tensor in trace"))?;
        idx.insert(id, shapes.len());
        shapes.push(s);
        dtypes.push(d);
        Ok(shapes.len() - 1)
    };
    let input = *g.graph.inputs.first().ok_or_else(|| anyhow!("trace has no input"))?;
    id_of(input, &mut idx)?;
    let mut ops = vec![];
    for op in &g.graph.operations {
        let Some(mut l) = lower(op)? else { continue };
        if l.kind == "Init" && l.outs[0] == input {
            continue;
        }
        let ins: Vec<usize> = l.ins.iter().map(|&t| id_of(t, &mut idx)).collect::<Result<_>>()?;
        let outs: Vec<usize> = l.outs.iter().map(|&t| id_of(t, &mut idx)).collect::<Result<_>>()?;
        l.ins = ins.iter().map(|&i| TensorId::new(i as u64)).collect();
        l.outs = outs.iter().map(|&i| TensorId::new(i as u64)).collect();
        ops.push(l);
    }
    let mut values = HashMap::new();
    for (id, v) in &g.values {
        if let Some(&i) = idx.get(id)
            && *id != input
        {
            values.insert(i, v.clone());
        }
    }
    let output = *idx.get(g.graph.outputs.first().ok_or_else(|| anyhow!("trace has no output"))?).ok_or_else(|| anyhow!("output not produced"))?;
    let names = pnames.iter().filter_map(|(t, k)| idx.get(t).map(|&i| (i, k.clone()))).collect();
    Ok(Lowered { ops, shapes, dtypes, values, output, names })
}

fn cid(t: TensorId) -> usize {
    // TensorId's raw value (canonical indices are stored as ids)
    format!("{t:?}").chars().filter(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap_or(0)
}

// ------------------------------------------------------------------ size expressions

/// `(h·H + w·W + x·X + y·Y + p·X·Y + c) / d` with `X`, `Y` the input height and width rounded
/// up to a multiple of `q` (`q == 1`: the sizes themselves, `x = y = 0`), exact on the traced sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct E {
    h: i64,
    w: i64,
    x: i64,
    y: i64,
    p: i64,
    c: i64,
    d: i64,
    q: i64,
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a.abs() } else { gcd(b, a % b) }
}

fn ceil_to(x: i64, q: i64) -> i64 {
    (x + q - 1) / q * q
}

impl E {
    fn k(v: i64) -> E {
        E { h: 0, w: 0, x: 0, y: 0, p: 0, c: v, d: 1, q: 1 }
    }
    fn is_const(&self) -> bool {
        self.h == 0 && self.w == 0 && self.x == 0 && self.y == 0 && self.p == 0
    }
    fn at(&self, h: i64, w: i64) -> Option<i64> {
        let (x, y) = (ceil_to(h, self.q), ceil_to(w, self.q));
        let n = self.h * h + self.w * w + self.x * x + self.y * y + self.p * x * y + self.c;
        (n % self.d == 0).then_some(n / self.d)
    }
}

/// Trace sizes: (H, W) per trace; any non-singular subset determines a fit, all of them validate.
fn trace_sizes(b: i64, u: i64, square: bool) -> Vec<(i64, i64)> {
    if square {
        {
        // wide offsets only for Q = 1 (they separate the rounding terms); larger Q stays small
        let ks: &[i64] = if u == 1 { &[0, 1, 2, 3, 5, 6, 9, 17, 40, 71] } else { &[0, 1, 2, 3, 5] };
        ks.iter().map(|&k| (b + k * u, b + k * u)).collect()
    }
    } else {
        {
        let ks: &[(i64, i64)] = if u == 1 { &[(0, 1), (1, 1), (0, 2), (1, 2), (2, 4), (3, 6), (6, 3), (5, 7), (9, 4), (17, 33), (40, 23), (71, 90), (33, 70), (90, 9)] } else { &[(0, 1), (1, 1), (0, 2), (1, 2), (2, 4), (3, 1)] };
        ks.iter().map(|&(i, j)| (b + i * u, b + j * u)).collect()
    }
    }
}

/// Exact solve of `rows · x = v` (n×n) by fraction-free elimination: `(numerators, denominator)`.
fn solve(rows: &[Vec<i128>], v: &[i128]) -> Option<(Vec<i128>, i128)> {
    let n = rows.len();
    let mut m: Vec<Vec<i128>> = rows.iter().zip(v).map(|(r, &b)| r.iter().copied().chain([b]).collect()).collect();
    let mut prev = 1i128;
    for k in 0..n {
        let piv = (k..n).find(|&i| m[i][k] != 0)?;
        m.swap(k, piv);
        for i in k + 1..n {
            for j in k + 1..=n {
                m[i][j] = (m[i][j] * m[k][k] - m[i][k] * m[k][j]) / prev;
            }
            m[i][k] = 0;
        }
        prev = m[k][k];
    }
    // back substitution with a common denominator det = m[n-1][n-1]
    let det = m[n - 1][n - 1];
    let mut x = vec![0i128; n];
    for i in (0..n).rev() {
        let mut acc = m[i][n] * det;
        for j in i + 1..n {
            acc -= m[i][j] * x[j];
        }
        if acc % m[i][i] != 0 {
            return None;
        }
        x[i] = acc / m[i][i];
    }
    Some((x, det))
}

fn fit_q(sizes: &[(i64, i64)], vals: &[i64], square: bool, q: i64) -> Option<E> {
    let feats = |h: i64, w: i64| -> Vec<i128> {
        let (x, y) = (ceil_to(h, q) as i128, ceil_to(w, q) as i128);
        let (h, w) = (h as i128, w as i128);
        match (square, q > 1) {
            (true, false) => vec![x * x, x, 1],
            (false, false) => vec![x, y, x * y, 1],
            (true, true) => vec![x * x, x, h, 1],
            (false, true) => vec![x, y, x * y, h, w, 1],
        }
    };
    let n = feats(1, 1).len();
    // pick the first n traces with independent features
    let mut pick: Vec<usize> = vec![];
    let mut sel: Vec<Vec<i128>> = vec![];
    for (i, &(h, w)) in sizes.iter().enumerate() {
        let f = feats(h, w);
        let mut trial = sel.clone();
        trial.push(f);
        if rank(&trial) == trial.len() {
            sel = trial;
            pick.push(i);
            if sel.len() == n {
                break;
            }
        }
    }
    if sel.len() < n {
        return None;
    }
    let rhs: Vec<i128> = pick.iter().map(|&i| vals[i] as i128).collect();
    let (x, det) = solve(&sel, &rhs)?;
    // (raw h, raw w, rounded x, rounded y, x·y, c)
    let (h, w, xx, yy, p, c) = match (square, q > 1) {
        (true, false) => (0, 0, x[1], 0, x[0], x[2]),
        (false, false) => (0, 0, x[0], x[1], x[2], x[3]),
        (true, true) => (x[2], 0, x[1], 0, x[0], x[3]),
        (false, true) => (x[3], x[4], x[0], x[1], x[2], x[5]),
    };
    let g = [h, w, xx, yy, p, c, det].into_iter().fold(0i128, |a, b| gcd(a as i64, b as i64) as i128).max(1);
    let s = if det < 0 { -1 } else { 1 };
    let cv = |v: i128| i64::try_from(s * v / g).ok();
    let e = E { h: cv(h)?, w: cv(w)?, x: cv(xx)?, y: cv(yy)?, p: cv(p)?, c: cv(c)?, d: cv(det)?, q };
    let e = if e.is_const() { E { q: 1, ..e } } else { e };
    sizes.iter().zip(vals).all(|(&(h, w), &v)| e.at(h, w) == Some(v)).then_some(e)
}

fn rank(rows: &[Vec<i128>]) -> usize {
    let mut m: Vec<Vec<f64>> = rows.iter().map(|r| r.iter().map(|&v| v as f64).collect()).collect();
    let (mut r, cols) = (0, m.first().map_or(0, |x| x.len()));
    for c in 0..cols {
        let Some(p) = (r..m.len()).max_by(|&a, &b| m[a][c].abs().total_cmp(&m[b][c].abs())) else { break };
        if m[p][c].abs() < 1e-9 {
            continue;
        }
        m.swap(r, p);
        for i in 0..m.len() {
            if i != r {
                let f = m[i][c] / m[r][c];
                for j in 0..cols {
                    m[i][j] -= f * m[r][j];
                }
            }
        }
        r += 1;
    }
    r
}

fn fit(sizes: &[(i64, i64)], vals: &[i64], square: bool) -> Option<E> {
    if vals.iter().all(|&v| v == vals[0]) {
        return Some(E::k(vals[0]));
    }
    // q > 1: padding to a multiple of q inside the arch
    [1, 2, 4, 8, 16, 32, 64].into_iter().find_map(|q| fit_q(sizes, vals, square, q))
}

/// The traces merged into one graph with size expressions.
struct Merged {
    ops: Vec<(L, Vec<E>)>,
    shapes: Vec<Vec<E>>,
    dtypes: Vec<DType>,
    values: HashMap<usize, TensorData>,
    output: usize,
    names: HashMap<usize, String>,
}

fn merge(ls: &[Lowered], sizes: &[(i64, i64)], square: bool) -> Result<Merged> {
    let a = &ls[0];
    for b in &ls[1..] {
        ensure!(b.ops.len() == a.ops.len() && b.shapes.len() == a.shapes.len() && b.output == a.output, "graph structure depends on the input size");
    }
    let mut ops = vec![];
    for (i, o) in a.ops.iter().enumerate() {
        let mut ints = vec![];
        for b in &ls[1..] {
            let p = &b.ops[i];
            ensure!(p.kind == o.kind && p.fixed == o.fixed && p.ins == o.ins && p.outs == o.outs && p.ints.len() == o.ints.len(), "graph structure depends on the input size ({})", o.kind);
            ensure!(p.floats.iter().zip(&o.floats).all(|(x, y)| x == y || (x.is_nan() && y.is_nan())), "a scalar depends on the input size ({})", o.kind);
        }
        for k in 0..o.ints.len() {
            let vals: Vec<i64> = ls.iter().map(|l| l.ops[i].ints[k]).collect();
            ints.push(fit(sizes, &vals, square).ok_or_else(|| anyhow!("a size-dependent value could not be generalized ({})", o.kind))?);
        }
        ops.push((o.clone(), ints));
    }
    let mut shapes = vec![];
    for t in 0..a.shapes.len() {
        let r = a.shapes[t].len();
        ensure!(ls.iter().all(|l| l.shapes[t].len() == r), "tensor rank depends on the input size");
        let mut dims = vec![];
        for d in 0..r {
            let vals: Vec<i64> = ls.iter().map(|l| l.shapes[t][d] as i64).collect();
            dims.push(fit(sizes, &vals, square).ok_or_else(|| anyhow!("a tensor shape could not be generalized (tensor {t} dim {d}: {vals:?}, sizes {sizes:?})"))?);
        }
        shapes.push(dims);
    }
    for (k, v) in &a.values {
        for b in &ls[1..] {
            let w = b.values.get(k).ok_or_else(|| anyhow!("constants depend on the input size"))?;
            ensure!(w.shape() == v.shape() && w.as_bytes() == v.as_bytes(), "constants depend on the input size");
        }
    }
    Ok(Merged { ops, shapes, dtypes: a.dtypes.clone(), values: a.values.clone(), output: a.output, names: a.names.clone() })
}

// ------------------------------------------------------------------ host constants

#[derive(Clone, Debug)]
struct HostT {
    dims: Vec<usize>,
    dtype: DType,
    /// all values as f64 (floats, ints and bools)
    v: Vec<f64>,
}

impl HostT {
    fn from_data(d: &TensorData) -> Result<HostT> {
        let dims = d.shape().to_vec();
        let v: Vec<f64> = match d.dtype() {
            DType::F32 | DType::F16 | DType::BF16 | DType::F64 => d.clone().convert::<f64>().try_into_vec::<f64>().map_err(|e| anyhow!("{e:?}"))?,
            DType::Bool(_) => d.clone().convert::<u8>().try_into_vec::<u8>().map_err(|e| anyhow!("{e:?}"))?.into_iter().map(|x| x as f64).collect(),
            _ => d.clone().convert::<i64>().try_into_vec::<i64>().map_err(|e| anyhow!("{e:?}"))?.into_iter().map(|x| x as f64).collect(),
        };
        Ok(HostT { dims, dtype: d.dtype(), v })
    }
}

fn onnx_type(d: DType) -> i64 {
    match d {
        DType::F32 => 1,
        DType::F16 => 10,
        DType::BF16 => 16,
        DType::F64 => 11,
        DType::I64 => 7,
        DType::I32 => 6,
        DType::I16 => 5,
        DType::I8 => 3,
        DType::U8 => 2,
        DType::U16 => 4,
        DType::U32 => 12,
        DType::U64 => 13,
        DType::Bool(_) => 9,
        _ => 1,
    }
}

fn tensor_proto(name: &str, dims: &[i64], dtype: DType, v: &[f64]) -> Msg {
    let mut t = Msg::default();
    for &d in dims {
        t.push_int(1, d);
    }
    t.push_int(2, onnx_type(dtype));
    t.push_bytes(8, name.as_bytes().to_vec());
    let raw: Vec<u8> = match dtype {
        DType::F32 => v.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect(),
        DType::F16 => v.iter().flat_map(|&x| half::f16::from_f64(x).to_bits().to_le_bytes()).collect(),
        DType::BF16 => v.iter().flat_map(|&x| half::bf16::from_f64(x).to_bits().to_le_bytes()).collect(),
        DType::F64 => v.iter().flat_map(|&x| x.to_le_bytes()).collect(),
        DType::I32 => v.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect(),
        DType::Bool(_) | DType::U8 => v.iter().map(|&x| (x != 0.0) as u8 * if matches!(dtype, DType::U8) { x as u8 } else { 1 }).collect(),
        _ => v.iter().flat_map(|&x| (x as i64).to_le_bytes()).collect(),
    };
    t.push_bytes(9, raw);
    t
}

// ------------------------------------------------------------------ ONNX emission

fn attr_i(name: &str, v: i64) -> Msg {
    let mut a = Msg::default();
    a.push_bytes(1, name.as_bytes().to_vec());
    a.push_int(3, v);
    a.push_int(20, 2);
    a
}
fn attr_f(name: &str, v: f32) -> Msg {
    let mut a = Msg::default();
    a.push_bytes(1, name.as_bytes().to_vec());
    a.fields.push((2, Field::Fixed32(v.to_bits())));
    a.push_int(20, 1);
    a
}
fn attr_s(name: &str, v: &str) -> Msg {
    let mut a = Msg::default();
    a.push_bytes(1, name.as_bytes().to_vec());
    a.push_bytes(4, v.as_bytes().to_vec());
    a.push_int(20, 3);
    a
}
fn attr_is(name: &str, v: &[i64]) -> Msg {
    let mut a = Msg::default();
    a.push_bytes(1, name.as_bytes().to_vec());
    for &x in v {
        a.push_int(8, x);
    }
    a.push_int(20, 7);
    a
}
fn attr_t(name: &str, t: Msg) -> Msg {
    let mut a = Msg::default();
    a.push_bytes(1, name.as_bytes().to_vec());
    a.push_bytes(5, t.encode());
    a.push_int(20, 4);
    a
}

struct Em {
    nodes: Vec<Msg>,
    inits: Vec<Msg>,
    n: usize,
    names: HashMap<usize, String>,
    consts: HashMap<usize, HostT>,
    emitted_consts: HashMap<usize, String>,
    ecache: HashMap<(E, bool), String>,
    /// [1]-shaped int64 tensors holding H and W of the core input, and of the original input
    hw: (String, String),
    hw_orig: (String, String),
    /// tensors whose H/W `hw`/`hw_orig` are (computed on first use)
    core_name: String,
    orig_name: String,
    opset: i64,
    /// constant index -> state-dict key, and the keys' shapes (initializers that hold a
    /// parameter as it is in the state dict are named after it)
    param_names: HashMap<usize, String>,
    param_shapes: HashMap<String, Vec<usize>>,
    used_names: HashSet<String>,
    /// initializers that hold a parameter in another shape: (initializer, key)
    aliases: Vec<(String, String)>,
    /// constants that are a transposed 2-D parameter
    transposed: HashSet<usize>,
}

impl Em {
    /// `[1]` int64 tensors with H and W of the core input (or the original input).
    fn hw_pair(&mut self, orig: bool) -> (String, String) {
        let cur = if orig { &self.hw_orig } else { &self.hw };
        if !cur.0.is_empty() {
            return cur.clone();
        }
        let x = if orig { self.orig_name.clone() } else { self.core_name.clone() };
        let sh = self.op1("Shape", &[&x], vec![]);
        let i2 = self.ints(&[2]);
        let i3 = self.ints(&[3]);
        let r = (self.op1("Gather", &[&sh, &i2], vec![attr_i("axis", 0)]), self.op1("Gather", &[&sh, &i3], vec![attr_i("axis", 0)]));
        if orig {
            self.hw_orig = r.clone();
        } else {
            self.hw = r.clone();
        }
        r
    }
    fn fresh(&mut self, p: &str) -> String {
        self.n += 1;
        format!("/{p}_{}", self.n)
    }
    fn node(&mut self, op: &str, ins: &[&str], outs: &[&str], attrs: Vec<Msg>) {
        let mut n = Msg::default();
        for i in ins {
            n.push_bytes(1, i.as_bytes().to_vec());
        }
        for o in outs {
            n.push_bytes(2, o.as_bytes().to_vec());
        }
        let name = format!("/{op}_{}", self.nodes.len());
        n.push_bytes(3, name.into_bytes());
        n.push_bytes(4, op.as_bytes().to_vec());
        for a in attrs {
            n.push_bytes(5, a.encode());
        }
        self.nodes.push(n);
    }
    fn init(&mut self, dims: &[i64], dtype: DType, v: &[f64]) -> String {
        let name = self.fresh("const");
        self.inits.push(tensor_proto(&name, dims, dtype, v));
        name
    }
    fn op1(&mut self, op: &str, ins: &[&str], attrs: Vec<Msg>) -> String {
        let o = self.fresh(op);
        self.node(op, ins, &[&o], attrs);
        o
    }
    /// Name of a canonical tensor, materializing constants as initializers.
    fn x(&mut self, i: usize) -> String {
        if let Some(n) = self.names.get(&i) {
            return n.clone();
        }
        if let Some(n) = self.emitted_consts.get(&i) {
            return n.clone();
        }
        let c = self.consts.get(&i).cloned().expect("tensor used before it is produced");
        let name = match self.param_names.get(&i) {
            Some(k) if !self.used_names.contains(k) && !self.transposed.contains(&i) && self.param_shapes.get(k) == Some(&c.dims) => {
                self.used_names.insert(k.clone());
                k.clone()
            }
            Some(k) => {
                let n = format!("/w{i}");
                let k = if self.transposed.contains(&i) { format!("{k}\u{1}T") } else { k.clone() };
                self.aliases.push((n.clone(), k));
                n
            }
            _ => format!("/w{i}"),
        };
        self.inits.push(tensor_proto(&name, &c.dims.iter().map(|&d| d as i64).collect::<Vec<_>>(), c.dtype, &c.v));
        self.emitted_consts.insert(i, name.clone());
        name
    }
    /// A `[1]` int64 tensor for an expression (on the core input's H/W, or the original's).
    fn ex(&mut self, e: E, orig: bool) -> String {
        if let Some(n) = self.ecache.get(&(e, orig)) {
            return n.clone();
        }
        let r = if e.is_const() {
            self.init(&[1], DType::I64, &[(e.c / e.d) as f64])
        } else {
            let (rh, rw) = self.hw_pair(orig);
            let (mut hn, mut wn) = (rh.clone(), rw.clone());
            if e.q > 1 {
                let q = self.init(&[1], DType::I64, &[e.q as f64]);
                let one = self.init(&[1], DType::I64, &[(e.q - 1) as f64]);
                for v in [&mut hn, &mut wn] {
                    let a = self.op1("Add", &[v, &one], vec![]);
                    let dv = self.op1("Div", &[&a, &q], vec![]);
                    *v = self.op1("Mul", &[&dv, &q], vec![]);
                }
            }
            let mut acc: Option<String> = None;
            let hw = if e.p != 0 { self.op1("Mul", &[&hn, &wn], vec![]) } else { String::new() };
            for (coef, v) in [(e.x, hn.clone()), (e.y, wn.clone()), (e.p, hw), (e.h, rh), (e.w, rw)] {
                if coef == 0 {
                    continue;
                }
                let t = if coef == 1 {
                    v
                } else {
                    let k = self.init(&[1], DType::I64, &[coef as f64]);
                    self.op1("Mul", &[&v, &k], vec![])
                };
                acc = Some(match acc {
                    None => t,
                    Some(a) => self.op1("Add", &[&a, &t], vec![]),
                });
            }
            let mut a = acc.unwrap();
            if e.c != 0 {
                let k = self.init(&[1], DType::I64, &[e.c as f64]);
                a = self.op1("Add", &[&a, &k], vec![]);
            }
            if e.d != 1 {
                let k = self.init(&[1], DType::I64, &[e.d as f64]);
                a = self.op1("Div", &[&a, &k], vec![]);
            }
            a
        };
        self.ecache.insert((e, orig), r.clone());
        r
    }
    /// An int64 vector tensor of expressions.
    fn ev(&mut self, es: &[E], orig: bool) -> String {
        if es.iter().all(|e| e.is_const()) {
            let v: Vec<f64> = es.iter().map(|e| (e.c / e.d) as f64).collect();
            return self.init(&[es.len() as i64], DType::I64, &v);
        }
        let parts: Vec<String> = es.iter().map(|&e| self.ex(e, orig)).collect();
        let refs: Vec<&str> = parts.iter().map(|s| s.as_str()).collect();
        self.op1("Concat", &refs, vec![attr_i("axis", 0)])
    }
    fn ints(&mut self, v: &[i64]) -> String {
        let f: Vec<f64> = v.iter().map(|&x| x as f64).collect();
        self.init(&[v.len() as i64], DType::I64, &f)
    }
    fn scalar(&mut self, v: f64, dtype: DType) -> String {
        self.init(&[], dtype, &[v])
    }
}

fn parse_list(s: &str) -> Vec<i64> {
    s.trim_matches(|c| c == '[' || c == ']').split(',').filter_map(|x| x.trim().parse().ok()).collect()
}

/// Try to evaluate `op` on constant inputs (weights preprocessing).
fn fold(o: &L, ins: &[&HostT], out_shape: &[usize], out_dtype: DType) -> Option<HostT> {
    let n: usize = out_shape.iter().product();
    let same = |v: Vec<f64>| Some(HostT { dims: out_shape.to_vec(), dtype: out_dtype, v });
    let bin = |f: fn(f64, f64) -> f64| -> Option<HostT> {
        let (a, b) = (ins[0], ins[1]);
        if a.dims == out_shape && b.dims == out_shape {
            same(a.v.iter().zip(&b.v).map(|(&x, &y)| f(x, y)).collect())
        } else if b.v.len() == 1 && a.dims == out_shape {
            same(a.v.iter().map(|&x| f(x, b.v[0])).collect())
        } else {
            None
        }
    };
    let un = |f: fn(f64, f64) -> f64, s: f64| same(ins[0].v.iter().map(|&x| f(x, s)).collect());
    match o.kind.as_str() {
        "Reshape" => same(ins[0].v.clone()),
        "Transpose" => {
            let perm: Vec<usize> = parse_list(&o.fixed).into_iter().map(|x| x as usize).collect();
            let src = &ins[0].dims;
            let r = src.len();
            let mut st = vec![1usize; r];
            for k in (0..r.saturating_sub(1)).rev() {
                st[k] = st[k + 1] * src[k + 1];
            }
            let mut out = vec![0f64; n];
            let mut idx = vec![0usize; r];
            for o_ in out.iter_mut() {
                *o_ = ins[0].v[(0..r).map(|k| idx[k] * st[perm[k]]).sum::<usize>()];
                for k in (0..r).rev() {
                    idx[k] += 1;
                    if idx[k] < out_shape[k] {
                        break;
                    }
                    idx[k] = 0;
                }
            }
            same(out)
        }
        "Cast" => same(ins[0].v.iter().map(|&x| if out_dtype.is_float() { x } else { x.trunc() }).collect()),
        "Add" => bin(|a, b| a + b),
        "Sub" => bin(|a, b| a - b),
        "Mul" => bin(|a, b| a * b),
        "Div" => bin(|a, b| a / b),
        "AddS" => un(|a, b| a + b, o.floats[0]),
        "SubS" => un(|a, b| a - b, o.floats[0]),
        "MulS" => un(|a, b| a * b, o.floats[0]),
        "DivS" => un(|a, b| a / b, o.floats[0]),
        "Neg" => un(|a, _| -a, 0.0),
        "Sqrt" => un(|a, _| a.sqrt(), 0.0),
        "Exp" => un(|a, _| a.exp(), 0.0),
        "Reciprocal" => un(|a, _| 1.0 / a, 0.0),
        _ => None,
    }
}

/// Converts the merged graph to ONNX nodes; returns the core output name.
/// Reshape → Transpose([0,1,4,2,5,3]) → Reshape chains that are a pixel shuffle:
/// (op index of the last Reshape → (source tensor, block size)) and the ops it replaces.
fn pixel_shuffles(m: &Merged) -> (HashMap<usize, (usize, i64)>, HashSet<usize>) {
    let mut producer: HashMap<usize, usize> = HashMap::new();
    let mut uses: HashMap<usize, usize> = HashMap::new();
    for (k, (o, _)) in m.ops.iter().enumerate() {
        for &t in &o.outs {
            producer.insert(cid(t), k);
        }
        for &t in &o.ins {
            *uses.entry(cid(t)).or_default() += 1;
        }
    }
    let cst = |e: &E| e.is_const().then_some(e.c / e.d);
    let (mut found, mut skip) = (HashMap::new(), HashSet::new());
    for (k, (o, _)) in m.ops.iter().enumerate() {
        if o.kind != "Transpose" || parse_list(&o.fixed) != [0, 1, 4, 2, 5, 3] {
            continue;
        }
        let tin = cid(o.ins[0]);
        let tout = cid(o.outs[0]);
        let s6 = &m.shapes[tin];
        if s6.len() != 6 || uses.get(&tin) != Some(&1) || uses.get(&tout) != Some(&1) {
            continue;
        }
        let (Some(1), Some(c), Some(r), Some(r2)) = (cst(&s6[0]), cst(&s6[1]), cst(&s6[2]), cst(&s6[3])) else { continue };
        if r != r2 {
            continue;
        }
        // the consumer: Reshape to [1, c, rH, rW]
        let Some(last) = m.ops.iter().position(|(p, _)| p.ins.first().map(|&t| cid(t)) == Some(tout)) else { continue };
        if m.ops[last].0.kind != "Reshape" || m.shapes[cid(m.ops[last].0.outs[0])].len() != 4 {
            continue;
        }
        // back through single-use Reshapes to a [1, c·r·r, H, W] tensor
        let mut chain = vec![k];
        let mut src = tin;
        let mut ok = false;
        while let Some(&pk) = producer.get(&src) {
            if m.ops[pk].0.kind != "Reshape" {
                break;
            }
            chain.push(pk);
            src = cid(m.ops[pk].0.ins[0]);
            let s = &m.shapes[src];
            if s.len() == 4 && cst(&s[1]) == Some(c * r * r) && s[2] == s6[4] && s[3] == s6[5] {
                ok = true;
                break;
            }
            if uses.get(&src) != Some(&1) {
                break;
            }
        }
        if ok {
            skip.extend(chain);
            found.insert(last, (src, r));
        }
    }
    (found, skip)
}

/// `out = k · in` for a rational `k` on all sizes (checked on a few).
fn ratio(out: &E, inp: &E) -> Option<f64> {
    let mut k = None;
    for (h, w) in [(16, 16), (37, 51), (64, 48), (128, 96), (200, 333)] {
        let (a, b) = (out.at(h, w)? as f64, inp.at(h, w)? as f64);
        if b == 0.0 {
            return None;
        }
        let r = a / b;
        match k {
            None => k = Some(r),
            Some(x) if (x - r).abs() > 1e-9 => return None,
            _ => {}
        }
    }
    k
}

fn emit(m: &Merged, em: &mut Em, input: &str) -> Result<String> {
    em.names.insert(0, input.to_string());
    for (k, v) in &m.values {
        em.consts.insert(*k, HostT::from_data(v)?);
    }
    em.param_names = m.names.clone();
    let (shuffles, shuffle_skip) = pixel_shuffles(m);
    for (op_index, (o, ints)) in m.ops.iter().enumerate() {
        if shuffle_skip.contains(&op_index) {
            continue;
        }
        if let Some(&(src, r)) = shuffles.get(&op_index) {
            let x = em.x(src);
            let name = format!("/t{}", cid(o.outs[0]));
            em.node("DepthToSpace", &[&x], &[&name], vec![attr_i("blocksize", r), attr_s("mode", "CRD")]);
            em.names.insert(cid(o.outs[0]), name);
            continue;
        }
        let ins: Vec<usize> = o.ins.iter().map(|&t| cid(t)).collect();
        let outs: Vec<usize> = o.outs.iter().map(|&t| cid(t)).collect();
        if o.kind == "Init" {
            continue;
        }
        let out = outs[0];
        let oshape = &m.shapes[out];
        let odt = m.dtypes[out];
        // constant folding
        if !ins.is_empty() && ins.iter().all(|i| em.consts.contains_key(i)) && oshape.iter().all(|e| e.is_const()) {
            let cs: Vec<HostT> = ins.iter().map(|i| em.consts[i].clone()).collect();
            let refs: Vec<&HostT> = cs.iter().collect();
            let shape: Vec<usize> = oshape.iter().map(|e| (e.c / e.d) as usize).collect();
            if let Some(r) = fold(o, &refs, &shape, odt) {
                em.consts.insert(out, r);
                // a reshaped or transposed (Linear) parameter is still the parameter
                if let Some(k) = em.param_names.get(&ins[0]).cloned() {
                    let t = em.transposed.contains(&ins[0]);
                    if o.kind == "Reshape" && !t {
                        em.param_names.insert(out, k);
                    } else if o.kind == "Transpose" && !t && shape.len() == 2 && em.param_shapes.get(&k).is_some_and(|s| s.len() == 2) {
                        em.param_names.insert(out, k);
                        em.transposed.insert(out);
                    }
                }
                continue;
            }
        }
        let xs: Vec<String> = ins.iter().map(|&i| em.x(i)).collect();
        let xr: Vec<&str> = xs.iter().map(|s| s.as_str()).collect();
        let idt = ins.first().map(|&i| m.dtypes[i]).unwrap_or(odt);
        let name = format!("/t{out}");
        let fl = |k: usize| o.floats.get(k).copied().unwrap_or(0.0);
        let simple = |em: &mut Em, op: &str, attrs: Vec<Msg>| em.node(op, &xr, &[&name], attrs);
        // x ± c, x · c, x / c with a per-channel constant c on a 4D tensor: BatchNormalization
        // (NCNN can't take constant tensors as operands; torch exports keep BatchNorm too)
        if matches!(o.kind.as_str(), "Add" | "Sub" | "Mul" | "Div") && ins.len() == 2 && idt.is_float() {
            let rank = m.shapes[ins[0]].len().max(m.shapes[ins[1]].len());
            let ch = |t: usize| -> Option<i64> {
                let sh = &m.shapes[t];
                if sh.len() != 4 || !sh.iter().all(|e| e.is_const()) {
                    return None;
                }
                let v: Vec<i64> = sh.iter().map(|e| e.c / e.d).collect();
                (v[0] == 1 && v[2] == 1 && v[3] == 1).then_some(v[1])
            };
            let (xi, ci, const_left) = if em.consts.contains_key(&ins[1]) && !em.consts.contains_key(&ins[0]) {
                (ins[0], ins[1], false)
            } else if em.consts.contains_key(&ins[0]) && !em.consts.contains_key(&ins[1]) {
                (ins[1], ins[0], true)
            } else {
                (0, 0, true)
            };
            let xs4 = &m.shapes[xi];
            if rank == 4
                && xi != ci
                && xs4.len() == 4
                && *oshape == *xs4
                && let Some(c) = ch(ci)
                && c > 1
                && xs4[1].is_const()
                && xs4[1].c / xs4[1].d == c
                && !(const_left && matches!(o.kind.as_str(), "Div"))
            {
                let cv = em.consts[&ci].v.clone();
                let n = cv.len();
                let (scale, bias): (Vec<f64>, Vec<f64>) = match (o.kind.as_str(), const_left) {
                    ("Add", _) => (vec![1.0; n], cv),
                    ("Sub", false) => (vec![1.0; n], cv.iter().map(|v| -v).collect()),
                    ("Sub", true) => (vec![-1.0; n], cv),
                    ("Mul", _) => (cv, vec![0.0; n]),
                    _ => (cv.iter().map(|v| 1.0 / v).collect(), vec![0.0; n]),
                };
                let x = em.x(xi);
                let sc = em.init(&[c], idt, &scale);
                let bi = em.init(&[c], idt, &bias);
                let mean = em.init(&[c], idt, &vec![0.0; n]);
                let var = em.init(&[c], idt, &vec![1.0; n]);
                let name = format!("/t{out}");
                em.node("BatchNormalization", &[&x, &sc, &bi, &mean, &var], &[&name], vec![attr_f("epsilon", 0.0)]);
                em.names.insert(out, name);
                continue;
            }
        }
        match o.kind.as_str() {
            "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Greater" | "GreaterOrEqual" | "Less" | "LessOrEqual" | "Equal" | "MatMul" | "And" | "Or" | "Xor" | "Abs" | "Neg" | "Sign" | "Exp" | "Log"
            | "Erf" | "Sqrt" | "Cos" | "Sin" | "Tan" | "Tanh" | "Cosh" | "Sinh" | "Acos" | "Asin" | "Atan" | "Round" | "Floor" | "Ceil" | "Reciprocal" | "IsNaN" | "Not" | "Relu" | "Sigmoid"
            | "Where" => simple(em, &o.kind, vec![]),
            "Rem" => simple(em, "Mod", vec![attr_i("fmod", idt.is_float() as i64)]),
            "NotEqual" => {
                let e = em.op1("Equal", &xr, vec![]);
                em.node("Not", &[&e], &[&name], vec![]);
            }
            "AddS" | "SubS" | "MulS" | "DivS" | "RemS" | "PowS" | "GreaterS" | "GreaterOrEqualS" | "LessS" | "LessOrEqualS" | "EqualS" | "NotEqualS" => {
                let op = o.kind.trim_end_matches('S');
                let s = em.scalar(fl(0), idt);
                let ins2 = [xr[0], s.as_str()];
                match op {
                    "Rem" => em.node("Mod", &ins2, &[&name], vec![attr_i("fmod", idt.is_float() as i64)]),
                    "NotEqual" => {
                        let e = em.op1("Equal", &ins2, vec![]);
                        em.node("Not", &[&e], &[&name], vec![]);
                    }
                    _ => em.node(op, &ins2, &[&name], vec![]),
                }
            }
            "ClampMin" | "ClampMax" | "Clamp" => {
                let (lo, hi) = match o.kind.as_str() {
                    "ClampMin" => (Some(fl(0)), None),
                    "ClampMax" => (None, Some(fl(0))),
                    _ => (Some(fl(0)), Some(fl(1))),
                };
                let lo = lo.map(|v| em.scalar(v, idt)).unwrap_or_default();
                let hi = hi.map(|v| em.scalar(v, idt)).unwrap_or_default();
                if idt.is_float() {
                    em.node("Clip", &[xr[0], &lo, &hi], &[&name], vec![]);
                } else {
                    let mut t = xr[0].to_string();
                    if !lo.is_empty() {
                        t = em.op1("Max", &[&t, &lo], vec![]);
                    }
                    if !hi.is_empty() {
                        t = em.op1("Min", &[&t, &hi], vec![]);
                    }
                    em.node("Identity", &[&t], &[&name], vec![]);
                }
            }
            "Log1p" => {
                let one = em.scalar(1.0, idt);
                let a = em.op1("Add", &[xr[0], &one], vec![]);
                em.node("Log", &[&a], &[&name], vec![]);
            }
            "Gelu" => {
                let s2 = em.scalar(std::f64::consts::SQRT_2, idt);
                let one = em.scalar(1.0, idt);
                let half = em.scalar(0.5, idt);
                let d = em.op1("Div", &[xr[0], &s2], vec![]);
                let e = em.op1("Erf", &[&d], vec![]);
                let a = em.op1("Add", &[&e, &one], vec![]);
                let mx = em.op1("Mul", &[xr[0], &a], vec![]);
                em.node("Mul", &[&mx, &half], &[&name], vec![]);
            }
            "LogSigmoid" => {
                let n = em.op1("Neg", &[xr[0]], vec![]);
                let s = em.op1("Softplus", &[&n], vec![]);
                em.node("Neg", &[&s], &[&name], vec![]);
            }
            "LeakyRelu" => simple(em, "LeakyRelu", vec![attr_f("alpha", fl(0) as f32)]),
            "HardSigmoid" => simple(em, "HardSigmoid", vec![attr_f("alpha", fl(0) as f32), attr_f("beta", fl(1) as f32)]),
            "PRelu" => {
                // burn's alpha is [C] (or [1]); ONNX broadcasts from the right
                let rank = m.shapes[ins[0]].len();
                let an = m.shapes[ins[1]].iter().map(|e| e.c / e.d).product::<i64>();
                let slope = if rank >= 3 && an > 1 {
                    let mut dims = vec![an];
                    dims.extend(std::iter::repeat_n(1, rank - 2));
                    if let Some(c) = em.consts.get(&ins[1]).cloned() {
                        let n = em.init(&dims, c.dtype, &c.v);
                        if let Some(k) = em.param_names.get(&ins[1]).cloned() {
                            em.aliases.push((n.clone(), k));
                        }
                        n
                    } else {
                        let s = em.ints(&dims);
                        em.op1("Reshape", &[xr[1], &s], vec![])
                    }
                } else {
                    xr[1].to_string()
                };
                em.node("PRelu", &[xr[0], &slope], &[&name], vec![]);
            }
            "Softmax" | "LogSoftmax" => simple(em, &o.kind, vec![attr_i("axis", o.fixed.parse()?)]),
            "Softmin" => {
                let n = em.op1("Neg", &[xr[0]], vec![]);
                em.node("Softmax", &[&n], &[&name], vec![attr_i("axis", o.fixed.parse()?)]);
            }
            "Reshape" | "Expand" => {
                // constants where possible: Reshape 0 = keep the input's dim, -1 = infer one dim;
                // Expand 1 = keep (aligned from the right)
                let ishape = &m.shapes[ins[0]];
                let reshape = o.kind == "Reshape";
                let off = oshape.len() as isize - ishape.len() as isize;
                let mut dims: Vec<Option<i64>> = oshape
                    .iter()
                    .enumerate()
                    .map(|(d, e)| {
                        if e.is_const() {
                            return Some(e.c / e.d);
                        }
                        let id = d as isize - if reshape { 0 } else { off };
                        if id >= 0 && (id as usize) < ishape.len() && ishape[id as usize] == *e {
                            return Some(if reshape { 0 } else { 1 });
                        }
                        None
                    })
                    .collect();
                if reshape && dims.iter().filter(|d| d.is_none()).count() == 1 {
                    for d in dims.iter_mut() {
                        if d.is_none() {
                            *d = Some(-1);
                        }
                    }
                }
                let s = if dims.iter().all(|d| d.is_some()) { em.ints(&dims.iter().map(|d| d.unwrap()).collect::<Vec<_>>()) } else { em.ev(oshape, false) };
                em.node(&o.kind, &[xr[0], &s], &[&name], vec![]);
            }
            "Transpose" => simple(em, "Transpose", vec![attr_is("perm", &parse_list(&o.fixed))]),
            "Flip" => {
                let axes = parse_list(&o.fixed);
                let n = axes.len();
                let st = em.ints(&vec![-1; n]);
                let en = em.ints(&vec![i64::MIN; n]);
                let ax = em.ints(&axes);
                let sp = em.ints(&vec![-1; n]);
                em.node("Slice", &[xr[0], &st, &en, &ax, &sp], &[&name], vec![]);
            }
            "Slice" => {
                let n = ints.len() / 2;
                let ishape = &m.shapes[ins[0]];
                let starts: Vec<E> = (0..n).map(|d| ints[2 * d]).collect();
                // an end at the input's size: "to the end" (a constant)
                let ends: Vec<E> = (0..n).map(|d| if ints[2 * d + 1] == ishape[d] { E::k(i64::MAX) } else { ints[2 * d + 1] }).collect();
                let st = em.ev(&starts, false);
                let en = em.ev(&ends, false);
                // only the axes that are cut; no steps input when they are all 1 (onnx2ncnn)
                let steps = parse_list(&o.fixed);
                let keep: Vec<usize> = (0..n).filter(|&d| starts[d] != E::k(0) || ends[d] != E::k(i64::MAX) || steps[d] != 1).collect();
                if keep.is_empty() {
                    // cuts nothing (dropped with the other Identity nodes)
                    em.node("Identity", &[xr[0]], &[&name], vec![]);
                    em.names.insert(out, name);
                    continue;
                }
                let st = if keep.len() == n { st } else { em.ev(&keep.iter().map(|&d| starts[d]).collect::<Vec<_>>(), false) };
                let en = if keep.len() == n { en } else { em.ev(&keep.iter().map(|&d| ends[d]).collect::<Vec<_>>(), false) };
                let ax = em.ints(&keep.iter().map(|&d| d as i64).collect::<Vec<_>>());
                if keep.iter().all(|&d| steps[d] == 1) {
                    em.node("Slice", &[xr[0], &st, &en, &ax], &[&name], vec![]);
                } else {
                    let sp = em.ints(&keep.iter().map(|&d| steps[d]).collect::<Vec<_>>());
                    em.node("Slice", &[xr[0], &st, &en, &ax, &sp], &[&name], vec![]);
                }
            }
            "Gather" | "GatherElements" => simple(em, &o.kind, vec![attr_i("axis", o.fixed.parse()?)]),
            "MaskFill" => {
                let v = em.scalar(fl(0), m.dtypes[ins[1]]);
                em.node("Where", &[xr[0], &v, xr[1]], &[&name], vec![]);
            }
            "RepeatDim" => {
                let p = parse_list(&o.fixed);
                let rank = oshape.len();
                let mut reps = vec![1i64; rank];
                reps[p[0] as usize] = p[1];
                if p[1] <= 64 {
                    // NCNN has no Tile
                    let copies = vec![xr[0]; p[1] as usize];
                    em.node("Concat", &copies, &[&name], vec![attr_i("axis", p[0])]);
                } else {
                    let r = em.ints(&reps);
                    em.node("Tile", &[xr[0], &r], &[&name], vec![]);
                }
            }
            "Concat" => simple(em, "Concat", vec![attr_i("axis", o.fixed.parse()?)]),
            "Cast" => simple(em, "Cast", vec![attr_i("to", onnx_type(odt))]),
            "Full" => {
                let s = em.ev(oshape, false);
                let v = tensor_proto("value", &[1], odt, &[fl(0)]);
                em.node("ConstantOfShape", &[&s], &[&name], vec![attr_t("value", v)]);
            }
            "ReduceMean" | "ReduceSum" | "ReduceMax" | "ReduceMin" | "ReduceProd" => {
                let all = o.fixed == "all";
                let axes: Vec<i64> = if all { (0..m.shapes[ins[0]].len() as i64).collect() } else { parse_list(&o.fixed) };
                let keep = if all { 0 } else { 1 };
                let r = if o.kind == "ReduceSum" {
                    let a = em.ints(&axes);
                    em.op1("ReduceSum", &[xr[0], &a], vec![attr_i("keepdims", keep)])
                } else {
                    em.op1(&o.kind, &[xr[0]], vec![attr_is("axes", &axes), attr_i("keepdims", keep)])
                };
                if all {
                    let s = em.ints(&[1]);
                    em.node("Reshape", &[&r, &s], &[&name], vec![]);
                } else {
                    em.node("Identity", &[&r], &[&name], vec![]);
                }
            }
            "ArgMax" | "ArgMin" => {
                let a = em.op1(&o.kind, &[xr[0]], vec![attr_i("axis", o.fixed.parse()?), attr_i("keepdims", 1)]);
                em.node("Cast", &[&a], &[&name], vec![attr_i("to", onnx_type(odt))]);
            }
            "MaxWithIdx" | "MinWithIdx" => {
                let ax: i64 = o.fixed.parse()?;
                let (r, a) = if o.kind == "MaxWithIdx" { ("ReduceMax", "ArgMax") } else { ("ReduceMin", "ArgMin") };
                em.node(r, &[xr[0]], &[&name], vec![attr_is("axes", &[ax]), attr_i("keepdims", 1)]);
                let i = em.op1(a, &[xr[0]], vec![attr_i("axis", ax), attr_i("keepdims", 1)]);
                let n2 = format!("/t{}", outs[1]);
                em.node("Cast", &[&i], &[&n2], vec![attr_i("to", onnx_type(m.dtypes[outs[1]]))]);
                em.names.insert(outs[1], n2);
            }
            "CumSum" => {
                let a = em.ints(&[o.fixed.parse()?]);
                let a0 = em.op1("Squeeze", &[&a], vec![]);
                em.node("CumSum", &[xr[0], &a0], &[&name], vec![]);
            }
            "Pad" => {
                let p = em.ev(ints, false);
                let attrs = vec![attr_s("mode", &o.fixed)];
                if o.fixed == "constant" {
                    let v = em.scalar(fl(0), idt);
                    em.node("Pad", &[xr[0], &p, &v], &[&name], attrs);
                } else {
                    em.node("Pad", &[xr[0], &p], &[&name], attrs);
                }
            }
            "GridSample" => {
                ensure!(em.opset >= 16, "this model needs opset 16 or newer (GridSample)");
                let f: Vec<&str> = o.fixed.split(',').collect();
                let mode = match f[0] {
                    "Nearest" => "nearest",
                    "Bicubic" => "bicubic",
                    _ => "bilinear",
                };
                let pad = match f[1] {
                    "Border" => "border",
                    "Reflection" => "reflection",
                    _ => "zeros",
                };
                simple(em, "GridSample", vec![attr_s("mode", mode), attr_s("padding_mode", pad), attr_i("align_corners", (f[2] == "true") as i64)]);
            }
            "Conv" | "ConvTranspose" => {
                let p: Vec<&str> = o.fixed.split(';').collect();
                let mut attrs = vec![attr_is("strides", &parse_list(p[0])), attr_is("pads", &parse_list(p[1])), attr_is("dilations", &parse_list(p[2])), attr_i("group", p[3].parse()?)];
                // explicit kernel_shape (optional in ONNX, but onnx2ncnn reads it)
                let ks: Vec<i64> = m.shapes[ins[1]][2..].iter().map(|e| e.c / e.d).collect();
                attrs.push(attr_is("kernel_shape", &ks));
                if o.kind == "ConvTranspose" {
                    attrs.push(attr_is("output_padding", &parse_list(p[4])));
                }
                simple(em, &o.kind, attrs);
            }
            "AveragePool" => {
                let p: Vec<&str> = o.fixed.split(';').collect();
                simple(
                    em,
                    "AveragePool",
                    vec![attr_is("kernel_shape", &parse_list(p[0])), attr_is("strides", &parse_list(p[1])), attr_is("pads", &parse_list(p[2])), attr_i("count_include_pad", p[3].parse()?), attr_i("ceil_mode", p[4].parse()?)],
                );
            }
            "MaxPool" => {
                let p: Vec<&str> = o.fixed.split(';').collect();
                simple(
                    em,
                    "MaxPool",
                    vec![attr_is("kernel_shape", &parse_list(p[0])), attr_is("strides", &parse_list(p[1])), attr_is("pads", &parse_list(p[2])), attr_is("dilations", &parse_list(p[3])), attr_i("ceil_mode", p[4].parse()?)],
                );
            }
            "AdaptiveAvgPool" => {
                ensure!(ints.iter().all(|e| *e == E::k(1)), "adaptive average pooling to sizes other than 1x1 is not supported");
                simple(em, "GlobalAveragePool", vec![]);
            }
            "Resize" => {
                let f: Vec<&str> = o.fixed.split(',').collect();
                let align = f[1] == "true";
                let (mode, ctm, extra) = match f[0] {
                    "Nearest" => ("nearest", "asymmetric", vec![attr_s("nearest_mode", "floor")]),
                    "NearestExact" => ("nearest", "half_pixel", vec![attr_s("nearest_mode", "round_prefer_ceil")]),
                    "Bilinear" => ("linear", if align { "align_corners" } else { "pytorch_half_pixel" }, vec![]),
                    "Bicubic" => ("cubic", if align { "align_corners" } else { "pytorch_half_pixel" }, vec![attr_f("cubic_coeff_a", -0.75)]),
                    other => bail!("interpolation mode {other} is not supported"),
                };
                let mut attrs = vec![attr_s("mode", mode), attr_s("coordinate_transformation_mode", ctm)];
                attrs.extend(extra);
                let ishape = &m.shapes[ins[0]];
                // a fixed scale factor where possible (sizes need Shape ops)
                let scales = (!align || mode == "nearest").then(|| (ratio(&oshape[2], &ishape[2]), ratio(&oshape[3], &ishape[3]))).and_then(|(a, b)| Some((a?, b?)));
                match scales {
                    Some((sh, sw)) => {
                        let sc = em.init(&[4], DType::F32, &[1.0, 1.0, sh, sw]);
                        let roi = em.init(&[0], DType::F32, &[]);
                        em.node("Resize", &[xr[0], &roi, &sc], &[&name], attrs);
                    }
                    _ => {
                        let s = em.ev(oshape, false);
                        em.node("Resize", &[xr[0], "", "", &s], &[&name], attrs);
                    }
                }
            }
            "BatchNormalization" => simple(em, "BatchNormalization", vec![attr_f("epsilon", fl(0) as f32)]),
            "Linear" => {
                let mm = em.op1("MatMul", &[xr[0], xr[1]], vec![]);
                if xr.len() > 2 {
                    em.node("Add", &[&mm, xr[2]], &[&name], vec![]);
                } else {
                    em.node("Identity", &[&mm], &[&name], vec![]);
                }
            }
            "Unfold4d" => {
                // im2col as a grouped convolution with one-hot kernels
                let p: Vec<&str> = o.fixed.split(';').collect();
                let k = parse_list(p[0]);
                let c = m.shapes[ins[0]][1].c / m.shapes[ins[0]][1].d;
                ensure!(m.shapes[ins[0]][1].is_const(), "unfold over a size-dependent channel count");
                let kk = (k[0] * k[1]) as usize;
                let mut wv = vec![0f64; c as usize * kk * kk];
                for ch in 0..c as usize {
                    for j in 0..kk {
                        wv[(ch * kk + j) * kk + j] = 1.0;
                    }
                }
                let w = em.init(&[c * kk as i64, 1, k[0], k[1]], idt, &wv);
                let pad = parse_list(p[2]);
                let cv = em.op1(
                    "Conv",
                    &[xr[0], &w],
                    vec![attr_is("strides", &parse_list(p[1])), attr_is("pads", &[pad[0], pad[1], pad[0], pad[1]]), attr_is("dilations", &parse_list(p[3])), attr_i("group", c)],
                );
                let s = em.ev(oshape, false);
                em.node("Reshape", &[&cv, &s], &[&name], vec![]);
            }
            other => bail!("operation {other} cannot be exported to ONNX"),
        }
        em.names.insert(out, name);
    }
    Ok(em.x(m.output))
}

/// Removes `Identity` nodes (NCNN has none): the producer writes the Identity's output directly.
fn drop_identities(nodes: &mut Vec<Msg>, inits: &[Msg]) {
    let strs = |m: &Msg, f: u32| -> Vec<String> { m.fields.iter().filter(|(k, _)| *k == f).filter_map(|(_, v)| if let Field::Bytes(b) = v { Some(String::from_utf8_lossy(b).into_owned()) } else { None }).collect() };
    let init_names: HashSet<String> = inits.iter().flat_map(|t| strs(t, 8)).collect();
    loop {
        let pos = nodes.iter().position(|n| {
            let op = strs(n, 4);
            op.first().map(|s| s.as_str()) == Some("Identity") && strs(n, 1).first().is_some_and(|x| !init_names.contains(x) && nodes.iter().any(|p| strs(p, 2).contains(x)))
        });
        let Some(i) = pos else { break };
        let (from, to) = (strs(&nodes[i], 1)[0].clone(), strs(&nodes[i], 2)[0].clone());
        nodes.remove(i);
        for n in nodes.iter_mut() {
            for (k, v) in n.fields.iter_mut() {
                if (*k == 1 || *k == 2)
                    && let Field::Bytes(b) = v
                    && *b == from.as_bytes()
                {
                    *b = to.as_bytes().to_vec();
                }
            }
        }
    }
}

fn value_info(name: &str, dtype: DType, dims: &[Result<i64, &str>]) -> Msg {
    let mut shape = Msg::default();
    for d in dims {
        let mut dim = Msg::default();
        match d {
            Ok(v) => dim.push_int(1, *v),
            Err(p) => dim.push_bytes(2, p.as_bytes().to_vec()),
        }
        shape.push_bytes(1, dim.encode());
    }
    let mut tt = Msg::default();
    tt.push_int(1, onnx_type(dtype));
    tt.push_bytes(2, shape.encode());
    let mut ty = Msg::default();
    ty.push_bytes(1, tt.encode());
    let mut vi = Msg::default();
    vi.push_bytes(1, name.as_bytes().to_vec());
    vi.push_bytes(2, ty.encode());
    vi
}

fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a as i64, b as i64) as usize * b
}

/// ONNX metadata key for parameters stored under another name or shape.
pub const STATE_DICT_META: &str = "chainner_state_dict";

pub struct ExportOptions<'a> {
    pub fp16: bool,
    pub opset: i64,
    pub input_name: &'a str,
    pub output_name: &'a str,
}

/// Export `model` to ONNX bytes.
pub fn to_onnx(model: &dyn Source, opts: &ExportOptions) -> Result<Vec<u8>> {
    let dtype = if opts.fp16 { DType::F16 } else { DType::F32 };
    let req = model.size_req();
    let m0 = req.multiple_of.max(1);
    let square = req.square;
    let trace_all = |sizes: &[(i64, i64)]| -> Result<Vec<Lowered>> { sizes.iter().map(|&(h, w)| trace(model, h as usize, w as usize, dtype).and_then(|g| lower_trace(&g))).collect() };
    // find the smallest Q (a multiple of the size requirement) on which the graph generalizes
    let mut found: Option<(usize, Merged)> = None;
    let mut last_err = None;
    let mut seen = vec![];
    for q in [1, 2, 4, 8, 16, 32, 64] {
        let u = lcm(m0, q);
        if seen.contains(&u) || u > 512 {
            continue;
        }
        seen.push(u);
        let base = u * req.minimum.max(64).div_ceil(u);
        let (b, ui) = (base as i64, u as i64);
        let sizes = trace_sizes(b, ui, square);
        match trace_all(&sizes).and_then(|ls| merge(&ls, &sizes, square)) {
            Ok(mg) => {
                found = Some((u, mg));
                break;
            }
            Err(e) => {
                if std::env::var_os("CHAINNER_EXPORT_DEBUG").is_some() {
                    eprintln!("export Q={u}: {e}");
                }
                let fatal = e.to_string().contains("unsupported operation") || e.to_string().contains("graph capture failed");
                last_err = Some(e);
                if fatal {
                    break;
                }
            }
        }
    }
    if let Some(e) = &last_err
        && found.is_none()
        && (e.to_string().contains("unsupported operation") || e.to_string().contains("graph capture failed"))
    {
        bail!("{} cannot be converted: {e}", model.label());
    }
    let fixed_size = found.is_none();
    let (u, merged) = match found {
        Some(f) => f,
        None => {
            // one fixed input size
            let s = m0 * req.minimum.max(64).div_ceil(m0);
            let ls = trace_all(&[(s as i64, s as i64)])?;
            (s, merge(&ls, &[(s as i64, s as i64)], true)?)
        }
    };
    // pad to Q like spandrel pads to the size requirement (and archs pad internally)
    let needs_wrap = !fixed_size && u > 1;
    // the wrapper pads like the arch's own internal padding (seen on a size that is not a multiple of Q)
    let (mut pad_mode, mut pad_value) = ("reflect".to_string(), 0.0);
    if needs_wrap && u > m0 {
        let probe = u * req.minimum.max(64).div_ceil(u) + m0;
        if let Ok(l) = trace(model, probe, probe, dtype).and_then(|g| lower_trace(&g))
            && let Some(o) = l.ops.iter().find(|o| o.kind == "Pad" && cid(o.ins[0]) == 0)
        {
            pad_mode = o.fixed.clone();
            pad_value = o.floats.first().copied().unwrap_or(0.0);
        }
    }
    let mut em = Em {
        nodes: vec![],
        inits: vec![],
        n: 0,
        names: HashMap::new(),
        consts: HashMap::new(),
        emitted_consts: HashMap::new(),
        ecache: HashMap::new(),
        hw: (String::new(), String::new()),
        hw_orig: (String::new(), String::new()),
        core_name: opts.input_name.to_string(),
        orig_name: opts.input_name.to_string(),
        opset: opts.opset,
        param_names: HashMap::new(),
        param_shapes: model.param_shapes(),
        used_names: HashSet::new(),
        aliases: vec![],
        transposed: HashSet::new(),
    };
    let input = opts.input_name.to_string();
    let mut core_in = input.clone();
    if needs_wrap {
        // pad to a multiple of Q like the arch does internally (reflect unless the trace shows otherwise)
        let q = em.ints(&[u as i64]);
        let (h, w) = em.hw_pair(true);
        let mut pads = vec![];
        for v in [&h, &w] {
            let r = em.op1("Mod", &[v, &q], vec![]);
            let s = em.op1("Sub", &[&q, &r], vec![]);
            pads.push(em.op1("Mod", &[&s, &q], vec![]));
        }
        let z = em.ints(&[0, 0, 0, 0, 0, 0]);
        let p = em.op1("Concat", &[&z, &pads[0], &pads[1]], vec![attr_i("axis", 0)]);
        // reorder to ONNX [b0 b1 b2 b3 a0 a1 a2 a3]: zeros(6) + ph + pw = [0,0,0,0, 0,0,ph,pw]
        core_in = if pad_mode == "constant" {
            let v = em.scalar(pad_value, dtype);
            em.op1("Pad", &[&input, &p, &v], vec![attr_s("mode", "constant")])
        } else {
            em.op1("Pad", &[&input, &p], vec![attr_s("mode", &pad_mode)])
        };
        em.core_name = core_in.clone();
    }
    let core_out = emit(&merged, &mut em, &core_in)?;
    // spandrel's ImageModelDescriptor clamps the output to [0, 1]
    let core_out = if !model.clamp() {
        core_out
    } else {
        let lo = em.scalar(0.0, dtype);
        let hi = em.scalar(1.0, dtype);
        em.op1("Clip", &[&core_out, &lo, &hi], vec![])
    };
    let out_dims = merged.shapes[merged.output].clone();
    if needs_wrap {
        // crop the output back to scale * original size
        let ends = em.ev(&out_dims[2..4], true);
        let st = em.ints(&[0, 0]);
        let ax = em.ints(&[2, 3]);
        em.node("Slice", &[&core_out, &st, &ends, &ax], &[opts.output_name], vec![]);
    } else {
        em.node("Identity", &[&core_out], &[opts.output_name], vec![]);
    }
    let in_shape: Vec<Result<i64, &str>> = if fixed_size {
        vec![Ok(1), Ok(model.in_nc() as i64), Ok(u as i64), Ok(u as i64)]
    } else {
        vec![Err("batch_size"), Ok(model.in_nc() as i64), Err("height"), Err("width")]
    };
    let oc = out_dims[1].c / out_dims[1].d;
    let out_shape: Vec<Result<i64, &str>> = if fixed_size {
        out_dims.iter().map(|e| Ok(e.c / e.d)).collect()
    } else {
        vec![Err("batch_size"), Ok(oc), Err("height"), Err("width")]
    };
    drop_identities(&mut em.nodes, &em.inits);
    // only initializers some node uses
    let used: HashSet<Vec<u8>> = em
        .nodes
        .iter()
        .flat_map(|n| n.fields.iter().filter(|(k, _)| *k == 1).filter_map(|(_, v)| if let Field::Bytes(b) = v { Some(b.clone()) } else { None }))
        .collect();
    let mut g = Msg::default();
    for n in std::mem::take(&mut em.nodes) {
        g.push_bytes(1, n.encode());
    }
    g.push_bytes(2, b"main_graph".to_vec());
    let mut kept: HashSet<String> = HashSet::new();
    for t in std::mem::take(&mut em.inits) {
        let name = t.fields.iter().find(|(k, _)| *k == 8).and_then(|(_, v)| if let Field::Bytes(b) = v { Some(b.clone()) } else { None }).unwrap_or_default();
        if !used.contains(&name) {
            continue;
        }
        kept.insert(String::from_utf8_lossy(&name).into_owned());
        g.push_bytes(5, t.encode());
    }
    let mut alias = serde_json::Map::new();
    let mut have: HashSet<String> = kept.clone();
    for (n, k) in &em.aliases {
        let (k, t) = match k.split_once('\u{1}') {
            Some((k, _)) => (k, true),
            None => (k.as_str(), false),
        };
        if !kept.contains(n) || have.contains(k) {
            continue;
        }
        have.insert(k.to_string());
        let mut v = vec![serde_json::json!(k), serde_json::json!(em.param_shapes.get(k).cloned().unwrap_or_default())];
        if t {
            v.push(serde_json::json!("T"));
        }
        alias.insert(n.clone(), serde_json::Value::Array(v));
    }
    // the rest of the state dict (buffers, weights the forward pass rebuilds), unused by
    // the graph, so Convert To PyTorch can recover the model
    for k in model.param_keys() {
        if have.contains(&k) {
            continue;
        }
        if let Some((dims, v)) = model.param_data(&k) {
            let dims: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
            let v: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            g.push_bytes(5, tensor_proto(&k, &dims, DType::F32, &v).encode());
        }
    }

    g.push_bytes(11, value_info(&input, dtype, &in_shape).encode());
    g.push_bytes(12, value_info(opts.output_name, dtype, &out_shape).encode());
    let mut opset = Msg::default();
    opset.push_bytes(1, vec![]);
    opset.push_int(2, opts.opset);
    let mut mp = Msg::default();
    mp.push_int(1, if opts.opset >= 15 { 8 } else { 7 });
    mp.push_bytes(2, b"chaiNNer".to_vec());
    mp.push_bytes(3, env!("CARGO_PKG_VERSION").as_bytes().to_vec());
    mp.push_bytes(7, g.encode());
    mp.push_bytes(8, opset.encode());
    // parameters stored under another name/shape, for Convert To PyTorch:
    // {"initializer": ["state-dict key", [state-dict shape]]}
    if !alias.is_empty() {
        let mut e = Msg::default();
        e.push_bytes(1, STATE_DICT_META.as_bytes().to_vec());
        e.push_bytes(2, serde_json::Value::Object(alias).to_string().into_bytes());
        mp.push_bytes(14, e.encode());
    }
    let bytes = mp.encode();
    ensure!(bytes.len() < i32::MAX as usize, "the converted model would be larger than 2 GB, which ONNX does not support");
    Ok(bytes)
}
