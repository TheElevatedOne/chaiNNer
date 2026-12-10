//! ONNX models: a lossless protobuf layer and an interpreter on Burn.

pub mod optimize;
pub mod proto;
pub mod run;
pub mod to_ncnn;
pub mod to_pytorch;
