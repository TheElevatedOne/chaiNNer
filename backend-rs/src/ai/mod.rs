//! AI model support: weights (state dicts), devices, architectures and the
//! tiled upscaling used by the PyTorch, ONNX and NCNN packages.

pub mod device;
pub mod export;
pub mod face;
pub mod pixtransform;
pub mod rife;
pub mod xfeat;
pub mod statedict;
pub mod tiling;
pub mod archs;
pub mod model;
pub mod nn;
pub mod upscale;
pub mod swin;
