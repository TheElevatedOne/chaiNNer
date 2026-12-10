//! Node implementations, by package (like `backend/src/packages` of the Python backend).

pub mod external;
pub mod ncnn;
pub mod onnx;
pub mod pytorch;
pub mod standard;

use serde_json::Value as Json;

use crate::node::Registry;
use crate::value::Opaque;

pub fn register(r: &mut Registry) {
    standard::register(r);
    pytorch::register(r);
    onnx::register(r);
    ncnn::register(r);
    external::register(r);
}

/// Broadcast data and type of package-owned values (models).
pub fn broadcast_opaque(v: &dyn Opaque) -> (Json, Json) {
    if let Some(m) = v.as_any().downcast_ref::<crate::ai::model::ModelDescriptor>() {
        return pytorch::broadcast(m);
    }
    if let Some(m) = v.as_any().downcast_ref::<onnx::OnnxModel>() {
        return onnx::broadcast(m);
    }
    if let Some(m) = v.as_any().downcast_ref::<ncnn::NcnnModel>() {
        return ncnn::broadcast(m);
    }
    (Json::Null, Json::Null)
}

/// Fills in package settings that depend on this machine (GPU lists, ...).
pub fn package_settings(_package: &mut Json) {}
