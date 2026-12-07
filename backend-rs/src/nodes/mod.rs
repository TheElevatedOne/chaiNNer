//! Node implementations, by package (like `backend/src/packages`).

pub mod standard;

use serde_json::Value as Json;

use crate::node::Registry;
use crate::value::Opaque;

pub fn register(r: &mut Registry) {
    standard::register(r);
}

/// Broadcast data and type of package-owned values (models).
pub fn broadcast_opaque(_v: &dyn Opaque) -> (Json, Json) {
    (Json::Null, Json::Null)
}

/// Fills in package settings that depend on this machine (GPU lists, ...).
pub fn package_settings(_package: &mut Json) {}
