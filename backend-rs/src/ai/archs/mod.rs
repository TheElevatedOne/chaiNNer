//! Architectures, detected in spandrel's registry order.

use anyhow::{Result, bail};

use super::model::ModelDescriptor;
use super::statedict::StateDict;

mod compact;
mod esrgan;
pub mod util;

type Detect = fn(&StateDict) -> bool;
type Load = fn(StateDict) -> Result<ModelDescriptor>;

/// (id, detect, load) in MAIN_REGISTRY order, then the extra architectures.
fn registry() -> Vec<(&'static str, Detect, Load)> {
    vec![
        ("Compact", compact::detect, compact::load),
        ("ESRGAN", esrgan::detect, esrgan::load),
    ]
}

/// `MAIN_REGISTRY.load(state_dict)`.
pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    for (_, detect, load) in registry() {
        if detect(&sd) {
            return load(sd);
        }
    }
    bail!("UnsupportedModelError")
}
