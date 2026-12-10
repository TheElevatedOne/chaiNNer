//! Remove Background (rembg U²-Net / IS-Net / cloth models).

use anyhow::{Result, bail};

use crate::node::Ctx;
use crate::value::{Args, Value};

pub fn remove_background(_: &Ctx, _a: Args) -> Result<Vec<Value>> {
    bail!("Remove Background is not implemented yet")
}
