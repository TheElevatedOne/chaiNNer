//! Wide search for Align Image to Reference (XFeat matching + homography).

use std::path::Path;

use anyhow::{Result, bail};
use burn::tensor::{Device, Tensor};

pub fn align_wide(_storage: &Path, _device: &Device, _clip: Tensor<4>, _reference: Tensor<4>, _mask: Option<Tensor<4>>, _precision: i64, _lq: bool) -> Result<Tensor<4>> {
    bail!("Wide Search is not implemented yet")
}
