//! `chaiNNer_standard`: image, utility and material nodes.

pub mod io;
pub mod utility;

use crate::node::Registry;

pub fn register(r: &mut Registry) {
    io::register(r);
    utility::register(r);
}
