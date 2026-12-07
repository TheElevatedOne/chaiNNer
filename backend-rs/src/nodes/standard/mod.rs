//! `chaiNNer_standard`: image, utility and material nodes.

pub mod batch;
pub mod io;
pub mod utility;

use crate::node::Registry;

pub fn register(r: &mut Registry) {
    batch::register(r);
    io::register(r);
    utility::register(r);
}
