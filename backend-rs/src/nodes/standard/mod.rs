//! `chaiNNer_standard`: image, utility and material nodes.

pub mod io;

use crate::node::Registry;

pub fn register(r: &mut Registry) {
    io::register(r);
}
