//! `chaiNNer_standard`: image, utility and material nodes.

pub mod adjust;
pub mod batch;
pub mod channel;
pub mod dimension;
pub mod io;
pub mod utility;

use crate::node::Registry;

pub fn register(r: &mut Registry) {
    adjust::register(r);
    batch::register(r);
    channel::register(r);
    dimension::register(r);
    io::register(r);
    utility::register(r);
}
