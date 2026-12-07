//! `chaiNNer_standard`: image, utility and material nodes.

pub mod adjust;
pub mod batch;
pub mod channel;
pub mod compositing;
pub mod dimension;
pub mod filter;
pub mod modification;
pub mod io;
pub mod utility;

use crate::node::Registry;

pub fn register(r: &mut Registry) {
    adjust::register(r);
    batch::register(r);
    channel::register(r);
    compositing::register(r);
    dimension::register(r);
    filter::register(r);
    modification::register(r);
    io::register(r);
    utility::register(r);
}
