//! `chaiNNer_standard`: image, utility and material nodes.

pub mod adjust;
pub mod batch;
pub mod channel;
pub mod compositing;
pub mod create;
pub mod dimension;
pub mod filter;
pub mod filter_misc;
pub mod filter_more;
pub mod misc;
pub mod modification;
pub mod normals;
pub mod text;
pub mod io;
pub mod utility;
pub mod video;

use crate::node::Registry;

pub fn register(r: &mut Registry) {
    adjust::register(r);
    batch::register(r);
    channel::register(r);
    compositing::register(r);
    create::register(r);
    dimension::register(r);
    filter::register(r);
    filter_misc::register(r);
    filter_more::register(r);
    misc::register(r);
    modification::register(r);
    normals::register(r);
    text::register(r);
    io::register(r);
    utility::register(r);
    video::register(r);
}
