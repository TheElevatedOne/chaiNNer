//! chaiNNer's tiled processing (`nodes/impl/upscale`): auto split with
//! VRAM-driven tile splitting, exact-size split, half-sine tile blending.

use anyhow::{Result, bail};

use crate::image::Image;

/// What one tile run produced: an image, or "out of memory, split smaller".
pub enum TileOut {
    Image(Image),
    Split,
}

pub type Size = (usize, usize);

#[derive(Clone, Copy, Debug)]
pub enum Tiler {
    NoTiling,
    MaxTileSize(usize),
    ExactTileSize(Size),
    Bounded { tile: usize, min: Size, max: Size },
}

impl Tiler {
    /// `parse_tile_size_input`: 0 estimate, -1 none, -2 max, else max size.
    pub fn parse(tile_size: i64, estimate: impl FnOnce() -> Tiler) -> Tiler {
        match tile_size {
            0 => estimate(),
            -1 => Tiler::NoTiling,
            -2 => Tiler::MaxTileSize(1 << 31),
            t => Tiler::MaxTileSize(t as usize),
        }
    }

    /// Caps the automatic choices (0 = estimate, -2 = maximum) so that one tile's
    /// output is at most `CHAINNER_GPU_TILE_OUTPUT` (default 1024) pixels wide.
    /// Each kernel then stays well inside the GPU driver's watchdog (Linux amdgpu
    /// resets the GPU after 10 s, Windows TDR after 2 s); one 64-channel 3x3
    /// convolution over 1024² takes ~0.7 s on an RX 6000-class GPU here.
    pub fn gpu_capped(self, tile_size: i64, scale: usize) -> Tiler {
        if tile_size != 0 && tile_size != -2 {
            return self;
        }
        let out = std::env::var("CHAINNER_GPU_TILE_OUTPUT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024);
        let t = (out / scale.max(1)).max(64);
        let cap = 1usize << (usize::BITS - 1 - t.leading_zeros());
        match self {
            Tiler::MaxTileSize(m) => Tiler::MaxTileSize(m.min(cap)),
            Tiler::NoTiling => Tiler::MaxTileSize(cap),
            t => t,
        }
    }

    pub fn bounded(tile_size: usize, min: Option<Size>, max: Option<Size>) -> Tiler {
        let (min_w, min_h) = min.unwrap_or((1, 1));
        let (max_w, max_h) = max.unwrap_or((1 << 31, 1 << 31));
        Tiler::Bounded { tile: min_w.max(min_h).max(tile_size.min(max_w).min(max_h)), min: (min_w, min_h), max: (max_w, max_h) }
    }

    fn allow_smaller(&self) -> bool {
        matches!(self, Tiler::NoTiling | Tiler::MaxTileSize(_))
    }

    fn starting(&self, w: usize, h: usize) -> Size {
        match *self {
            Tiler::NoTiling => (w.max(h), w.max(h)),
            Tiler::MaxTileSize(t) => {
                let s = t.min((w + 10).max(h + 10));
                (s, s)
            }
            Tiler::ExactTileSize(s) => s,
            Tiler::Bounded { tile, .. } => (tile, tile),
        }
    }

    fn split(&self, (w, h): Size) -> Result<Size> {
        match *self {
            Tiler::NoTiling => bail!("Image cannot be upscale with No Tiling mode."),
            Tiler::MaxTileSize(_) => {
                if w < 16 || h < 16 {
                    bail!("Tile size too small to split further");
                }
                Ok((16.max(w / 2), 16.max(h / 2)))
            }
            Tiler::ExactTileSize((ew, eh)) => bail!(
                "Splits are not supported for exact size ({ew}x{eh}px) splitting. This typically means that your machine does not have enough VRAM to run the current model."
            ),
            Tiler::Bounded { min: (min_w, min_h), .. } => {
                let (nw, nh) = (min_w.max(w / 2), min_h.max(h / 2));
                if (nw, nh) == (w, h) {
                    bail!(
                        "Cannot reduce tile size below the minimum size ({min_w}x{min_h}). This typically means your machine does not have enough VRAM."
                    );
                }
                Ok((nw, nh))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Pad {
    top: usize,
    right: usize,
    bottom: usize,
    left: usize,
}

#[derive(Clone, Copy, Debug)]
struct Region {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Region {
    fn intersect(&self, o: &Region) -> Region {
        let x = self.x.max(o.x);
        let y = self.y.max(o.y);
        Region { x, y, w: (self.x + self.w).min(o.x + o.w) - x, h: (self.y + self.h).min(o.y + o.h) - y }
    }
    fn add_padding(&self, p: Pad) -> Region {
        Region { x: self.x - p.left, y: self.y - p.top, w: self.w + p.left + p.right, h: self.h + p.top + p.bottom }
    }
    fn child_padding(&self, c: &Region) -> Pad {
        let left = c.x - self.x;
        let top = c.y - self.y;
        Pad { top, left, right: self.w - c.w - left, bottom: self.h - c.h - top }
    }
    fn read(&self, img: &Image) -> Image {
        if (img.width, img.height) == (self.w, self.h) { img.clone() } else { img.crop(self.x, self.y, self.w, self.h) }
    }
}

fn half_sin_blend(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = i as f32 / (n as f32 - 1.0);
            let x = (x * 2.0 - 0.5).clamp(0.0, 1.0);
            ((x * std::f64::consts::PI as f32 - (std::f64::consts::PI / 2.0) as f32).sin() + 1.0) / 2.0
        })
        .collect()
}

/// `TileBlender` (half-sine blend).
struct Blender {
    x_dir: bool,
    w: usize,
    h: usize,
    c: usize,
    data: Vec<f32>,
    offset: usize,
    last_end: usize,
}

impl Blender {
    fn new(w: usize, h: usize, c: usize, x_dir: bool) -> Self {
        Blender { x_dir, w, h, c, data: vec![0.0; w * h * c], offset: 0, last_end: 0 }
    }

    /// Copies tile columns/rows [from..] of `tile` to result position `at`.
    fn put(&mut self, tile: &Image, from: usize, at: usize, len: usize, blend: Option<&[f32]>) {
        let c = self.c;
        if self.x_dir {
            for y in 0..self.h {
                for i in 0..len {
                    let s = &tile.data[(y * tile.width + from + i) * c..][..c];
                    let d = &mut self.data[(y * self.w + at + i) * c..][..c];
                    match blend {
                        None => d.copy_from_slice(s),
                        Some(b) => {
                            for k in 0..c {
                                let (a, bb) = (d[k], s[k]);
                                let mut r = bb * b[i];
                                r += a;
                                r -= a * b[i];
                                d[k] = r;
                            }
                        }
                    }
                }
            }
        } else {
            for i in 0..len {
                for x in 0..self.w {
                    let s = &tile.data[((from + i) * tile.width + x) * c..][..c];
                    let d = &mut self.data[((at + i) * self.w + x) * c..][..c];
                    match blend {
                        None => d.copy_from_slice(s),
                        Some(b) => {
                            for k in 0..c {
                                let (a, bb) = (d[k], s[k]);
                                let mut r = bb * b[i];
                                r += a;
                                r -= a * b[i];
                                d[k] = r;
                            }
                        }
                    }
                }
            }
        }
    }

    fn add(&mut self, tile: &Image, start: usize, end: usize) {
        let len = if self.x_dir { tile.width } else { tile.height };
        if self.offset == 0 {
            self.put(tile, 0, 0, len, None);
            self.offset += len - end;
            self.last_end = end;
            return;
        }
        let (mut from, mut start) = (0, start);
        if self.last_end < start {
            from = start - self.last_end;
            start = self.last_end;
        }
        let len = len - from;
        // the part after the blend region
        self.put(tile, from + start * 2, self.offset + start, len - start * 2, None);
        let blend = half_sin_blend(start * 2);
        self.put(tile, from, self.offset - start, start * 2, Some(&blend));
        self.offset += len - (start + end);
        self.last_end = end;
    }

    fn result(self) -> Image {
        Image::from_data(self.w, self.h, self.c, self.data).unwrap()
    }
}

/// `auto_split(img, upscale, tiler, overlap=16)`.
pub fn auto_split(
    img: &Image,
    upscale: &mut dyn FnMut(&Image) -> Result<TileOut>,
    tiler: Tiler,
    progress: &dyn Fn(f64),
) -> Result<Image> {
    let start = tiler.starting(img.width, img.height);
    if tiler.allow_smaller() { max_split(img, upscale, tiler, start, 16, progress) } else { exact_split_retry(img, upscale, tiler, start, progress) }
}

fn exact_split_retry(
    img: &Image,
    upscale: &mut dyn FnMut(&Image) -> Result<TileOut>,
    tiler: Tiler,
    mut size: Size,
    progress: &dyn Fn(f64),
) -> Result<Image> {
    for _ in 0..20 {
        let overlap = (size.0.min(size.1) / 4).min(16);
        match exact_split(img, size, upscale, overlap, progress)? {
            Some(r) => return Ok(r),
            None => size = tiler.split(size)?,
        }
    }
    bail!("Aborting after 20 splits. Unable to upscale image.")
}

fn max_split(
    img: &Image,
    upscale: &mut dyn FnMut(&Image) -> Result<TileOut>,
    tiler: Tiler,
    mut max_tile: Size,
    overlap: usize,
    progress: &dyn Fn(f64),
) -> Result<Image> {
    let (w, h) = (img.width, img.height);
    let full = Region { x: 0, y: 0, w, h };
    if w <= max_tile.0 && h <= max_tile.1 {
        match upscale(img)? {
            TileOut::Image(r) => {
                progress(1.0);
                return Ok(r);
            }
            TileOut::Split => max_tile = tiler.split(max_tile)?,
        }
    }
    let mut start_y = 0;
    let mut result: Option<Blender> = None;
    let (mut scale, mut out_c) = (0, 0);
    let mut restart = true;
    while restart {
        restart = false;
        let (tcx, tcy) = (w.div_ceil(max_tile.0), h.div_ceil(max_tile.1));
        let (tsx, tsy) = (w.div_ceil(tcx), h.div_ceil(tcy));
        let total = tcx * tcy;
        let mut done = 0;
        for y in start_y..tcy {
            let mut row: Option<Blender> = None;
            let mut row_overlap = (0, 0);
            for x in 0..tcx {
                let tile = Region { x: x * tsx, y: y * tsy, w: tsx, h: tsy }.intersect(&full);
                let p = full.child_padding(&tile);
                let pad = Pad { top: p.top.min(overlap), right: p.right.min(overlap), bottom: p.bottom.min(overlap), left: p.left.min(overlap) };
                let padded = tile.add_padding(pad);
                let up = match upscale(&padded.read(img))? {
                    TileOut::Image(i) => i,
                    TileOut::Split => {
                        max_tile = tiler.split(max_tile)?;
                        let ncy = h.div_ceil(max_tile.1);
                        let nsy = h.div_ceil(ncy);
                        // (sic) chaiNNer uses tile_size_x here
                        start_y = (y * tsx) / nsy;
                        if let Some(r) = result.as_mut() {
                            r.offset = start_y * nsy;
                        }
                        restart = true;
                        break;
                    }
                };
                let s = up.height / padded.h;
                if s == 0 || padded.h * s != up.height || padded.w * s != up.width {
                    bail!("The model returned an image with an unexpected size");
                }
                if row.is_none() {
                    scale = s;
                    out_c = up.channels;
                    row = Some(Blender::new(w * scale, padded.h * scale, out_c, true));
                    row_overlap = (pad.top * scale, pad.bottom * scale);
                }
                ensure_scale(s, scale)?;
                row.as_mut().unwrap().add(&up, pad.left * scale, pad.right * scale);
                done += 1;
                progress(done as f64 / total as f64);
            }
            if restart {
                break;
            }
            let row = row.unwrap().result();
            let r = result.get_or_insert_with(|| Blender::new(w * scale, h * scale, out_c, false));
            r.add(&row, row_overlap.0, row_overlap.1);
        }
    }
    Ok(result.ok_or_else(|| anyhow::anyhow!("nothing was upscaled"))?.result())
}

fn ensure_scale(s: usize, scale: usize) -> Result<()> {
    if s != scale {
        bail!("All tiles must be upscaled by the same factor");
    }
    Ok(())
}

fn segments(length: usize, exact: usize, overlap: usize) -> Vec<(usize, usize, usize, usize)> {
    // (start, end, start_padding, end_padding)
    if length == exact {
        return vec![(0, exact, 0, 0)];
    }
    let mut r = vec![(0, exact - overlap, 0, overlap)];
    while r.last().unwrap().1 < length {
        let start = r.last().unwrap().1;
        let mut sp = overlap;
        let mut end = start + exact - overlap * 2;
        let mut ep = overlap;
        if end + ep >= length {
            ep = 0;
            end = length;
            sp = exact - (end - start);
        }
        r.push((start, end, sp, ep));
    }
    r
}

/// `exact_split`; `None` when a tile asked for a split.
fn exact_split(
    img: &Image,
    exact: Size,
    upscale: &mut dyn FnMut(&Image) -> Result<TileOut>,
    overlap: usize,
    progress: &dyn Fn(f64),
) -> Result<Option<Image>> {
    use crate::nodes::standard::dimension::{Padding, copy_make_border};
    let (ew, eh) = exact;
    let x = ew.saturating_sub(img.width) as f64 / 2.0;
    let y = eh.saturating_sub(img.height) as f64 / 2.0;
    let bp = Padding { top: y.floor() as usize, right: x.ceil() as usize, bottom: y.ceil() as usize, left: x.floor() as usize };
    let padded_img =
        if x > 0.0 || y > 0.0 { copy_make_border(img, bp, Some(crate::ops::cv::reflect101), &[]) } else { img.clone() };
    let (w, h) = (padded_img.width, padded_img.height);
    let result = if (w, h) == exact {
        progress(1.0);
        match upscale(&padded_img)? {
            TileOut::Image(i) => i,
            TileOut::Split => return Ok(None),
        }
    } else {
        let xs = segments(w, ew, overlap);
        let ys = segments(h, eh, overlap);
        let total = xs.len() * ys.len();
        let mut done = 0;
        let (mut scale, mut out_c) = (0, 0);
        let mut result: Option<Blender> = None;
        for yseg in &ys {
            let mut row: Option<Blender> = None;
            let mut row_overlap = (0, 0);
            for xseg in &xs {
                let tile = Region { x: xseg.0, y: yseg.0, w: xseg.1 - xseg.0, h: yseg.1 - yseg.0 };
                let pad = Pad { top: yseg.2, right: xseg.3, bottom: yseg.3, left: xseg.2 };
                let padded = tile.add_padding(pad);
                let up = match upscale(&padded.read(&padded_img))? {
                    TileOut::Image(i) => i,
                    TileOut::Split => return Ok(None),
                };
                let s = up.height / eh;
                if s == 0 || eh * s != up.height || ew * s != up.width {
                    bail!("The model returned an image with an unexpected size");
                }
                if row.is_none() {
                    scale = s;
                    out_c = up.channels;
                    row = Some(Blender::new(w * scale, eh * scale, out_c, true));
                    row_overlap = (pad.top * scale, pad.bottom * scale);
                }
                ensure_scale(s, scale)?;
                row.as_mut().unwrap().add(&up, pad.left * scale, pad.right * scale);
                done += 1;
                progress(done as f64 / total as f64);
            }
            let row = row.unwrap().result();
            let r = result.get_or_insert_with(|| Blender::new(w * scale, h * scale, out_c, false));
            r.add(&row, row_overlap.0, row_overlap.1);
        }
        result.unwrap().result()
    };
    if x == 0.0 && y == 0.0 {
        return Ok(Some(result));
    }
    let scale = result.height / h;
    Ok(Some(result.crop(bp.left * scale, bp.top * scale, img.width * scale, img.height * scale)))
}

/// `estimate_tile_size(budget, model_size, img, element_size)`.
pub fn estimate_tile_size(budget: u64, model_size: u64, img: &Image, elem: usize) -> usize {
    let img_bytes = (img.width * img.height * img.channels * elem) as f64;
    let mem = (model_size as f64 / (1024.0 * 52.0)) * img_bytes;
    let tile_pixels = (img.width * img.height) as f64 * budget as f64 / mem;
    let v = tile_pixels.sqrt() as u64;
    if v == 0 { 1 } else { 1usize << (63 - v.leading_zeros()) }
}
