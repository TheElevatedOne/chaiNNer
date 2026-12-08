//! Guided Upscale: PixTransform (Lutio et al.) trains a per-pixel network that
//! maps the guide image to the source so that every guide patch averages to
//! its source pixel. The network only has 1x1 convolutions, so it is a
//! per-pixel MLP; forward, backward and Adam are written out on tensors.
//! Initialization and batch order are random like the Python node (fixed seed
//! here), so results match it only approximately.

use anyhow::{Result, bail, ensure};
use burn::tensor::activation::relu;
use burn::tensor::{DType, Device, Int, Tensor, TensorCreationOptions, TensorData};

use crate::ai::tiling::{TileOut, Tiler, auto_split};
use crate::image::Image;
use crate::ops::nprandom::Generator;

#[derive(Clone, Copy, PartialEq)]
pub enum SplitMode {
    Rgb,
    Lab,
}

struct Layer {
    w: Tensor<2>, // out x in
    b: Tensor<1>,
    wd: f64,
    mw: Tensor<2>,
    vw: Tensor<2>,
    mb: Tensor<1>,
    vb: Tensor<1>,
}

impl Layer {
    /// PyTorch's Conv2d init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weight and bias.
    fn new(rng: &mut Generator, inp: usize, out: usize, wd: f64, dev: &Device) -> Layer {
        let bound = 1.0 / (inp as f64).sqrt();
        let w: Vec<f32> = (0..inp * out).map(|_| rng.uniform(-bound, bound) as f32).collect();
        let b: Vec<f32> = (0..out).map(|_| rng.uniform(-bound, bound) as f32).collect();
        let opts = || TensorCreationOptions::new(dev.clone()).with_dtype(DType::F32);
        let w = Tensor::<2>::from_data(TensorData::new(w, [out, inp]), opts());
        let b = Tensor::<1>::from_data(TensorData::new(b, [out]), opts());
        Layer { mw: w.zeros_like(), vw: w.zeros_like(), mb: b.zeros_like(), vb: b.zeros_like(), w, b, wd }
    }

    fn fwd(&self, x: Tensor<2>) -> Tensor<2> {
        let o = self.b.dims()[0];
        x.matmul(self.w.clone().transpose()) + self.b.clone().reshape([1, o])
    }

    /// Adam (lr 1e-3, betas 0.9/0.999, eps 1e-8) with L2 weight decay on `dw`, `db`.
    fn step(&mut self, dw: Tensor<2>, db: Tensor<1>, t: i32) {
        let (b1, b2, lr, eps) = (0.9, 0.999, 1e-3, 1e-8);
        let bc1 = 1.0 - f64::powi(b1, t);
        let bc2 = 1.0 - f64::powi(b2, t);
        let gw = dw + self.w.clone() * self.wd;
        let gb = db + self.b.clone() * self.wd;
        self.mw = self.mw.clone() * b1 + gw.clone() * (1.0 - b1);
        self.vw = self.vw.clone() * b2 + gw.powi_scalar(2) * (1.0 - b2);
        self.mb = self.mb.clone() * b1 + gb.clone() * (1.0 - b1);
        self.vb = self.vb.clone() * b2 + gb.powi_scalar(2) * (1.0 - b2);
        let dw = self.mw.clone() / (self.vw.clone().sqrt() / bc2.sqrt() + eps) * (lr / bc1);
        let db = self.mb.clone() / (self.vb.clone().sqrt() / bc2.sqrt() + eps) * (lr / bc1);
        self.w = self.w.clone() - dw;
        self.b = self.b.clone() - db;
    }
}

struct Net {
    cg: usize,
    s1: Layer,
    s2: Layer,
    c1: Layer,
    c2: Layer,
    h1: Layer,
    h2: Layer,
}

struct Acts {
    s1: Tensor<2>,
    c1: Tensor<2>,
    m: Tensor<2>,
    h: Tensor<2>,
    y: Tensor<2>,
}

impl Net {
    fn new(rng: &mut Generator, cg: usize, dev: &Device) -> Net {
        Net {
            cg,
            s1: Layer::new(rng, 2, 32, 1e-4, dev),
            s2: Layer::new(rng, 32, 2048, 1e-4, dev),
            c1: Layer::new(rng, cg, 32, 1e-3, dev),
            c2: Layer::new(rng, 32, 2048, 1e-3, dev),
            h1: Layer::new(rng, 2048, 32, 1e-3, dev),
            h2: Layer::new(rng, 32, 1, 1e-3, dev),
        }
    }

    fn split(&self, x: &Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let [n, c] = x.dims();
        (x.clone().slice([0..n, self.cg..c]), x.clone().slice([0..n, 0..self.cg]))
    }

    fn forward(&self, x: &Tensor<2>) -> Acts {
        let (xs, xc) = self.split(x);
        let s1 = self.s1.fwd(xs);
        let c1 = self.c1.fwd(xc);
        let m = self.s2.fwd(relu(s1.clone())) + self.c2.fwd(relu(c1.clone()));
        let h = self.h1.fwd(relu(m.clone()));
        let y = self.h2.fwd(relu(h.clone()));
        Acts { s1, c1, m, h, y }
    }

    /// One Adam step on (patch pixels x, targets t) with the L1 loss of patch means.
    fn train_step(&mut self, x: &Tensor<2>, t: &Tensor<1>, patch: usize, step: i32) {
        let a = self.forward(x);
        let b = t.dims()[0];
        let mean = a.y.clone().reshape([b, patch]).mean_dim(1).reshape([b]);
        // d|mean - t| / d pixel = sign / (B * patch)
        let g = (mean - t.clone()).sign() / (b * patch) as f64;
        let dy = g.reshape([b, 1]).expand([b, patch]).reshape([b * patch, 1]);
        let grads = |d: Tensor<2>, input: Tensor<2>| { let o = d.dims()[1]; (d.clone().transpose().matmul(input), d.sum_dim(0).reshape([o])) };
        let rh = relu(a.h.clone());
        let (dw4, db4) = grads(dy.clone(), rh);
        let dh = dy.matmul(self.h2.w.clone()).mask_fill(a.h.lower_equal_elem(0.0), 0.0);
        let rm = relu(a.m.clone());
        let (dw3, db3) = grads(dh.clone(), rm);
        let dm = dh.matmul(self.h1.w.clone()).mask_fill(a.m.lower_equal_elem(0.0), 0.0);
        let (xs, xc) = self.split(x);
        let (dw2s, db2s) = grads(dm.clone(), relu(a.s1.clone()));
        let (dw2c, db2c) = grads(dm.clone(), relu(a.c1.clone()));
        let ds1 = dm.clone().matmul(self.s2.w.clone()).mask_fill(a.s1.lower_equal_elem(0.0), 0.0);
        let dc1 = dm.matmul(self.c2.w.clone()).mask_fill(a.c1.lower_equal_elem(0.0), 0.0);
        let (dw1s, db1s) = grads(ds1, xs);
        let (dw1c, db1c) = grads(dc1, xc);
        self.h2.step(dw4, db4, step);
        self.h1.step(dw3, db3, step);
        self.s2.step(dw2s, db2s, step);
        self.c2.step(dw2c, db2c, step);
        self.s1.step(dw1s, db1s, step);
        self.c1.step(dw1c, db1c, step);
    }
}

fn mean_std(v: &[f32]) -> (f32, f32) {
    let n = v.len() as f64;
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n;
    (mean as f32, var.sqrt() as f32)
}

/// `pix_transform` for one square source channel (m x m) and its guide (cg x n x n).
fn pix_transform(source: &[f32], m: usize, guide: &[Vec<f32>], n: usize, iterations: usize, dev: &Device) -> Result<Vec<f32>> {
    let d = n / m;
    let mut feats: Vec<Vec<f32>> = guide
        .iter()
        .map(|g| {
            let (mean, std) = mean_std(g);
            g.iter().map(|&x| (x - mean) / std.max(1e-4)).collect()
        })
        .collect();
    let (smean, sstd) = mean_std(source);
    let src: Vec<f32> = source.iter().map(|&x| (x - smean) / sstd.max(1e-4)).collect();
    let lin = |i: usize| if n == 1 { -0.5 } else { -0.5 + i as f64 / (n - 1) as f64 };
    feats.push((0..n * n).map(|k| lin(k / n) as f32).collect());
    feats.push((0..n * n).map(|k| lin(k % n) as f32).collect());
    let cin = feats.len();
    // patches: (m*m, d*d, cin), pixel-major
    let mut patches = vec![0f32; m * m * d * d * cin];
    for i in 0..m {
        for j in 0..m {
            let p = j + i * m;
            for y in 0..d {
                for x in 0..d {
                    let pix = (i * d + y) * n + j * d + x;
                    for (c, f) in feats.iter().enumerate() {
                        patches[((p * d * d) + y * d + x) * cin + c] = f[pix];
                    }
                }
            }
        }
    }
    let opts = || TensorCreationOptions::new(dev.clone()).with_dtype(DType::F32);
    let patches = Tensor::<3>::from_data(TensorData::new(patches, [m * m, d * d, cin]), opts());
    let targets = Tensor::<1>::from_data(TensorData::new(src, [m * m]), opts());
    let mut rng = Generator::new(0);
    let mut net = Net::new(&mut rng, cin - 2, dev);
    let epochs = 32 * iterations / (m * m);
    let mut order: Vec<usize> = (0..m * m).collect();
    let mut step = 0;
    for _ in 0..epochs {
        rng.shuffle(&mut order);
        for batch in order.chunks(32) {
            let idx: Vec<i64> = batch.iter().map(|&i| i as i64).collect();
            let b = idx.len();
            let idx = Tensor::<1, Int>::from_data(TensorData::new(idx, [b]), dev);
            let x = patches.clone().select(0, idx.clone()).reshape([b * d * d, cin]);
            let t = targets.clone().select(0, idx);
            step += 1;
            net.train_step(&x, &t, d * d, step);
        }
    }
    // full-resolution prediction in chunks
    let mut all = vec![0f32; n * n * cin];
    for (c, f) in feats.iter().enumerate() {
        for (k, v) in f.iter().enumerate() {
            all[k * cin + c] = *v;
        }
    }
    let mut out = Vec::with_capacity(n * n);
    for chunk in all.chunks(16384 * cin) {
        let rows = chunk.len() / cin;
        let x = Tensor::<2>::from_data(TensorData::new(chunk.to_vec(), [rows, cin]), opts());
        let y = net.forward(&x).y;
        let v = y.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        out.extend(v.into_iter().map(|p| smean + sstd * p));
    }
    Ok(out)
}

/// `pix_transform_auto_split` with `grayscale_split` and `passthrough_single_color`.
pub fn guided_upscale(source: &Image, guide: &Image, iterations: usize, mode: SplitMode, dev: &Device, check: &dyn Fn() -> Result<()>) -> Result<Image> {
    ensure!(guide.height > source.height && guide.width > source.width, "The guide image mus be larger than the source image.");
    ensure!(
        guide.height % source.height == 0 && guide.height / source.height * source.width == guide.width,
        "The size of the guide image must be an integer multiple of the size of the source image (e.g. 2x, 3x, 4x, ...)."
    );
    let scale = guide.height / source.height;
    // pack each guide block under its source pixel so tiles carry their guide
    let (sc, gc) = (source.channels, guide.channels);
    let pc = sc + gc * scale * scale;
    let mut packed = Image::new(source.width, source.height, pc);
    for y in 0..source.height {
        for x in 0..source.width {
            let o = (y * source.width + x) * pc;
            packed.data[o..o + sc].copy_from_slice(&source.data[(y * source.width + x) * sc..][..sc]);
            for dy in 0..scale {
                for dx in 0..scale {
                    let g = ((y * scale + dy) * guide.width + x * scale + dx) * gc;
                    let k = o + sc + (dy * scale + dx) * gc;
                    packed.data[k..k + gc].copy_from_slice(&guide.data[g..g + gc]);
                }
            }
        }
    }
    let sq = source.width.min(source.height).min(2048);
    let mut tile_fn = |tile: &Image| -> Result<TileOut> {
        check()?;
        let (w, h) = (tile.width, tile.height);
        if w != h {
            bail!("PixTransform needs square tiles");
        }
        let n = w * scale;
        let src = Image::from_data(w, h, sc, tile.data.chunks(pc).flat_map(|p| p[..sc].to_vec()).collect())?;
        let mut gch = vec![vec![0f32; n * n]; gc];
        for y in 0..h {
            for x in 0..w {
                let p = &tile.data[(y * w + x) * pc + sc..(y * w + x + 1) * pc];
                for dy in 0..scale {
                    for dx in 0..scale {
                        for (c, ch) in gch.iter_mut().enumerate() {
                            ch[(y * scale + dy) * n + x * scale + dx] = p[(dy * scale + dx) * gc + c];
                        }
                    }
                }
            }
        }
        // grayscale_split: channels in BGR(A) order, or the L*a*b* planes
        let planes: Vec<Vec<f32>> = if mode == SplitMode::Lab && sc >= 3 {
            let lab: Vec<Vec<f32>> = src.data.chunks(sc).map(|p| crate::nodes::standard::misc::rgb_lab(&p[..3])).collect();
            let mut v: Vec<Vec<f32>> = (0..3).map(|c| lab.iter().map(|p| p[c]).collect()).collect();
            v.extend((3..sc).map(|c| src.data.chunks(sc).map(|p| p[c]).collect()));
            v
        } else {
            (0..sc).map(|c| src.data.chunks(sc).map(|p| p[c]).collect()).collect()
        };
        let mut outs = vec![];
        for plane in &planes {
            let first = plane[0];
            if plane.iter().all(|&v| v == first) {
                outs.push(vec![first; n * n]);
            } else {
                outs.push(pix_transform(plane, w, &gch, n, iterations, dev)?);
            }
        }
        let mut data = vec![0f32; n * n * sc];
        for (c, o) in outs.iter().enumerate() {
            for (k, v) in o.iter().enumerate() {
                data[k * sc + c] = *v;
            }
        }
        let mut img = Image::from_data(n, n, sc, data)?;
        if mode == SplitMode::Lab && sc >= 3 {
            let lab3 = Image::from_data(n, n, 3, img.data.chunks(sc).flat_map(|p| p[..3].to_vec()).collect())?;
            let rgb = crate::nodes::standard::misc::lab_rgb(&lab3);
            for (k, p) in img.data.chunks_mut(sc).enumerate() {
                p[..3].copy_from_slice(&rgb.data[k * 3..k * 3 + 3]);
            }
        }
        Ok(TileOut::Image(img))
    };
    auto_split(&packed, &mut tile_fn, Tiler::ExactTileSize((sq, sq)), &|_| {})
}
