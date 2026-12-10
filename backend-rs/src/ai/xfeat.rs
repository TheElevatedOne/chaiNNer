//! Wide search for Align Image to Reference: XFeat keypoints and descriptors,
//! mutual nearest-neighbour matching, a robust homography (OpenCV's
//! USAC_MAGSAC is approximated by RANSAC + least squares + Gauss-Newton),
//! a bicubic homography warp, then RIFE on the overlapping region.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow};
use burn::tensor::activation::{relu, sigmoid, softmax};
use burn::tensor::module::{avg_pool2d, interpolate, max_pool2d};
use burn::tensor::ops::{AvgPoolOptions, InterpolateMode, InterpolateOptions, MaxPoolOptions, PadMode};
use burn::tensor::{DType, Device, Int, Tensor, TensorCreationOptions, TensorData};

use crate::ai::model::Params;
use crate::ai::nn;
use crate::ai::rife;
use crate::ai::statedict;

const XFEAT_URL: &str = "https://raw.githubusercontent.com/verlab/accelerated_features/e92685f57f8318b18725c5c8c0bd28c7fe188d9a/weights/xfeat.pt";

static XFEAT: Mutex<Option<(PathBuf, Device, Arc<Params>)>> = Mutex::new(None);

fn params(storage: &Path, device: &Device) -> Result<Arc<Params>> {
    let dir = storage.join("xfeat/weights");
    let mut g = XFEAT.lock().unwrap();
    if let Some((d, dev, p)) = g.as_ref()
        && *d == dir
        && dev == device
    {
        return Ok(p.clone());
    }
    let path = rife::download(XFEAT_URL, &dir, "xfeat.pt", None)?;
    let sd = statedict::load_file(&path)?;
    let p = Arc::new(Params::from_state(&sd, device, DType::F32));
    *g = Some((dir, device.clone(), p.clone()));
    Ok(p)
}

fn to_vec(t: Tensor<4>) -> Result<Vec<f32>> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow!("{e:?}"))
}

/// Conv (no bias) + BatchNorm without affine + ReLU.
fn basic(p: &Params, name: &str, x: Tensor<4>, stride: usize, pad: usize) -> Result<Tensor<4>> {
    let x = nn::conv(p, &format!("{name}.layer.0"), x, stride, pad)?;
    let c = x.dims()[1];
    let g = |k: &str| p.get::<1>(&format!("{name}.layer.1.{k}")).map(|t| t.reshape([1, c, 1, 1]));
    Ok(relu((x - g("running_mean")?) / (g("running_var")? + 1e-5).sqrt()))
}

fn bilinear_to(x: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
    let [_, _, ih, iw] = x.dims();
    if (ih, iw) == (h, w) {
        return x;
    }
    interpolate(x, InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false).with_output_size([h, w]))
}

/// A CPU feature map (C x H x W).
struct Map {
    c: usize,
    h: usize,
    w: usize,
    d: Vec<f32>,
}

impl Map {
    fn at(&self, c: usize, y: i64, x: i64) -> f32 {
        if y < 0 || x < 0 || y >= self.h as i64 || x >= self.w as i64 {
            return 0.0;
        }
        self.d[(c * self.h + y as usize) * self.w + x as usize]
    }

    /// `InterpolateSparse2d`: the grid is normalized with (W-1, H-1) of the
    /// heatmap size but sampled with align_corners=False and zero padding.
    fn src(&self, kx: f32, ky: f32, nw: usize, nh: usize) -> (f32, f32) {
        let gx = 2.0f32 * (kx / (nw - 1) as f32) - 1.0;
        let gy = 2.0f32 * (ky / (nh - 1) as f32) - 1.0;
        (((gx + 1.0) * self.w as f32 - 1.0) / 2.0, ((gy + 1.0) * self.h as f32 - 1.0) / 2.0)
    }

    fn nearest(&self, c: usize, ix: f32, iy: f32) -> f32 {
        self.at(c, iy.round_ties_even() as i64, ix.round_ties_even() as i64)
    }

    fn bilinear(&self, c: usize, ix: f32, iy: f32) -> f32 {
        let (x0, y0) = (ix.floor(), iy.floor());
        let (tx, ty) = (ix - x0, iy - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        self.at(c, y0, x0) * (1.0 - tx) * (1.0 - ty)
            + self.at(c, y0, x0 + 1) * tx * (1.0 - ty)
            + self.at(c, y0 + 1, x0) * (1.0 - tx) * ty
            + self.at(c, y0 + 1, x0 + 1) * tx * ty
    }

    fn bicubic(&self, c: usize, ix: f32, iy: f32) -> f32 {
        const A: f32 = -0.75;
        let cc1 = |t: f32| ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
        let cc2 = |t: f32| ((A * t - 5.0 * A) * t + 8.0 * A) * t - 4.0 * A;
        let wts = |t: f32| [cc2(t + 1.0), cc1(t), cc1(1.0 - t), cc2(2.0 - t)];
        let (x0, y0) = (ix.floor(), iy.floor());
        let (wx, wy) = (wts(ix - x0), wts(iy - y0));
        let (x0, y0) = (x0 as i64, y0 as i64);
        let mut s = 0.0;
        for (j, wyj) in wy.iter().enumerate() {
            let mut r = 0.0;
            for (i, wxi) in wx.iter().enumerate() {
                r += self.at(c, y0 - 1 + j as i64, x0 - 1 + i as i64) * wxi;
            }
            s += r * wyj;
        }
        s
    }
}

/// `XFeat.detectAndCompute` (top_k 3000, threshold 0.05, 480x704): keypoints in
/// input pixels and their normalized 64-d descriptors.
fn detect(p: &Params, x: Tensor<4>) -> Result<(Vec<[f32; 2]>, Vec<f32>)> {
    let (th, tw) = (480usize, 704usize);
    let [_, _, h, w] = x.dims();
    let (rh, rw) = if (h, w) != (th, tw) { (h as f64 / th as f64, w as f64 / tw as f64) } else { (1.0, 1.0) };
    let x = bilinear_to(x, th, tw);
    // forward
    let x = x.mean_dim(1);
    let mean = x.clone().mean_dim(2).mean_dim(3);
    let d = x - mean;
    let var = d.clone().powi_scalar(2).mean_dim(2).mean_dim(3);
    let x = d / (var + 1e-5).sqrt();
    let mut x1 = x.clone();
    for (i, s) in [1, 2, 1, 2].into_iter().enumerate() {
        x1 = basic(p, &format!("block1.{i}"), x1, s, 1)?;
    }
    let skip = nn::conv(p, "skip1.1", avg_pool2d(x.clone(), AvgPoolOptions::new([4, 4]).with_stride([4, 4])), 1, 0)?;
    let mut x2 = x1 + skip;
    for i in 0..2 {
        x2 = basic(p, &format!("block2.{i}"), x2, 1, 1)?;
    }
    let x3 = basic(p, "block3.2", basic(p, "block3.1", basic(p, "block3.0", x2, 2, 1)?, 1, 1)?, 1, 0)?;
    let mut x4 = basic(p, "block4.0", x3.clone(), 2, 1)?;
    for i in 1..3 {
        x4 = basic(p, &format!("block4.{i}"), x4, 1, 1)?;
    }
    let mut x5 = basic(p, "block5.0", x4.clone(), 2, 1)?;
    for i in 1..3 {
        x5 = basic(p, &format!("block5.{i}"), x5, 1, 1)?;
    }
    let x5 = basic(p, "block5.3", x5, 1, 0)?;
    let [_, _, h3, w3] = x3.dims();
    let f = x3 + bilinear_to(x4, h3, w3) + bilinear_to(x5, h3, w3);
    let f = basic(p, "block_fusion.1", basic(p, "block_fusion.0", f, 1, 1)?, 1, 1)?;
    let feats = nn::conv(p, "block_fusion.2", f, 1, 0)?;
    let hm = basic(p, "heatmap_head.1", basic(p, "heatmap_head.0", feats.clone(), 1, 0)?, 1, 0)?;
    let heat = sigmoid(nn::conv(p, "heatmap_head.2", hm, 1, 0)?);
    let mut k = nn::pixel_unshuffle(x, 8);
    for i in 0..3 {
        k = basic(p, &format!("keypoint_head.{i}"), k, 1, 0)?;
    }
    let k = nn::conv(p, "keypoint_head.3", k, 1, 0)?;
    // descriptors normalized over channels
    let m1 = feats.clone() / feats.powi_scalar(2).sum_dim(1).sqrt().clamp_min(1e-12);
    let kh = nn::pixel_shuffle(nn::chans(softmax(k, 1), 0, 64), 8);
    let local = max_pool2d(kh.clone(), MaxPoolOptions::new([5, 5]).with_stride([1, 1]).with_padding([2, 2]));
    let khm = Map { c: 1, h: th, w: tw, d: to_vec(kh)? };
    let lm = to_vec(local)?;
    let hmap = Map { c: 1, h: h3, w: w3, d: to_vec(heat)? };
    let m1 = Map { c: 64, h: h3, w: w3, d: to_vec(m1)? };
    // NMS, row-major like nonzero()
    let mut kpts = vec![];
    for y in 0..th {
        for xx in 0..tw {
            let v = khm.d[y * tw + xx];
            if v == lm[y * tw + xx] && v > 0.05 {
                kpts.push([xx as f32, y as f32]);
            }
        }
    }
    let mut scored: Vec<(f32, [f32; 2])> = kpts
        .iter()
        .map(|&[kx, ky]| {
            let (nx, ny) = khm.src(kx, ky, tw, th);
            let (bx, by) = hmap.src(kx, ky, tw, th);
            let s = if kx == 0.0 && ky == 0.0 { -1.0 } else { khm.nearest(0, nx, ny) * hmap.bilinear(0, bx, by) };
            (s, [kx, ky])
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.truncate(3000);
    let mut out_k = vec![];
    let mut out_d = vec![];
    for (s, [kx, ky]) in scored {
        if s <= 0.0 {
            continue;
        }
        let (ix, iy) = m1.src(kx, ky, tw, th);
        let v: Vec<f32> = (0..m1.c).map(|c| m1.bicubic(c, ix, iy)).collect();
        let n = v.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
        out_d.extend(v.iter().map(|a| a / n));
        out_k.push([(kx as f64 * rw) as f32, (ky as f64 * rh) as f32]);
    }
    Ok((out_k, out_d))
}

/// `XFeat.match`: mutual nearest neighbours with cosine similarity > 0.82.
fn match_feats(d1: &[f32], n1: usize, d2: &[f32], n2: usize, dev: &Device) -> Result<Vec<(usize, usize)>> {
    let opts = || TensorCreationOptions::new(dev.clone()).with_dtype(DType::F32);
    let f1 = Tensor::<2>::from_data(TensorData::new(d1.to_vec(), [n1, 64]), opts());
    let f2 = Tensor::<2>::from_data(TensorData::new(d2.to_vec(), [n2, 64]), opts());
    let sim = f1.clone().matmul(f2.clone().transpose());
    let sim_t = f2.matmul(f1.transpose());
    let ints = |t: Tensor<2, Int>| -> Result<Vec<i64>> { t.into_data().convert::<i64>().try_into_vec::<i64>().map_err(|e| anyhow!("{e:?}")) };
    let m12 = ints(sim.clone().argmax(1).reshape([n1, 1]))?;
    let m21 = ints(sim_t.argmax(1).reshape([n2, 1]))?;
    let best = sim.max_dim(1).into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow!("{e:?}"))?;
    Ok((0..n1).filter(|&i| m21[m12[i] as usize] as usize == i && best[i] > 0.82).map(|i| (i, m12[i] as usize)).collect())
}

// ---- homography ----

type H = [f64; 9];

fn project(h: &H, x: f64, y: f64) -> (f64, f64) {
    let w = h[6] * x + h[7] * y + h[8];
    let w = if w.abs() > f64::EPSILON { 1.0 / w } else { 0.0 };
    ((h[0] * x + h[1] * y + h[2]) * w, (h[3] * x + h[4] * y + h[5]) * w)
}

fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let piv = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[piv][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, piv);
        b.swap(c, piv);
        for r in 0..n {
            if r != c {
                let f = a[r][c] / a[c][c];
                for k in c..n {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    Some((0..n).map(|i| b[i] / a[i][i]).collect())
}

/// Least-squares DLT with h33 = 1 on Hartley-normalized points.
fn fit(src: &[(f64, f64)], dst: &[(f64, f64)], idx: &[usize]) -> Option<H> {
    let norm = |pts: &[(f64, f64)]| {
        let n = idx.len() as f64;
        let (mx, my) = idx.iter().fold((0.0, 0.0), |a, &i| (a.0 + pts[i].0 / n, a.1 + pts[i].1 / n));
        let d = idx.iter().map(|&i| ((pts[i].0 - mx).powi(2) + (pts[i].1 - my).powi(2)).sqrt()).sum::<f64>() / n;
        let s = if d > 1e-12 { std::f64::consts::SQRT_2 / d } else { 1.0 };
        (s, mx, my)
    };
    let (s1, mx1, my1) = norm(src);
    let (s2, mx2, my2) = norm(dst);
    let mut ata = vec![vec![0.0; 8]; 8];
    let mut atb = vec![0.0; 8];
    for &i in idx {
        let (x, y) = ((src[i].0 - mx1) * s1, (src[i].1 - my1) * s1);
        let (u, v) = ((dst[i].0 - mx2) * s2, (dst[i].1 - my2) * s2);
        for (row, rhs) in [([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y], u), ([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y], v)] {
            for r in 0..8 {
                for c in 0..8 {
                    ata[r][c] += row[r] * row[c];
                }
                atb[r] += row[r] * rhs;
            }
        }
    }
    let h = solve(ata, atb)?;
    let hn = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0];
    // H = T2^-1 * Hn * T1
    let t1 = [s1, 0.0, -s1 * mx1, 0.0, s1, -s1 * my1, 0.0, 0.0, 1.0];
    let t2i = [1.0 / s2, 0.0, mx2, 0.0, 1.0 / s2, my2, 0.0, 0.0, 1.0];
    let mul = |a: &H, b: &H| -> H {
        let mut o = [0.0; 9];
        for r in 0..3 {
            for c in 0..3 {
                o[r * 3 + c] = (0..3).map(|k| a[r * 3 + k] * b[k * 3 + c]).sum();
            }
        }
        o
    };
    let h = mul(&t2i, &mul(&hn, &t1));
    (h[8].abs() > 1e-12).then(|| h.map(|v| v / h[8]))
}

fn err(h: &H, s: (f64, f64), d: (f64, f64)) -> f64 {
    let (x, y) = project(h, s.0, s.1);
    ((x - d.0).powi(2) + (y - d.1).powi(2)).sqrt()
}

/// Gauss-Newton on the reprojection error of the inliers.
fn refine(mut h: H, src: &[(f64, f64)], dst: &[(f64, f64)], idx: &[usize]) -> H {
    for _ in 0..10 {
        let mut jtj = vec![vec![0.0; 8]; 8];
        let mut jte = vec![0.0; 8];
        for &i in idx {
            let (x, y) = src[i];
            let w = h[6] * x + h[7] * y + h[8];
            if w.abs() < 1e-12 {
                continue;
            }
            let px = (h[0] * x + h[1] * y + h[2]) / w;
            let py = (h[3] * x + h[4] * y + h[5]) / w;
            let jx = [x / w, y / w, 1.0 / w, 0.0, 0.0, 0.0, -px * x / w, -px * y / w];
            let jy = [0.0, 0.0, 0.0, x / w, y / w, 1.0 / w, -py * x / w, -py * y / w];
            for (j, e) in [(jx, px - dst[i].0), (jy, py - dst[i].1)] {
                for r in 0..8 {
                    for c in 0..8 {
                        jtj[r][c] += j[r] * j[c];
                    }
                    jte[r] += j[r] * e;
                }
            }
        }
        let Some(delta) = solve(jtj, jte) else { break };
        for k in 0..8 {
            h[k] -= delta[k];
        }
        if delta.iter().map(|d| d.abs()).fold(0.0, f64::max) < 1e-12 {
            break;
        }
    }
    h
}

fn find_homography(src: &[(f64, f64)], dst: &[(f64, f64)]) -> Option<H> {
    let n = src.len();
    let thr = 10.0;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = |m: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % m as u64) as usize
    };
    let inliers = |h: &H| (0..n).filter(|&i| err(h, src[i], dst[i]) < thr).collect::<Vec<_>>();
    let mut best: Option<(H, usize)> = None;
    for _ in 0..1000 {
        let mut s = [0usize; 4];
        for k in 0..4 {
            loop {
                let v = rnd(n);
                if !s[..k].contains(&v) {
                    s[k] = v;
                    break;
                }
            }
        }
        let Some(h) = fit(src, dst, &s) else { continue };
        let c = inliers(&h).len();
        if best.as_ref().is_none_or(|b| c > b.1) {
            best = Some((h, c));
        }
    }
    let (mut h, _) = best?;
    let mut inl = inliers(&h);
    for _ in 0..10 {
        if inl.len() < 4 {
            break;
        }
        let Some(nh) = fit(src, dst, &inl) else { break };
        let ni = inliers(&nh);
        let done = ni == inl;
        h = nh;
        inl = ni;
        if done {
            break;
        }
    }
    if inl.len() >= 4 {
        h = refine(h, src, dst, &inl);
    }
    Some(h)
}

fn invert(h: &H) -> Option<H> {
    let [a, b, c, d, e, f, g, hh, i] = *h;
    let det = a * (e * i - f * hh) - b * (d * i - f * g) + c * (d * hh - e * g);
    if det.abs() < 1e-15 {
        return None;
    }
    let inv = [e * i - f * hh, c * hh - b * i, b * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f, d * hh - e * g, b * g - a * hh, a * e - b * d];
    Some(inv.map(|v| v / det))
}

// ---- OpenCV fillConvexPoly (shift 0, LINE_8) ----

fn set(m: &mut [f32], w: usize, h: usize, x: i64, y: i64, v: f32) {
    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
        m[y as usize * w + x as usize] = v;
    }
}

/// 8-connected line in the style of `cv::LineIterator`.
fn line(m: &mut [f32], w: usize, h: usize, p0: (i64, i64), p1: (i64, i64), v: f32) {
    let (mut dx, mut dy) = (p1.0 - p0.0, p1.1 - p0.1);
    let (sx, sy) = (dx.signum(), dy.signum());
    dx = dx.abs();
    dy = dy.abs();
    let steep = dy > dx;
    if steep {
        std::mem::swap(&mut dx, &mut dy);
    }
    let mut err = dx - (dy + dy);
    let (plus, minus) = (dx + dx, -(dy + dy));
    let (mut x, mut y) = p0;
    for _ in 0..=dx {
        set(m, w, h, x, y, v);
        let diag = err < 0;
        err += minus + if diag { plus } else { 0 };
        if steep {
            y += sy;
            if diag {
                x += sx;
            }
        } else {
            x += sx;
            if diag {
                y += sy;
            }
        }
    }
}

fn fill_convex_poly(m: &mut [f32], w: usize, h: usize, v: &[(i64, i64)], val: f32) {
    const SHIFT: i64 = 16;
    const ONE: i64 = 1 << SHIFT;
    let npts = v.len();
    let (delta1, delta2) = (ONE >> 1, ONE >> 1);
    let mut imin = 0;
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (v[0].0, v[0].0, v[0].1, v[0].1);
    let mut p0 = v[npts - 1];
    for (i, &p) in v.iter().enumerate() {
        if p.1 < ymin {
            ymin = p.1;
            imin = i;
        }
        ymax = ymax.max(p.1);
        xmax = xmax.max(p.0);
        xmin = xmin.min(p.0);
        line(m, w, h, p0, p, val);
        p0 = p;
    }
    if npts < 3 || xmax < 0 || ymax < 0 || xmin >= w as i64 || ymin >= h as i64 {
        return;
    }
    let ymax = ymax.min(h as i64 - 1);
    struct Edge {
        idx: usize,
        di: usize,
        x: i64,
        dx: i64,
        ye: i64,
    }
    let mut edge = [Edge { idx: imin, di: 1, x: -ONE, dx: 0, ye: ymin }, Edge { idx: imin, di: npts - 1, x: -ONE, dx: 0, ye: ymin }];
    let mut edges = npts as i64;
    let mut y = ymin;
    loop {
        for e in edge.iter_mut() {
            if y >= e.ye {
                let mut idx0 = e.idx;
                let mut idx = (idx0 + e.di) % npts;
                loop {
                    edges -= 1;
                    if edges < 0 {
                        break;
                    }
                    let ty = v[idx].1;
                    if ty > y {
                        let xs = v[idx0].0 << SHIFT;
                        let xe = v[idx].0 << SHIFT;
                        e.ye = ty;
                        e.dx = ((xe - xs) * 2 + (ty - y)) / (2 * (ty - y));
                        e.x = xs;
                        e.idx = idx;
                        break;
                    }
                    idx0 = idx;
                    idx = (idx + e.di) % npts;
                }
            }
        }
        if edges < 0 {
            break;
        }
        if y >= 0 {
            let (l, r) = if edge[0].x > edge[1].x { (1, 0) } else { (0, 1) };
            let mut x1 = (edge[l].x + delta1) >> SHIFT;
            let mut x2 = (edge[r].x + delta2) >> SHIFT;
            if x2 >= 0 && x1 < w as i64 {
                x1 = x1.max(0);
                x2 = x2.min(w as i64 - 1);
                for x in x1..=x2 {
                    m[y as usize * w + x as usize] = val;
                }
            }
        }
        edge[0].x += edge[0].dx;
        edge[1].x += edge[1].dx;
        y += 1;
        if y > ymax {
            break;
        }
    }
}

/// `F.interpolate(x, size, mode="nearest")` with torch's float32 index math.
fn nearest_to(x: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
    let [_, _, ih, iw] = x.dims();
    let dev = x.device();
    let ix = |o: usize, i: usize| -> Tensor<1, Int> {
        let s = i as f32 / o as f32;
        let v: Vec<i64> = (0..o).map(|d| ((d as f32 * s).floor() as i64).min(i as i64 - 1)).collect();
        Tensor::<1, Int>::from_data(TensorData::new(v, [o]), &dev)
    };
    x.select(2, ix(h, ih)).select(3, ix(w, iw))
}

fn crop(x: Tensor<4>, y0: usize, y1: usize, x0: usize, x1: usize) -> Tensor<4> {
    let [b, c, _, _] = x.dims();
    x.slice([0..b, 0..c, y0..y1, x0..x1])
}

/// `align_images` with wide search.
pub fn align_wide(storage: &Path, device: &Device, clip: Tensor<4>, reference: Tensor<4>, mask: Option<Tensor<4>>, precision: i64, lq: bool) -> Result<Tensor<4>> {
    let p = params(storage, device)?;
    let mut fref = reference.pad((4, 4, 4, 4), PadMode::Edge);
    let [_, _, rh, rw] = fref.dims();
    let [_, _, ch, cw] = clip.dims();
    let (k1, d1) = detect(&p, clip.clone())?;
    let (k2, d2) = detect(&p, fref.clone())?;
    let mut fclip = clip;
    let mut fmask = mask;
    let mut bbox = None;
    if k1.len() > 100 && k2.len() > 100 {
        let m = match_feats(&d1, k1.len(), &d2, k2.len(), device)?;
        if m.len() > 50 {
            let src: Vec<(f64, f64)> = m.iter().map(|&(i, _)| (k1[i][0] as f64, k1[i][1] as f64)).collect();
            let dst: Vec<(f64, f64)> = m.iter().map(|&(_, j)| (k2[j][0] as f64, k2[j][1] as f64)).collect();
            let h = find_homography(&src, &dst).ok_or_else(|| anyhow!("homography estimation failed"))?;
            let hi = invert(&h.map(|v| v as f32 as f64)).ok_or_else(|| anyhow!("singular homography"))?;
            // gen_grid + grid_sample(bicubic, border, align_corners=True)
            let (mut gx, mut gy) = (Vec::with_capacity(rh * rw), Vec::with_capacity(rh * rw));
            for y in 0..rh {
                for x in 0..rw {
                    let (sx, sy) = project(&hi, x as f64, y as f64);
                    gx.push(sx as f32);
                    gy.push(sy as f32);
                }
            }
            let opts = || TensorCreationOptions::new(device.clone()).with_dtype(DType::F32);
            let gx = Tensor::<2>::from_data(TensorData::new(gx, [rh, rw]), opts());
            let gy = Tensor::<2>::from_data(TensorData::new(gy, [rh, rw]), opts());
            fclip = rife::grid_sample_bicubic(fclip, gx, gy);
            let corners: Vec<(f64, f64)> =
                [(0.0, 0.0), (cw as f64 - 1.0, 0.0), (cw as f64 - 1.0, ch as f64 - 1.0), (0.0, ch as f64 - 1.0)].iter().map(|&(x, y)| {
                    let (u, v) = project(&h, x, y);
                    (u as f32 as f64, v as f32 as f64)
                }).collect();
            let mut hmask = vec![1f32; rh * rw];
            let poly: Vec<(i64, i64)> = corners.iter().map(|&(x, y)| (x as i32 as i64, y as i32 as i64)).collect();
            fill_convex_poly(&mut hmask, rw, rh, &poly, 0.0);
            let fl = |f: fn(f64, f64) -> f64, k: usize| corners.iter().map(|c| if k == 0 { c.0 } else { c.1 }).fold(if f(0.0, 1.0) == 0.0 { f64::INFINITY } else { f64::NEG_INFINITY }, f);
            let (mut x0, mut y0) = ((fl(f64::min, 0).floor() as i64).max(0), (fl(f64::min, 1).floor() as i64).max(0));
            let (mut x1, mut y1) = ((fl(f64::max, 0).ceil() as i64).min(rw as i64), (fl(f64::max, 1).ceil() as i64).min(rh as i64));
            if x1 - x0 < 16 {
                (x0, x1) = (0, 16);
            }
            if y1 - y0 < 16 {
                (y0, y1) = (0, 16);
            }
            let hm = Tensor::<4>::from_data(TensorData::new(hmask, [1, 1, rh, rw]), opts());
            fmask = Some(match fmask {
                Some(m) => {
                    let [_, _, mh, mw] = m.dims();
                    let m = if (mh, mw) != (rh, rw) { nearest_to(m, rh - 8, rw - 8).pad((4, 4, 4, 4), PadMode::Edge) } else { m };
                    m + hm
                }
                None => hm,
            });
            let (x0, x1, y0, y1) = (x0 as usize, x1 as usize, y0 as usize, y1 as usize);
            fclip = crop(fclip, y0, y1, x0, x1);
            fref = crop(fref, y0, y1, x0, x1);
            fmask = fmask.map(|m| crop(m, y0, y1, x0, x1));
            bbox = Some((x0, x1, y0, y1));
        }
    }
    let mut out = rife::align(storage, device, fclip, fref, fmask, precision, lq)?;
    if let Some((x0, x1, y0, y1)) = bbox {
        out = out.pad((x0, rw - x1, y0, rh - y1), PadMode::Edge);
    }
    Ok(crop(out, 4, rh - 4, 4, rw - 4))
}
