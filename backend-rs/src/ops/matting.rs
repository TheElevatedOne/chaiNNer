//! pymatting 1.1.10: `estimate_alpha_cf` (closed-form matting Laplacian,
//! thresholded incomplete Cholesky preconditioner, conjugate gradients) and
//! `estimate_foreground_ml` (multi-level foreground estimation), with the
//! same arithmetic types as the Numba code. CG dot products are sequential
//! sums, BLAS's are blocked, so results agree to the solver tolerance.

use anyhow::{Result, bail};

/// `cf_laplacian(image, epsilon=1e-7, radius=1, is_known)` as CSR rows:
/// per pixel the 5×5 neighbourhood values (out-of-image entries are zero).
fn cf_laplacian(img: &[f64], w: usize, h: usize, is_known: &[bool]) -> Vec<[f64; 25]> {
    const R: usize = 1;
    const SIZE: usize = 2 * R + 1;
    let eps = 1e-7f64;
    let area = (SIZE * SIZE) as f64;
    let mut values = vec![[0f64; 25]; w * h];
    let mut c = [[[0f64; 3]; SIZE]; SIZE];
    if h < SIZE || w < SIZE {
        return values;
    }
    for y in R..h - R {
        for x in R..w - R {
            let mut all_known = true;
            'k: for yy in y - R..=y + R {
                for xx in x - R..=x + R {
                    if !is_known[yy * w + xx] {
                        all_known = false;
                        break 'k;
                    }
                }
            }
            if all_known {
                continue;
            }
            for dc in 0..3 {
                let mut s = 0.0;
                for dy in 0..SIZE {
                    for dx in 0..SIZE {
                        s += img[((y + dy - R) * w + x + dx - R) * 3 + dc];
                    }
                }
                for dy in 0..SIZE {
                    for dx in 0..SIZE {
                        c[dy][dx][dc] = img[((y + dy - R) * w + x + dx - R) * 3 + dc] - s / area;
                    }
                }
            }
            let (mut a00, mut a01, mut a02, mut a11, mut a12, mut a22) = (eps, 0.0, 0.0, eps, 0.0, eps);
            for row in &c {
                for v in row {
                    a00 += v[0] * v[0];
                    a01 += v[0] * v[1];
                    a02 += v[0] * v[2];
                    a11 += v[1] * v[1];
                    a12 += v[1] * v[2];
                    a22 += v[2] * v[2];
                }
            }
            a00 /= area;
            a01 /= area;
            a02 /= area;
            a11 /= area;
            a12 /= area;
            a22 /= area;
            let det = a00 * a12 * a12 + a01 * a01 * a22 + a02 * a02 * a11 - a00 * a11 * a22 - 2.0 * a01 * a02 * a12;
            let inv = 1.0 / det;
            let m00 = (a12 * a12 - a11 * a22) * inv;
            let m01 = (a01 * a22 - a02 * a12) * inv;
            let m02 = (a02 * a11 - a01 * a12) * inv;
            let m11 = (a02 * a02 - a00 * a22) * inv;
            let m12 = (a00 * a12 - a01 * a02) * inv;
            let m22 = (a01 * a01 - a00 * a11) * inv;
            for dyi in 0..SIZE {
                for dxi in 0..SIZE {
                    let [s, t, u] = c[dyi][dxi];
                    let c0 = m00 * s + m01 * t + m02 * u;
                    let c1 = m01 * s + m11 * t + m12 * u;
                    let c2 = m02 * s + m12 * t + m22 * u;
                    let i = (y + dyi - R) * w + x + dxi - R;
                    for dyj in 0..SIZE {
                        for dxj in 0..SIZE {
                            let j = (y + dyj - R) * w + x + dxj - R;
                            let temp = c0 * c[dyj][dxj][0] + c1 * c[dyj][dxj][1] + c2 * c[dyj][dxj][2];
                            let value = (if i == j { 1.0 } else { 0.0 }) - (1.0 + temp) / area;
                            let (dx, dy) = (dxj + 2 * R - dxi, dyj + 2 * R - dyi);
                            values[i][dy * 5 + dx] += value;
                        }
                    }
                }
            }
        }
    }
    values
}

/// A sparse symmetric-ish matrix as rows of (column, value), columns ascending.
type Rows = Vec<Vec<(usize, f64)>>;

/// `_ichol` with the default settings on A = rows(L_U)ᵀ; returns L in CSC.
fn ichol_once(a: &Rows, shift: f64) -> Option<(Vec<f64>, Vec<usize>, Vec<usize>)> {
    let n = a.len();
    let discard = 1e-4f64;
    let mut s = vec![0usize; n];
    let mut t = vec![0usize; n];
    let mut l = vec![-1isize; n];
    let mut av = vec![0f64; n];
    let mut b = vec![false; n];
    let mut c: Vec<usize> = Vec::with_capacity(n);
    let mut d = vec![shift; n];
    // column j of A = row j of L_U
    for (j, col) in a.iter().enumerate() {
        t[j] = col.len();
        for (idx, (i, v)) in col.iter().enumerate() {
            if *i == j {
                d[j] += v;
                t[j] = idx + 1;
            }
        }
        // no diagonal: t[j] stays 0 like numpy's zeros
        if !col.iter().any(|(i, _)| *i == j) {
            t[j] = 0;
        }
    }
    let (mut lv, mut lr, mut lp): (Vec<f64>, Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new(), vec![0usize; n + 1]);
    for j in 0..n {
        for &(i, v) in &a[j][t[j]..] {
            if v != 0.0 && i > j {
                av[i] += v;
                if !b[i] {
                    b[i] = true;
                    c.push(i);
                }
            }
        }
        let mut k = l[j];
        while k != -1 {
            let ku = k as usize;
            let mut k0 = s[ku];
            let k1 = lp[ku + 1];
            let k2 = l[ku];
            let l_jk = lv[k0];
            k0 += 1;
            if k0 < k1 {
                s[ku] = k0;
                let i = lr[k0];
                l[ku] = l[i];
                l[i] = k;
                for idx in k0..k1 {
                    let i = lr[idx];
                    av[i] -= lv[idx] * l_jk;
                    if !b[i] {
                        b[i] = true;
                        c.push(i);
                    }
                }
            }
            k = k2;
        }
        if d[j] <= 0.0 {
            return None;
        }
        d[j] = d[j].sqrt();
        lv.push(d[j]);
        lr.push(j);
        s[j] = lv.len();
        c.sort_unstable();
        for &i in &c {
            let l_ij = av[i] / d[j];
            d[i] -= l_ij * l_ij;
            if l_ij.abs() > discard && av[i].abs() > 0.0 {
                lv.push(l_ij);
                lr.push(i);
            }
            av[i] = 0.0;
            b[i] = false;
        }
        c.clear();
        lp[j + 1] = lv.len();
        if lp[j] + 1 < lp[j + 1] {
            let i = lr[lp[j] + 1];
            l[j] = l[i];
            l[i] = j as isize;
        }
    }
    Some((lv, lr, lp))
}

fn ichol(a: &Rows) -> Result<(Vec<f64>, Vec<usize>, Vec<usize>)> {
    for shift in [0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5] {
        if let Some(r) = ichol_once(a, shift) {
            return Ok(r);
        }
        eprintln!("[WARNING] Thresholded incomplete Cholesky decomposition failed with shift {shift:e}; trying a larger shift");
    }
    bail!("Thresholded incomplete Cholesky decomposition failed due to insufficient positive-definiteness of matrix A and diagonal shifts did not help.")
}

fn precondition(l: &(Vec<f64>, Vec<usize>, Vec<usize>), b: &[f64]) -> Vec<f64> {
    let (lv, lr, lp) = l;
    let n = b.len();
    let mut x = b.to_vec();
    for j in 0..n {
        let temp = x[j] / lv[lp[j]];
        x[j] = temp;
        for k in lp[j] + 1..lp[j + 1] {
            x[lr[k]] -= lv[k] * temp;
        }
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for k in lp[i] + 1..lp[i + 1] {
            s -= lv[k] * x[lr[k]];
        }
        x[i] = s / lv[lp[i]];
    }
    x
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn matvec(a: &Rows, x: &[f64]) -> Vec<f64> {
    a.iter().map(|row| row.iter().fold(0.0, |s, (j, v)| s + v * x[*j])).collect()
}

fn cg(a: &Rows, b: &[f64], m: &(Vec<f64>, Vec<usize>, Vec<usize>)) -> Result<Vec<f64>> {
    let rtol = 1e-7;
    let mut x = vec![0f64; b.len()];
    let norm_b = dot(b, b).sqrt();
    let mut r = b.to_vec();
    if dot(&r, &r).sqrt() < rtol * norm_b {
        return Ok(x);
    }
    let mut z = precondition(m, &r);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    for _ in 0..10000 {
        let ap = matvec(a, &p);
        let alpha = rz / dot(&p, &ap);
        for i in 0..x.len() {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if dot(&r, &r).sqrt() < rtol * norm_b {
            return Ok(x);
        }
        z = precondition(m, &r);
        let mut beta = 1.0 / rz;
        rz = dot(&r, &z);
        beta *= rz;
        for i in 0..p.len() {
            p[i] = p[i] * beta + z[i];
        }
    }
    bail!("Conjugate gradient descent did not converge within 10000 iterations")
}

/// `pymatting.estimate_alpha_cf(image, trimap)`; `img` is RGB h×w×3.
pub fn estimate_alpha_cf(img: &[f64], trimap: &[f64], w: usize, h: usize) -> Result<Vec<f64>> {
    let n = w * h;
    let is_fg: Vec<bool> = trimap.iter().map(|t| *t >= 0.9).collect();
    let is_bg: Vec<bool> = trimap.iter().map(|t| *t <= 0.1).collect();
    if !is_bg.iter().any(|b| *b) {
        bail!("Trimap did not contain background values (values <= 0.100000)");
    }
    if !is_fg.iter().any(|b| *b) {
        bail!("Trimap did not contain foreground values (values >= 0.900000)");
    }
    let is_known: Vec<bool> = (0..n).map(|i| is_fg[i] || is_bg[i]).collect();
    let values = cf_laplacian(img, w, h, &is_known);
    let mut new_index = vec![usize::MAX; n];
    let unknown: Vec<usize> = (0..n).filter(|i| !is_known[*i]).collect();
    for (k, i) in unknown.iter().enumerate() {
        new_index[*i] = k;
    }
    let mut lu: Rows = Vec::with_capacity(unknown.len());
    let mut rhs = Vec::with_capacity(unknown.len());
    for &i in &unknown {
        let (yi, xi) = ((i / w) as isize, (i % w) as isize);
        let mut row = Vec::new();
        let mut r = 0.0;
        for dy in 0..5isize {
            for dx in 0..5isize {
                let (yj, xj) = (yi + dy - 2, xi + dx - 2);
                if yj < 0 || xj < 0 || yj >= h as isize || xj >= w as isize {
                    continue;
                }
                let j = yj as usize * w + xj as usize;
                let v = values[i][(dy * 5 + dx) as usize];
                if is_known[j] {
                    r += v * if is_fg[j] { 1.0 } else { 0.0 };
                } else {
                    row.push((new_index[j], v));
                }
            }
        }
        lu.push(row);
        rhs.push(-r);
    }
    let mut x: Vec<f64> = trimap.to_vec();
    if !unknown.is_empty() {
        let m = ichol(&lu)?;
        let sol = cg(&lu, &rhs, &m)?;
        for (k, i) in unknown.iter().enumerate() {
            x[*i] = sol[k];
        }
    }
    Ok(x.iter().map(|v| v.clamp(0.0, 1.0)).collect())
}

fn resize_nearest(dst: &mut [f32], dw: usize, dh: usize, src: &[f32], sw: usize, sh: usize, depth: usize) {
    for y in 0..dh {
        let ys = (y * sh / dh).min(sh - 1);
        for x in 0..dw {
            let xs = (x * sw / dw).min(sw - 1);
            dst[(y * dw + x) * depth..][..depth].copy_from_slice(&src[(ys * sw + xs) * depth..][..depth]);
        }
    }
}

/// `pymatting.estimate_foreground_ml(image, alpha)` (float32 RGB in and out).
pub fn estimate_foreground_ml(image: &[f32], alpha: &[f32], w0: usize, h0: usize) -> Vec<f32> {
    let depth = 3;
    let reg = 1e-5f32;
    let gw = 1.0f32;
    let mut f_prev = vec![0f32; depth];
    let mut b_prev = vec![0f32; depth];
    let (mut wp, mut hp) = (1usize, 1usize);
    let n_levels = (w0.max(h0) as f64).log2().ceil() as i64;
    if n_levels == 0 {
        // 1×1: Python divides by zero here
        return image.to_vec();
    }
    let mut f_out = Vec::new();
    for level in 0..=n_levels {
        let e = level as f64 / n_levels as f64;
        let w = (w0 as f64).powf(e).round_ties_even() as usize;
        let h = (h0 as f64).powf(e).round_ties_even() as usize;
        let mut img = vec![0f32; w * h * depth];
        let mut al = vec![0f32; w * h];
        resize_nearest(&mut img, w, h, image, w0, h0, depth);
        resize_nearest(&mut al, w, h, alpha, w0, h0, 1);
        let mut f = vec![0f32; w * h * depth];
        let mut b = vec![0f32; w * h * depth];
        resize_nearest(&mut f, w, h, &f_prev, wp, hp, depth);
        resize_nearest(&mut b, w, h, &b_prev, wp, hp, depth);
        let n_iter = if w <= 32 && h <= 32 { 10 } else { 2 };
        let dxs = [-1isize, 1, 0, 0];
        let dys = [0isize, 0, -1, 1];
        for _ in 0..n_iter {
            for y in 0..h {
                for x in 0..w {
                    let a0 = al[y * w + x];
                    let a1 = 1.0f64 - a0 as f64;
                    let mut a00 = a0 * a0;
                    let a01 = a0 as f64 * a1;
                    let mut a11 = a1 * a1;
                    let mut bb = [[0f32; 3]; 2];
                    for c in 0..depth {
                        let v = img[(y * w + x) * depth + c];
                        bb[0][c] = a0 * v;
                        bb[1][c] = (a1 * v as f64) as f32;
                    }
                    for d in 0..4 {
                        let x2 = (x as isize + dxs[d]).clamp(0, w as isize - 1) as usize;
                        let y2 = (y as isize + dys[d]).clamp(0, h as isize - 1) as usize;
                        let gradient = (a0 - al[y2 * w + x2]).abs();
                        let da = reg + gw * gradient;
                        a00 += da;
                        a11 += da as f64;
                        for c in 0..depth {
                            bb[0][c] += da * f[(y2 * w + x2) * depth + c];
                            bb[1][c] += da * b[(y2 * w + x2) * depth + c];
                        }
                    }
                    let det = a00 as f64 * a11 - a01 * a01;
                    let inv = 1.0 / det;
                    let b00 = inv * a11;
                    let b01 = inv * -a01;
                    let b11 = inv * a00 as f64;
                    for c in 0..depth {
                        let fc = b00 * bb[0][c] as f64 + b01 * bb[1][c] as f64;
                        let bc = b01 * bb[0][c] as f64 + b11 * bb[1][c] as f64;
                        f[(y * w + x) * depth + c] = fc.clamp(0.0, 1.0) as f32;
                        b[(y * w + x) * depth + c] = bc.clamp(0.0, 1.0) as f32;
                    }
                }
            }
        }
        f_out = f.clone();
        f_prev = f;
        b_prev = b;
        wp = w;
        hp = h;
    }
    f_out
}

/// alpha + foreground for a BGR(A) float image and a float64 trimap:
/// returns BGRA.
pub fn matte(img: &crate::image::Image, trimap: &[f64]) -> Result<crate::image::Image> {
    let (w, h, c) = (img.width, img.height, img.channels);
    let rgb64: Vec<f64> = img.data.chunks(c).flat_map(|p| [p[2] as f64, p[1] as f64, p[0] as f64]).collect();
    let alpha = estimate_alpha_cf(&rgb64, trimap, w, h)?;
    let rgb32: Vec<f32> = rgb64.iter().map(|v| *v as f32).collect();
    let a32: Vec<f32> = alpha.iter().map(|v| *v as f32).collect();
    let fg = estimate_foreground_ml(&rgb32, &a32, w, h);
    let mut o = crate::image::Image::new(w, h, 4);
    for (i, p) in o.data.chunks_mut(4).enumerate() {
        p[0] = fg[i * 3 + 2];
        p[1] = fg[i * 3 + 1];
        p[2] = fg[i * 3];
        p[3] = a32[i];
    }
    Ok(o)
}
