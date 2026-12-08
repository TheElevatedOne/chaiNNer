//! OpenCV 4.8's `cv::inpaint` for 8-bit 1- and 3-channel images: fast marching
//! with Telea's or the Navier-Stokes based weighting, quirks included.

use std::collections::BTreeMap;

const KNOWN: u8 = 0;
const BAND: u8 = 1;
const INSIDE: u8 = 2;
const CHANGE: u8 = 3;

/// `CvPriorityQueueFloat`: sorted by T, FIFO among equal T.
#[derive(Default)]
struct Queue {
    map: BTreeMap<(u32, u64), (usize, usize)>,
    seq: u64,
}

fn key(t: f32) -> u32 {
    let b = t.to_bits();
    if b >> 31 == 1 { !b } else { b | 1 << 31 }
}

impl Queue {
    fn push(&mut self, i: usize, j: usize, t: f32) {
        self.seq += 1;
        self.map.insert((key(t), self.seq), (i, j));
    }
    fn pop(&mut self) -> Option<(usize, usize)> {
        self.map.pop_first().map(|(_, v)| v)
    }
}

struct Grid<T> {
    w: usize,
    d: Vec<T>,
}

impl<T: Copy> Grid<T> {
    fn new(w: usize, h: usize, v: T) -> Self {
        Grid { w, d: vec![v; w * h] }
    }
    #[inline]
    fn g(&self, i: usize, j: usize) -> T {
        self.d[i * self.w + j]
    }
    #[inline]
    fn s(&mut self, i: usize, j: usize, v: T) {
        self.d[i * self.w + j] = v;
    }
}

fn min4(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let a = if a < b { a } else { b };
    let c = if c < d { c } else { d };
    if a < c { a } else { c }
}

fn solve(i1: usize, j1: usize, i2: usize, j2: usize, f: &Grid<u8>, t: &Grid<f32>) -> f32 {
    let (a11, a22) = (t.g(i1, j1) as f64, t.g(i2, j2) as f64);
    let m12 = a11.min(a22);
    let sol = if f.g(i1, j1) != INSIDE {
        if f.g(i2, j2) != INSIDE {
            if (a11 - a22).abs() >= 1.0 { 1.0 + m12 } else { (a11 + a22 + (2.0 - (a11 - a22) * (a11 - a22)).sqrt()) * 0.5 }
        } else {
            1.0 + a11
        }
    } else if f.g(i2, j2) != INSIDE {
        1.0 + a22
    } else {
        1.0 + m12
    };
    sol as f32
}

fn neighbors(ii: usize, jj: usize) -> [(isize, isize); 4] {
    let (ii, jj) = (ii as isize, jj as isize);
    [(ii - 1, jj), (ii, jj - 1), (ii + 1, jj), (ii, jj + 1)]
}

fn dist(i: usize, j: usize, f: &Grid<u8>, t: &Grid<f32>) -> f32 {
    min4(solve(i - 1, j, i, j - 1, f, t), solve(i + 1, j, i, j - 1, f, t), solve(i - 1, j, i, j + 1, f, t), solve(i + 1, j, i, j + 1, f, t))
}

fn calc_fmm(f: &mut Grid<u8>, t: &mut Grid<f32>, heap: &mut Queue, rows: usize, cols: usize) {
    while let Some((ii, jj)) = heap.pop() {
        f.s(ii, jj, CHANGE);
        for (i, j) in neighbors(ii, jj) {
            if i <= 0 || j <= 0 || i > rows as isize || j > cols as isize {
                continue;
            }
            let (i, j) = (i as usize, j as usize);
            if f.g(i, j) == INSIDE {
                let d = dist(i, j, f, t);
                t.s(i, j, d);
                f.s(i, j, BAND);
                heap.push(i, j, d);
            }
        }
    }
    for k in 0..f.d.len() {
        if f.d[k] == CHANGE {
            f.d[k] = KNOWN;
            t.d[k] = -t.d[k];
        }
    }
}

fn dilate(src: &Grid<u8>, rows: usize, cols: usize, r: isize, cross: bool) -> Grid<u8> {
    let mut o = Grid::new(cols, rows, 0u8);
    for i in 0..rows as isize {
        for j in 0..cols as isize {
            let mut m = 0;
            for di in -r..=r {
                for dj in -r..=r {
                    if cross && di != 0 && dj != 0 {
                        continue;
                    }
                    let (y, x) = (i + di, j + dj);
                    if y >= 0 && x >= 0 && y < rows as isize && x < cols as isize {
                        m = m.max(src.g(y as usize, x as usize));
                    }
                }
            }
            o.s(i as usize, j as usize, m);
        }
    }
    o
}

fn clear_border(g: &mut Grid<u8>, rows: usize, cols: usize) {
    for j in 0..cols {
        g.s(0, j, 0);
        g.s(rows - 1, j, 0);
    }
    for i in 0..rows {
        g.s(i, 0, 0);
        g.s(i, cols - 1, 0);
    }
}

fn sat(v: f64) -> u8 {
    v.round_ties_even().clamp(0.0, 255.0) as u8
}

/// `cv2.inpaint(img, mask, radius, flags)`; `data` is h×w×c (c = 1 or 3),
/// `mask` h×w (non-zero = inpaint).
pub fn inpaint(data: &[u8], mask: &[u8], w: usize, h: usize, c: usize, radius: f64, telea: bool) -> Vec<u8> {
    let mut out = data.to_vec();
    let range = (radius.round_ties_even() as i64).clamp(1, 100) as isize;
    let (rows, cols) = (h + 2, w + 2);
    let mut m = Grid::new(cols, rows, KNOWN);
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] != 0 {
                m.s(y + 1, x + 1, INSIDE);
            }
        }
    }
    clear_border(&mut m, rows, cols);
    let mut t = Grid::new(cols, rows, 1.0e6f32);
    let mut band = dilate(&m, rows, cols, 1, true);
    if !band.d.iter().any(|v| *v != 0) {
        return out;
    }
    for k in 0..band.d.len() {
        band.d[k] = band.d[k].saturating_sub(m.d[k]);
    }
    clear_border(&mut band, rows, cols);
    let mut heap = Queue::default();
    for i in 0..rows {
        for j in 0..cols {
            if band.g(i, j) != 0 {
                heap.push(i, j, 0.0);
            }
        }
    }
    let mut f = m;
    for k in 0..f.d.len() {
        if band.d[k] != 0 {
            f.d[k] = BAND;
            t.d[k] = 0.0;
        }
        if f.d[k] == INSIDE {
            // f was the mask: INSIDE stays where the mask is set
        }
    }
    if telea {
        let mut o = dilate(&f_mask(&f), rows, cols, range, false);
        let fm = f_mask(&f);
        for k in 0..o.d.len() {
            o.d[k] = o.d[k].saturating_sub(fm.d[k]);
        }
        let mut oq = Queue::default();
        for i in 0..rows {
            for j in 0..cols {
                if band.g(i, j) != 0 {
                    oq.push(i, j, 0.0);
                }
            }
        }
        for k in 0..o.d.len() {
            o.d[k] = o.d[k].saturating_sub(band.d[k]);
        }
        clear_border(&mut o, rows, cols);
        calc_fmm(&mut o, &mut t, &mut oq, rows, cols);
    }
    let row = w * c;
    let px = |o: &[u8], y: usize, x: usize, ch: usize| o[y * row + x * c + ch] as f32;
    while let Some((ii, jj)) = heap.pop() {
        f.s(ii, jj, KNOWN);
        for (i, j) in neighbors(ii, jj) {
            if i <= 0 || j <= 0 || i > rows as isize - 1 || j > cols as isize - 1 {
                continue;
            }
            let (i, j) = (i as usize, j as usize);
            if f.g(i, j) != INSIDE {
                continue;
            }
            let d = dist(i, j, &f, &t);
            t.s(i, j, d);
            let tg = |a: usize, b: usize| t.g(a, b);
            let ins = |a: usize, b: usize| f.g(a, b) == INSIDE;
            let mut grad_t = (0f32, 0f32);
            if telea {
                grad_t.0 = match (!ins(i, j + 1), !ins(i, j - 1)) {
                    (true, true) => (tg(i, j + 1) - tg(i, j - 1)) * 0.5,
                    (true, false) => tg(i, j + 1) - tg(i, j),
                    (false, true) => tg(i, j) - tg(i, j - 1),
                    _ => 0.0,
                };
                grad_t.1 = match (!ins(i + 1, j), !ins(i - 1, j)) {
                    (true, true) => (tg(i + 1, j) - tg(i - 1, j)) * 0.5,
                    (true, false) => tg(i + 1, j) - tg(i, j),
                    (false, true) => tg(i, j) - tg(i - 1, j),
                    _ => 0.0,
                };
            }
            let mut ia = [0f32; 3];
            let mut jx = [0f32; 3];
            let mut jy = [0f32; 3];
            let mut s = [1.0e-20f32; 3];
            let (ii_, jj_) = (i as isize, j as isize);
            for k in ii_ - range..=ii_ + range {
                let km = (k - 1 + (k == 1) as isize) as usize;
                let kp = k - 1 - (k == rows as isize - 2) as isize;
                for l in jj_ - range..=jj_ + range {
                    let lm = (l - 1 + (l == 1) as isize) as usize;
                    let lp = l - 1 - (l == cols as isize - 2) as isize;
                    if !(k > 0 && l > 0 && k < rows as isize - 1 && l < cols as isize - 1) {
                        continue;
                    }
                    let (ku, lu) = (k as usize, l as usize);
                    if ins(ku, lu) || (l - jj_) * (l - jj_) + (k - ii_) * (k - ii_) > range * range {
                        continue;
                    }
                    let kp = kp as usize;
                    let lp = lp as usize;
                    for ch in 0..c {
                        let p = |y: usize, x: usize| px(&out, y, x, ch);
                        if telea {
                            let (ry, rx) = ((ii_ - k) as f32, (jj_ - l) as f32);
                            let vl = rx * rx + ry * ry;
                            let dst = if c == 3 { (1.0 / (vl as f64 * (vl as f64).sqrt())) as f32 } else { (1.0 / (vl * vl.sqrt()) as f64) as f32 };
                            let lev = (1.0 / (1.0 + (t.g(ku, lu) - t.g(i, j)).abs()) as f64) as f32;
                            let mut dir = rx * grad_t.0 + ry * grad_t.1;
                            if (dir.abs() as f64) <= 0.01 {
                                dir = 0.000001;
                            }
                            let wt = (dst * lev * dir).abs();
                            let gx = match (!ins(ku, lu + 1), !ins(ku, lu - 1)) {
                                (true, true) => (p(km, lp + 1) - p(km, lm - 1)) * 2.0,
                                (true, false) => p(km, lp + 1) - p(km, lm),
                                (false, true) => p(km, lp) - p(km, lm - 1),
                                _ => 0.0,
                            };
                            let gy = match (!ins(ku + 1, lu), !ins(ku - 1, lu)) {
                                (true, true) => (p(kp + 1, lm) - p(km - 1, lm)) * 2.0,
                                (true, false) => p(kp + 1, lm) - p(km, lm),
                                (false, true) => p(kp, lm) - p(km - 1, lm),
                                _ => 0.0,
                            };
                            ia[ch] += wt * p(km, lm);
                            jx[ch] -= wt * (gx * rx);
                            jy[ch] -= wt * (gy * ry);
                            s[ch] += wt;
                        } else {
                            let (ry, rx) = if c == 3 { ((k - ii_) as f32, (l - jj_) as f32) } else { ((ii_ - k) as f32, (jj_ - l) as f32) };
                            let vl = rx * rx + ry * ry;
                            let dst = 1.0 / (vl * vl + 1.0);
                            let a = |y: usize, x: usize, y2: usize, x2: usize| (p(y, x) as i32 - p(y2, x2) as i32).abs() as f32;
                            let mut gx = match (!ins(ku + 1, lu), !ins(ku - 1, lu)) {
                                (true, true) => a(kp + 1, lm, kp, lm) + a(kp, lm, km - 1, lm),
                                (true, false) => a(kp + 1, lm, kp, lm) * 2.0,
                                (false, true) => a(kp, lm, km - 1, lm) * 2.0,
                                _ => 0.0,
                            };
                            let gy = match (!ins(ku, lu + 1), !ins(ku, lu - 1)) {
                                (true, true) => a(km, lp + 1, km, lm) + a(km, lm, km, lm - 1),
                                (true, false) => a(km, lp + 1, km, lm) * 2.0,
                                (false, true) => a(km, lm, km, lm - 1) * 2.0,
                                _ => 0.0,
                            };
                            gx = -gx;
                            let mut dir = rx * gx + ry * gy;
                            if (dir.abs() as f64) <= 0.01 {
                                dir = 0.000001;
                            } else {
                                dir = (dir / (vl * (gx * gx + gy * gy)).sqrt()).abs();
                            }
                            let wt = dst * dir;
                            ia[ch] += wt * p(km, lm);
                            s[ch] += wt;
                        }
                    }
                }
            }
            for ch in 0..c {
                let v = if telea {
                    (ia[ch] / s[ch] + (jx[ch] + jy[ch]) / ((jx[ch] * jx[ch] + jy[ch] * jy[ch]).sqrt() + 1.0e-20) + 0.5) as f64
                } else {
                    ia[ch] as f64 / s[ch] as f64
                };
                out[(i - 1) * row + (j - 1) * c + ch] = sat(v);
            }
            f.s(i, j, BAND);
            heap.push(i, j, d);
        }
    }
    out
}

/// The INSIDE pixels of `f` as a mask with value INSIDE (the original `mask`).
fn f_mask(f: &Grid<u8>) -> Grid<u8> {
    Grid { w: f.w, d: f.d.iter().map(|v| if *v == INSIDE { INSIDE } else { 0 }).collect() }
}
