//! OpenCV 4.8's float `COLOR_BGR2Lab` (3D LUT with trilinear interpolation)
//! and `COLOR_Lab2BGR` (spline gamma; SIMD blocks of 8 pixels per row use
//! reciprocal multiplies, the row tail uses divisions).

use std::sync::OnceLock;

const SRGB2XYZ: [u64; 9] = [
    0x3fda65a14488c60d, 0x3fd6e297396d0918, 0x3fc71819d2391d58, 0x3fcb38cda6e75ff6, 0x3fe6e297396d0918, 0x3fb279aae6c8f755,
    0x3f93cc4ac6cdaf4b, 0x3fbe836eb4e98138, 0x3fee68427418d691,
];
const XYZ2SRGB: [u64; 9] = [
    0x4009ec804102ff8f, 0xbff8982a9930be0e, 0xbfdfe7ff583a53b9, 0xbfef042528ae74f3, 0x3ffe040f23897204, 0x3fa546d3f9e7b80b,
    0x3fac7de5082cf52c, 0xbfca1e14bdfd2631, 0x3ff0eabef06b3786,
];
const D65: [u64; 3] = [0x3fee6a22b3892ee8, 0x3ff0000000000000, 0x3ff16b8950763a19];

const LUT_SHIFT: u32 = 5;
const DIM: usize = (1 << LUT_SHIFT) + 1;
const BASE_SHIFT: u32 = 14;
const BASE: i32 = 1 << BASE_SHIFT;
const TRI_SHIFT: u32 = 8 - LUT_SHIFT + 1;
const TRI: usize = 1 << TRI_SHIFT;
const GAMMA_TAB: usize = 1024;

fn d(x: u64) -> f64 {
    f64::from_bits(x)
}

fn apply_gamma(x: f32) -> f32 {
    let x = x as f64;
    (if x <= 809.0 / 20000.0 { x / (323.0 / 25.0) } else { ((x + 11.0 / 200.0) / (1.0 + 11.0 / 200.0)).powf(12.0 / 5.0) }) as f32
}

fn apply_inv_gamma(x: f32) -> f32 {
    let x = x as f64;
    (if x <= 7827.0 / 2500000.0 { x * (323.0 / 25.0) } else { x.powf(1.0 / (12.0 / 5.0)) * (1.0 + 11.0 / 200.0) - 11.0 / 200.0 }) as f32
}

/// `splineBuild` in float arithmetic.
fn spline_build(f: &[f32], n: usize) -> Vec<f32> {
    let mut tab = vec![0f32; n * 4];
    for i in 1..n {
        let t = (f[i + 1] - f[i] * 2.0 + f[i - 1]) * 3.0;
        let l = 1.0 / (4.0 - tab[(i - 1) * 4]);
        tab[i * 4] = l;
        tab[i * 4 + 1] = (t - tab[(i - 1) * 4 + 1]) * l;
    }
    let mut cn = 0f32;
    for j in 0..n {
        let i = n - j - 1;
        let c = tab[i * 4 + 1] - tab[i * 4] * cn;
        let b = f[i + 1] - f[i] - (cn + c * 2.0) / 3.0;
        let dd = (cn - c) / 3.0;
        tab[i * 4] = f[i];
        tab[i * 4 + 1] = b;
        tab[i * 4 + 2] = c;
        tab[i * 4 + 3] = dd;
        cn = c;
    }
    tab
}

fn spline(x: f32, tab: &[f32], n: usize) -> f32 {
    let ix = (x as i32).clamp(0, n as i32 - 1) as usize;
    let x = x - ix as f32;
    let t = &tab[ix * 4..];
    ((t[3] * x + t[2]) * x + t[1]) * x + t[0]
}

struct Tabs {
    lut: Vec<i16>,
    tri: Vec<i16>,
    inv_gamma: Vec<f32>,
    inv_coeffs: [f32; 9],
}

fn tabs() -> &'static Tabs {
    static T: OnceLock<Tabs> = OnceLock::new();
    T.get_or_init(|| {
        let lthresh = 216f32 / 24389.0;
        let lscale = 841f32 / 108.0;
        let lbias = 16f32 / 116.0;
        let scale_white = [1.0 / d(D65[0]), 1.0, 1.0 / d(D65[2])];
        let mut s = [0f32; 9];
        for i in 0..3 {
            s[i * 3] = (d(SRGB2XYZ[i * 3 + 2]) * scale_white[i]) as f32;
            s[i * 3 + 1] = (d(SRGB2XYZ[i * 3 + 1]) * scale_white[i]) as f32;
            s[i * 3 + 2] = (d(SRGB2XYZ[i * 3]) * scale_white[i]) as f32;
        }
        let lld = (DIM - 1) as f32;
        let f9033 = 24389f32 / 27.0;
        let lbase = BASE as f32;
        let f = |x: f32| if x > lthresh { (x as f64).cbrt() as f32 } else { x.mul_add(lscale, lbias) };
        let mut prev = vec![0i16; DIM * DIM * DIM * 3];
        for p in 0..DIM {
            for q in 0..DIM {
                for r in 0..DIM {
                    let idx = p * 3 + q * DIM * 3 + r * DIM * DIM * 3;
                    let (rr, gg, bb) = (apply_gamma(p as f32 / lld), apply_gamma(q as f32 / lld), apply_gamma(r as f32 / lld));
                    let x = rr * s[0] + gg * s[1] + bb * s[2];
                    let y = rr * s[3] + gg * s[4] + bb * s[5];
                    let z = rr * s[6] + gg * s[7] + bb * s[8];
                    let (fx, fy, fz) = (f(x), f(y), f(z));
                    let l = if y > lthresh { 116.0 * fy - 16.0 } else { f9033 * y };
                    let a = 500.0 * (fx - fy);
                    let b = 200.0 * (fy - fz);
                    prev[idx] = (lbase * l / 100.0).round_ties_even() as i16;
                    prev[idx + 1] = (lbase * (a + 128.0) / 256.0).round_ties_even() as i16;
                    prev[idx + 2] = (lbase * (b + 128.0) / 256.0).round_ties_even() as i16;
                }
            }
        }
        let mut lut = vec![0i16; DIM * DIM * DIM * 3 * 8];
        for p in 0..DIM {
            for q in 0..DIM {
                for r in 0..DIM {
                    for p_ in 0..2 {
                        for q_ in 0..2 {
                            for r_ in 0..2 {
                                let old = (p + p_).min(DIM - 1) * 3 + (q + q_).min(DIM - 1) * DIM * 3 + (r + r_).min(DIM - 1) * DIM * DIM * 3;
                                let new = p * 24 + q * DIM * 24 + r * DIM * DIM * 24 + 4 * p_ + 2 * q_ + r_;
                                lut[new] = prev[old];
                                lut[new + 8] = prev[old + 1];
                                lut[new + 16] = prev[old + 2];
                            }
                        }
                    }
                }
            }
        }
        let mut tri = vec![0i16; TRI * TRI * TRI * 8];
        for p in 0..TRI {
            let pp = TRI - p;
            for q in 0..TRI {
                let qq = TRI - q;
                for r in 0..TRI {
                    let rr = TRI - r;
                    let w = &mut tri[8 * p + 8 * TRI * q + 8 * TRI * TRI * r..][..8];
                    let v = [pp * qq * rr, pp * qq * r, pp * q * rr, pp * q * r, p * qq * rr, p * qq * r, p * q * rr, p * q * r];
                    for k in 0..8 {
                        w[k] = v[k] as i16;
                    }
                }
            }
        }
        let ig: Vec<f32> = (0..=GAMMA_TAB).map(|i| apply_inv_gamma((1.0 / GAMMA_TAB as f32) * i as f32)).collect();
        let inv_gamma = spline_build(&ig, GAMMA_TAB);
        let mut inv_coeffs = [0f32; 9];
        for i in 0..3 {
            let wp = d(D65[i]);
            inv_coeffs[i + 6] = (d(XYZ2SRGB[i]) * wp) as f32;
            inv_coeffs[i + 3] = (d(XYZ2SRGB[i + 3]) * wp) as f32;
            inv_coeffs[i] = (d(XYZ2SRGB[i + 6]) * wp) as f32;
        }
        Tabs { lut, tri, inv_gamma, inv_coeffs }
    })
}

/// One BGR pixel (float, any range) to OpenCV float Lab.
pub fn bgr_to_lab(px: &[f32]) -> [f32; 3] {
    let t = tabs();
    let c: [i32; 3] = std::array::from_fn(|k| (px[k].clamp(0.0, 1.0) * BASE as f32).round_ties_even() as i32);
    let sh = BASE_SHIFT - LUT_SHIFT;
    let base = &t.lut[3 * 8 * (c[0] >> sh) as usize + 3 * 8 * DIM * (c[1] >> sh) as usize + 3 * 8 * DIM * DIM * (c[2] >> sh) as usize..];
    let mask = (1 << TRI_SHIFT) - 1;
    let fr: [usize; 3] = std::array::from_fn(|k| ((c[k] >> (BASE_SHIFT - 9)) & mask) as usize);
    let w = &t.tri[8 * fr[0] + 8 * TRI * fr[1] + 8 * TRI * TRI * fr[2]..][..8];
    let mut out = [0i32; 3];
    for (ch, o) in out.iter_mut().enumerate() {
        let s: i32 = (0..8).map(|i| base[i + 8 * ch] as i32 * w[i] as i32).sum();
        *o = (s + (1 << (TRI_SHIFT * 3 - 1))) >> (TRI_SHIFT * 3);
    }
    let l = out[0] as f32 * 1.0 / BASE as f32 * 100.0;
    let a = out[1] as f32 * 1.0 / BASE as f32 * 256.0 - 128.0;
    let b = out[2] as f32 * 1.0 / BASE as f32 * 256.0 - 128.0;
    [l, a, b]
}

/// One Lab pixel to BGR; `simd` selects OpenCV's vectorized arithmetic,
/// used for pixels in the row's leading multiple-of-8 blocks.
pub fn lab_to_bgr(px: &[f32], simd: bool) -> [f32; 3] {
    let t = tabs();
    let c = &t.inv_coeffs;
    let (li, ai, bi) = (px[0], px[1], px[2]);
    let fthresh = 6f32 / 29.0;
    let c16_116 = 16.0f32 / 116.0;
    let (x, y, z);
    if simd {
        let ylo = li * (1.0f32 / 903.3);
        let fylo = 7.787f32 * ylo + c16_116;
        let fyhi = (li + 16.0) * (1.0f32 / 116.0);
        let yhi = fyhi * fyhi * fyhi;
        let (yy, fy) = if li <= 8.0 { (ylo, fylo) } else { (yhi, fyhi) };
        let g = |f: f32| if f <= fthresh { (f - c16_116) * (1.0f32 / 7.787) } else { f * f * f };
        x = g(ai * (1.0f32 / 500.0) + fy);
        z = g(bi * (-1.0f32 / 200.0) + fy);
        y = yy;
    } else {
        let (yy, fy) = if li <= 8.0 {
            let yy = li / 903.3f32;
            (yy, 7.787f32 * yy + c16_116)
        } else {
            let fy = (li + 16.0) / 116.0f32;
            (fy * fy * fy, fy)
        };
        let g = |f: f32| if f <= fthresh { (f - c16_116) / 7.787f32 } else { f * f * f };
        x = g(ai / 500.0 + fy);
        z = g(fy - bi / 200.0);
        y = yy;
    }
    let mix = |k: usize| if simd { c[k] * x + (c[k + 1] * y + c[k + 2] * z) } else { c[k] * x + c[k + 1] * y + c[k + 2] * z };
    let g = |v: f32| spline(v.clamp(0.0, 1.0) * GAMMA_TAB as f32, &t.inv_gamma, GAMMA_TAB);
    [g(mix(0)), g(mix(3)), g(mix(6))]
}

/// Whether column `x` of a row of `width` pixels is in OpenCV's SIMD blocks.
pub fn simd_col(x: usize, width: usize) -> bool {
    x < width / 8 * 8
}

/// `cv2.cvtColor(img, COLOR_Lab2BGR)` on a 3-channel float image (row-major).
pub fn lab_to_bgr_image(data: &[f32], width: usize) -> Vec<f32> {
    let mut out = vec![0f32; data.len()];
    for (row, orow) in data.chunks(width * 3).zip(out.chunks_mut(width * 3)) {
        for x in 0..width {
            orow[x * 3..x * 3 + 3].copy_from_slice(&lab_to_bgr(&row[x * 3..x * 3 + 3], simd_col(x, width)));
        }
    }
    out
}
