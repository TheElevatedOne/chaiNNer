//! chaiNNer's `nodes/impl/blend.py` (float32 arithmetic in the same order as NumPy).

use crate::image::Image;

/// Whether the mode always gives values in 0..1 (`blend_mode_normalized`).
fn normalized(mode: i64) -> bool {
    matches!(mode, 0 | 1 | 2 | 3 | 9 | 10 | 11 | 12 | 13 | 16 | 17 | 18 | 21)
}

fn color_burn(a: f32, b: f32) -> f32 {
    if a == 0.0 { 0.0 } else { (1.0 - ((1.0 - b) / a.max(0.0001))).max(0.0) }
}

fn color_dodge(a: f32, b: f32) -> f32 {
    if a == 1.0 { 1.0 } else { (b / (1.0 - a).max(0.0001)).min(1.0) }
}

fn u8r(v: f32) -> u8 {
    (v * 255.0).round_ties_even().clamp(0.0, 255.0) as u8
}

/// One blend mode (BlendMode values) for overlay `a` on base `b`.
pub fn apply(mode: i64, a: f32, b: f32) -> f32 {
    match mode {
        0 => a,
        1 => a * b,
        2 => a.min(b),
        3 => a.max(b),
        4 => a + b,
        5 => color_burn(a, b),
        6 => color_dodge(a, b),
        7 => if a == 1.0 { 1.0 } else { (b * b / (1.0 - a).max(0.0001)).min(1.0) },
        8 => if b == 1.0 { 1.0 } else { (a * a / (1.0 - b).max(0.0001)).min(1.0) },
        9 => if b < 0.5 { 2.0 * b * a } else { 1.0 - 2.0 * (1.0 - b) * (1.0 - a) },
        10 => (a - b).abs(),
        11 => 1.0 - ((1.0 - b) - a).abs(),
        12 => a + b - (a * b),
        13 => (u8r(a) ^ u8r(b)) as f32 / 255.0,
        14 => b - a,
        15 => b / a.max(0.0001),
        16 => a * (1.0 - b) + b * (1.0 - a),
        17 => {
            if a <= 0.5 { 2.0 * b * a + (b * b) * (1.0 - 2.0 * a) } else { b.sqrt() * (2.0 * a - 1.0) + 2.0 * b * (1.0 - a) }
        }
        18 => if a <= 0.5 { 2.0 * a * b } else { 1.0 - 2.0 * (1.0 - a) * (1.0 - b) },
        19 => if a <= 0.5 { color_burn(2.0 * a, b) } else { color_dodge(2.0 * (a - 0.5), b) },
        20 => b + 2.0 * a - 1.0,
        21 => {
            let x = 2.0 * a;
            let y = x - 1.0;
            if b < y { y } else if b > x { x } else { b }
        }
        _ => a + b - 1.0,
    }
}

fn blend_px(mode: i64, o: &Image, b: &Image) -> Image {
    let mut r = o.clone();
    for (x, y) in r.data.iter_mut().zip(&b.data) {
        *x = apply(mode, *x, *y);
    }
    r
}

/// `blend_images(overlay, base, mode)`: same-size images, result has max channels.
pub fn blend_images(overlay: &Image, base: &Image, mode: i64) -> Image {
    let (oc, bc) = (overlay.channels, base.channels);
    let tc = oc.max(bc);
    let clip = !normalized(mode);
    if tc == 4 && bc < 4 {
        let base = base.with_channels(3);
        let o_rgb = overlay.with_channels(3);
        let blend = blend_px(mode, &o_rgb, &base);
        let mut f = blend.clone();
        for (i, p) in f.data.chunks_mut(3).enumerate() {
            let oa = overlay.data[i * 4 + 3];
            for k in 0..3 {
                let v = oa * p[k] + (1.0 - oa) * base.data[i * 3 + k];
                p[k] = if clip { v.clamp(0.0, 1.0) } else { v };
            }
        }
        return f.with_channels(4);
    }
    let overlay = overlay.with_channels(tc);
    let base = base.with_channels(tc);
    if tc != 4 {
        let r = blend_px(mode, &overlay, &base);
        return if clip { r.clip() } else { r };
    }
    let mut r = overlay.clone();
    for (i, p) in r.data.chunks_mut(4).enumerate() {
        let o = &overlay.data[i * 4..i * 4 + 4];
        let b = &base.data[i * 4..i * 4 + 4];
        let (oa, ba) = (o[3], b[3]);
        let fa = 1.0 - (1.0 - oa) * (1.0 - ba);
        let bs = oa * ba;
        let os = oa - bs;
        let bst = ba - bs;
        for k in 0..3 {
            let v = os * o[k] + bst * b[k] + bs * apply(mode, o[k], b[k]);
            p[k] = (v / fa.max(0.0001)).clamp(0.0, 1.0);
        }
        p[3] = if clip { fa.clamp(0.0, 1.0) } else { fa };
    }
    r
}
