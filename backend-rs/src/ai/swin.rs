//! Swin Transformer building blocks shared by SwinIR, HAT, DAT, DRCT, ...

use anyhow::Result;
use burn::tensor::activation::softmax;
use burn::tensor::{Int, Tensor, TensorCreationOptions, TensorData};

use super::model::Params;
use super::nn;

/// (B, H, W, C) -> (nW*B, hs*ws, C) for rectangular windows.
pub fn partition_rect(x: Tensor<4>, hs: usize, ws: usize) -> Tensor<3> {
    let [b, h, w, c] = x.dims();
    x.reshape([b, h / hs, hs, w / ws, ws, c]).permute([0, 1, 3, 2, 4, 5]).reshape([b * (h / hs) * (w / ws), hs * ws, c])
}

/// (nW*B, hs*ws, C) -> (B, H, W, C)
pub fn reverse_rect(x: Tensor<3>, hs: usize, ws: usize, h: usize, w: usize) -> Tensor<4> {
    let [n, _, c] = x.dims();
    let b = n / ((h / hs) * (w / ws));
    x.reshape([b, h / hs, w / ws, hs, ws, c]).permute([0, 1, 3, 2, 4, 5]).reshape([b, h, w, c])
}

/// (B, H, W, C) -> (nW*B, ws*ws, C)
pub fn window_partition(x: Tensor<4>, ws: usize) -> Tensor<3> {
    let [b, h, w, c] = x.dims();
    x.reshape([b, h / ws, ws, w / ws, ws, c]).permute([0, 1, 3, 2, 4, 5]).reshape([b * (h / ws) * (w / ws), ws * ws, c])
}

/// (nW*B, ws*ws, C) -> (B, H, W, C)
pub fn window_reverse(x: Tensor<3>, ws: usize, h: usize, w: usize) -> Tensor<4> {
    let [n, _, c] = x.dims();
    let b = n / ((h / ws) * (w / ws));
    x.reshape([b, h / ws, w / ws, ws, ws, c]).permute([0, 1, 3, 2, 4, 5]).reshape([b, h, w, c])
}

/// `torch.roll(x, shifts=(s, s), dims=(1, 2))` on (B, H, W, C); s may be negative.
pub fn roll_hw(x: Tensor<4>, sh: isize, sw: isize) -> Tensor<4> {
    let [b, h, w, c] = x.dims();
    let mut x = x;
    let sh = sh.rem_euclid(h as isize) as usize;
    if sh != 0 {
        let a = x.clone().slice([0..b, h - sh..h, 0..w, 0..c]);
        let r = x.slice([0..b, 0..h - sh, 0..w, 0..c]);
        x = Tensor::cat(vec![a, r], 1);
    }
    let sw = sw.rem_euclid(w as isize) as usize;
    if sw != 0 {
        let a = x.clone().slice([0..b, 0..h, w - sw..w, 0..c]);
        let r = x.slice([0..b, 0..h, 0..w - sw, 0..c]);
        x = Tensor::cat(vec![a, r], 2);
    }
    x
}

/// `calculate_mask(x_size)`: (nW, N, N) with 0 / -100.
pub fn shift_mask(h: usize, w: usize, ws: usize, shift: usize, like: &Tensor<3>) -> Tensor<3> {
    shift_mask_rect(h, w, ws, ws, shift, shift, like)
}

/// Shifted-window mask for (hs x ws) windows shifted by (sh, sw).
pub fn shift_mask_rect(h: usize, w: usize, hs: usize, ws: usize, sh: usize, sw: usize, like: &Tensor<3>) -> Tensor<3> {
    let band = |i: usize, n: usize, win: usize, s: usize| if i + win < n { 0 } else if i + s < n { 1 } else { 2 };
    let ids: Vec<f32> = (0..h * w).map(|i| (band(i / w, h, hs, sh) * 3 + band(i % w, w, ws, sw)) as f32).collect();
    let (nh, nw, n) = (h / hs, w / ws, hs * ws);
    let mut out = vec![0f32; nh * nw * n * n];
    for wy in 0..nh {
        for wx in 0..nw {
            let win: Vec<f32> = (0..n).map(|i| ids[(wy * hs + i / ws) * w + wx * ws + i % ws]).collect();
            let base = (wy * nw + wx) * n * n;
            for i in 0..n {
                for j in 0..n {
                    out[base + i * n + j] = if win[j] - win[i] != 0.0 { -100.0 } else { 0.0 };
                }
            }
        }
    }
    host(out, [nh * nw, n, n], like)
}

pub fn host<const D: usize>(v: Vec<f32>, shape: [usize; D], like: &Tensor<3>) -> Tensor<D> {
    Tensor::<D>::from_data(TensorData::new(v, shape), TensorCreationOptions::new(like.device()).with_dtype(like.dtype()))
}

/// (N, heads) bias values for every relative offset -> (heads, N, N) via `index`.
pub fn gather_bias(pos: Tensor<2>, index: &[i64], n: usize) -> Tensor<3> {
    rel_bias(pos, index, n)
}

/// Swin's `relative_position_index` for a (wh, ww) window.
pub fn rel_index(wh: usize, ww: usize) -> Vec<i64> {
    let n = wh * ww;
    let mut idx = vec![0i64; n * n];
    for i in 0..n {
        for j in 0..n {
            let dy = (i / ww) as i64 - (j / ww) as i64 + wh as i64 - 1;
            let dx = (i % ww) as i64 - (j % ww) as i64 + ww as i64 - 1;
            idx[i * n + j] = dy * (2 * ww as i64 - 1) + dx;
        }
    }
    idx
}

/// `relative_position_bias_table[index]` -> (nH, N, N)
pub fn rel_bias(table: Tensor<2>, index: &[i64], n: usize) -> Tensor<3> {
    let heads = table.dims()[1];
    let idx = Tensor::<1, Int>::from_data(TensorData::new(index.to_vec(), [index.len()]), &table.device());
    table.select(0, idx).reshape([n, n, heads]).permute([2, 0, 1])
}

/// (B_, N, C) -> q, k, v as (B_, heads, N, hd); q is not scaled.
pub fn qkv(p: &Params, name: &str, x: Tensor<3>, heads: usize) -> Result<[Tensor<4>; 3]> {
    let [b, n, c] = x.dims();
    let t = nn::linear(p, name, x)?.reshape([b, n, 3, heads, c / heads]).permute([2, 0, 3, 1, 4]);
    let get = |i: usize| t.clone().slice([i..i + 1, 0..b, 0..heads, 0..n, 0..c / heads]).reshape([b, heads, n, c / heads]);
    Ok([get(0), get(1), get(2)])
}

/// Softmax attention with an additive (heads, N, N) bias and optional
/// (nW, N, N) mask; returns (B_, N, C).
pub fn attend(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, scale: f64, bias: Option<Tensor<3>>, mask: Option<&Tensor<3>>) -> Tensor<3> {
    let [b, heads, n, hd] = q.dims();
    let m = k.dims()[2];
    let mut attn = (q * scale).matmul(k.swap_dims(2, 3));
    if let Some(bias) = bias {
        attn = attn + bias.unsqueeze_dim(0);
    }
    if let Some(mask) = mask {
        let nw = mask.dims()[0];
        attn = (attn.reshape([b / nw, nw, heads, n, m]) + mask.clone().unsqueeze_dim::<4>(1).unsqueeze_dim(0)).reshape([b, heads, n, m]);
    }
    let attn = softmax(attn, 3);
    attn.matmul(v).swap_dims(1, 2).reshape([b, n, heads * hd])
}

/// Swin `WindowAttention.forward`.
pub fn window_attention(p: &Params, pre: &str, x: Tensor<3>, heads: usize, ws: usize, mask: Option<&Tensor<3>>) -> Result<Tensor<3>> {
    let c = x.dims()[2];
    let [q, k, v] = qkv(p, &format!("{pre}.qkv"), x, heads)?;
    let table = p.get::<2>(&format!("{pre}.relative_position_bias_table"))?;
    let bias = rel_bias(table, &rel_index(ws, ws), ws * ws);
    let scale = ((c / heads) as f64).powf(-0.5);
    nn::linear(p, &format!("{pre}.proj"), attend(q, k, v, scale, Some(bias), mask))
}

/// `Mlp`: fc1 -> GELU -> fc2.
pub fn mlp(p: &Params, pre: &str, x: Tensor<3>) -> Result<Tensor<3>> {
    let h = nn::gelu(nn::linear(p, &format!("{pre}.fc1"), x)?);
    nn::linear(p, &format!("{pre}.fc2"), h)
}

/// NCHW -> (B, HW, C)
pub fn to_tokens(x: Tensor<4>) -> Tensor<3> {
    let [b, c, h, w] = x.dims();
    x.reshape([b, c, h * w]).swap_dims(1, 2)
}

/// (B, HW, C) -> NCHW
pub fn from_tokens(x: Tensor<3>, h: usize, w: usize) -> Tensor<4> {
    let [b, _, c] = x.dims();
    x.swap_dims(1, 2).reshape([b, c, h, w])
}

/// Standard shifted-window Swin block (`SwinTransformerBlock.forward`).
#[allow(clippy::too_many_arguments)]
pub fn swin_block(p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize, heads: usize, ws: usize, shift: usize) -> Result<Tensor<3>> {
    let [b, _, c] = x.dims();
    let shortcut = x.clone();
    let mut t = nn::layer_norm(p, &format!("{pre}.norm1"), x, 1e-5)?.reshape([b, h, w, c]);
    if shift > 0 {
        t = roll_hw(t, -(shift as isize), -(shift as isize));
    }
    let win = window_partition(t, ws);
    let mask = (shift > 0).then(|| shift_mask(h, w, ws, shift, &win));
    let a = window_attention(p, &format!("{pre}.attn"), win, heads, ws, mask.as_ref())?;
    let mut t = window_reverse(a, ws, h, w);
    if shift > 0 {
        t = roll_hw(t, shift as isize, shift as isize);
    }
    let x = shortcut + t.reshape([b, h * w, c]);
    let m = mlp(p, &format!("{pre}.mlp"), nn::layer_norm(p, &format!("{pre}.norm2"), x.clone(), 1e-5)?)?;
    Ok(x + m)
}

/// Pixel-shuffle `Upsample` (2^n or 3) at `pre.{0,2,..}`.
pub fn upsample(p: &Params, pre: &str, x: Tensor<4>, scale: usize) -> Result<Tensor<4>> {
    let mut x = x;
    if scale == 3 {
        x = nn::conv(p, &format!("{pre}.0"), x, 1, 1)?;
        return Ok(nn::pixel_shuffle(x, 3));
    }
    let mut i = 0;
    let mut s = scale;
    while s > 1 {
        x = nn::pixel_shuffle(nn::conv(p, &format!("{pre}.{i}"), x, 1, 1)?, 2);
        i += 2;
        s /= 2;
    }
    Ok(x)
}

/// HAT's `calculate_rpi_oca`: (ws*ws) x (wse*wse) indices.
pub fn rel_index_oca(ws: usize, wse: usize) -> Vec<i64> {
    let (n, m) = (ws * ws, wse * wse);
    let mut idx = vec![0i64; n * m];
    for i in 0..n {
        for j in 0..m {
            let dy = (j / wse) as i64 - (i / ws) as i64 + ws as i64 - wse as i64 + 1;
            let dx = (j % wse) as i64 - (i % ws) as i64 + ws as i64 - wse as i64 + 1;
            idx[i * m + j] = dy * (ws + wse - 1) as i64 + dx;
        }
    }
    idx
}

/// `nn.Unfold(kernel, stride, padding)` + rearrange to (nc, b*nw, k*k, ch)
/// where the unfolded channels are `nc * ch`.
pub fn unfold_windows(x: Tensor<4>, k: usize, stride: usize, pad: usize, nc: usize) -> Vec<Tensor<3>> {
    use burn::tensor::module::unfold4d;
    use burn::tensor::ops::UnfoldOptions;
    let [b, c, _, _] = x.dims();
    let u = unfold4d(x, [k, k], UnfoldOptions::new([stride, stride], [pad, pad], [1, 1])); // b, c*k*k, nw
    let nw = u.dims()[2];
    let ch = c / nc;
    // b (nc ch kk) nw -> nc (b nw) kk ch
    let t = u.reshape([b, nc, ch, k * k, nw]).permute([1, 0, 4, 3, 2]).reshape([nc, b * nw, k * k, ch]);
    (0..nc).map(|i| t.clone().slice([i..i + 1, 0..b * nw, 0..k * k, 0..ch]).reshape([b * nw, k * k, ch])).collect()
}
