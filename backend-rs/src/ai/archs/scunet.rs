//! SCUNet (Swin-Conv UNet).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::relu;

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq, Tiling};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

const WS: usize = 8;
const HEAD_DIM: usize = 32;

struct ScuNet {
    config: [usize; 7],
}

/// WMSA's shifted-window mask (-inf across the wrap-around seam).
fn sw_mask(hw: usize, ww: usize, like: &Tensor<3>) -> Tensor<3> {
    let (p, s) = (WS, WS - WS / 2);
    let n = p * p;
    let mut v = vec![0f32; hw * ww * n * n];
    for wy in 0..hw {
        for wx in 0..ww {
            let base = (wy * ww + wx) * n * n;
            for i in 0..n {
                for j in 0..n {
                    let (p1, p2, p3, p4) = (i / p, i % p, j / p, j % p);
                    let m = (wy == hw - 1 && ((p1 < s) != (p3 < s))) || (wx == ww - 1 && ((p2 < s) != (p4 < s)));
                    if m {
                        v[base + i * n + j] = -1e30;
                    }
                }
            }
        }
    }
    swin::host(v, [hw * ww, n, n], like)
}

fn trans_block(p: &Params, pre: &str, x: Tensor<4>, shifted: bool) -> Result<Tensor<4>> {
    let [b, h, w, c] = x.dims(); // b h w c
    let heads = c / HEAD_DIM;
    let t = nn::layer_norm(p, &format!("{pre}.ln1"), x.clone(), 1e-5)?;
    let shift = WS / 2;
    let t = if shifted { swin::roll_hw(t, -(shift as isize), -(shift as isize)) } else { t };
    let win = swin::window_partition(t, WS);
    let [q, k, v] = swin::qkv(p, &format!("{pre}.msa.embedding_layer"), win.clone(), heads)?;
    let params = p.get::<3>(&format!("{pre}.msa.relative_position_params"))?; // h, 2w-1, 2w-1
    let table = params.reshape([heads, (2 * WS - 1) * (2 * WS - 1)]).swap_dims(0, 1);
    let bias = swin::rel_bias(table, &swin::rel_index(WS, WS), WS * WS);
    let mask = shifted.then(|| sw_mask(h / WS, w / WS, &win));
    let a = swin::attend(q, k, v, (HEAD_DIM as f64).powf(-0.5), Some(bias), mask.as_ref());
    let a = nn::linear(p, &format!("{pre}.msa.linear"), a)?;
    let a = swin::window_reverse(a, WS, h, w);
    let a = if shifted { swin::roll_hw(a, shift as isize, shift as isize) } else { a };
    let x = x + a;
    let m = nn::linear(p, &format!("{pre}.mlp.0"), nn::layer_norm(p, &format!("{pre}.ln2"), x.clone(), 1e-5)?)?;
    let m = nn::linear(p, &format!("{pre}.mlp.2"), nn::gelu(m))?;
    let _ = b;
    Ok(x + m)
}

fn conv_trans_block(p: &Params, pre: &str, x: Tensor<4>, shifted: bool) -> Result<Tensor<4>> {
    let y = nn::conv(p, &format!("{pre}.conv1_1"), x.clone(), 1, 0)?;
    let c = y.dims()[1] / 2;
    let conv_x = nn::chans(y.clone(), 0, c);
    let trans_x = nn::chans(y, c, 2 * c);
    let cb = nn::conv(p, &format!("{pre}.conv_block.0"), conv_x.clone(), 1, 1)?;
    let conv_x = nn::conv(p, &format!("{pre}.conv_block.2"), relu(cb), 1, 1)? + conv_x;
    let t = trans_block(p, &format!("{pre}.trans_block"), trans_x.permute([0, 2, 3, 1]), shifted)?.permute([0, 3, 1, 2]);
    Ok(x + nn::conv(p, &format!("{pre}.conv1_2"), Tensor::cat(vec![conv_x, t], 1), 1, 0)?)
}

fn blocks(p: &Params, pre: &str, x: Tensor<4>, from: usize, n: usize) -> Result<Tensor<4>> {
    let mut x = x;
    for i in 0..n {
        // input_resolution (256 >> level) stays above the window for every level
        x = conv_trans_block(p, &format!("{pre}.{}", from + i), x, i % 2 == 1)?;
    }
    Ok(x)
}

impl Network for ScuNet {
    fn forward(&self, p: &Params, x0: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x0.dims();
        let x0 = nn::pad_reflect(x0, (64 - w % 64) % 64, (64 - h % 64) % 64);
        let c = self.config;
        let x1 = nn::conv(p, "m_head.0", x0, 1, 1)?;
        let x2 = nn::conv(p, &format!("m_down1.{}", c[0]), blocks(p, "m_down1", x1.clone(), 0, c[0])?, 2, 0)?;
        let x3 = nn::conv(p, &format!("m_down2.{}", c[1]), blocks(p, "m_down2", x2.clone(), 0, c[1])?, 2, 0)?;
        let x4 = nn::conv(p, &format!("m_down3.{}", c[2]), blocks(p, "m_down3", x3.clone(), 0, c[2])?, 2, 0)?;
        let x = blocks(p, "m_body", x4.clone(), 0, c[3])?;
        let x = blocks(p, "m_up3", nn::conv_t(p, "m_up3.0", x + x4, 2, 0)?, 1, c[4])?;
        let x = blocks(p, "m_up2", nn::conv_t(p, "m_up2.0", x + x3, 2, 0)?, 1, c[5])?;
        let x = blocks(p, "m_up1", nn::conv_t(p, "m_up1.0", x + x2, 2, 0)?, 1, c[6])?;
        let x = nn::conv(p, "m_tail.0", x + x1, 1, 1)?;
        let [n, cc, _, _] = x.dims();
        Ok(x.slice([0..n, 0..cc, 0..h, 0..w]))
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_nc = dim(&sd, "m_head.0.weight", 1)?;
    let config = [
        seq_len(&sd, "m_down1") - 1,
        seq_len(&sd, "m_down2") - 1,
        seq_len(&sd, "m_down3") - 1,
        seq_len(&sd, "m_body"),
        seq_len(&sd, "m_up3") - 1,
        seq_len(&sd, "m_up2") - 1,
        seq_len(&sd, "m_up1") - 1,
    ];
    let mut d = Desc::sr(1, in_nc, in_nc, vec![]);
    d.size_req = SizeReq::new(40, 1, false);
    d.tiling = Tiling::Discouraged;
    Ok(ModelDescriptor::new("SCUNet", "SCUNet", d, Box::new(ScuNet { config }), sd))
}
