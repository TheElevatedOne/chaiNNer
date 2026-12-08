//! OmniSR (omni self-attention).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::{sigmoid, silu, softmax};
use burn::tensor::module::{interpolate, max_pool2d};
use burn::tensor::ops::{InterpolateMode, InterpolateOptions, MaxPoolOptions};

use super::util::{dim, scale_and_out, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

struct OmniSr {
    res_num: usize,
    block_num: usize,
    ws: usize,
    pe: bool,
    scale: usize,
}

/// (B, C, H, W) -> windows (B*X*Y, w*w, C); grid = "(w1 x)" layout.
fn to_windows(x: Tensor<4>, w: usize, grid: bool) -> Tensor<3> {
    let [b, c, h, wd] = x.dims();
    let (xn, yn) = (h / w, wd / w);
    if grid {
        x.reshape([b, c, w, xn, w, yn]).permute([0, 3, 5, 2, 4, 1]).reshape([b * xn * yn, w * w, c])
    } else {
        x.reshape([b, c, xn, w, yn, w]).permute([0, 2, 4, 3, 5, 1]).reshape([b * xn * yn, w * w, c])
    }
}

fn from_windows(t: Tensor<3>, b: usize, h: usize, wd: usize, w: usize, grid: bool) -> Tensor<4> {
    let c = t.dims()[2];
    let (xn, yn) = (h / w, wd / w);
    let t = t.reshape([b, xn, yn, w, w, c]);
    if grid {
        t.permute([0, 5, 3, 1, 4, 2]).reshape([b, c, h, wd])
    } else {
        t.permute([0, 5, 1, 3, 2, 4]).reshape([b, c, h, wd])
    }
}

impl OmniSr {
    /// PreNormResidual(Attention) on block or grid windows.
    fn attention(&self, p: &Params, pre: &str, x: Tensor<4>, grid: bool) -> Result<Tensor<4>> {
        let [b, c, h, w] = x.dims();
        let t = to_windows(x, self.ws, grid);
        let n = nn::layer_norm(p, &format!("{pre}.norm"), t.clone(), 1e-5)?;
        let heads = c / (c / 4);
        let d = c / heads;
        let qkv = nn::linear(p, &format!("{pre}.fn.to_qkv"), n)?;
        let [bn, nt, _] = qkv.dims();
        let split = |i: usize| qkv.clone().slice([0..bn, 0..nt, i * c..(i + 1) * c]).reshape([bn, nt, heads, d]).swap_dims(1, 2);
        let bias = if self.pe {
            let table = p.get::<2>(&format!("{pre}.fn.rel_pos_bias.weight"))?;
            Some(swin::rel_bias(table, &swin::rel_index(self.ws, self.ws), self.ws * self.ws))
        } else {
            None
        };
        let out = swin::attend(split(0), split(1), split(2), (d as f64).powf(-0.5), bias, None);
        let out = nn::linear(p, &format!("{pre}.fn.to_out.0"), out)? + t;
        Ok(from_windows(out, b, h, w, self.ws, grid))
    }

    /// Conv_PreNormResidual(Gated_Conv_FeedForward)
    fn gated_ff(&self, p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
        let n = nn::layer_norm_c(p, &format!("{pre}.norm"), x.clone(), 1e-6)?;
        let y = nn::dwconv(p, &format!("{pre}.fn.dwconv"), nn::conv(p, &format!("{pre}.fn.project_in"), n, 1, 0)?)?;
        let c2 = y.dims()[1] / 2;
        let y = nn::gelu(nn::chans(y.clone(), 0, c2)) * nn::chans(y.clone(), c2, 2 * c2);
        Ok(nn::conv(p, &format!("{pre}.fn.project_out"), y, 1, 0)? + x)
    }

    /// Conv_PreNormResidual(Channel_Attention[_grid]) with 4 heads.
    fn channel_attention(&self, p: &Params, pre: &str, x: Tensor<4>, grid: bool) -> Result<Tensor<4>> {
        let [b, c, h, w] = x.dims();
        let n = nn::layer_norm_c(p, &format!("{pre}.norm"), x.clone(), 1e-6)?;
        let qkv = nn::dwconv(p, &format!("{pre}.fn.qkv_dwconv"), nn::conv(p, &format!("{pre}.fn.qkv"), n, 1, 0)?)?;
        let (heads, ps) = (4, self.ws);
        let d = c / heads;
        let (hn, wn) = (h / ps, w / ps);
        // b (head d) (h ph) (w pw) -> b (h w) head d (ph pw)   [grid: b (ph pw) head d (h w)]
        let arr = |t: Tensor<4>| -> Tensor<4> {
            let t = t.reshape([b, heads, d, hn, ps, wn, ps]);
            if grid {
                t.permute([0, 4, 6, 1, 2, 3, 5]).reshape([b * ps * ps, heads, d, hn * wn])
            } else {
                t.permute([0, 3, 5, 1, 2, 4, 6]).reshape([b * hn * wn, heads, d, ps * ps])
            }
        };
        let q = arr(nn::chans(qkv.clone(), 0, c));
        let k = arr(nn::chans(qkv.clone(), c, 2 * c));
        let v = arr(nn::chans(qkv, 2 * c, 3 * c));
        let (q, k) = (nn::l2_normalize(q), nn::l2_normalize(k));
        let temp = p.get::<3>(&format!("{pre}.fn.temperature"))?.unsqueeze_dim::<4>(0);
        let out = softmax(q.matmul(k.swap_dims(2, 3)) * temp, 3).matmul(v);
        let out = if grid {
            out.reshape([b, ps, ps, heads, d, hn, wn]).permute([0, 3, 4, 5, 1, 6, 2]).reshape([b, c, h, w])
        } else {
            out.reshape([b, hn, wn, heads, d, ps, ps]).permute([0, 3, 4, 1, 5, 2, 6]).reshape([b, c, h, w])
        };
        Ok(nn::conv(p, &format!("{pre}.fn.project_out"), out, 1, 0)? + x)
    }

    fn osa_block(&self, p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
        // MBConv (residual)
        let m = nn::gelu(nn::conv(p, &format!("{pre}.layer.0.fn.0"), x.clone(), 1, 0)?);
        let m = nn::gelu(nn::dwconv(p, &format!("{pre}.layer.0.fn.2"), m)?);
        let g = m.clone().mean_dim(2).mean_dim(3);
        let [b, hc, _, _] = g.dims();
        let g = nn::linear(p, &format!("{pre}.layer.0.fn.4.gate.1"), g.reshape([b, hc]))?;
        let g = sigmoid(nn::linear(p, &format!("{pre}.layer.0.fn.4.gate.3"), silu(g))?).reshape([b, hc, 1, 1]);
        let mut x = nn::conv(p, &format!("{pre}.layer.0.fn.5"), m * g, 1, 0)? + x;
        x = self.attention(p, &format!("{pre}.layer.2"), x, false)?;
        x = self.gated_ff(p, &format!("{pre}.layer.4"), x)?;
        x = self.channel_attention(p, &format!("{pre}.layer.5"), x, false)?;
        x = self.gated_ff(p, &format!("{pre}.layer.6"), x)?;
        x = self.attention(p, &format!("{pre}.layer.8"), x, true)?;
        x = self.gated_ff(p, &format!("{pre}.layer.10"), x)?;
        x = self.channel_attention(p, &format!("{pre}.layer.11"), x, true)?;
        self.gated_ff(p, &format!("{pre}.layer.12"), x)
    }

    fn esa(&self, p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let c1_ = nn::conv(p, &format!("{pre}.conv1"), x.clone(), 1, 0)?;
        let c1 = nn::conv(p, &format!("{pre}.conv2"), c1_.clone(), 2, 0)?;
        let vmax = max_pool2d(c1, MaxPoolOptions::new([7, 7]).with_stride([3, 3]));
        let c3 = nn::conv(p, &format!("{pre}.conv3"), vmax, 1, 1)?;
        let c3 = interpolate(c3, InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false).with_output_size([h, w]));
        let cf = nn::conv(p, &format!("{pre}.conv_f"), c1_, 1, 0)?;
        let m = sigmoid(nn::conv(p, &format!("{pre}.conv4"), c3 + cf, 1, 0)?);
        Ok(x * m)
    }
}

impl Network for OmniSr {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let ws = self.ws;
        let x = nn::pad_zero(x, (ws - w % ws) % ws, (ws - h % ws) % ws);
        let residual = nn::conv(p, "input", x, 1, 1)?;
        let mut out = residual.clone();
        for r in 0..self.res_num {
            let pre = format!("residual_layer.{r}");
            let mut o = out.clone();
            for bi in 0..self.block_num {
                o = self.osa_block(p, &format!("{pre}.residual_layer.{bi}"), o)?;
            }
            o = nn::conv(p, &format!("{pre}.residual_layer.{}", self.block_num), o, 1, 0)? + out;
            out = self.esa(p, &format!("{pre}.esa"), o)?;
        }
        let out = nn::conv(p, "output", out, 1, 1)? + residual;
        let out = nn::pixel_shuffle(nn::conv(p, "up.0", out, 1, 1)?, self.scale);
        let [n, c, _, _] = out.dims();
        Ok(out.slice([0..n, 0..c, 0..h * self.scale, 0..w * self.scale]))
    }
}

pub fn load(mut sd: StateDict) -> Result<ModelDescriptor> {
    for k in sd.keys.clone() {
        if k.ends_with("total_ops") || k.ends_with("total_params") {
            sd.remove(&k);
        }
    }
    let nf = dim(&sd, "input.weight", 0)?;
    let in_ch = dim(&sd, "input.weight", 1)?;
    let (scale, out_ch) = scale_and_out(dim(&sd, "up.0.weight", 0)?, in_ch)?;
    let res_num = seq_len(&sd, "residual_layer");
    let block_num = seq_len(&sd, "residual_layer.0.residual_layer") - 1;
    let key = "residual_layer.0.residual_layer.0.layer.2.fn.rel_pos_bias.weight";
    let (pe, ws) = match sd.shape(key) {
        Some(s) => (true, (((s[0] as f64).sqrt() + 1.0) / 2.0) as usize),
        None => (false, 8),
    };
    let tags = vec![format!("{nf}nf"), format!("w{ws}"), format!("{res_num}nr")];
    let mut d = Desc::sr(scale, in_ch, out_ch, tags);
    d.size_req = SizeReq::new(16, 1, false);
    Ok(ModelDescriptor::new("OmniSR", "OmniSR", d, Box::new(OmniSr { res_num, block_num, ws, pe, scale }), sd))
}
