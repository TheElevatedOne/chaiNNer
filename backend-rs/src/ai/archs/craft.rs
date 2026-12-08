//! CRAFT (Cross-Refinement Adaptive Feature Transformer).

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::softmax;
use burn::tensor::module::max_pool2d;
use burn::tensor::ops::MaxPoolOptions;

use super::atd::pad_flip;
use super::dat::spatial;
use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;
use crate::ai::swin;

const WS: usize = 16;

struct Craft {
    depths: Vec<usize>,
    heads: Vec<usize>,
    split: [usize; 2],
    scale: usize,
    mean: bool,
    conv_after: bool,
}

impl Craft {
    fn srwab(&self, p: &Params, pre: &str, x: Tensor<3>, h: usize, w: usize, heads: usize, shifted: bool) -> Result<Tensor<3>> {
        let [b, l, c] = x.dims();
        let shortcut = x.clone();
        let qkv = nn::linear(p, &format!("{pre}.qkv"), nn::layer_norm(p, &format!("{pre}.norm1"), x, 1e-5)?)?.reshape([b, l, 3, c]);
        let part = |i: usize, lo: bool| {
            let r = if lo { 0..c / 2 } else { c / 2..c };
            qkv.clone().slice([0..b, 0..l, i..i + 1, r]).reshape([b, h, w, c / 2])
        };
        let v_full = qkv.clone().slice([0..b, 0..l, 2..3, 0..c]).reshape([b, l, c]);
        let [s0, s1] = self.split;
        let (sh0, sh1) = if shifted { (s0 / 2, s1 / 2) } else { (0, 0) };
        let roll = |t: Tensor<4>, a: usize, bb: usize, sign: isize| if a > 0 || bb > 0 { swin::roll_hw(t, sign * a as isize, sign * bb as isize) } else { t };
        let x1 = spatial(p, &format!("{pre}.attns.0"), roll(part(0, true), sh0, sh1, -1), roll(part(1, true), sh0, sh1, -1), roll(part(2, true), sh0, sh1, -1), heads / 2, s0, s1, None)?;
        let x2 = spatial(p, &format!("{pre}.attns.1"), roll(part(0, false), sh1, sh0, -1), roll(part(1, false), sh1, sh0, -1), roll(part(2, false), sh1, sh0, -1), heads / 2, s1, s0, None)?;
        let att = Tensor::cat(vec![roll(x1, sh0, sh1, 1), roll(x2, sh1, sh0, 1)], 3).reshape([b, l, c]);
        let lcm = swin::to_tokens(nn::conv_auto(p, &format!("{pre}.get_v"), swin::from_tokens(v_full, h, w))?);
        let x = shortcut + nn::linear(p, &format!("{pre}.proj"), att + lcm)?;
        let m = nn::layer_norm(p, &format!("{pre}.norm2"), x.clone(), 1e-5)?;
        let m = nn::linear(p, &format!("{pre}.mlp.fc2"), nn::gelu(nn::linear(p, &format!("{pre}.mlp.fc1"), m)?))?;
        Ok(x + m)
    }
}

fn hferb(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let c = x.dims()[1];
    let lfe = nn::gelu(nn::conv(p, &format!("{pre}.conv"), nn::chans(x.clone(), 0, c / 2), 1, 1)?);
    let mp = max_pool2d(nn::chans(x.clone(), c / 2, c), MaxPoolOptions::new([3, 3]).with_stride([1, 1]).with_padding([1, 1]));
    let hfe = nn::gelu(nn::conv(p, &format!("{pre}.fc"), mp, 1, 0)?);
    Ok(x + nn::conv(p, &format!("{pre}.last_fc"), Tensor::cat(vec![lfe, hfe], 1), 1, 0)?)
}

fn hfb(p: &Params, pre: &str, low: Tensor<4>, high: Tensor<4>, heads: usize) -> Result<Tensor<4>> {
    let [b, c, h, w] = low.dims();
    let n1 = nn::layer_norm_c(p, &format!("{pre}.norm1.body"), low.clone(), 1e-5)?;
    let q = nn::conv_auto(p, &format!("{pre}.attn.q_dwconv"), nn::conv(p, &format!("{pre}.attn.q"), high, 1, 0)?)?;
    let kv = nn::conv_auto(p, &format!("{pre}.attn.kv_dwconv"), nn::conv(p, &format!("{pre}.attn.kv"), n1, 1, 0)?)?;
    let r = |t: Tensor<4>| t.reshape([b, heads, c / heads, h * w]);
    let q = nn::l2_normalize(r(q));
    let k = nn::l2_normalize(r(nn::chans(kv.clone(), 0, c)));
    let v = r(nn::chans(kv, c, 2 * c));
    let temp = p.get::<3>(&format!("{pre}.attn.temperature"))?.reshape([1, heads, 1, 1]);
    let a = softmax(q.matmul(k.swap_dims(2, 3)) * temp, 3).matmul(v).reshape([b, c, h, w]);
    let x = low + nn::conv(p, &format!("{pre}.attn.project_out"), a, 1, 0)?;
    let f = nn::conv_auto(p, &format!("{pre}.ffn.dwconv"), nn::conv(p, &format!("{pre}.ffn.project_in"), nn::layer_norm_c(p, &format!("{pre}.norm2.body"), x.clone(), 1e-5)?, 1, 0)?)?;
    let hc = f.dims()[1] / 2;
    let f = nn::gelu(nn::chans(f.clone(), 0, hc)) * nn::chans(f, hc, 2 * hc);
    Ok(x + nn::conv(p, &format!("{pre}.ffn.project_out"), f, 1, 0)?)
}

impl Network for Craft {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h0, w0] = x.dims();
        let x = pad_flip(x, (h0 / WS + 1) * WS, (w0 / WS + 1) * WS);
        let [_, _, h, w] = x.dims();
        let mean = self.mean.then(|| nn::floats(vec![0.4488, 0.4371, 0.4040], &x.device(), x.dtype()).reshape([1, 3, 1, 1]));
        let x = match &mean {
            Some(m) => x - m.clone(),
            None => x,
        };
        let first = nn::conv(p, "conv_first", x, 1, 1)?;
        let mut f = first.clone();
        for (l, (&depth, &heads)) in self.depths.iter().zip(&self.heads).enumerate() {
            let pre = format!("layers.{l}.residual_group");
            let mut y = f.clone();
            for i in 0..depth {
                let mut low = swin::to_tokens(y.clone());
                low = self.srwab(p, &format!("{pre}.srwa_blocks.{}", 2 * i), low, h, w, heads, false)?;
                low = self.srwab(p, &format!("{pre}.srwa_blocks.{}", 2 * i + 1), low, h, w, heads, true)?;
                let high = hferb(p, &format!("{pre}.hfer_blocks.{i}"), y)?;
                y = hfb(p, &format!("{pre}.hf_blocks.{i}"), swin::from_tokens(low, h, w), high, heads)?;
            }
            f = nn::conv(p, &format!("layers.{l}.conv"), y, 1, 1)? + f;
        }
        let f = nn::layer_norm_c(p, "norm.body", f, 1e-5)?;
        let f = if self.conv_after { nn::conv(p, "conv_after_body", f, 1, 1)? } else { f } + first;
        let y = nn::pixel_shuffle(nn::conv(p, "upsample.0", f, 1, 1)?, self.scale);
        let y = match mean {
            Some(m) => y + m,
            None => y,
        };
        let [n, c, _, _] = y.dims();
        Ok(y.slice([0..n, 0..c, 0..h0 * self.scale, 0..w0 * self.scale]))
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "conv_first.weight", 1)?;
    let embed = dim(&sd, "conv_first.weight", 0)?;
    let n = seq_len(&sd, "layers");
    let depths: Vec<usize> = (0..n).map(|i| seq_len(&sd, &format!("layers.{i}.residual_group.hf_blocks"))).collect();
    let heads = (0..n).map(|i| dim(&sd, &format!("layers.{i}.residual_group.hf_blocks.0.attn.temperature"), 0)).collect::<Result<Vec<_>>>()?;
    let scale = ((dim(&sd, "upsample.0.bias", 0)? / in_ch) as f64).sqrt() as usize;
    let conv_after = sd.contains("conv_after_body.weight");
    let a = dim(&sd, "relative_position_index_h", 0)? as f64;
    let b = dim(&sd, "biases_v", 0)? as f64;
    let s1 = (0.25 * (-(16.0 * a * a - 8.0 * a * (b + 1.0) + (b - 1.0).powi(2)).sqrt() + 4.0 * a - b + 1.0)) as usize;
    if s1 == 0 || (a as usize) % s1 != 0 {
        anyhow::bail!("Could not find valid split_size_0 and split_size_1");
    }
    let s0 = a as usize / s1;
    let split = [s0.min(s1), s0.max(s1)];
    let tags = vec![format!("{}x{}", split[0], split[1]), format!("{embed}dim"), if conv_after { "1conv" } else { "identity" }.to_string()];
    let mut d = Desc::sr(scale, in_ch, in_ch, tags);
    d.size_req = SizeReq::new(16, 16, false);
    Ok(ModelDescriptor::new("CRAFT", "CRAFT", d, Box::new(Craft { depths, heads, split, scale, mean: in_ch == 3, conv_after }), sd))
}
