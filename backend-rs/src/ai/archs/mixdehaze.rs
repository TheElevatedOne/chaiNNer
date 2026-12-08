//! MixDehazeNet.

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::activation::{relu, sigmoid, softmax};

use super::util::{dim, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq, Tiling};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

struct Mix {
    depths: [usize; 5],
}

/// Conv with `padding_mode="reflect"`.
fn rconv(p: &Params, name: &str, x: Tensor<4>, pad: usize, stride: usize, dil: usize, groups: usize) -> Result<Tensor<4>> {
    let x = if pad > 0 { nn::pad_reflect4(x, pad, pad, pad, pad) } else { x };
    nn::conv_ext(p, name, x, stride, 0, dil, groups)
}

fn gap(x: Tensor<4>) -> Tensor<4> {
    x.mean_dim(2).mean_dim(3)
}

fn block(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let c = x.dims()[1];
    let f = |n: &str| format!("{pre}.{n}");
    let id = x.clone();
    let y = nn::batch_norm(p, &f("norm1"), x, 1e-5)?;
    let y = nn::conv(p, &f("conv1"), y, 1, 0)?;
    let y = rconv(p, &f("conv2"), y, 2, 1, 1, 1)?;
    let y = Tensor::cat(
        vec![rconv(p, &f("conv3_19"), y.clone(), 9, 1, 3, c)?, rconv(p, &f("conv3_13"), y.clone(), 6, 1, 3, c)?, rconv(p, &f("conv3_7"), y, 3, 1, 3, c)?],
        1,
    );
    let y = nn::conv(p, &f("mlp.2"), nn::gelu(nn::conv(p, &f("mlp.0"), y, 1, 0)?), 1, 0)?;
    let x = id + y;
    let id = x.clone();
    let y = nn::batch_norm(p, &f("norm2"), x, 1e-5)?;
    let wv = rconv(p, &f("Wv.1"), nn::conv(p, &f("Wv.0"), y.clone(), 1, 0)?, 1, 1, 1, c)?;
    let wg = sigmoid(nn::conv(p, &f("Wg.1"), gap(y.clone()), 1, 0)?);
    let ca = sigmoid(nn::conv(p, &f("ca.3"), nn::gelu(nn::conv(p, &f("ca.1"), gap(y.clone()), 1, 0)?), 1, 0)?);
    let pa = sigmoid(nn::conv(p, &f("pa.2"), nn::gelu(nn::conv(p, &f("pa.0"), y.clone(), 1, 0)?), 1, 0)?);
    let y = Tensor::cat(vec![wv * wg, ca * y.clone(), pa * y], 1);
    let y = nn::conv(p, &f("mlp2.2"), nn::gelu(nn::conv(p, &f("mlp2.0"), y, 1, 0)?), 1, 0)?;
    Ok(id + y)
}

fn sk_fusion(p: &Params, pre: &str, a: Tensor<4>, b: Tensor<4>) -> Result<Tensor<4>> {
    let [n, c, h, w] = a.dims();
    let attn = nn::conv(p, &format!("{pre}.mlp.0"), gap(a.clone() + b.clone()), 1, 0)?;
    let attn = nn::conv(p, &format!("{pre}.mlp.2"), relu(attn), 1, 0)?;
    let attn = softmax(attn.reshape([n, 2, c, 1, 1]), 1);
    let feats = Tensor::stack::<5>(vec![a, b], 1);
    Ok((feats * attn).sum_dim(1).reshape([n, c, h, w]))
}

impl Mix {
    fn layer(&self, p: &Params, i: usize, x: Tensor<4>) -> Result<Tensor<4>> {
        let mut x = x;
        for b in 0..self.depths[i - 1] {
            x = block(p, &format!("layer{i}.blocks.{b}"), x)?;
        }
        Ok(x)
    }
}

impl Network for Mix {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let x = nn::pad_reflect(x, (4 - w % 4) % 4, (4 - h % 4) % 4);
        let y = rconv(p, "patch_embed.proj", x.clone(), 1, 1, 1, 1)?;
        let y = self.layer(p, 1, y)?;
        let skip1 = y.clone();
        let y = self.layer(p, 2, rconv(p, "patch_merge1.proj", y, 1, 2, 1, 1)?)?;
        let skip2 = y.clone();
        let y = self.layer(p, 3, rconv(p, "patch_merge2.proj", y, 1, 2, 1, 1)?)?;
        let y = nn::pixel_shuffle(nn::conv(p, "patch_split1.proj.0", y, 1, 0)?, 2);
        let y = sk_fusion(p, "fusion1", y.clone(), nn::conv(p, "skip2", skip2, 1, 0)?)? + y;
        let y = self.layer(p, 4, y)?;
        let y = nn::pixel_shuffle(nn::conv(p, "patch_split2.proj.0", y, 1, 0)?, 2);
        let y = sk_fusion(p, "fusion2", y.clone(), nn::conv(p, "skip1", skip1, 1, 0)?)? + y;
        let y = self.layer(p, 5, y)?;
        let feat = rconv(p, "patch_unembed.proj.0", y, 1, 1, 1, 1)?;
        let c = feat.dims()[1];
        let k = nn::chans(feat.clone(), 0, 1);
        let b = nn::chans(feat, 1, c);
        let out = k * x.clone() - b + x;
        let [n, oc, _, _] = out.dims();
        // spandrel's call_fn maps the output from [-1, 1] to [0, 1]
        Ok(out.slice([0..n, 0..oc, 0..h, 0..w]) * 0.5 + 0.5)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let in_ch = dim(&sd, "patch_embed.proj.weight", 1)?;
    let depths = [1, 2, 3, 4, 5].map(|i| seq_len(&sd, &format!("layer{i}.blocks")));
    let mut tags = vec![];
    match depths {
        [1, 1, 2, 1, 1] => tags.push("tiny".to_string()),
        [2, 2, 4, 2, 2] => tags.push("small".to_string()),
        [4, 4, 8, 4, 4] => tags.push("big".to_string()),
        [8, 8, 16, 8, 8] => tags.push("large".to_string()),
        _ => {}
    }
    let mut d = Desc::sr(1, in_ch, in_ch, tags);
    d.supports_half = false;
    d.size_req = SizeReq::new(40, 1, false);
    d.tiling = Tiling::Discouraged;
    Ok(ModelDescriptor::new("MixDehazeNet", "MixDehazeNet", d, Box::new(Mix { depths }), sd))
}
