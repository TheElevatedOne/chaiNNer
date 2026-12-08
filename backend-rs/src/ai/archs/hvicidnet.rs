//! HVI-CIDNet (low-light enhancement in the HVI colour space).

use std::f32::consts::PI;

use anyhow::{Result, anyhow};
use burn::tensor::activation::softmax;
use burn::tensor::module::interpolate;
use burn::tensor::ops::{InterpolateMode, InterpolateOptions, PadMode};
use burn::tensor::{Tensor, TensorData};

use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq, Tiling};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

struct Cid {
    heads: [usize; 3],
    norm: bool,
}

fn to_host(t: Tensor<4>) -> Result<Vec<f32>> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow!("{e:?}"))
}

fn from_host(v: Vec<f32>, shape: [usize; 4], like: &Tensor<4>) -> Tensor<4> {
    Tensor::<4>::from_data(TensorData::new(v, shape), &like.device()).cast(like.dtype())
}

/// RGB -> HVI (`RGB_HVI.HVIT`).
fn hvit(x: &Tensor<4>, k: f32) -> Result<Tensor<4>> {
    let [b, _, h, w] = x.dims();
    let d = to_host(x.clone())?;
    let n = h * w;
    let eps = 1e-8f32;
    let mut out = vec![0f32; b * 3 * n];
    for bi in 0..b {
        for i in 0..n {
            let (r, g, bl) = (d[bi * 3 * n + i], d[bi * 3 * n + n + i], d[bi * 3 * n + 2 * n + i]);
            let v = r.max(g).max(bl);
            let mn = r.min(g).min(bl);
            let mut hue = 0f32;
            if bl == v {
                hue = 4.0 + (r - g) / (v - mn + eps);
            }
            if g == v {
                hue = 2.0 + (bl - r) / (v - mn + eps);
            }
            if r == v {
                hue = ((g - bl) / (v - mn + eps)).rem_euclid(6.0);
            }
            if mn == v {
                hue = 0.0;
            }
            hue /= 6.0;
            let s = if v == 0.0 { 0.0 } else { (v - mn) / (v + eps) };
            let cs = ((v * 0.5 * PI).sin() + eps).powf(k);
            out[bi * 3 * n + i] = cs * s * (2.0 * PI * hue).cos();
            out[bi * 3 * n + n + i] = cs * s * (2.0 * PI * hue).sin();
            out[bi * 3 * n + 2 * n + i] = v;
        }
    }
    Ok(from_host(out, [b, 3, h, w], x))
}

/// HVI -> RGB (`RGB_HVI.PHVIT`).
fn phvit(x: &Tensor<4>, k: f32) -> Result<Tensor<4>> {
    let [b, _, h, w] = x.dims();
    let d = to_host(x.clone())?;
    let n = h * w;
    let eps = 1e-8f32;
    let mut out = vec![0f32; b * 3 * n];
    for bi in 0..b {
        for i in 0..n {
            let hh = d[bi * 3 * n + i].clamp(-1.0, 1.0);
            let vv = d[bi * 3 * n + n + i].clamp(-1.0, 1.0);
            let v = d[bi * 3 * n + 2 * n + i].clamp(0.0, 1.0);
            let cs = ((v * 0.5 * PI).sin() + eps).powf(k);
            let hh = (hh / (cs + eps)).clamp(-1.0, 1.0);
            let vv = (vv / (cs + eps)).clamp(-1.0, 1.0);
            let hue = (vv.atan2(hh) / (2.0 * PI)).rem_euclid(1.0);
            let s = (hh * hh + vv * vv).sqrt().clamp(0.0, 1.0);
            let hi = (hue * 6.0).floor();
            let f = hue * 6.0 - hi;
            let p = v * (1.0 - s);
            let q = v * (1.0 - f * s);
            let t = v * (1.0 - (1.0 - f) * s);
            let (r, g, bl) = match hi as i32 {
                0 => (v, t, p),
                1 => (q, v, p),
                2 => (p, v, t),
                3 => (p, q, v),
                4 => (t, p, v),
                5 => (v, p, q),
                _ => (0.0, 0.0, 0.0),
            };
            out[bi * 3 * n + i] = r;
            out[bi * 3 * n + n + i] = g;
            out[bi * 3 * n + 2 * n + i] = bl;
        }
    }
    Ok(from_host(out, [b, 3, h, w], x))
}

fn bilinear_ac(x: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
    interpolate(x, InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(true).with_output_size([h, w]))
}

fn rep_conv(p: &Params, name: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    nn::conv(p, name, x.pad((1, 1, 1, 1), PadMode::Edge), 1, 0)
}

impl Cid {
    fn down(&self, p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let x = bilinear_ac(nn::conv(p, &format!("{pre}.down.0"), x, 1, 1)?, h / 2, w / 2);
        let x = nn::prelu(p, &format!("{pre}.prelu"), x)?;
        if self.norm { nn::layer_norm_c(p, &format!("{pre}.norm"), x, 1e-6) } else { Ok(x) }
    }

    fn up(&self, p: &Params, pre: &str, x: Tensor<4>, y: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, h, w] = x.dims();
        let x = bilinear_ac(nn::conv(p, &format!("{pre}.up_scale.0"), x, 1, 1)?, h * 2, w * 2);
        let x = nn::conv(p, &format!("{pre}.up"), Tensor::cat(vec![x, y], 1), 1, 0)?;
        let x = nn::prelu(p, &format!("{pre}.prelu"), x)?;
        if self.norm { nn::layer_norm_c(p, &format!("{pre}.norm"), x, 1e-6) } else { Ok(x) }
    }
}

fn cab(p: &Params, pre: &str, x: Tensor<4>, y: Tensor<4>, heads: usize) -> Result<Tensor<4>> {
    let [b, c, h, w] = x.dims();
    let q = nn::conv_auto(p, &format!("{pre}.q_dwconv"), nn::conv(p, &format!("{pre}.q"), x, 1, 0)?)?;
    let kv = nn::conv_auto(p, &format!("{pre}.kv_dwconv"), nn::conv(p, &format!("{pre}.kv"), y, 1, 0)?)?;
    let r = |t: Tensor<4>| t.reshape([b, heads, c / heads, h * w]);
    let q = nn::l2_normalize(r(q));
    let k = nn::l2_normalize(r(nn::chans(kv.clone(), 0, c)));
    let v = r(nn::chans(kv, c, 2 * c));
    let temp = p.get::<3>(&format!("{pre}.temperature"))?.reshape([1, heads, 1, 1]);
    let attn = softmax(q.matmul(k.swap_dims(2, 3)) * temp, 3);
    nn::conv(p, &format!("{pre}.project_out"), attn.matmul(v).reshape([b, c, h, w]), 1, 0)
}

fn iel(p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
    let x = nn::conv_auto(p, &format!("{pre}.dwconv"), nn::conv(p, &format!("{pre}.project_in"), x, 1, 0)?)?;
    let c = x.dims()[1] / 2;
    let x1 = nn::chans(x.clone(), 0, c);
    let x2 = nn::chans(x, c, 2 * c);
    let x1 = nn::conv_auto(p, &format!("{pre}.dwconv1"), x1.clone())?.tanh() + x1;
    let x2 = nn::conv_auto(p, &format!("{pre}.dwconv2"), x2.clone())?.tanh() + x2;
    nn::conv(p, &format!("{pre}.project_out"), x1 * x2, 1, 0)
}

/// HV_LCA (`residual` false) and I_LCA (`residual` true).
fn lca(p: &Params, pre: &str, x: Tensor<4>, y: Tensor<4>, heads: usize, residual: bool) -> Result<Tensor<4>> {
    let n = |t: Tensor<4>| nn::layer_norm_c(p, &format!("{pre}.norm"), t, 1e-6);
    let x = x.clone() + cab(p, &format!("{pre}.ffn"), n(x)?, n(y)?, heads)?;
    let g = iel(p, &format!("{pre}.gdfn"), n(x.clone())?)?;
    Ok(if residual { x + g } else { g })
}

impl Network for Cid {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let k = to_host(p.get::<1>("trans.density_k")?.reshape([1, 1, 1, 1]))?[0];
        let hvi = hvit(&x, k)?;
        let [b, _, h, w] = hvi.dims();
        let [h2, h3, h4] = self.heads;
        let i = hvi.clone().slice([0..b, 2..3, 0..h, 0..w]);
        let i_enc0 = rep_conv(p, "IE_block0.1", i)?;
        let i_enc1 = self.down(p, "IE_block1", i_enc0.clone())?;
        let hv_0 = rep_conv(p, "HVE_block0.1", hvi.clone())?;
        let hv_1 = self.down(p, "HVE_block1", hv_0.clone())?;
        let i_enc2 = lca(p, "I_LCA1", i_enc1.clone(), hv_1.clone(), h2, true)?;
        let hv_2 = lca(p, "HV_LCA1", hv_1, i_enc1, h2, false)?;
        let (v_jump1, hv_jump1) = (i_enc2.clone(), hv_2.clone());
        let i_enc2 = self.down(p, "IE_block2", i_enc2)?;
        let hv_2 = self.down(p, "HVE_block2", hv_2)?;
        let i_enc3 = lca(p, "I_LCA2", i_enc2.clone(), hv_2.clone(), h3, true)?;
        let hv_3 = lca(p, "HV_LCA2", hv_2.clone(), i_enc2.clone(), h3, false)?;
        let (v_jump2, hv_jump2) = (i_enc3, hv_3);
        let i_enc3 = self.down(p, "IE_block3", i_enc2)?;
        let hv_3 = self.down(p, "HVE_block3", hv_2)?;
        let i_enc4 = lca(p, "I_LCA3", i_enc3.clone(), hv_3.clone(), h4, true)?;
        let hv_4 = lca(p, "HV_LCA3", hv_3, i_enc3, h4, false)?;
        let i_dec4 = lca(p, "I_LCA4", i_enc4.clone(), hv_4.clone(), h4, true)?;
        let hv_4 = lca(p, "HV_LCA4", hv_4, i_enc4, h4, false)?;
        let hv_3 = self.up(p, "HVD_block3", hv_4, hv_jump2)?;
        let i_dec3 = self.up(p, "ID_block3", i_dec4, v_jump2)?;
        let i_dec2 = lca(p, "I_LCA5", i_dec3.clone(), hv_3.clone(), h3, true)?;
        let hv_2 = lca(p, "HV_LCA5", hv_3, i_dec3.clone(), h3, false)?;
        let hv_2 = self.up(p, "HVD_block2", hv_2, hv_jump1)?;
        let i_dec2 = self.up(p, "ID_block2", i_dec3, v_jump1)?;
        let i_dec1 = lca(p, "I_LCA6", i_dec2.clone(), hv_2.clone(), h2, true)?;
        let hv_1 = lca(p, "HV_LCA6", hv_2, i_dec2, h2, false)?;
        let i_dec1 = self.up(p, "ID_block1", i_dec1, i_enc0)?;
        let i_dec0 = rep_conv(p, "ID_block0.1", i_dec1)?;
        let hv_1 = self.up(p, "HVD_block1", hv_1, hv_0)?;
        let hv_0 = rep_conv(p, "HVD_block0.1", hv_1)?;
        let out = Tensor::cat(vec![hv_0, i_dec0], 1) + hvi;
        phvit(&out, k)
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let t = |k: &str| super::util::dim(&sd, k, 0);
    let heads = [t("HV_LCA1.ffn.temperature")?, t("HV_LCA2.ffn.temperature")?, t("HV_LCA3.ffn.temperature")?];
    let norm = sd.contains("HVE_block1.norm.weight");
    let mut d = Desc::sr(1, 3, 3, vec![]);
    d.supports_half = false;
    d.size_req = SizeReq::new(0, 8, false);
    d.tiling = Tiling::Discouraged;
    Ok(ModelDescriptor::new("HVICIDNet", "HVI-CIDNet", d, Box::new(Cid { heads, norm }), sd))
}
