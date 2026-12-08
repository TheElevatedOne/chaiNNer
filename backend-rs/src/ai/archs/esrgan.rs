//! ESRGAN / Real-ESRGAN / BSRGAN / ESRGAN+ (RRDBNet), old and new key layouts.

use anyhow::Result;
use burn::tensor::Tensor;
use regex::Regex;

use super::util::{dim, has_all, seq_len};
use crate::ai::model::{Desc, ModelDescriptor, Network, Params, SizeReq};
use crate::ai::nn;
use crate::ai::statedict::StateDict;

pub fn detect(sd: &StateDict) -> bool {
    has_all(sd, &["model.0.weight", "model.1.sub.0.RDB1.conv1.0.weight"])
        || has_all(sd, &["conv_first.weight", "body.0.rdb1.conv1.weight", "conv_body.weight", "conv_last.weight"])
        || has_all(sd, &["conv_first.weight", "RRDB_trunk.0.RDB1.conv1.weight", "trunk_conv.weight", "conv_last.weight"])
        || has_all(sd, &["model.0.weight", "model.1.sub.0.RDB1.conv1x1.weight"])
}

/// spandrel's `_to_old_arch`.
fn to_old_arch(sd: StateDict) -> StateDict {
    if !sd.contains("conv_first.weight") {
        return sd;
    }
    let rdb = [
        Regex::new(r"RRDB_trunk\.(\d+)\.RDB(\d)\.conv(\d+)\.(weight|bias)").unwrap(),
        Regex::new(r"body\.(\d+)\.rdb(\d)\.conv(\d+)\.(weight|bias)").unwrap(),
    ];
    let mut nbs = Vec::new();
    for re in &rdb {
        for k in &sd.keys {
            if let Some(c) = re.captures(k) {
                nbs.push(c[1].parse::<usize>().unwrap());
            }
        }
        if !nbs.is_empty() {
            break;
        }
    }
    let nb = nbs.iter().max().map_or(0, |m| m + 1);
    let mut old: Vec<(String, String)> = Vec::new(); // (old key, new key)
    for (o, news) in [
        ("model.0.weight", &["conv_first.weight"][..]),
        ("model.0.bias", &["conv_first.bias"][..]),
        (&*format!("model.1.sub.{nb}.weight"), &["trunk_conv.weight", "conv_body.weight"][..]),
        (&*format!("model.1.sub.{nb}.bias"), &["trunk_conv.bias", "conv_body.bias"][..]),
    ] {
        for n in news {
            if sd.contains(n) {
                old.push((o.to_string(), n.to_string()));
            }
        }
    }
    for re in &rdb {
        for k in &sd.keys {
            let sub = re.replace(k, "model.1.sub.${1}.RDB${2}.conv${3}.0.${4}").into_owned();
            if &sub != k {
                old.push((sub, k.clone()));
            }
        }
    }
    let up = Regex::new(r"^(upconv|conv_up)(\d)\.(weight|bias)").unwrap();
    let mut max_up = 0;
    for k in &sd.keys {
        if let Some(c) = up.captures(k) {
            let n: usize = c[2].parse().unwrap();
            old.push((format!("model.{}.{}", n * 3, &c[3]), k.clone()));
            max_up = max_up.max(n * 3);
        }
    }
    for k in &sd.keys {
        let o = match k.as_str() {
            "HRconv.weight" | "conv_hr.weight" => format!("model.{}.weight", max_up + 2),
            "HRconv.bias" | "conv_hr.bias" => format!("model.{}.bias", max_up + 2),
            "conv_last.weight" => format!("model.{}.weight", max_up + 4),
            "conv_last.bias" => format!("model.{}.bias", max_up + 4),
            _ => continue,
        };
        old.push((o, k.clone()));
    }
    // stable sort by the model index
    old.sort_by_key(|(o, _)| o.split('.').nth(1).and_then(|i| i.parse::<usize>().ok()).unwrap_or(0));
    let mut out = StateDict::default();
    for (o, n) in old {
        out.insert(o, sd.map[&n].clone());
    }
    out
}

struct Rrdb {
    nb: usize,
    plus: bool,
    upconvs: usize,
    upconv_factor: usize,
    last: usize,
    shuffle: Option<usize>,
    true_scale: usize,
}

fn lrelu(x: Tensor<4>) -> Tensor<4> {
    nn::leaky(x, 0.2)
}

impl Rrdb {
    fn rdb(&self, p: &Params, pre: &str, x: Tensor<4>) -> Result<Tensor<4>> {
        let c = |i: usize, x: Tensor<4>| nn::conv(p, &format!("{pre}.conv{i}.0"), x, 1, 1);
        let x1 = lrelu(c(1, x.clone())?);
        let mut x2 = lrelu(c(2, Tensor::cat(vec![x.clone(), x1.clone()], 1))?);
        if self.plus {
            x2 = x2 + nn::conv(p, &format!("{pre}.conv1x1"), x.clone(), 1, 0)?;
        }
        let x3 = lrelu(c(3, Tensor::cat(vec![x.clone(), x1.clone(), x2.clone()], 1))?);
        let mut x4 = lrelu(c(4, Tensor::cat(vec![x.clone(), x1.clone(), x2.clone(), x3.clone()], 1))?);
        if self.plus {
            x4 = x4 + x2.clone();
        }
        let x5 = c(5, Tensor::cat(vec![x.clone(), x1, x2, x3, x4], 1))?;
        Ok(x5 * 0.2 + x)
    }

    fn model(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let fea = nn::conv(p, "model.0", x, 1, 1)?;
        let mut t = fea.clone();
        for b in 0..self.nb {
            let pre = format!("model.1.sub.{b}");
            let mut o = self.rdb(p, &format!("{pre}.RDB1"), t.clone())?;
            o = self.rdb(p, &format!("{pre}.RDB2"), o)?;
            o = self.rdb(p, &format!("{pre}.RDB3"), o)?;
            t = o * 0.2 + t;
        }
        t = nn::conv(p, &format!("model.1.sub.{}", self.nb), t, 1, 1)?;
        let mut x = fea + t;
        for i in 1..=self.upconvs {
            x = nn::upsample_nearest(x, self.upconv_factor);
            x = lrelu(nn::conv(p, &format!("model.{}", 3 * i), x, 1, 1)?);
        }
        x = lrelu(nn::conv(p, &format!("model.{}", self.last - 2), x, 1, 1)?);
        nn::conv(p, &format!("model.{}", self.last), x, 1, 1)
    }
}

impl Network for Rrdb {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>> {
        let Some(sf) = self.shuffle else { return self.model(p, x) };
        let [_, _, h, w] = x.dims();
        let x = nn::pad_reflect(x, (sf - w % sf) % sf, (sf - h % sf) % sf);
        let y = self.model(p, nn::pixel_unshuffle(x, sf))?;
        let [n, c, _, _] = y.dims();
        Ok(y.slice([0..n, 0..c, 0..h * self.true_scale, 0..w * self.true_scale]))
    }
}

pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    let sd = to_old_arch(sd);
    let len = seq_len(&sd, "model");
    let mut in_nc = dim(&sd, "model.0.weight", 1)?;
    let out_nc = dim(&sd, &format!("model.{}.weight", len - 1), 0)?;
    let mut scale = 1usize << ((len as isize - 5) / 3).max(0);
    let nb = seq_len(&sd, "model.1.sub") - 1;
    let nf = dim(&sd, "model.0.weight", 0)?;
    let plus = sd.keys.iter().any(|k| k.contains(".conv1x1."));
    let shuffle = if (in_nc == out_nc * 4 || in_nc == out_nc * 16) && (out_nc * 4 == in_nc || out_nc * 16 == in_nc) {
        Some(((in_nc / out_nc) as f64).sqrt() as usize)
    } else {
        None
    };
    // RRDBNet(scale): 3 -> one x3 upconv, else log2(scale) x2 upconvs
    let (upconvs, factor) = if scale == 3 { (1, 3) } else { ((scale as f64).log2() as usize, 2) };
    let net = Rrdb { nb, plus, upconvs, upconv_factor: factor, last: len - 1, shuffle, true_scale: scale / shuffle.unwrap_or(1) };
    let mut tags = vec![format!("{nf}nf"), format!("{nb}nb")];
    if plus {
        tags.insert(0, "ESRGAN+".into());
    }
    if let Some(sf) = shuffle {
        in_nc /= sf * sf;
        scale /= sf;
        tags.push("unshuffle".into());
    }
    let mut d = Desc::sr(scale, in_nc, out_nc, tags);
    d.size_req = SizeReq::new(2, if shuffle.is_some() { 4 } else { 1 }, false);
    Ok(ModelDescriptor::new("ESRGAN", "ESRGAN", d, Box::new(net), sd))
}
