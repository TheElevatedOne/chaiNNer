//! Architectures, detected in spandrel's registry order.

use anyhow::{Result, bail};

use super::model::ModelDescriptor;
use super::statedict::StateDict;

mod atd;
mod compact;
mod codeformer;
mod craft;
mod dat;
mod dctlsa;
mod ddcolor;
mod ditn;
mod drct;
mod esrgan;
mod femasr;
mod fftformer;
mod gfpgan;
mod grl;
mod hat;
mod hvicidnet;
mod m3snet;
mod mirnet2;
mod mixdehaze;
mod mmrealsr;
mod mprnet;
mod ipt;
mod kair;
mod kbnet;
mod lama;
mod mat;
mod omnisr;
mod plksr;
mod realcugan;
mod restore;
mod restoreformer;
mod restormer;
mod retinexformer;
mod rgt;
mod scunet;
mod seemore;
mod small;
mod span;
mod srformer;
mod swin2sr;
mod swinir;
pub mod uformer;
mod util;

type Load = fn(StateDict) -> Result<ModelDescriptor>;

/// spandrel's KeyCondition for every architecture in MAIN_REGISTRY order
/// (spandrel + spandrel_extra_arches), dumped from spandrel 0.4.1.
static DETECT: std::sync::LazyLock<Vec<(String, String, serde_json::Value)>> = std::sync::LazyLock::new(|| {
    let v: Vec<serde_json::Value> = serde_json::from_str(include_str!("../../../schema/arch_detect.json")).unwrap();
    v.into_iter().map(|a| (a["id"].as_str().unwrap().to_string(), a["name"].as_str().unwrap().to_string(), a["cond"].clone())).collect()
});

fn matches(sd: &StateDict, cond: &serde_json::Value) -> bool {
    let keys = cond["keys"].as_array().map(|v| &v[..]).unwrap_or(&[]);
    let test = |k: &serde_json::Value| match k {
        serde_json::Value::String(s) => sd.contains(s),
        c => matches(sd, c),
    };
    if cond["kind"] == "all" { keys.iter().all(test) } else { keys.iter().any(test) }
}

fn loader(id: &str) -> Option<Load> {
    Some(match id {
        "Compact" => compact::load,
        "SPAN" => span::load,
        "FeMaSR" => femasr::load,
        "AdaCode" => femasr::load_adacode,
        "DDColor" => ddcolor::load,
        "MAT" => mat::load,
        "LaMa" => lama::load,
        "CodeFormer" => codeformer::load,
        "RestoreFormer" => restoreformer::load,
        "GFPGAN" => gfpgan::load,
        "M3SNet" => m3snet::load,
        "MIRNet2" => mirnet2::load,
        "MPRNet" => mprnet::load,
        "Restormer" => restormer::load,
        "GRL" => grl::load,
        "Uformer" => uformer::load,
        "IPT" => ipt::load,
        "MMRealSR" => mmrealsr::load,
        "KBNet" => kbnet::load,
        "FFTformer" => fftformer::load,
        "CRAFT" => craft::load,
        "RetinexFormer" => retinexformer::load,
        "MixDehazeNet" => mixdehaze::load,
        "HVICIDNet" => hvicidnet::load,
        "SeemoRe" => seemore::load,
        "DCTLSA" => dctlsa::load,
        "DITN" => ditn::load,
        "RGT" => rgt::load,
        "SCUNet" => scunet::load,
        "ATD" => atd::load,
        "SRFormer" => srformer::load,
        "Swin2SR" => swin2sr::load,
        "DRCT" => drct::load,
        "NAFNet" => restore::load_nafnet,
        "MoSR" => restore::load_mosr,
        "MoESR" => restore::load_moesr,
        "FBCNN" => restore::load_fbcnn,
        "RCAN" => small::load_rcan,
        "SAFMN" => small::load_safmn,
        "SAFMNBCIE" => small::load_safmn_bcie,
        "SwiftSRGAN" => small::load_swift,
        "DnCNN" => kair::load_dncnn,
        "DRUNet" => kair::load_drunet,
        "OmniSR" => omnisr::load,
        "RealCUGAN" => realcugan::load,
        "DAT" => dat::load,
        "HAT" => hat::load,
        "SwinIR" => swinir::load,
        "ESRGAN" => esrgan::load,
        "PLKSR" => plksr::load,
        _ => return None,
    })
}

/// `MAIN_REGISTRY.load(state_dict)`.
pub fn load(sd: StateDict) -> Result<ModelDescriptor> {
    for (id, name, cond) in DETECT.iter() {
        if matches(&sd, cond) {
            return match loader(id) {
                Some(l) => l(sd),
                None => bail!("The {name} architecture is not supported by the Rust backend yet"),
            };
        }
    }
    bail!("UnsupportedModelError")
}
