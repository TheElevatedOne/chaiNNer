//! Environment for the backend so that ROCm works on consumer AMD GPUs that
//! ROCm doesn't list officially (e.g. RX 6700 XT = gfx1031, which runs the
//! gfx1030 kernels fine).

use std::path::Path;

/// `gfx_target_version` from the KFD topology (e.g. 100301 for gfx1031).
fn kfd_targets() -> Vec<u32> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes") else {
        return out;
    };
    for node in dir.flatten() {
        let Ok(props) = std::fs::read_to_string(node.path().join("properties")) else {
            continue;
        };
        for line in props.lines() {
            if let Some(v) = line.strip_prefix("gfx_target_version ")
                && let Ok(v) = v.trim().parse::<u32>()
                && v != 0
            {
                out.push(v);
            }
        }
    }
    out
}

/// The `HSA_OVERRIDE_GFX_VERSION` that makes ROCm load kernels for this GPU,
/// if one is needed.
pub fn hsa_override() -> Option<&'static str> {
    if !Path::new("/dev/kfd").exists() {
        return None;
    }
    let targets = kfd_targets();
    let major_minor = |v: u32| (v / 10000, (v / 100) % 100, v % 100);
    targets.iter().find_map(|&t| match major_minor(t) {
        // RDNA 2: everything but gfx1030 runs gfx1030 code
        (10, 3, s) if s != 0 => Some("10.3.0"),
        // RDNA 3: gfx1101/1102/1103 → gfx1100
        (11, 0, s) if s != 0 => Some("11.0.0"),
        // RDNA 1 isn't supported by ROCm at all; gfx1010 kernels sometimes work
        (10, 1, s) if s != 0 => Some("10.1.0"),
        _ => None,
    })
}

/// Extra environment for the backend process. User-set values win.
pub fn extra_env() -> Vec<(&'static str, String)> {
    let mut env = Vec::new();
    if std::env::var_os("HSA_OVERRIDE_GFX_VERSION").is_none()
        && let Some(v) = hsa_override()
    {
        env.push(("HSA_OVERRIDE_GFX_VERSION", v.to_string()));
    }
    // MIOpen's kernel search is slow on first use; cache it per user
    if std::env::var_os("MIOPEN_USER_DB_PATH").is_none()
        && let Some(cache) = dirs::cache_dir()
    {
        env.push((
            "MIOPEN_USER_DB_PATH",
            cache.join("chaiNNer-rs/miopen").to_string_lossy().into_owned(),
        ));
    }
    env
}

/// GPU vendors found in /sys/class/drm (PCI vendor ids).
pub fn gpu_vendors() -> Vec<&'static str> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/sys/class/drm") else { return out };
    for e in dir.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let v = std::fs::read_to_string(e.path().join("device/vendor")).unwrap_or_default();
        let vendor = match v.trim() {
            "0x1002" => "AMD",
            "0x10de" => "NVIDIA",
            "0x8086" => "Intel",
            _ => continue,
        };
        if !out.contains(&vendor) {
            out.push(vendor);
        }
    }
    out
}

/// One line for the dependency manager: detected GPUs and the ROCm override.
pub fn summary() -> String {
    let v = gpu_vendors();
    if v.is_empty() {
        return String::new();
    }
    let mut s = format!("GPU: {}", v.join(", "));
    if v.contains(&"AMD") {
        if Path::new("/dev/kfd").exists() {
            s.push_str(" · ROCm available");
            if let Some(o) = hsa_override() {
                s.push_str(&format!(" (HSA_OVERRIDE_GFX_VERSION={o})"));
            }
        } else {
            s.push_str(" · /dev/kfd missing: PyTorch will run on the CPU, NCNN uses Vulkan");
        }
    }
    s
}
