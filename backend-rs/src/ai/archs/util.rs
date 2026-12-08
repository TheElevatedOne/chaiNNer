//! spandrel.util helpers.

use crate::ai::statedict::StateDict;

pub fn has_all(sd: &StateDict, keys: &[&str]) -> bool {
    keys.iter().all(|k| sd.contains(k))
}

/// `get_seq_len(state_dict, seq_key)`.
pub fn seq_len(sd: &StateDict, seq_key: &str) -> usize {
    let prefix = format!("{seq_key}.");
    sd.keys
        .iter()
        .filter_map(|k| k.strip_prefix(&prefix))
        .filter_map(|r| r.split('.').next().and_then(|i| i.parse::<usize>().ok()))
        .max()
        .map_or(0, |m| m + 1)
}

/// `get_scale_and_output_channels(x, input_channels)`.
pub fn scale_and_out(x: usize, in_nc: usize) -> anyhow::Result<(usize, usize)> {
    for c in [in_nc, 3, 4, 1] {
        if c > 0 && x % c == 0 {
            let s = ((x / c) as f64).sqrt();
            if s == s.trunc() {
                return Ok((s as usize, c));
            }
        }
    }
    anyhow::bail!("Expected output channels to be either 1, 3, or 4. Could not find a pair (scale, out_nc) such that `scale**2 * out_nc = {x}`")
}

pub fn dim(sd: &StateDict, k: &str, i: usize) -> anyhow::Result<usize> {
    sd.shape(k).and_then(|s| s.get(i).copied()).ok_or_else(|| anyhow::anyhow!("missing weight {k}"))
}

/// `get_pixelshuffle_params(state_dict, upsample_key, default_nf)`.
pub fn pixelshuffle_params(sd: &StateDict, key: &str, default_nf: usize) -> (usize, usize) {
    let mut scale = 1;
    let mut nf = default_nf;
    for i in (0..10).step_by(2) {
        let Some(s) = sd.shape(&format!("{key}.{i}.weight")) else { break };
        nf = s[1];
        scale *= ((s[0] / nf) as f64).sqrt() as usize;
    }
    (scale, nf)
}

/// Python's `f"{x}"` for a float (`4.0`, `2.5`).
pub fn pyfloat(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e16 { format!("{x:.1}") } else { format!("{x}") }
}
