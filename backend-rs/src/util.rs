//! Small helpers shared by nodes.

/// A number as Python's `str()` would print it for ints, and without a
/// trailing `.0` for whole floats (what the front-end shows).
pub fn js_number_string(n: f64) -> String {
    if n.fract() == 0.0 && n.abs() < 1e15 { format!("{}", n as i64) } else { format!("{n}") }
}

/// Python's `round` for .5 cases used by chaiNNer (`round_half_up`).
pub fn round_half_up(v: f64) -> f64 {
    (v + 0.5).floor()
}

/// Python's built-in `round` (half to even).
pub fn round_half_even(v: f64) -> f64 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 { 2.0 * (v / 2.0).round() } else { r }
}
