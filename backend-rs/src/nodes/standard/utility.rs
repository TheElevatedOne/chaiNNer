//! utility: value, math, text, color, random, directory and clipboard nodes.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use sha2::{Digest, Sha256};

use crate::mathexpr;
use crate::node::{Collector, Ctx, Generated, Registry, out};
use crate::pyrandom::{PyRandom, seed_from_bytes};
use crate::util::{js_number_string, round_half_up};
use crate::value::{Args, Color, Value};

pub fn register(r: &mut Registry) {
    // value
    r.regular("chainner:utility:conditional", conditional);
    r.regular("chainner:utility:directory", |_, a| out([Value::Path(a.path(0)?)]));
    r.regular("chainner:utility:execution_number", |_, a| out([a.raw(0).clone()]));
    r.regular("chainner:utility:number", |_, a| out([Value::Number(a.f64(0)?)]));
    r.regular("chainner:utility:parse_number", parse_number);
    r.regular("chainner:utility:pass_through", |_, a| out(a.values.clone()));
    r.regular("chainner:utility:percent", |_, a| out([Value::Number(a.f64(0)?)]));
    r.generator("chainner:utility:range", range);
    r.regular("chainner:utility:resolutions", resolutions);
    r.regular("chainner:utility:switch", switch);
    r.regular("chainner:utility:text", |_, a| out([Value::Str(a.str(0)?)]));
    // math
    r.collector("chainner:utility:accumulate", accumulate);
    r.regular("chainner:utility:compare", compare);
    r.regular("chainner:utility:logic_operation", logic);
    r.regular("chainner:utility:math", math);
    r.regular("chainner:utility:math_expression", math_expression);
    r.regular("chainner:utility:math_round", math_round);
    // text
    r.regular("chainner:utility:note", |_, _| out([]));
    r.regular("chainner:utility:regex_find", regex_find);
    r.regular("chainner:utility:regex_replace", regex_replace);
    r.regular("chainner:utility:text_append", text_append);
    r.regular("chainner:utility:text_length", |_, a| out([Value::Number(a.str(0)?.chars().count() as f64)]));
    r.regular("chainner:utility:text_padding", text_padding);
    r.regular("chainner:utility:text_pattern", text_pattern);
    r.regular("chainner:utility:text_replace", text_replace);
    r.regular("chainner:utility:text_slice", text_slice);
    // color
    r.regular("chainner:utility:color", |_, a| out([Value::Color(a.color(0)?)]));
    r.regular("chainner:utility:color_from_channels", color_from_channels);
    r.regular("chainner:utility:separate_color", separate_color);
    // random
    r.regular("chainner:utility:derive_seed", derive_seed);
    r.regular("chainner:utility:random_number", random_number);
    // directory
    r.regular("chainner:utility:into_directory", into_directory);
    r.regular("chainner:utility:back_directory", back_directory);
    r.regular("chainner:utility:directory_to_text", |_, a| out([Value::Str(a.path(0)?.to_string_lossy().into_owned())]));
    // clipboard
    r.regular("chainner:utility:copy_to_clipboard", copy_to_clipboard);
}

// ---------------------------------------------------------------- value

fn conditional(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let v = if a.bool(0)? { ctx.input(&a, 1)? } else { ctx.input(&a, 2)? };
    out([v])
}

/// Python's `int(text, base)`.
pub fn py_int(text: &str, base: u32) -> Result<i128> {
    let err = || anyhow!("invalid literal for int() with base {base}: '{text}'");
    let t = text.trim();
    let (neg, t) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let lower = t.to_ascii_lowercase();
    let t = match base {
        16 => lower.strip_prefix("0x").unwrap_or(&lower).to_string(),
        8 => lower.strip_prefix("0o").unwrap_or(&lower).to_string(),
        2 => lower.strip_prefix("0b").unwrap_or(&lower).to_string(),
        _ => lower.clone(),
    };
    if t.is_empty() || t.starts_with('_') || t.ends_with('_') || t.contains("__") {
        return Err(err());
    }
    let digits: String = t.chars().filter(|c| *c != '_').collect();
    let v = i128::from_str_radix(&digits, base).map_err(|_| err())?;
    Ok(if neg { -v } else { v })
}

fn parse_number(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let base = a.usize(1)? as u32;
    if !(2..=36).contains(&base) {
        bail!("int() base must be >= 2 and <= 36, or 0");
    }
    out([Value::Number(py_int(&a.str(0)?, base)? as f64)])
}

fn range(_: &Ctx, a: Args) -> Result<Generated> {
    let mut start = a.i64(0)?;
    let mut end = a.i64(2)?;
    if !a.bool(1)? {
        start += 1;
    }
    if a.bool(3)? {
        end += 1;
    }
    let count = (end - start).max(0) as usize;
    Ok(Generated {
        outputs: vec![Value::None],
        expected_length: count,
        items: Box::new((0..count).map(move |i| Ok(vec![Value::Number((start + i as i64) as f64)]))),
        fail_fast: true,
    })
}

fn resolutions(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (w, h) = match a.choice(0)?.as_str() {
        "HD_1080" => (1920, 1080),
        "NTSC MPEG2" => (704, 480),
        "NTSC" => (720, 486),
        "NTSC_DV" => (720, 480),
        "PAL" => (720, 576),
        "PAL MPEG2" => (702, 576),
        "HD_720" => (1280, 720),
        "UHD_4K" => (3840, 2160),
        "UHD2_8K" => (7680, 4320),
        "DCI_2KFLAT" => (1998, 1080),
        "DCI_2KSCOPE" => (2048, 858),
        "DCI_2K1080" => (2048, 1080),
        "DCI_4K2160" => (4096, 2160),
        "DCI_4KFLAT" => (3996, 2160),
        "DCI_4KSCOPE" => (4096, 1716),
        "SQ256" => (256, 256),
        "SQ512" => (512, 512),
        "SQ1024" => (1024, 1024),
        "SQ2048" => (2048, 2048),
        "SQ4096" => (4096, 4096),
        "SQ8192" => (8192, 8192),
        _ => return out([Value::Number(a.f64(1)?), Value::Number(a.f64(2)?)]),
    };
    out([Value::Number(w as f64), Value::Number(h as f64)])
}

fn switch(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let i = a.usize(0)?;
    match a.raw(i + 1) {
        Value::None => bail!("Invalid value selected. The selected value should have a connection."),
        v => out([v.clone()]),
    }
}

// ---------------------------------------------------------------- math

struct Accumulate {
    op: String,
    value: f64,
}

impl Collector for Accumulate {
    fn iterate(&mut self, _: &Ctx, a: Args) -> Result<()> {
        let x = a.f64(0)?;
        self.value = match self.op.as_str() {
            "sum" => self.value + x,
            "prod" => self.value * x,
            "max" => py_max(self.value, x),
            _ => py_min(self.value, x),
        };
        Ok(())
    }

    fn complete(self: Box<Self>, _: &Ctx) -> Result<Vec<Value>> {
        out([Value::Number(self.value)])
    }
}

fn accumulate(_: &Ctx, a: Args) -> Result<Box<dyn Collector>> {
    let op = a.choice(1)?;
    let value = match op.as_str() {
        "sum" => 0.0,
        "prod" => 1.0,
        "max" => f64::NEG_INFINITY,
        _ => f64::INFINITY,
    };
    Ok(Box::new(Accumulate { op, value }))
}

/// Python's `max(a, b)` (keeps `a` unless `b` is larger).
pub fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

pub fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

fn compare(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (l, r) = (a.f64(1)?, a.f64(2)?);
    let v = match a.i64(0)? {
        0 => l == r,
        1 => l != r,
        2 => l > r,
        3 => l < r,
        4 => l >= r,
        _ => l <= r,
    };
    out([Value::Bool(v)])
}

fn logic(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let x = a.bool(1)?;
    let b = |ctx: &Ctx| -> Result<bool> { Args::new(vec![ctx.input(&a, 2)?], vec!["B".into()]).bool(0) };
    let v = match a.choice(0)?.as_str() {
        "and" => x && b(ctx)?,
        "or" => x || b(ctx)?,
        "xor" => x != b(ctx)?,
        _ => !x,
    };
    out([Value::Bool(v)])
}

fn math(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (x, y) = (a.f64(1)?, a.f64(2)?);
    let v = match a.choice(0)?.as_str() {
        "add" => x + y,
        "sub" => x - y,
        "mul" => x * y,
        "div" => {
            if y == 0.0 {
                bail!("float division by zero");
            }
            x / y
        }
        "pow" => mathexpr::py_pow(x, y).map_err(|_| anyhow!("{}^{} is not defined for real numbers.", js_number_string(x), js_number_string(y)))?,
        "log" => {
            if x <= 0.0 || y <= 0.0 {
                bail!("math domain error");
            }
            if x == 1.0 {
                bail!("float division by zero");
            }
            y.ln() / x.ln()
        }
        "max" => py_max(x, y),
        "min" => py_min(x, y),
        "mod" => {
            let special = |v: f64| v == 0.0 || v.is_infinite() || v.is_nan();
            if special(x) || special(y) {
                if y == 0.0 {
                    bail!("float division by zero");
                }
                x - y * (x / y).floor()
            } else {
                mathexpr::py_mod(x, y)?
            }
        }
        _ => x * y / 100.0,
    };
    out([Value::Number(v)])
}

fn math_expression(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let expr = a.str(0)?;
    let mut vars = HashMap::new();
    for i in 0..26 {
        if let Some(v) = a.opt_f64(i + 1)? {
            vars.insert(((b'a' + i as u8) as char).to_string(), v);
        }
    }
    let v = mathexpr::eval(&expr, &vars).map_err(|e| anyhow!("Error evaluating expression '{expr}': {e}"))?;
    out([Value::Number(v)])
}

fn math_round(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let x = a.f64(0)?;
    let op: fn(f64) -> f64 = match a.choice(1)?.as_str() {
        "Round down" => f64::floor,
        "Round up" => f64::ceil,
        _ => round_half_up,
    };
    let v = match a.choice(2)?.as_str() {
        "Integer" => op(x),
        "Multiple of..." => {
            let m = a.f64(3)?;
            if m == 0.0 {
                bail!("float division by zero");
            }
            op(x / m) * m
        }
        _ => {
            let p = a.f64(4)?;
            if x <= 0.0 || p <= 0.0 {
                bail!("math domain error");
            }
            p.powf(op(x.ln() / p.ln()))
        }
    };
    out([Value::Number(v)])
}

// ---------------------------------------------------------------- text

/// chaiNNer's `ReplacementString`: `{name}` interpolation, `{{` escapes.
pub struct ReplacementString {
    tokens: Vec<(bool, String)>, // (is_name, text)
}

impl ReplacementString {
    pub fn new(pattern: &str) -> Result<Self> {
        let re = regex::Regex::new(r"(\{\{)|\{([^{}]*)\}").unwrap();
        let name_re = regex::Regex::new(r"^\w+$").unwrap();
        let mut tokens = Vec::new();
        let mut last = 0;
        let mut text = String::new();
        for m in re.captures_iter(pattern) {
            let whole = m.get(0).unwrap();
            text.push_str(&pattern[last..whole.start()]);
            last = whole.end();
            if let Some(name) = m.get(2) {
                let name = name.as_str();
                if name.is_empty() {
                    bail!("Invalid replacement pattern. {{}} is not a valid replacement. Full pattern: {pattern}");
                }
                if !name_re.is_match(name) {
                    bail!(
                        "Invalid replacement pattern. {{{name}}} is not a valid replacement. Names and ids only allow letters and digits. Full pattern: {pattern}"
                    );
                }
                tokens.push((false, std::mem::take(&mut text)));
                tokens.push((true, name.to_string()));
            } else {
                text.push('{');
            }
        }
        text.push_str(&pattern[last..]);
        tokens.push((false, text));
        Ok(Self { tokens })
    }

    pub fn replace(&self, map: &[(String, String)]) -> Result<String> {
        let mut out = String::new();
        for (is_name, t) in &self.tokens {
            if !is_name {
                out.push_str(t);
            } else if let Some((_, v)) = map.iter().find(|(k, _)| k == t) {
                out.push_str(v);
            } else {
                let keys: Vec<&str> = map.iter().map(|(k, _)| k.as_str()).collect();
                bail!(
                    "Unknown replacement. There is no replacement with the name or id {t}. Available replacements: {}.",
                    keys.join(", ")
                );
            }
        }
        Ok(out)
    }
}

fn captures_map(re: &regex::Regex, caps: &regex::Captures) -> Vec<(String, String)> {
    let mut map = Vec::new();
    for i in 0..caps.len() {
        map.push((i.to_string(), caps.get(i).map(|m| m.as_str().to_string()).unwrap_or_default()));
    }
    for (i, name) in re.capture_names().enumerate() {
        if let Some(name) = name {
            map.push((name.to_string(), caps.get(i).map(|m| m.as_str().to_string()).unwrap_or_default()));
        }
    }
    map
}

fn regex_find(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let text = a.str(0)?;
    let re = regex::Regex::new(&a.str(1)?)?;
    let Some(caps) = re.captures(&text) else {
        return out([Value::Str(String::new()), Value::Bool(false)]);
    };
    let result = if a.i64(2)? == 0 {
        caps.get(0).unwrap().as_str().to_string()
    } else {
        ReplacementString::new(&a.str(3)?)?.replace(&captures_map(&re, &caps))?
    };
    out([Value::Str(result), Value::Bool(true)])
}

fn regex_replace(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let text = a.str(0)?;
    let re = regex::Regex::new(&a.str(1)?)?;
    let replacement = ReplacementString::new(&a.str(2)?)?;
    let first_only = a.i64(3)? == 1;
    let mut result = String::new();
    let mut last = 0;
    for caps in re.captures_iter(&text) {
        let m = caps.get(0).unwrap();
        result.push_str(&text[last..m.start()]);
        result.push_str(&replacement.replace(&captures_map(&re, &caps))?);
        last = m.end();
        if first_only {
            break;
        }
    }
    result.push_str(&text[last..]);
    out([Value::Str(result)])
}

fn text_append(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let sep = a.str(0)?;
    let parts: Vec<String> = (1..a.values.len()).filter_map(|i| a.opt_str(i).ok().flatten()).collect();
    out([Value::Str(parts.join(&sep))])
}

fn text_padding(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let text = a.str(0)?;
    let width = a.i64(1)?.max(0) as usize;
    let pad: Vec<char> = a.str(2)?.chars().collect();
    if pad.len() != 1 {
        bail!("The fill character must be exactly one character long");
    }
    let fill = pad[0];
    let len = text.chars().count();
    if width <= len {
        return out([Value::Str(text)]);
    }
    let marg = width - len;
    let rep = |n: usize| fill.to_string().repeat(n);
    let s = match a.choice(3)?.as_str() {
        "start" => format!("{}{text}", rep(marg)),
        "end" => format!("{text}{}", rep(marg)),
        _ => {
            let left = marg / 2 + (marg & width & 1);
            format!("{}{text}{}", rep(left), rep(marg - left))
        }
    };
    out([Value::Str(s)])
}

fn text_pattern(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let mut map = Vec::new();
    for i in 1..a.values.len() {
        if let Some(s) = a.opt_str(i)? {
            map.push((i.to_string(), s));
        }
    }
    out([Value::Str(ReplacementString::new(&a.str(0)?)?.replace(&map)?)])
}

fn text_replace(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (text, old, new) = (a.str(0)?, a.str(1)?, a.str(2)?);
    let s = if a.i64(3)? == 0 { py_replace(&text, &old, &new, usize::MAX) } else { py_replace(&text, &old, &new, 1) };
    out([Value::Str(s)])
}

/// Python's `str.replace` (an empty `old` inserts between all characters).
fn py_replace(text: &str, old: &str, new: &str, count: usize) -> String {
    if old.is_empty() {
        let mut out = String::new();
        let mut n = 0;
        for c in text.chars() {
            if n < count {
                out.push_str(new);
                n += 1;
            }
            out.push(c);
        }
        if n < count {
            out.push_str(new);
        }
        return out;
    }
    text.replacen(old, new, count)
}

/// Python's `s[start:end]` on characters.
fn py_slice(chars: &[char], start: Option<i64>, end: Option<i64>) -> String {
    let n = chars.len() as i64;
    let norm = |v: i64| if v < 0 { (v + n).max(0) } else { v.min(n) };
    let s = start.map(norm).unwrap_or(0);
    let e = end.map(norm).unwrap_or(n);
    if s >= e { String::new() } else { chars[s as usize..e as usize].iter().collect() }
}

fn text_slice(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let text: Vec<char> = a.str(0)?.chars().collect();
    let (start, length, max_len) = (a.i64(2)?, a.i64(3)?, a.i64(4)?);
    let s = match a.i64(1)? {
        0 => py_slice(&text, Some(start), None),
        1 => {
            let start = start.max(-(text.len() as i64));
            py_slice(&text, Some(start), Some(start + length))
        }
        _ => {
            if max_len == 0 {
                String::new()
            } else if a.choice(5)? == "start" {
                py_slice(&text, None, Some(max_len))
            } else {
                py_slice(&text, Some(-max_len), None)
            }
        }
    };
    out([Value::Str(s)])
}

// ---------------------------------------------------------------- color

fn color_from_channels(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let c = match a.i64(0)? {
        0 => Color(vec![(a.f64(1)? / 255.0) as f32]),
        1 => Color(vec![(a.f64(4)? / 255.0) as f32, (a.f64(3)? / 255.0) as f32, (a.f64(2)? / 255.0) as f32]),
        _ => Color(vec![
            (a.f64(4)? / 255.0) as f32,
            (a.f64(3)? / 255.0) as f32,
            (a.f64(2)? / 255.0) as f32,
            (a.f64(5)? / 100.0) as f32,
        ]),
    };
    out([Value::Color(c)])
}

fn separate_color(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let c = a.color(0)?;
    let v = &c.0;
    let (r, g, b, al) = match v.len() {
        1 => (v[0], v[0], v[0], 1.0),
        3 => (v[2], v[1], v[0], 1.0),
        _ => (v[2], v[1], v[0], v[3]),
    };
    let to_num = |n: f32, max: f64| round_half_up((n as f64 * max).clamp(0.0, max));
    let vals: Vec<Value> = match a.i64(1)? {
        0 => [r, g, b, al].iter().map(|x| Value::Number(to_num(*x, 255.0))).collect(),
        1 => [r, g, b, al].iter().map(|x| Value::Number(to_num(*x, 1000.0) / 10.0)).collect(),
        _ => [r, g, b, al].iter().map(|x| Value::Color(Color(vec![*x]))).collect(),
    };
    out(vals)
}

// ---------------------------------------------------------------- random

/// chaiNNer's `_to_bytes` of a seed source.
fn source_bytes(v: &Value) -> Vec<u8> {
    match v {
        Value::Str(s) => s.as_bytes().to_vec(),
        Value::Path(p) => p.to_string_lossy().as_bytes().to_vec(),
        Value::Number(n) if n.fract() == 0.0 && n.abs() < 1e30 => int_to_bytes(*n as i128),
        Value::Number(n) => n.to_le_bytes().to_vec(),
        Value::Bool(b) => int_to_bytes(*b as i128),
        _ => Vec::new(),
    }
}

/// Python's `i.to_bytes(i.bit_length() // 8 + 1, "big", signed=True)`.
fn int_to_bytes(i: i128) -> Vec<u8> {
    let bits = 128 - i.unsigned_abs().leading_zeros() as usize;
    let len = bits / 8 + 1;
    let all = i.to_be_bytes();
    all[16 - len.min(16)..].to_vec()
}

fn derive_seed(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let seed = a.raw(0).clone();
    let sources: Vec<&Value> = (1..a.values.len()).map(|i| a.raw(i)).filter(|v| !v.is_none()).collect();
    if sources.is_empty() {
        return out([seed]);
    }
    let mut h = Sha256::new();
    h.update(source_bytes(&seed));
    for s in sources {
        h.update(source_bytes(s));
    }
    out([Value::Number(seed_from_bytes(&h.finalize()) as f64)])
}

fn random_number(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (min, max, seed) = (a.i64(0)? as i128, a.i64(1)? as i128, a.i64(2)? as i128);
    out([Value::Number(PyRandom::from_int(seed).randint(min, max)? as f64)])
}

// ---------------------------------------------------------------- directory

/// `Path.resolve()` without following links: absolute, `.`/`..` removed.
pub fn resolve(p: &Path) -> PathBuf {
    let abs = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let mut out = PathBuf::new();
    for c in abs.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

fn into_directory(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let mut dir = a.path(0)?;
    for i in 1..a.values.len() {
        if let Some(f) = a.opt_str(i)? {
            dir = resolve(&dir.join(f));
        }
    }
    out([Value::Path(dir)])
}

fn back_directory(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let mut dir = a.path(0)?;
    for _ in 0..a.usize(1)? {
        if let Some(p) = dir.parent() {
            dir = p.to_path_buf();
        }
    }
    out([Value::Path(dir)])
}

// ---------------------------------------------------------------- clipboard

fn copy_to_clipboard(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let mut cb = arboard::Clipboard::new().map_err(|e| anyhow!("Clipboard not available: {e}"))?;
    match a.raw(0) {
        Value::Image(img) => {
            let rgba = img.to_dynamic_u8().to_rgba8();
            cb.set_image(arboard::ImageData {
                width: img.width,
                height: img.height,
                bytes: rgba.into_raw().into(),
            })?;
        }
        _ => cb.set_text(a.str(0)?)?,
    }
    out([])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_string_helpers() {
        assert_eq!(py_int(" 0x1F ", 16).unwrap(), 31);
        assert_eq!(py_int("-1_000", 10).unwrap(), -1000);
        assert!(py_int("1__0", 10).is_err());
        let c: Vec<char> = "hello".chars().collect();
        assert_eq!(py_slice(&c, Some(-3), None), "llo");
        assert_eq!(py_slice(&c, Some(1), Some(3)), "el");
        assert_eq!(int_to_bytes(255), vec![0, 255]);
        assert_eq!(int_to_bytes(-1), vec![255]);
        let r = ReplacementString::new("{1}-{{x}}-{name}").unwrap();
        let m = vec![("1".to_string(), "a".to_string()), ("name".to_string(), "b".to_string())];
        assert_eq!(r.replace(&m).unwrap(), "a-{x}}-b");
    }
}
