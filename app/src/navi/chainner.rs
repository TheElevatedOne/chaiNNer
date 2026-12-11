//! chaiNNer's Navi scope, intrinsics and JSON expressions
//! (`src/common/types/chainner-scope.ts`, `chainner-builtin.ts`, `json.ts`).

use super::builtin::{wrap_binary, wrap_unary};
use super::expr::{Expr, MatchArm, TopLevel};
use super::intersection::intersect2;
use super::scope::{Scope, ScopeBuilder};
use super::types::*;
use super::union::union;
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

const CODE: &str = r#"
struct null;
struct Sequence { length: uint }
struct Error { message: string }
def error(message: invStrSet("")): Error { Error { message } }
struct Seed;
struct Directory { path: string }
struct File { kind: string, path: string }
struct Audio;
struct Image { width: int(1..), height: int(1..), channels: int(1..) }
struct Color { channels: int(1..) }
struct Video;
struct PyTorchScript;
struct PyTorchModel {
    scale: int(1..), inputChannels: int(1..), outputChannels: int(1..),
    arch: string, size: string, subType: string, tiling: ModelTiling,
}
enum ModelTiling { Supported, Discouraged, Internal }
struct NcnnNetwork { scale: int(1..), inputChannels: int(1..), outputChannels: int(1..), nf: int(1..), fp: string }
struct OnnxModel {
    arch: string, subType: string, scaleHeight: int(1..), scaleWidth: int(1..),
    inputChannels: int(1..), outputChannels: int(1..),
}
let OnnxRemBgModel = OnnxModel { subType: "RemBg" };
let OnnxGenericModel = OnnxModel { subType: "Generic" };
struct TensorRTEngine {
    scale: int(1..), inputChannels: int(1..), outputChannels: int(1..), precision: string,
    minHeight: int(1..) | null, minWidth: int(1..) | null,
    optHeight: int(1..) | null, optWidth: int(1..) | null,
    maxHeight: int(1..) | null, maxWidth: int(1..) | null,
}
enum TrtPrecision { fp32, fp16, bf16 }
enum TrtShapeMode { fixed, dynamic }
def pytorchToOnnx(model: PyTorchModel): OnnxModel {
    OnnxModel {
        scaleHeight: model.scale, scaleWidth: model.scale,
        inputChannels: model.inputChannels, outputChannels: model.outputChannels,
    }
}
def onnxToNcnn(model: OnnxModel): NcnnNetwork {
    NcnnNetwork {
        scale: model.scaleWidth & model.scaleHeight,
        inputChannels: model.inputChannels, outputChannels: model.outputChannels,
    }
}
struct ColorSpace { channels: 1 | 3 | 4, supportsAlpha: bool }
struct DdsFormat;
struct DdsMipMaps;
struct RotateInterpolationMode;
struct TileSize { value: int }
struct AudioStream;
enum FpMode { fp32, fp16 }
def FpMode::toString(mode: FpMode) {
    match mode { FpMode::fp32 => "fp32", FpMode::fp16 => "fp16" }
}
def convenientUpscale(model: PyTorchModel | NcnnNetwork, image: Image) {
    Image {
        width: model.scale * image.width,
        height: model.scale * image.height,
        channels: if model.inputChannels == model.outputChannels { image.channels } else { model.outputChannels }
    }
}
def convenientUpscaleOnnx(model: OnnxModel, image: Image) {
    Image {
        width: model.scaleWidth * image.width,
        height: model.scaleHeight * image.height,
        channels: if model.inputChannels == model.outputChannels { image.channels } else { model.outputChannels }
    }
}
def convenientUpscaleTrt(engine: TensorRTEngine, image: Image) {
    Image {
        width: engine.scale * image.width,
        height: engine.scale * image.height,
        channels: if engine.inputChannels == engine.outputChannels { image.channels } else { engine.outputChannels }
    }
}
struct SplitFilePath { dir: Directory, basename: string, ext: string }
intrinsic def formatPattern(pattern: string, ...args: string | null): string | Error;
intrinsic def regexReplace(text: string, regex: string, replacement: string, count: uint | inf): string | Error;
intrinsic def regexFind(text: string, regex: string, pattern: string): string | Error;
intrinsic def padStart(text: string, width: uint, padding: string): string;
intrinsic def padEnd(text: string, width: uint, padding: string): string;
intrinsic def padCenter(text: string, width: uint, padding: string): string;
intrinsic def splitFilePath(path: string): SplitFilePath;
intrinsic def parseColorJson(json: string): Color;
intrinsic def getParentDirectory(path: string, times: uint): string;
intrinsic def goIntoDirectory(basePath: string, path: string): string | Error;
"#;

thread_local! {
    static SCOPE: Rc<Scope> = create();
}

fn create() -> Rc<Scope> {
    let mut b = ScopeBuilder::new("Chainner scope", Some(&super::global_scope()));
    for item in super::parse::parse_definitions(CODE).expect("chainner scope") {
        match item {
            TopLevel::Definition(d) => b.add(d).unwrap(),
            TopLevel::Intrinsic(decl) => {
                let f: super::scope::IntrinsicFn = match decl.name.as_str() {
                    "formatPattern" => format_pattern,
                    "regexReplace" => regex_replace,
                    "regexFind" => regex_find,
                    "padStart" => |_, a| Ok(pad(a, 0)),
                    "padEnd" => |_, a| Ok(pad(a, 1)),
                    "padCenter" => |_, a| Ok(pad(a, 2)),
                    "splitFilePath" => split_file_path,
                    "parseColorJson" => parse_color_json,
                    "getParentDirectory" => |_, a| Ok(get_parent_directory(&a[0], &a[1])),
                    "goIntoDirectory" => go_into_directory,
                    n => panic!("Unable to find definition for intrinsic {n}"),
                };
                b.add_intrinsic(decl, f).unwrap();
            }
        }
    }
    b.create()
}

pub fn chainner_scope() -> Rc<Scope> {
    SCOPE.with(Rc::clone)
}

/// Evaluates a named type (e.g. `Image`) in the chaiNNer scope.
pub fn named(name: &str) -> Type {
    super::evaluate(&Expr::Named(name.to_string()), &chainner_scope()).unwrap_or(Type::Never)
}

// ---------------- JSON expressions ----------------

fn num_json(v: &Value) -> f64 {
    match v {
        Value::String(s) if s == "NaN" => f64::NAN,
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        v => v.as_f64().unwrap_or(f64::NAN),
    }
}

/// `fromJson` of `src/common/types/json.ts`.
pub fn from_json(e: &Value) -> Result<Expr, String> {
    Ok(match e {
        Value::Bool(b) => Expr::Named(if *b { "true" } else { "false" }.into()),
        Value::Number(n) => Expr::Type(Type::NumLit(n.as_f64().unwrap_or(f64::NAN))),
        Value::String(s) => super::parse::parse_expression(s)?,
        Value::Array(items) => Expr::Union(items.iter().map(from_json).collect::<Result<_, _>>()?),
        Value::Object(o) => {
            let ty = o.get("type").and_then(Value::as_str).unwrap_or("");
            let items = || -> Result<Vec<Expr>, String> {
                o.get("items").and_then(Value::as_array).into_iter().flatten().map(from_json).collect()
            };
            match ty {
                "numeric-literal" => Expr::Type(Type::NumLit(num_json(&o["value"]))),
                "string-literal" => Expr::Type(Type::str_lit(o["value"].as_str().unwrap_or(""))),
                "interval" => Expr::Type(closed_interval(num_json(&o["min"]), num_json(&o["max"]))),
                "int-interval" => Expr::Type(int_interval(num_json(&o["min"]), num_json(&o["max"]))),
                "union" => Expr::Union(items()?),
                "intersection" => Expr::Intersection(items()?),
                "named" => {
                    let name = o["name"].as_str().unwrap_or("").to_string();
                    let fields: Vec<(String, Expr)> = match o.get("fields").and_then(Value::as_object) {
                        Some(f) => f.iter().map(|(k, v)| Ok((k.clone(), from_json(v)?))).collect::<Result<_, String>>()?,
                        None => vec![],
                    };
                    if fields.is_empty() {
                        Expr::Named(name)
                    } else {
                        Expr::Struct { name, spread: vec![], fields }
                    }
                }
                "field-access" => Expr::FieldAccess(
                    Box::new(from_json(&o["of"])?),
                    o["field"].as_str().unwrap_or("").to_string(),
                ),
                "function-call" => Expr::Call(
                    o["name"].as_str().unwrap_or("").to_string(),
                    o.get("args").and_then(Value::as_array).into_iter().flatten().map(from_json).collect::<Result<_, _>>()?,
                ),
                "match" => Expr::Match(
                    Box::new(from_json(&o["of"])?),
                    o.get("arms")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .map(|a| {
                            Ok(MatchArm {
                                pattern: from_json(&a["pattern"])?,
                                binding: a.get("binding").and_then(Value::as_str).map(String::from),
                                to: from_json(&a["to"])?,
                            })
                        })
                        .collect::<Result<_, String>>()?,
                ),
                t => return Err(format!("unknown expression JSON type {t:?}")),
            }
        }
        Value::Null => return Err("null expression".into()),
    })
}

// ---------------- intrinsics ----------------

fn error_desc(scope: &Rc<Scope>) -> Result<Rc<StructDescriptor>, String> {
    scope.struct_descriptor("Error")
}

fn new_error(scope: &Rc<Scope>, msg: &str) -> Type {
    match error_desc(scope) {
        Ok(d) => Type::instance(&d, vec![Type::str_lit(msg)]),
        Err(_) => Type::Never,
    }
}

fn error_default(scope: &Rc<Scope>) -> Type {
    error_desc(scope).map(|d| d.default_instance()).unwrap_or(Type::Never)
}

enum Token {
    Lit(String),
    Interp(String),
}

/// `ReplacementString`: `{name}` interpolations, `{{` escapes a brace.
fn parse_replacement(pattern: &str) -> Result<(Vec<Token>, BTreeSet<String>), String> {
    let re = regex::Regex::new(r"\{([^{}]*)\}|\{\{").unwrap();
    let content = regex::Regex::new(r"^\w+$").unwrap();
    let mut tokens = Vec::new();
    let mut names = BTreeSet::new();
    let mut last = 0;
    let mut last_str = String::new();
    for m in re.captures_iter(pattern) {
        let whole = m.get(0).unwrap();
        last_str.push_str(&pattern[last..whole.start()]);
        last = whole.end();
        match m.get(1) {
            Some(i) => {
                let name = i.as_str();
                if name.is_empty() {
                    return Err(format!(
                        "Invalid replacement pattern. {{}} is not a valid replacement. Either specify a name or id number, or escape a single \"{{\" as \"{{{{\". Full pattern: {pattern}"
                    ));
                }
                if !content.is_match(name) {
                    return Err(format!(
                        "Invalid replacement pattern. \"{{{name}}}\" is not a valid replacement. Names and ids only allow letters and digits. Full pattern: {pattern}"
                    ));
                }
                tokens.push(Token::Lit(std::mem::take(&mut last_str)));
                tokens.push(Token::Interp(name.to_string()));
                names.insert(name.to_string());
            }
            None => last_str.push('{'),
        }
    }
    last_str.push_str(&pattern[last..]);
    tokens.push(Token::Lit(last_str));
    Ok((tokens, names))
}

fn replace_tokens(tokens: &[Token], map: &HashMap<String, String>) -> Result<String, String> {
    let mut out = String::new();
    for t in tokens {
        match t {
            Token::Lit(s) => out.push_str(s),
            Token::Interp(n) => match map.get(n) {
                Some(v) => out.push_str(v),
                None => {
                    let mut keys: Vec<&String> = map.keys().collect();
                    keys.sort();
                    return Err(format!(
                        "Unknown replacement. There is no replacement with the name or id {n}. Available replacements: {}.",
                        keys.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
                    ));
                }
            },
        }
    }
    Ok(out)
}

fn format_pattern(scope: &Rc<Scope>, args: &[Type]) -> Result<Type, String> {
    let pattern = &args[0];
    if pattern.is_never() {
        return Ok(Type::Never);
    }
    let mut map: HashMap<String, Type> = HashMap::new();
    for (i, a) in args[1..].iter().enumerate() {
        if a.is_never() {
            return Ok(Type::Never);
        }
        let s = intersect2(a, &Type::String);
        if !s.is_never() {
            map.insert((i + 1).to_string(), s);
        }
    }
    let Type::StrLit(p) = pattern else {
        return Ok(union(&[Type::String, error_default(scope)]));
    };
    let (tokens, _) = match parse_replacement(p) {
        Ok(t) => t,
        Err(e) => return Ok(new_error(scope, &format!("Error: {e}"))),
    };
    let mut parts = Vec::new();
    for t in tokens {
        match t {
            Token::Lit(s) => parts.push(Type::str_lit(&s)),
            Token::Interp(n) => match map.get(&n) {
                Some(v) => parts.push(v.clone()),
                None => return Ok(new_error(scope, &format!("Invalid reference {{{n}}} in pattern."))),
            },
        }
    }
    super::builtin::intrinsic("string::concat").unwrap()(scope, &parts)
}

fn compile_regex(p: &str) -> Result<regex::Regex, String> {
    regex::Regex::new(p).map_err(|e| {
        let s = e.to_string();
        let s = s.rsplit_once("error: ").map(|x| x.1.trim().to_string()).unwrap_or(s);
        format!("Invalid regex: {s}")
    })
}

fn validate_replacement(re: &regex::Regex, names: &BTreeSet<String>) -> Result<(), String> {
    let mut avail: Vec<String> = re.capture_names().flatten().map(String::from).collect();
    avail.extend((0..re.captures_len()).map(|i| i.to_string()));
    for n in names {
        if !avail.contains(n) {
            return Err(format!(
                "Error: Invalid replacement pattern. \"{{{n}}}\" is not a valid replacement. Available replacements: {}.",
                avail.join(", ")
            ));
        }
    }
    Ok(())
}

fn captures_map(re: &regex::Regex, c: &regex::Captures) -> HashMap<String, String> {
    let mut m = HashMap::new();
    for i in 0..c.len() {
        m.insert(i.to_string(), c.get(i).map(|x| x.as_str().to_string()).unwrap_or_default());
    }
    for name in re.capture_names().flatten() {
        if let Some(v) = c.name(name) {
            m.insert(name.to_string(), v.as_str().to_string());
        }
    }
    m
}

fn regex_common(
    scope: &Rc<Scope>,
    re_t: &Type,
    rep_t: &Type,
) -> Result<(Option<regex::Regex>, Option<Vec<Token>>), Type> {
    let mut re = None;
    if let Type::StrLit(p) = re_t {
        re = Some(compile_regex(p).map_err(|e| new_error(scope, &e))?);
    }
    let mut rep = None;
    if let Type::StrLit(p) = rep_t {
        let (tokens, names) = parse_replacement(p).map_err(|e| new_error(scope, &format!("Error: {e}")))?;
        if let Some(r) = &re {
            validate_replacement(r, &names).map_err(|e| new_error(scope, &e))?;
        }
        rep = Some(tokens);
    }
    Ok((re, rep))
}

fn product(args: &[Type]) -> Vec<Vec<Type>> {
    let lists: Vec<Vec<Type>> = args
        .iter()
        .map(|t| match t {
            Type::Union(i) => i.to_vec(),
            Type::Never => vec![],
            o => vec![o.clone()],
        })
        .collect();
    let mut out = vec![vec![]];
    for l in lists {
        let mut next = Vec::new();
        for prefix in &out {
            for x in &l {
                let mut p = prefix.clone();
                p.push(x.clone());
                next.push(p);
            }
        }
        out = next;
    }
    out
}

fn regex_replace(scope: &Rc<Scope>, args: &[Type]) -> Result<Type, String> {
    let mut items = Vec::new();
    for a in product(args) {
        let (text, re_t, rep_t, count) = (&a[0], &a[1], &a[2], &a[3]);
        items.push(match regex_common(scope, re_t, rep_t) {
            Err(e) => e,
            Ok((re, rep)) => match (text, count, re, rep) {
                (Type::StrLit(t), Type::NumLit(c), Some(re), Some(rep)) => {
                    let c = *c;
                    if c == 0.0 {
                        Type::StrLit(t.clone())
                    } else {
                        let max = if c.is_nan() { 0 } else if c.is_infinite() { usize::MAX } else { c.max(0.0) as usize };
                        let mut out = String::new();
                        let mut last = 0;
                        let mut err = None;
                        for caps in re.captures_iter(t).take(max) {
                            let full = caps.get(0).unwrap();
                            out.push_str(&t[last..full.start()]);
                            match replace_tokens(&rep, &captures_map(&re, &caps)) {
                                Ok(s) => out.push_str(&s),
                                Err(e) => err = Some(e),
                            }
                            last = full.end();
                        }
                        out.push_str(&t[last..]);
                        match err {
                            Some(e) => new_error(scope, &format!("Error: {e}")),
                            None => Type::str_lit(&out),
                        }
                    }
                }
                _ => union(&[Type::String, error_default(scope)]),
            },
        });
    }
    Ok(union(&items))
}

fn regex_find(scope: &Rc<Scope>, args: &[Type]) -> Result<Type, String> {
    let mut items = Vec::new();
    for a in product(args) {
        let (text, re_t, rep_t) = (&a[0], &a[1], &a[2]);
        items.push(match regex_common(scope, re_t, rep_t) {
            Err(e) => e,
            Ok((re, rep)) => match (text, re, rep) {
                (Type::StrLit(t), Some(re), Some(rep)) => match re.captures(t) {
                    None => Type::str_lit(""),
                    Some(c) => match replace_tokens(&rep, &captures_map(&re, &c)) {
                        Ok(s) => Type::str_lit(&s),
                        Err(e) => new_error(scope, &format!("Error: {e}")),
                    },
                },
                _ => union(&[Type::String, error_default(scope)]),
            },
        });
    }
    Ok(union(&items))
}

fn pad(args: &[Type], mode: u8) -> Type {
    let mut items = Vec::new();
    for a in product(args) {
        let (Type::StrLit(text), Type::StrLit(padding)) = (&a[0], &a[2]) else {
            items.push(Type::String);
            continue;
        };
        if padding.chars().count() != 1 {
            items.push(Type::Never);
            continue;
        }
        let p = |w: f64| -> Type {
            let len = text.chars().count() as f64;
            let missing = w - len;
            if missing <= 0.0 {
                return Type::StrLit(text.clone());
            }
            let m = missing as usize;
            Type::str_lit(&match mode {
                0 => format!("{}{text}", padding.repeat(m)),
                1 => format!("{text}{}", padding.repeat(m)),
                _ => {
                    let s = m / 2;
                    format!("{}{text}{}", padding.repeat(s), padding.repeat(m - s))
                }
            })
        };
        items.push(match a[1] {
            Type::NumLit(w) => p(w),
            Type::IntInterval { min, max } if max - min <= 10.0 => {
                let mut v = Vec::new();
                let mut i = min;
                while i <= max {
                    v.push(p(i));
                    i += 1.0;
                }
                union(&v)
            }
            _ => Type::String,
        });
    }
    union(&items)
}

// ---- Node's posix `path` ----

// Node's `path` is platform dependent: POSIX rules here, Windows rules (both
// separators, drive letters) below.
#[cfg(windows)]
pub fn path_dirname(p: &str) -> String {
    match std::path::Path::new(p).parent() {
        Some(d) if !d.as_os_str().is_empty() => d.to_string_lossy().into_owned(),
        Some(_) => ".".into(),
        None => p.to_string(),
    }
}

#[cfg(windows)]
pub fn path_basename(p: &str) -> String {
    std::path::Path::new(p).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

#[cfg(windows)]
fn path_resolve(p: &str) -> String {
    use std::path::Component;
    let abs = std::path::absolute(p).unwrap_or_else(|_| std::path::PathBuf::from(p));
    let mut out = std::path::PathBuf::new();
    for c in abs.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            c => out.push(c.as_os_str()),
        }
    }
    out.to_string_lossy().into_owned()
}

#[cfg(not(windows))]
pub fn path_dirname(p: &str) -> String {
    if p.is_empty() {
        return ".".into();
    }
    let has_root = p.starts_with('/');
    let bytes = p.as_bytes();
    let mut end: Option<usize> = None;
    let mut matched_slash = true;
    for i in (1..bytes.len()).rev() {
        if bytes[i] == b'/' {
            if !matched_slash {
                end = Some(i);
                break;
            }
        } else {
            matched_slash = false;
        }
    }
    match end {
        None => if has_root { "/".into() } else { ".".into() },
        Some(1) if has_root => "//".into(),
        Some(e) => p[..e].to_string(),
    }
}

#[cfg(not(windows))]
pub fn path_basename(p: &str) -> String {
    let t = p.trim_end_matches('/');
    if t.is_empty() {
        return String::new();
    }
    t.rsplit('/').next().unwrap_or("").to_string()
}

pub fn path_extname(base: &str) -> String {
    // the last '.' that is not the first character
    match base.rfind('.') {
        Some(i) if i > 0 => base[i..].to_string(),
        _ => String::new(),
    }
}

#[cfg(not(windows))]
fn path_normalize(p: &str) -> String {
    let abs = p.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in p.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|l| *l != "..") {
                    parts.pop();
                } else if !abs {
                    parts.push("..");
                }
            }
            s => parts.push(s),
        }
    }
    let joined = parts.join("/");
    if abs {
        format!("/{joined}")
    } else if joined.is_empty() {
        ".".into()
    } else {
        joined
    }
}

#[cfg(not(windows))]
fn path_resolve(p: &str) -> String {
    if p.starts_with('/') {
        path_normalize(p)
    } else {
        let cwd = std::env::current_dir().map(|c| c.to_string_lossy().into_owned()).unwrap_or_else(|_| "/".into());
        path_normalize(&format!("{cwd}/{p}"))
    }
}

fn split_file_path(scope: &Rc<Scope>, args: &[Type]) -> Result<Type, String> {
    let sfp = scope.struct_descriptor("SplitFilePath")?;
    let dir = scope.struct_descriptor("Directory")?;
    Ok(wrap_unary(&args[0], |p| match p {
        Type::StrLit(v) => {
            let base = path_basename(v);
            let ext = path_extname(&base);
            let stem = if ext.is_empty() { base.clone() } else { base[..base.len() - ext.len()].to_string() };
            Type::instance(
                &sfp,
                vec![
                    Type::instance(&dir, vec![Type::str_lit(&path_dirname(v))]),
                    Type::str_lit(&stem),
                    Type::str_lit(&ext),
                ],
            )
        }
        _ => sfp.default_instance(),
    }))
}

fn parse_color_json(scope: &Rc<Scope>, args: &[Type]) -> Result<Type, String> {
    let color = scope.struct_descriptor("Color")?;
    Ok(wrap_unary(&args[0], |j| match j {
        Type::StrLit(v) => match serde_json::from_str::<Value>(v) {
            Ok(Value::Object(o)) if o.contains_key("kind") && o.contains_key("values") => {
                let n = o["values"].as_array().map(|a| a.len()).unwrap_or(0) as f64;
                Type::instance(&color, vec![Type::NumLit(n)])
            }
            _ => Type::Never,
        },
        _ => color.default_instance(),
    }))
}

fn get_parent_directory(p: &Type, times: &Type) -> Type {
    wrap_binary(p, times, |p, times| {
        if matches!(times, Type::NumLit(v) if *v == 0.0) {
            return p.clone();
        }
        let Type::StrLit(v) = p else { return Type::String };
        let (min, max) = match *times {
            Type::NumLit(v) => (v, v),
            Type::IntInterval { min, max } => (min, max),
            _ => return Type::String,
        };
        let mut cur = v.to_string();
        let mut i = 0.0;
        while i < min {
            let next = path_dirname(&cur);
            if next == cur {
                return Type::str_lit(&cur);
            }
            cur = next;
            i += 1.0;
        }
        if min == max {
            return Type::str_lit(&cur);
        }
        let mut values = vec![cur.clone()];
        let mut i = min;
        while i < max {
            cur = path_dirname(&cur);
            if values.contains(&cur) {
                break;
            }
            values.push(cur.clone());
            i += 1.0;
        }
        union(&values.iter().map(|s| Type::str_lit(s)).collect::<Vec<_>>())
    })
}

fn go_into_directory(scope: &Rc<Scope>, args: &[Type]) -> Result<Type, String> {
    let mut items = Vec::new();
    for a in product(args) {
        let (base, rel) = (&a[0], &a[1]);
        items.push(match rel {
            Type::StrLit(r) => {
                if r.starts_with('/') || r.starts_with('\\') {
                    new_error(scope, "Absolute paths are not allowed as folders.")
                } else if let Some(c) = r.chars().find(|c| matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*') || (*c as u32) < 0x20) {
                    new_error(scope, &format!("Invalid character '{c}' in folder name."))
                } else if let Type::StrLit(b) = base {
                    Type::str_lit(&path_resolve(&format!("{b}{}{r}", std::path::MAIN_SEPARATOR)))
                } else {
                    union(&[Type::String, error_default(scope)])
                }
            }
            _ => union(&[Type::String, error_default(scope)]),
        });
    }
    Ok(union(&items))
}
