//! Type display: `prettyPrintType`, `explain`, `simpleError` and the type
//! accent colors (`pretty.ts`, `explain.ts`, `mismatch.ts`, `accentColors.ts`).

use crate::navi::chainner::named;
use crate::navi::types::{Instance, Type};
use crate::navi::*;

fn pretty_number(t: &Type) -> String {
    match *t {
        Type::IntInterval { min, max } => {
            if min == f64::NEG_INFINITY && max == f64::INFINITY {
                "int".into()
            } else if min == 0.0 && max == f64::INFINITY {
                "uint".into()
            } else if min + 1.0 == max {
                format!("{} | {}", types::format_number(min), types::format_number(max))
            } else {
                t.to_string()
            }
        }
        _ => t.to_string(),
    }
}

pub fn pretty(t: &Type, omit_default_fields: bool) -> String {
    match t {
        Type::Any | Type::Never => t.to_string(),
        Type::InvStrSet(ex) => format!(
            "not({})",
            ex.iter().map(|s| serde_json::to_string(s).unwrap()).collect::<Vec<_>>().join(" | ")
        ),
        Type::InvStruct(ex) => format!("not({})", ex.0.iter().map(|d| d.name.clone()).collect::<Vec<_>>().join(" | ")),
        Type::Instance(i) => pretty_instance(i, omit_default_fields),
        Type::Union(items) => {
            let mut lits = Vec::new();
            let mut other = Vec::new();
            for i in items.iter() {
                match *i {
                    Type::NumLit(v) if v.is_finite() => lits.push(types::format_number(v)),
                    Type::IntInterval { min, max } if min + 1.0 == max => {
                        lits.push(types::format_number(min));
                        lits.push(types::format_number(max));
                    }
                    _ => other.push(pretty(i, omit_default_fields)),
                }
            }
            lits.extend(other);
            let s = lits.join(" | ");
            if s == "false | true" { "bool".into() } else { s }
        }
        t if t.underlying() == types::Underlying::Number => pretty_number(t),
        t => t.to_string(),
    }
}

fn pretty_instance(i: &Instance, omit: bool) -> String {
    if i.fields.is_empty() {
        return i.descriptor.name.clone();
    }
    let fields: Vec<String> = i
        .descriptor
        .fields
        .iter()
        .zip(&i.fields)
        .filter(|((_, d), f)| !omit || !types::is_same_type(f, d))
        .map(|((n, _), f)| format!("{n}: {}", pretty(f, omit)))
        .collect();
    if fields.is_empty() {
        i.descriptor.name.clone()
    } else {
        format!("{} {{ {} }}", i.descriptor.name, fields.join(", "))
    }
}

fn accepted_numbers(t: &Type) -> Option<Vec<f64>> {
    let mut out = Vec::new();
    let items: Vec<Type> = match t {
        Type::Union(i) => i.to_vec(),
        o => vec![o.clone()],
    };
    for i in items {
        match i {
            Type::NumLit(v) => out.push(v),
            Type::IntInterval { min, max } if max - min < 10.0 => {
                let mut k = min;
                while k <= max {
                    out.push(k);
                    k += 1.0;
                }
            }
            _ => return None,
        }
    }
    Some(out)
}

pub fn format_channel_number(t: &Type, subject: &str) -> Option<String> {
    let nums = accepted_numbers(t)?;
    let mut known = Vec::new();
    if nums.contains(&1.0) {
        known.push("grayscale");
    }
    if nums.contains(&3.0) {
        known.push("RGB");
    }
    if nums.contains(&4.0) {
        known.push("RGBA");
    }
    if known.len() != nums.len() || known.is_empty() {
        return None;
    }
    let article = if known[0] == "grayscale" { "a" } else { "an" };
    Some(match known.len() {
        1 => format!("{article} {} {subject}", known[0]),
        2 => format!("{article} {} or {} {subject}", known[0], known[1]),
        _ => format!("{article} {}, {} or {} {subject}", known[0], known[1], known[2]),
    })
}

fn is_int_from(t: &Type, min: f64) -> bool {
    matches!(*t, Type::IntInterval { min: a, max } if a == min && max == f64::INFINITY)
}

fn explain_value(t: &Type, detailed: bool) -> Option<String> {
    let d = |base: Option<String>, detail: &str| base.map(|b| if detailed { format!("{b} {detail}") } else { b });
    match t {
        Type::Number => Some("a number".into()),
        Type::NumLit(v) => Some(format!("the number {}", types::format_number(*v))),
        Type::IntInterval { min, max } | Type::Interval { min, max, .. } | Type::NonIntInterval { min, max } => {
            let kind = if matches!(t, Type::IntInterval { .. }) { "an integer" } else { "a number" };
            Some(if *min == f64::NEG_INFINITY && *max == f64::INFINITY {
                kind.into()
            } else if *min == f64::NEG_INFINITY {
                format!("{kind} that is at most {}", types::format_number(*max))
            } else if *max == f64::INFINITY {
                format!("{kind} that is at least {}", types::format_number(*min))
            } else {
                format!("{kind} between {} and {}", types::format_number(*min), types::format_number(*max))
            })
        }
        Type::String => Some("a string".into()),
        Type::StrLit(s) => Some(format!("the string {}", serde_json::to_string(&**s).unwrap())),
        Type::InvStrSet(ex) if ex.len() == 1 && ex.contains("") => Some("a non-empty string".into()),
        Type::Instance(i) => match i.descriptor.name.as_str() {
            "Image" => {
                let (w, h, c) = (&i.fields[0], &i.fields[1], &i.fields[2]);
                if is_int_from(w, 1.0) && is_int_from(h, 1.0) {
                    if is_int_from(c, 1.0) {
                        return d(Some("an image".into()), "of any size and any colorspace");
                    }
                    return d(format_channel_number(c, "image"), "of any size");
                }
                None
            }
            "Color" => {
                if is_int_from(&i.fields[0], 1.0) {
                    return d(Some("a color".into()), "of any colorspace");
                }
                format_channel_number(&i.fields[0], "color")
            }
            "Directory" if matches!(i.fields[0], Type::String) => Some("a directory path".into()),
            "Seed" => Some("a seed (for randomness)".into()),
            _ => None,
        },
        _ => None,
    }
}

pub fn explain(t: &Type, detailed: bool, strict_union: bool) -> Option<String> {
    match t {
        Type::Any => Some("any value".into()),
        Type::Never => Some("no value".into()),
        Type::Union(items) => {
            let mut known = Vec::new();
            let mut unknown = false;
            for i in items.iter() {
                match explain_value(i, detailed) {
                    Some(e) => known.push(e),
                    None if strict_union => return None,
                    None => unknown = true,
                }
            }
            if known.is_empty() {
                return None;
            }
            if unknown {
                known.push("some other value".into());
            }
            Some(join_english(&known, "or"))
        }
        t => explain_value(t, detailed),
    }
}

pub fn join_english(items: &[String], conj: &str) -> String {
    match items.len() {
        0 => String::new(),
        1 => items[0].clone(),
        n => format!("{} {conj} {}", items[..n - 1].join(", "), items[n - 1]),
    }
}

/// (definition, assigned) descriptions for an assignment error message.
pub fn mismatch(assigned: &Type, definition: &Type) -> (String, String) {
    for (name, field) in [("Image", 2usize), ("Color", 0)] {
        if let Type::Instance(a) = assigned
            && a.descriptor.name == name
            && let Type::Instance(d) = intersect2(definition, &named(name))
            && is_disjoint_with(&a.fields[field], &d.fields[field])
        {
            let subject = name.to_lowercase();
            if let (Some(x), Some(y)) = (
                format_channel_number(&a.fields[field], &subject),
                format_channel_number(&d.fields[field], &subject),
            ) {
                return (y, x);
            }
        }
    }
    let describe = |t: &Type| explain(t, false, false).unwrap_or_else(|| format!("`{}`", pretty(t, true)));
    (describe(definition), describe(assigned))
}

/// Type colors from `src/renderer/colors.scss` (dark theme).
pub const DEFAULT_COLOR: &str = "#718096";

thread_local! {
    static COLOR_LIST: Vec<(Type, &'static str)> = vec![
        (named("Directory"), "#805ad5"),
        (named("Image"), "#d69e2e"),
        (Type::Number, "#3182ce"),
        (Type::String, "#10b52c"),
        (named("bool"), "#319795"),
        (named("Color"), "#ffffff"),
        (named("PyTorchModel"), "#dd6b20"),
        (named("OnnxModel"), "#63b3ed"),
        (named("NcnnNetwork"), "#ed64a6"),
        (named("TensorRTEngine"), "#76b900"),
    ];
}

/// `getTypeAccentColors`.
pub fn type_colors(t: &Type) -> Vec<&'static str> {
    if t.is_never() {
        return vec![DEFAULT_COLOR];
    }
    COLOR_LIST.with(|list| {
        let colors: Vec<&'static str> = list.iter().filter(|(lt, _)| !is_disjoint_with(lt, t)).map(|(_, c)| *c).collect();
        if colors.is_empty() || colors.len() == list.len() {
            vec![DEFAULT_COLOR]
        } else {
            colors
        }
    })
}
