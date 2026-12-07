//! Navi types (port of chaiNNer-org/Navi `types.ts`, `types-util.ts`,
//! `canonical.ts`, `constants.ts`).

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::fmt;
use std::rc::Rc;

pub const INCLUSIVE: u8 = 0;
pub const MIN_EXCLUSIVE: u8 = 1;
pub const MAX_EXCLUSIVE: u8 = 2;
pub const EXCLUSIVE: u8 = 3;

pub fn new_bounds(min_excl: bool, max_excl: bool) -> u8 {
    (if min_excl { MIN_EXCLUSIVE } else { 0 }) | (if max_excl { MAX_EXCLUSIVE } else { 0 })
}

pub fn is_int(n: f64) -> bool {
    n.is_finite() && n.fract() == 0.0
}

pub fn same_number(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

/// JavaScript's `String(n)` for numbers.
pub fn format_number(n: f64) -> String {
    if n.is_nan() {
        return "nan".into();
    }
    if n == f64::INFINITY {
        return "inf".into();
    }
    if n == f64::NEG_INFINITY {
        return "-inf".into();
    }
    js_number_string(n)
}

pub fn js_number_string(n: f64) -> String {
    if n == 0.0 {
        return "0".into();
    }
    if n.fract() == 0.0 && n.abs() < 1e21 {
        return format!("{}", n as i128);
    }
    let abs = n.abs();
    if (1e-7..1e21).contains(&abs) {
        // Rust's shortest round-trip representation matches JS for this range
        format!("{n}")
    } else {
        // exponent form like JS: 1e+21, 1.5e-7
        let s = format!("{n:e}");
        let (m, e) = s.split_once('e').unwrap();
        let e: i32 = e.parse().unwrap();
        format!("{m}e{}{e}", if e >= 0 { "+" } else { "" })
    }
}

#[derive(Debug)]
pub struct StructDescriptor {
    pub name: String,
    pub fields: Vec<(String, Type)>,
}

impl StructDescriptor {
    pub fn new(name: &str, fields: Vec<(String, Type)>) -> Rc<Self> {
        Rc::new(Self {
            name: name.to_string(),
            fields,
        })
    }
    pub fn default_instance(self: &Rc<Self>) -> Type {
        Type::Instance(Rc::new(Instance {
            descriptor: self.clone(),
            fields: self.fields.iter().map(|(_, t)| t.clone()).collect(),
        }))
    }
    pub fn field_index(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|(n, _)| n == name)
    }
    pub fn compare(a: &Rc<Self>, b: &Rc<Self>) -> Ordering {
        a.fields
            .len()
            .cmp(&b.fields.len())
            .then_with(|| a.name.as_bytes().cmp(b.name.as_bytes()))
    }
}

#[derive(Debug)]
pub struct Instance {
    pub descriptor: Rc<StructDescriptor>,
    pub fields: Vec<Type>,
}

impl Instance {
    pub fn field(&self, name: &str) -> Option<&Type> {
        self.descriptor.field_index(name).map(|i| &self.fields[i])
    }
}

/// A set of struct descriptors, by identity, sorted with `StructDescriptor::compare`.
#[derive(Debug, Clone)]
pub struct DescSet(pub Rc<Vec<Rc<StructDescriptor>>>);

impl DescSet {
    pub fn new(mut v: Vec<Rc<StructDescriptor>>) -> Self {
        let mut out: Vec<Rc<StructDescriptor>> = Vec::new();
        v.sort_by(StructDescriptor::compare);
        for d in v {
            if !out.iter().any(|o| Rc::ptr_eq(o, &d)) {
                out.push(d);
            }
        }
        Self(Rc::new(out))
    }
    pub fn has(&self, d: &Rc<StructDescriptor>) -> bool {
        self.0.iter().any(|o| Rc::ptr_eq(o, d))
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

#[derive(Debug, Clone)]
pub enum Type {
    Never,
    Any,
    Number,
    NumLit(f64),
    Interval { min: f64, max: f64, bounds: u8 },
    IntInterval { min: f64, max: f64 },
    NonIntInterval { min: f64, max: f64 },
    String,
    StrLit(Rc<str>),
    InvStrSet(Rc<BTreeSet<String>>),
    Struct,
    Instance(Rc<Instance>),
    InvStruct(DescSet),
    Union(Rc<Vec<Type>>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Underlying {
    Never,
    Any,
    Number,
    String,
    Struct,
    Union,
}

pub const REAL: Type = Type::Interval {
    min: f64::NEG_INFINITY,
    max: f64::INFINITY,
    bounds: INCLUSIVE,
};
pub const INT: Type = Type::IntInterval {
    min: f64::NEG_INFINITY,
    max: f64::INFINITY,
};
pub const UINT: Type = Type::IntInterval {
    min: 0.0,
    max: f64::INFINITY,
};

impl Type {
    pub fn underlying(&self) -> Underlying {
        match self {
            Type::Never => Underlying::Never,
            Type::Any => Underlying::Any,
            Type::Number
            | Type::NumLit(_)
            | Type::Interval { .. }
            | Type::IntInterval { .. }
            | Type::NonIntInterval { .. } => Underlying::Number,
            Type::String | Type::StrLit(_) | Type::InvStrSet(_) => Underlying::String,
            Type::Struct | Type::Instance(_) | Type::InvStruct(_) => Underlying::Struct,
            Type::Union(_) => Underlying::Union,
        }
    }

    pub fn is_never(&self) -> bool {
        matches!(self, Type::Never)
    }
    pub fn is_any(&self) -> bool {
        matches!(self, Type::Any)
    }

    pub fn str_lit(s: &str) -> Type {
        Type::StrLit(Rc::from(s))
    }

    pub fn instance(desc: &Rc<StructDescriptor>, fields: Vec<Type>) -> Type {
        Type::Instance(Rc::new(Instance {
            descriptor: desc.clone(),
            fields,
        }))
    }

    /// The `type` tag of the TypeScript classes, used for sorting.
    fn tag_order(&self) -> usize {
        match self {
            // number: literal, int-interval, non-int-interval, interval, number
            Type::NumLit(_) => 0,
            Type::IntInterval { .. } => 1,
            Type::NonIntInterval { .. } => 2,
            Type::Interval { .. } => 3,
            Type::Number => 4,
            // string: literal, string, inverted-set
            Type::StrLit(_) => 0,
            Type::String => 1,
            Type::InvStrSet(_) => 2,
            // struct: instance, inverted-set, struct
            Type::Instance(_) => 0,
            Type::InvStruct(_) => 1,
            Type::Struct => 2,
            _ => 0,
        }
    }

    pub fn type_id(&self) -> String {
        let mut s = String::new();
        self.write_id(&mut s);
        s
    }

    fn write_id(&self, out: &mut String) {
        match self {
            Type::Never => out.push_str("never"),
            Type::Any => out.push_str("any"),
            Type::Number => out.push_str("number"),
            Type::NumLit(v) => out.push_str(&format_number(*v)),
            Type::Interval { min, max, bounds } => out.push_str(&format_interval(*min, *max, *bounds)),
            Type::IntInterval { min, max } => {
                out.push_str(&format!("int({})", format_interval(*min, *max, INCLUSIVE)))
            }
            Type::NonIntInterval { min, max } => {
                out.push_str(&format!("nonInt({})", format_interval(*min, *max, INCLUSIVE)))
            }
            Type::String => out.push_str("string"),
            Type::StrLit(v) => out.push_str(&serde_json::to_string(&**v).unwrap()),
            Type::InvStrSet(ex) => {
                let parts: Vec<String> = ex.iter().map(|s| serde_json::to_string(s).unwrap()).collect();
                out.push_str(&format!("invStrSet({})", parts.join(" | ")));
            }
            Type::Struct => out.push_str("anyStruct"),
            Type::Instance(i) => {
                out.push_str(&i.descriptor.name);
                if !i.fields.is_empty() {
                    out.push_str(" { ");
                    for (k, (f, t)) in i.descriptor.fields.iter().zip(&i.fields).enumerate() {
                        if k > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(&f.0);
                        out.push_str(": ");
                        t.write_id(out);
                    }
                    out.push_str(" }");
                }
            }
            Type::InvStruct(ex) => {
                let names: Vec<&str> = ex.0.iter().map(|d| d.name.as_str()).collect();
                out.push_str(&format!("notStructs({})", names.join(" | ")));
            }
            Type::Union(items) => {
                for (k, t) in items.iter().enumerate() {
                    if k > 0 {
                        out.push_str(" | ");
                    }
                    t.write_id(out);
                }
            }
        }
    }

    /// Min of a number primitive (for sorting).
    fn num_min(&self) -> f64 {
        match self {
            Type::NumLit(v) => *v,
            Type::Interval { min, .. } | Type::IntInterval { min, .. } | Type::NonIntInterval { min, .. } => *min,
            _ => f64::NEG_INFINITY,
        }
    }

    // ---- number set predicates ----

    /// Whether a number primitive interval contains `n`.
    pub fn has_number(&self, n: f64) -> bool {
        match *self {
            Type::Number => true,
            Type::NumLit(v) => same_number(v, n),
            Type::Interval { min, max, bounds } => interval_has(min, max, bounds, n),
            Type::IntInterval { min, max } => is_int(n) && min <= n && n <= max,
            Type::NonIntInterval { min, max } => !is_int(n) && !n.is_infinite() && min < n && n < max,
            _ => false,
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.type_id())
    }
}

pub fn interval_has(min: f64, max: f64, bounds: u8, n: f64) -> bool {
    let lo = if bounds & MIN_EXCLUSIVE != 0 { min < n } else { min <= n };
    let hi = if bounds & MAX_EXCLUSIVE != 0 { n < max } else { n <= max };
    lo && hi
}

fn format_interval(min: f64, max: f64, bounds: u8) -> String {
    let op = match bounds {
        INCLUSIVE => "..",
        MIN_EXCLUSIVE => "!..",
        MAX_EXCLUSIVE => "..!",
        _ => "!..!",
    };
    format!("{}{}{}", format_number(min), op, format_number(max))
}

pub fn is_same_type(a: &Type, b: &Type) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b) && a.type_id() == b.type_id()
}

// ---- constructors (types-util.ts) ----

pub fn interval(min: f64, max: f64, bounds: u8) -> Type {
    if min == max {
        return if bounds == INCLUSIVE { Type::NumLit(min) } else { Type::Never };
    }
    if bounds == EXCLUSIVE && min + 1.0 == max && is_int(min) {
        return Type::NonIntInterval { min, max };
    }
    Type::Interval { min, max, bounds }
}

pub fn closed_interval(min: f64, max: f64) -> Type {
    if min == max {
        Type::NumLit(min)
    } else {
        Type::Interval { min, max, bounds: INCLUSIVE }
    }
}

pub fn int_interval(min: f64, max: f64) -> Type {
    if min == max && min.is_finite() {
        Type::NumLit(min)
    } else {
        Type::IntInterval { min, max }
    }
}

pub fn non_int_interval(min: f64, max: f64) -> Type {
    if min == max {
        Type::Never
    } else {
        Type::NonIntInterval { min, max }
    }
}

// ---- canonical ordering ----

pub fn compare_number(a: f64, b: f64) -> Ordering {
    if a == 0.0 && b == 0.0 {
        return compare_number(1.0 / a, 1.0 / b);
    }
    if a.is_finite() && b.is_finite() {
        return a.partial_cmp(&b).unwrap();
    }
    if same_number(a, b) {
        return Ordering::Equal;
    }
    if a.is_nan() {
        return Ordering::Greater;
    }
    if b.is_nan() {
        return Ordering::Less;
    }
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

fn compare_seq<T>(a: &[T], b: &[T], cmp: impl Fn(&T, &T) -> Ordering) -> Ordering {
    if a.len() != b.len() {
        return a.len().cmp(&b.len());
    }
    for (x, y) in a.iter().zip(b) {
        let r = cmp(x, y);
        if r != Ordering::Equal {
            return r;
        }
    }
    Ordering::Equal
}

pub fn compare_types(a: &Type, b: &Type) -> Ordering {
    let (ua, ub) = (a.underlying(), b.underlying());
    if ua != ub {
        return ua.cmp(&ub);
    }
    match ua {
        Underlying::Never | Underlying::Any => Ordering::Equal,
        Underlying::Number => {
            let c = compare_number(a.num_min(), b.num_min());
            if c != Ordering::Equal {
                return c;
            }
            if a.tag_order() != b.tag_order() {
                return a.tag_order().cmp(&b.tag_order());
            }
            match (a, b) {
                (Type::NumLit(x), Type::NumLit(y)) => compare_number(*x, *y),
                (Type::IntInterval { min: a1, max: a2 }, Type::IntInterval { min: b1, max: b2 })
                | (Type::NonIntInterval { min: a1, max: a2 }, Type::NonIntInterval { min: b1, max: b2 }) => {
                    compare_number(*a1, *b1).then_with(|| compare_number(*a2, *b2))
                }
                (
                    Type::Interval { min: a1, max: a2, bounds: ab },
                    Type::Interval { min: b1, max: b2, bounds: bb },
                ) => compare_number(*a1, *b1)
                    .then_with(|| compare_number(*a2, *b2))
                    .then_with(|| ab.cmp(bb)),
                _ => Ordering::Equal,
            }
        }
        Underlying::String => {
            if a.tag_order() != b.tag_order() {
                return a.tag_order().cmp(&b.tag_order());
            }
            match (a, b) {
                (Type::StrLit(x), Type::StrLit(y)) => x.as_bytes().cmp(y.as_bytes()),
                (Type::InvStrSet(x), Type::InvStrSet(y)) => {
                    if x.len() != y.len() {
                        return x.len().cmp(&y.len());
                    }
                    // BTreeSet<String> iterates in byte order
                    x.iter().cmp(y.iter())
                }
                _ => Ordering::Equal,
            }
        }
        Underlying::Struct => {
            if a.tag_order() != b.tag_order() {
                return a.tag_order().cmp(&b.tag_order());
            }
            match (a, b) {
                (Type::Instance(x), Type::Instance(y)) => {
                    if !Rc::ptr_eq(&x.descriptor, &y.descriptor) {
                        return StructDescriptor::compare(&x.descriptor, &y.descriptor);
                    }
                    compare_seq(&x.fields, &y.fields, compare_types)
                }
                (Type::InvStruct(x), Type::InvStruct(y)) => {
                    if x.len() != y.len() {
                        return x.len().cmp(&y.len());
                    }
                    compare_seq(&x.0, &y.0, StructDescriptor::compare)
                }
                _ => Ordering::Equal,
            }
        }
        Underlying::Union => match (a, b) {
            (Type::Union(x), Type::Union(y)) => compare_seq(x, y, compare_types),
            _ => Ordering::Equal,
        },
    }
}

pub fn canonicalize(types: Vec<Type>) -> Vec<Type> {
    let mut seen = std::collections::HashSet::new();
    let mut result: Vec<Type> = types.into_iter().filter(|t| seen.insert(t.type_id())).collect();
    result.sort_by(compare_types);
    result
}
