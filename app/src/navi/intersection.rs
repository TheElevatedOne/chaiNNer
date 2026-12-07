//! Port of Navi `intersection.ts`.

use super::types::*;
use super::union::union;
use std::collections::BTreeSet;
use std::rc::Rc;

fn intersect_interval(a: (f64, f64, u8), b: (f64, f64, u8)) -> Type {
    let min = a.0.max(b.0);
    let max = a.1.min(b.1);
    if min > max {
        return Type::Never;
    }
    let min_incl = interval_has(a.0, a.1, a.2, min) && interval_has(b.0, b.1, b.2, min);
    let max_incl = interval_has(a.0, a.1, a.2, max) && interval_has(b.0, b.1, b.2, max);
    interval(min, max, new_bounds(!min_incl, !max_incl))
}

fn intersect_int_interval(amin: f64, amax: f64, b: &Type) -> Type {
    let (bmin, bmax) = match *b {
        Type::NonIntInterval { .. } => return Type::Never,
        Type::IntInterval { min, max } => (min, max),
        Type::Interval { min, max, bounds } => {
            let mut lo = min.ceil();
            let mut hi = max.floor();
            if lo == min && bounds & MIN_EXCLUSIVE != 0 {
                lo += 1.0;
            }
            if hi == max && bounds & MAX_EXCLUSIVE != 0 {
                hi -= 1.0;
            }
            (lo, hi)
        }
        _ => return Type::Never,
    };
    let min = amin.max(bmin);
    let max = amax.min(bmax);
    if min == max {
        Type::NumLit(min)
    } else if min < max {
        Type::IntInterval { min, max }
    } else {
        Type::Never
    }
}

fn intersect_non_int_interval(amin: f64, amax: f64, b: &Type) -> Type {
    let (bmin, bmax) = match *b {
        Type::NonIntInterval { min, max } | Type::Interval { min, max, .. } => (min, max),
        _ => return Type::Never,
    };
    let min = amin.max(bmin);
    let max = amax.min(bmax);
    if min >= max {
        return Type::Never;
    }
    let Type::Interval { bounds: bb, .. } = *b else {
        return Type::NonIntInterval { min, max };
    };
    let min_int = min.ceil();
    let max_int = max.floor();
    if min_int == min && max_int == max {
        return Type::NonIntInterval { min: min_int, max: max_int };
    }
    let a_has = |n: f64| !is_int(n) && amin < n && n < amax;
    if min_int >= max || max_int <= min {
        let min_excl = !a_has(min) || !interval_has(bmin, bmax, bb, min);
        let max_excl = !a_has(max) || !interval_has(bmin, bmax, bb, max);
        return Type::Interval { min, max, bounds: new_bounds(min_excl, max_excl) };
    }
    let mut items = Vec::new();
    if min_int < max_int {
        items.push(Type::NonIntInterval { min: min_int, max: max_int });
    }
    if min < min_int {
        items.push(Type::Interval { min, max: min_int, bounds: new_bounds(bb & MIN_EXCLUSIVE != 0, true) });
    }
    if max_int < max {
        items.push(Type::Interval { min: max_int, max, bounds: new_bounds(true, bb & MAX_EXCLUSIVE != 0) });
    }
    union(&items)
}

fn intersect_number(a: &Type, b: &Type) -> Type {
    if matches!(a, Type::Number) {
        return b.clone();
    }
    if matches!(b, Type::Number) {
        return a.clone();
    }
    if let Type::NumLit(v) = *a {
        return if b.has_number(v) { a.clone() } else { Type::Never };
    }
    if let Type::NumLit(v) = *b {
        return if a.has_number(v) { b.clone() } else { Type::Never };
    }
    if let Type::IntInterval { min, max } = *a {
        return intersect_int_interval(min, max, b);
    }
    if let Type::IntInterval { min, max } = *b {
        return intersect_int_interval(min, max, a);
    }
    if let Type::NonIntInterval { min, max } = *a {
        return intersect_non_int_interval(min, max, b);
    }
    if let Type::NonIntInterval { min, max } = *b {
        return intersect_non_int_interval(min, max, a);
    }
    match (a, b) {
        (&Type::Interval { min: a0, max: a1, bounds: a2 }, &Type::Interval { min: b0, max: b1, bounds: b2 }) => {
            intersect_interval((a0, a1, a2), (b0, b1, b2))
        }
        _ => Type::Never,
    }
}

fn intersect_string(a: &Type, b: &Type) -> Type {
    match (a, b) {
        (Type::String, _) => b.clone(),
        (_, Type::String) => a.clone(),
        (Type::StrLit(x), Type::StrLit(y)) => {
            if x == y {
                a.clone()
            } else {
                Type::Never
            }
        }
        (Type::StrLit(x), Type::InvStrSet(s)) | (Type::InvStrSet(s), Type::StrLit(x)) => {
            if s.contains(&**x) {
                Type::Never
            } else {
                Type::StrLit(x.clone())
            }
        }
        (Type::InvStrSet(x), Type::InvStrSet(y)) => {
            let u: BTreeSet<String> = x.union(y).cloned().collect();
            if u.len() == x.len() {
                a.clone()
            } else if u.len() == y.len() {
                b.clone()
            } else {
                Type::InvStrSet(Rc::new(u))
            }
        }
        _ => Type::Never,
    }
}

fn intersect_struct(a: &Type, b: &Type) -> Type {
    match (a, b) {
        (Type::Struct, _) => b.clone(),
        (_, Type::Struct) => a.clone(),
        (Type::Instance(x), Type::Instance(y)) => {
            if !Rc::ptr_eq(&x.descriptor, &y.descriptor) {
                return Type::Never;
            }
            if x.fields.is_empty() {
                return a.clone();
            }
            let mut fields = Vec::with_capacity(x.fields.len());
            for (p, q) in x.fields.iter().zip(&y.fields) {
                let t = intersect2(p, q);
                if t.is_never() {
                    return Type::Never;
                }
                fields.push(t);
            }
            Type::instance(&x.descriptor, fields)
        }
        (Type::Instance(i), Type::InvStruct(s)) | (Type::InvStruct(s), Type::Instance(i)) => {
            if s.has(&i.descriptor) {
                Type::Never
            } else {
                Type::Instance(i.clone())
            }
        }
        (Type::InvStruct(x), Type::InvStruct(y)) => {
            let mut all: Vec<_> = x.0.iter().cloned().collect();
            all.extend(y.0.iter().cloned());
            let u = DescSet::new(all);
            if u.len() == x.len() {
                a.clone()
            } else if u.len() == y.len() {
                b.clone()
            } else {
                Type::InvStruct(u)
            }
        }
        _ => Type::Never,
    }
}

fn intersect_value_type(a: &Type, b: &Type) -> Type {
    if a.underlying() != b.underlying() {
        return Type::Never;
    }
    match a.underlying() {
        Underlying::Number => intersect_number(a, b),
        Underlying::String => intersect_string(a, b),
        Underlying::Struct => intersect_struct(a, b),
        _ => Type::Never,
    }
}

fn as_disjoint(t: &Type) -> Vec<Type> {
    match t {
        Type::Never => Vec::new(),
        Type::Union(items) => items.to_vec(),
        other => vec![other.clone()],
    }
}

fn intersect_disjoint(a: &[Type], b: &[Type]) -> Vec<Type> {
    if a.len() == 1 && b.len() == 1 {
        return as_disjoint(&intersect_value_type(&a[0], &b[0]));
    }
    let mut result = Vec::new();
    for t1 in a {
        for t2 in b {
            match intersect_value_type(t1, t2) {
                Type::Union(items) => result.extend(items.iter().cloned()),
                Type::Never => {}
                t => result.push(t),
            }
        }
    }
    result
}

pub fn intersect(types: &[Type]) -> Type {
    let mut items: Vec<&Type> = Vec::new();
    for t in types {
        match t {
            Type::Never => return Type::Never,
            Type::Any => continue,
            _ => items.push(t),
        }
    }
    match items.len() {
        0 => return Type::Any,
        1 => return items[0].clone(),
        2 if !matches!(items[0], Type::Union(_)) && !matches!(items[1], Type::Union(_)) => {
            return intersect_value_type(items[0], items[1]);
        }
        _ => {}
    }
    let unions: Vec<Vec<Type>> = items.iter().map(|t| as_disjoint(t)).collect();
    let mut left = unions[0].clone();
    for u in &unions[1..] {
        if left.is_empty() {
            break;
        }
        left = intersect_disjoint(&left, u);
    }
    // unionValueTypes
    match left.len() {
        0 => Type::Never,
        1 => left.into_iter().next().unwrap(),
        _ => union(&left),
    }
}

pub fn intersect2(a: &Type, b: &Type) -> Type {
    intersect(&[a.clone(), b.clone()])
}

pub fn is_disjoint_with(a: &Type, b: &Type) -> bool {
    intersect2(a, b).is_never()
}
