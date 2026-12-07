//! Port of Navi `without.ts`, `relation.ts` and `value-equal.ts`.

use super::intersection::{intersect, intersect2, is_disjoint_with};
use super::types::*;
use super::union::union;
use std::collections::BTreeSet;
use std::rc::Rc;

const NAN: Type = Type::NumLit(f64::NAN);

fn complement_number(n: &Type) -> Type {
    match *n {
        Type::Number => Type::Never,
        Type::NumLit(v) => {
            if v.is_nan() {
                return REAL;
            }
            union(&[
                NAN,
                interval(f64::NEG_INFINITY, v, MAX_EXCLUSIVE),
                interval(v, f64::INFINITY, MIN_EXCLUSIVE),
            ])
        }
        Type::IntInterval { min, max } => {
            let mut items = vec![NAN];
            items.push(if min == f64::NEG_INFINITY {
                Type::NumLit(f64::NEG_INFINITY)
            } else {
                Type::Interval { min: f64::NEG_INFINITY, max: min, bounds: MAX_EXCLUSIVE }
            });
            items.push(if max == f64::INFINITY {
                Type::NumLit(f64::INFINITY)
            } else {
                Type::Interval { min: max, max: f64::INFINITY, bounds: MIN_EXCLUSIVE }
            });
            items.push(Type::NonIntInterval { min, max });
            union(&items)
        }
        Type::NonIntInterval { min, max } => {
            let mut items = vec![NAN, closed_interval(f64::NEG_INFINITY, min), closed_interval(max, f64::INFINITY)];
            if max - min > 1.0 {
                items.push(int_interval(min + 1.0, max - 1.0));
            }
            union(&items)
        }
        Type::Interval { min, max, bounds } => union(&[
            NAN,
            interval(f64::NEG_INFINITY, min, new_bounds(false, bounds & MIN_EXCLUSIVE == 0)),
            interval(max, f64::INFINITY, new_bounds(bounds & MAX_EXCLUSIVE == 0, false)),
        ]),
        _ => Type::Never,
    }
}

fn without_int_interval(lmin: f64, lmax: f64, right: &Type) -> Type {
    let left = Type::IntInterval { min: lmin, max: lmax };
    let (rmin, rmax) = match *right {
        Type::NonIntInterval { .. } => return left,
        Type::NumLit(v) => {
            if !is_int(v) {
                return left;
            }
            (v, v)
        }
        Type::Interval { min, max, bounds } => {
            let mut lo = min.ceil();
            let mut hi = max.floor();
            if lo == min && bounds & MIN_EXCLUSIVE != 0 {
                lo += 1.0;
            }
            if hi == max && bounds & MAX_EXCLUSIVE != 0 {
                hi -= 1.0;
            }
            if lo > hi {
                return left;
            }
            (lo, hi)
        }
        Type::IntInterval { min, max } => (min, max),
        _ => return left,
    };
    let mut items = Vec::new();
    if rmax < f64::INFINITY {
        let lower = lmin.max(rmax + 1.0);
        if lower <= lmax {
            items.push(int_interval(lower, lmax));
        }
    }
    if rmin > f64::NEG_INFINITY {
        let upper = lmax.min(rmin - 1.0);
        if lmin <= upper {
            items.push(int_interval(lmin, upper));
        }
    }
    union(&items)
}

fn without_number(left: &Type, right: &Type) -> Type {
    if matches!(right, Type::Number) {
        return Type::Never;
    }
    if matches!(left, Type::Number) {
        return complement_number(right);
    }
    if let Type::NumLit(v) = *left {
        return if right.has_number(v) { Type::Never } else { left.clone() };
    }
    if let Type::IntInterval { min, max } = *left {
        return without_int_interval(min, max, right);
    }
    intersect2(left, &complement_number(right))
}

fn lits(set: impl Iterator<Item = String>) -> Type {
    let items: Vec<Type> = set.map(|s| Type::str_lit(&s)).collect();
    union(&items)
}

fn without_string(left: &Type, right: &Type) -> Type {
    match (left, right) {
        (_, Type::String) => Type::Never,
        (Type::String, Type::StrLit(v)) => Type::InvStrSet(Rc::new(BTreeSet::from([v.to_string()]))),
        (Type::String, Type::InvStrSet(ex)) => lits(ex.iter().cloned()),
        (Type::StrLit(a), Type::StrLit(b)) => {
            if a == b {
                Type::Never
            } else {
                left.clone()
            }
        }
        (Type::StrLit(a), Type::InvStrSet(ex)) => {
            if !ex.contains(&**a) {
                Type::Never
            } else {
                left.clone()
            }
        }
        (Type::InvStrSet(ex), Type::StrLit(v)) => {
            if ex.contains(&**v) {
                return left.clone();
            }
            let mut e = (**ex).clone();
            e.insert(v.to_string());
            Type::InvStrSet(Rc::new(e))
        }
        (Type::InvStrSet(l), Type::InvStrSet(r)) => lits(r.iter().filter(|v| !l.contains(*v)).cloned()),
        _ => left.clone(),
    }
}

fn without_struct_instance(left: &Rc<Instance>, right: &Rc<Instance>) -> Type {
    if !Rc::ptr_eq(&left.descriptor, &right.descriptor) {
        return Type::Instance(left.clone());
    }
    if left.fields.is_empty() {
        return Type::Never;
    }
    if left.fields.len() == 1 {
        let f = without(&left.fields[0], &right.fields[0]);
        if f.is_never() {
            return Type::Never;
        }
        return Type::instance(&left.descriptor, vec![f]);
    }
    let mut subset = None;
    for (i, (l, r)) in left.fields.iter().zip(&right.fields).enumerate() {
        if !is_subset_of(l, r) {
            if subset.is_none() {
                subset = Some(i);
            } else {
                return Type::Instance(left.clone());
            }
        }
    }
    let Some(s) = subset else { return Type::Never };
    let fields = left
        .fields
        .iter()
        .enumerate()
        .map(|(i, l)| if i == s { without(l, &right.fields[i]) } else { l.clone() })
        .collect();
    Type::instance(&left.descriptor, fields)
}

fn complement_struct(s: &Type) -> Type {
    match s {
        Type::Instance(i) => {
            let Type::Instance(def) = i.descriptor.default_instance() else { unreachable!() };
            let within = without_struct_instance(&def, i);
            union(&[within, Type::InvStruct(DescSet::new(vec![i.descriptor.clone()]))])
        }
        Type::InvStruct(ex) => {
            let items: Vec<Type> = ex.0.iter().map(|d| d.default_instance()).collect();
            union(&items)
        }
        _ => Type::Never,
    }
}

fn without_struct(left: &Type, right: &Type) -> Type {
    if matches!(right, Type::Struct) {
        return Type::Never;
    }
    if matches!(left, Type::Struct) {
        return complement_struct(right);
    }
    if let (Type::Instance(l), Type::Instance(r)) = (left, right) {
        return without_struct_instance(l, r);
    }
    intersect2(left, &complement_struct(right))
}

fn without_value(left: &Type, right: &Type) -> Type {
    let items: Vec<Type> = match left {
        Type::Union(items) => items.to_vec(),
        other => vec![other.clone()],
    };
    let ru = right.underlying();
    let (same, rest): (Vec<Type>, Vec<Type>) = items.into_iter().partition(|t| t.underlying() == ru);
    if same.is_empty() {
        return left.clone();
    }
    let mut all = rest;
    for l in &same {
        all.push(match ru {
            Underlying::Number => without_number(l, right),
            Underlying::String => without_string(l, right),
            Underlying::Struct => without_struct(l, right),
            _ => l.clone(),
        });
    }
    union(&all)
}

fn complement_type(t: &Type) -> Type {
    match t {
        Type::Never => Type::Any,
        Type::Any => Type::Never,
        _ => union(&[
            without(&Type::Number, t),
            without(&Type::String, t),
            without(&Type::Struct, t),
        ]),
    }
}

pub fn without(left: &Type, right: &Type) -> Type {
    match (left, right) {
        (_, Type::Never) => left.clone(),
        (_, Type::Any) => Type::Never,
        (Type::Never, _) => Type::Never,
        (Type::Any, _) => complement_type(right),
        (_, Type::Union(items)) => {
            let mut result = left.clone();
            for r in items.iter() {
                if result.is_never() {
                    return Type::Never;
                }
                result = without_value(&result, r);
            }
            result
        }
        _ => without_value(left, right),
    }
}

pub fn is_subset_of(left: &Type, right: &Type) -> bool {
    match (left, right) {
        (Type::Never, _) => true,
        (_, Type::Any) => true,
        (_, Type::Never) => false,
        (Type::Any, _) => false,
        _ => is_same_type(&intersect(&[left.clone(), right.clone()]), left),
    }
}

fn value_count(t: &Type) -> f64 {
    match t {
        Type::Never => 0.0,
        Type::NumLit(_) | Type::StrLit(_) => 1.0,
        Type::IntInterval { min, max } => max - min + 1.0,
        Type::Instance(i) => {
            let mut total = 1.0;
            for f in &i.fields {
                total *= value_count(f);
                if total.is_infinite() {
                    break;
                }
            }
            total
        }
        Type::Union(items) => {
            let mut total = 0.0;
            for i in items.iter() {
                total += value_count(i);
                if total.is_infinite() {
                    break;
                }
            }
            total
        }
        _ => f64::INFINITY,
    }
}

pub struct ValueEquality {
    pub some_equal: bool,
    pub some_not_equal: bool,
}

pub fn value_equal(a: &Type, b: &Type) -> ValueEquality {
    if a.is_never() || b.is_never() {
        return ValueEquality { some_equal: false, some_not_equal: false };
    }
    if is_disjoint_with(a, b) {
        return ValueEquality { some_equal: false, some_not_equal: true };
    }
    if value_count(a) == 1.0 && value_count(b) == 1.0 {
        return ValueEquality { some_equal: true, some_not_equal: false };
    }
    ValueEquality { some_equal: true, some_not_equal: true }
}
