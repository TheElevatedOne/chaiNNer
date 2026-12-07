//! Port of Navi `union.ts`.

use super::types::*;
use std::collections::BTreeSet;
use std::rc::Rc;

enum U {
    One(Type),
    Many(Vec<Type>),
}

fn lit_int_interval(n: f64, bmin: f64, bmax: f64) -> Option<U> {
    if is_int(n) {
        if n == bmin - 1.0 {
            return Some(U::One(Type::IntInterval { min: n, max: bmax }));
        }
        if n == bmax + 1.0 {
            return Some(U::One(Type::IntInterval { min: bmin, max: n }));
        }
    }
    None
}

fn lit_non_int_interval(n: f64, bmin: f64, bmax: f64) -> Option<U> {
    if is_int(n) && bmin <= n && n <= bmax {
        let middle = if n == bmin {
            Type::Interval { min: n, max: n + 1.0, bounds: MAX_EXCLUSIVE }
        } else if n == bmax {
            Type::Interval { min: n - 1.0, max: n, bounds: MIN_EXCLUSIVE }
        } else {
            Type::Interval { min: n - 1.0, max: n + 1.0, bounds: EXCLUSIVE }
        };
        let mut items = vec![middle];
        let left_max = n - 1.0;
        if bmin < left_max {
            items.push(Type::NonIntInterval { min: bmin, max: left_max });
        }
        let right_min = n + 1.0;
        if right_min < bmax {
            items.push(Type::NonIntInterval { min: right_min, max: bmax });
        }
        return Some(U::Many(items));
    }
    None
}

fn lit_interval(n: f64, min: f64, max: f64, bounds: u8) -> Option<U> {
    if n.is_nan() && min == f64::NEG_INFINITY && max == f64::INFINITY && bounds == INCLUSIVE {
        return Some(U::One(Type::Number));
    }
    if min == n && bounds & MIN_EXCLUSIVE != 0 {
        return Some(U::One(Type::Interval { min, max, bounds: bounds & MAX_EXCLUSIVE }));
    }
    if max == n && bounds & MAX_EXCLUSIVE != 0 {
        return Some(U::One(Type::Interval { min, max, bounds: bounds & MIN_EXCLUSIVE }));
    }
    None
}

fn union_literal_number(a: f64, b: &Type) -> Option<U> {
    if let Type::NumLit(bv) = *b {
        if same_number(a, bv) {
            return Some(U::One(Type::NumLit(a)));
        }
        if is_int(a) && is_int(bv) {
            let (min, max) = (a.min(bv), a.max(bv));
            if min + 1.0 == max {
                return Some(U::One(Type::IntInterval { min, max }));
            }
        }
        return None;
    }
    if b.has_number(a) {
        return Some(U::One(b.clone()));
    }
    match *b {
        Type::IntInterval { min, max } => lit_int_interval(a, min, max),
        Type::NonIntInterval { min, max } => lit_non_int_interval(a, min, max),
        Type::Interval { min, max, bounds } => lit_interval(a, min, max, bounds),
        _ => None,
    }
}

fn union_int_int(amin: f64, amax: f64, bmin: f64, bmax: f64) -> Option<U> {
    let min_min = amin.min(bmin);
    let max_min = amin.max(bmin);
    let min_max = amax.min(bmax);
    let max_max = amax.max(bmax);
    if max_min - 1.0 > min_max {
        return None;
    }
    Some(U::One(Type::IntInterval { min: min_min, max: max_max }))
}

fn union_int_non_int(amin: f64, amax: f64, bmin: f64, bmax: f64) -> Option<U> {
    if bmax < amin || amax < bmin {
        return None;
    }
    let mut min = amin.max(bmin);
    let mut max = amax.min(bmax);
    let mut min_excl = min == f64::NEG_INFINITY;
    let mut max_excl = max == f64::INFINITY;
    if bmin < min {
        min -= 1.0;
        min_excl = true;
    }
    if max < bmax {
        max += 1.0;
        max_excl = true;
    }
    let mut items = vec![if min == max {
        Type::NumLit(min)
    } else {
        Type::Interval { min, max, bounds: new_bounds(min_excl, max_excl) }
    }];
    if amin < bmin {
        items.push(int_interval(amin, bmin - 1.0));
    }
    if bmin < min {
        items.push(Type::NonIntInterval { min: bmin, max: min });
    }
    if max < bmax {
        items.push(Type::NonIntInterval { min: max, max: bmax });
    }
    if bmax < amax {
        items.push(int_interval(bmax + 1.0, amax));
    }
    Some(U::Many(items))
}

fn interval_has_int_interval(min: f64, max: f64, bounds: u8, imin: f64, imax: f64) -> bool {
    let lo = if imin == f64::NEG_INFINITY { min == f64::NEG_INFINITY } else { interval_has(min, max, bounds, imin) };
    let hi = if imax == f64::INFINITY { max == f64::INFINITY } else { interval_has(min, max, bounds, imax) };
    lo && hi
}

fn union_int_interval(amin: f64, amax: f64, b: &Type) -> Option<U> {
    let Type::Interval { min: bmin, max: bmax, bounds } = *b else { return None };
    if interval_has_int_interval(bmin, bmax, bounds, amin, amax) {
        return Some(U::One(b.clone()));
    }
    if bmax < amin || amax < bmin {
        return None;
    }
    let b_int_min = bmin.ceil();
    let b_int_max = bmax.floor();
    if b_int_min > b_int_max {
        return None;
    }
    let left_max = b_int_min - 1.0;
    let right_min = b_int_max + 1.0;
    let a_has = |n: f64| is_int(n) && amin <= n && n <= amax;
    let mut result = vec![Type::Interval {
        min: bmin,
        max: bmax,
        bounds: new_bounds(
            bounds & MIN_EXCLUSIVE != 0 && !a_has(bmin),
            bounds & MAX_EXCLUSIVE != 0 && !a_has(bmax),
        ),
    }];
    if amin <= left_max && left_max != f64::NEG_INFINITY {
        result.push(int_interval(amin, left_max));
    }
    if right_min <= amax && right_min != f64::INFINITY {
        result.push(int_interval(right_min, amax));
    }
    Some(U::Many(result))
}

fn union_int(amin: f64, amax: f64, b: &Type) -> Option<U> {
    match *b {
        Type::IntInterval { min, max } => union_int_int(amin, amax, min, max),
        Type::NonIntInterval { min, max } => union_int_non_int(amin, amax, min, max),
        _ => union_int_interval(amin, amax, b),
    }
}

fn union_non_int_non_int(amin: f64, amax: f64, bmin: f64, bmax: f64) -> Option<U> {
    let ((lmin, lmax), (rmin, rmax)) = if amin < bmin { ((amin, amax), (bmin, bmax)) } else { ((bmin, bmax), (amin, amax)) };
    if lmax < rmin {
        return None;
    }
    Some(U::One(Type::NonIntInterval { min: lmin, max: lmax.max(rmax) }))
}

fn interval_has_any_integer(min: f64, max: f64, bounds: u8) -> bool {
    let m = min.floor();
    m == f64::NEG_INFINITY || interval_has(min, max, bounds, m) || interval_has(min, max, bounds, m + 1.0)
}

fn union_non_int_interval(amin: f64, amax: f64, b: &Type) -> Option<U> {
    let Type::Interval { min: bmin, max: bmax, bounds: bb } = *b else { return None };
    // b.hasNonIntInterval(a)
    if bmin <= amin && amax <= bmax {
        return Some(U::One(b.clone()));
    }
    // a.hasInterval(b)
    if !interval_has_any_integer(bmin, bmax, bb) && amin <= bmin && bmax <= amax {
        return Some(U::One(Type::NonIntInterval { min: amin, max: amax }));
    }
    if amax < bmin || bmax < amin {
        return None;
    }
    let b_min_excl = bb & MIN_EXCLUSIVE != 0;
    let b_max_excl = bb & MAX_EXCLUSIVE != 0;
    if (bmax == amin && b_max_excl) || (amax == bmin && b_min_excl) {
        return None;
    }
    let (mut min, mut max, mut min_excl, mut max_excl) = (bmin, bmax, b_min_excl, b_max_excl);
    if max == amin && !max_excl {
        max += 1.0;
        max_excl = true;
    }
    if min == amax && !min_excl {
        min -= 1.0;
        min_excl = true;
    }
    if amin < min {
        let min_int = min.floor();
        if min_int < min {
            min = min_int;
            min_excl = true;
        } else if !min_excl {
            min -= 1.0;
            min_excl = true;
        }
    }
    if max < amax {
        let max_int = max.ceil();
        if max < max_int {
            max = max_int;
            max_excl = true;
        } else if !max_excl {
            max += 1.0;
            max_excl = true;
        }
    }
    let mut items = vec![Type::Interval { min, max, bounds: new_bounds(min_excl, max_excl) }];
    if amin < min {
        items.push(Type::NonIntInterval { min: amin, max: min });
    }
    if max < amax {
        items.push(Type::NonIntInterval { min: max, max: amax });
    }
    Some(U::Many(items))
}

fn union_non_int(amin: f64, amax: f64, b: &Type) -> Option<U> {
    match *b {
        Type::NonIntInterval { min, max } => union_non_int_non_int(amin, amax, min, max),
        _ => union_non_int_interval(amin, amax, b),
    }
}

fn union_interval(a: &Type, b: &Type) -> Option<U> {
    let (Type::Interval { min: amin, max: amax, bounds: ab }, Type::Interval { min: bmin, max: bmax, bounds: bb }) = (a.clone(), b.clone()) else {
        return None;
    };
    let ((lmin, lmax, lb), (rmin, rmax, rb)) = if amin < bmin { ((amin, amax, ab), (bmin, bmax, bb)) } else { ((bmin, bmax, bb), (amin, amax, ab)) };
    if lmax < rmin {
        return None;
    }
    if lmax == rmin && lb & MAX_EXCLUSIVE != 0 && rb & MIN_EXCLUSIVE != 0 {
        return None;
    }
    let min = lmin;
    let max = lmax.max(rmax);
    let min_incl = lb & MIN_EXCLUSIVE == 0 || interval_has(rmin, rmax, rb, min);
    let max_incl = interval_has(lmin, lmax, lb, max) || interval_has(rmin, rmax, rb, max);
    let bounds = new_bounds(!min_incl, !max_incl);
    if bounds == EXCLUSIVE && min + 1.0 == max && is_int(min) {
        return Some(U::One(Type::NonIntInterval { min, max }));
    }
    Some(U::One(Type::Interval { min, max, bounds }))
}

fn union_number(a: &Type, b: &Type) -> Option<U> {
    if matches!(a, Type::Number) || matches!(b, Type::Number) {
        return Some(U::One(Type::Number));
    }
    if let Type::NumLit(v) = *a {
        return union_literal_number(v, b);
    }
    if let Type::NumLit(v) = *b {
        return union_literal_number(v, a);
    }
    if let Type::IntInterval { min, max } = *a {
        return union_int(min, max, b);
    }
    if let Type::IntInterval { min, max } = *b {
        return union_int(min, max, a);
    }
    if let Type::NonIntInterval { min, max } = *a {
        return union_non_int(min, max, b);
    }
    if let Type::NonIntInterval { min, max } = *b {
        return union_non_int(min, max, a);
    }
    union_interval(a, b)
}

fn union_inv_str(a: &Rc<BTreeSet<String>>, b: &Type) -> Type {
    match b {
        Type::StrLit(v) => {
            if !a.contains(&**v) {
                return Type::InvStrSet(a.clone());
            }
            if a.len() == 1 {
                return Type::String;
            }
            let mut ex = (**a).clone();
            ex.remove(&**v);
            Type::InvStrSet(Rc::new(ex))
        }
        Type::InvStrSet(bset) => {
            let inter: BTreeSet<String> = a.intersection(bset).cloned().collect();
            if inter.is_empty() {
                Type::String
            } else if inter.len() == a.len() {
                Type::InvStrSet(a.clone())
            } else if inter.len() == bset.len() {
                Type::InvStrSet(bset.clone())
            } else {
                Type::InvStrSet(Rc::new(inter))
            }
        }
        _ => Type::String,
    }
}

fn union_string(a: &Type, b: &Type) -> Option<U> {
    if matches!(a, Type::String) || matches!(b, Type::String) {
        return Some(U::One(Type::String));
    }
    if let Type::InvStrSet(s) = a {
        return Some(U::One(union_inv_str(s, b)));
    }
    if let Type::InvStrSet(s) = b {
        return Some(U::One(union_inv_str(s, a)));
    }
    if let (Type::StrLit(x), Type::StrLit(y)) = (a, b)
        && x == y
    {
        return Some(U::One(a.clone()));
    }
    None
}

fn union_inv_struct(a: &DescSet, b: &Type) -> Option<Type> {
    match b {
        Type::Instance(i) => {
            if !a.has(&i.descriptor) {
                return Some(Type::InvStruct(a.clone()));
            }
            if !is_same_type(b, &i.descriptor.default_instance()) {
                return None;
            }
            if a.len() == 1 {
                return Some(Type::Struct);
            }
            let ex: Vec<_> = a.0.iter().filter(|d| !Rc::ptr_eq(d, &i.descriptor)).cloned().collect();
            Some(Type::InvStruct(DescSet::new(ex)))
        }
        Type::InvStruct(bs) => {
            let inter: Vec<_> = a.0.iter().filter(|d| bs.has(d)).cloned().collect();
            Some(if inter.is_empty() {
                Type::Struct
            } else if inter.len() == a.len() {
                Type::InvStruct(a.clone())
            } else if inter.len() == bs.len() {
                Type::InvStruct(bs.clone())
            } else {
                Type::InvStruct(DescSet::new(inter))
            })
        }
        _ => None,
    }
}

fn union_struct(a: &Type, b: &Type) -> Option<U> {
    if matches!(a, Type::Struct) || matches!(b, Type::Struct) {
        return Some(U::One(Type::Struct));
    }
    if let Type::InvStruct(s) = a {
        return union_inv_struct(s, b).map(U::One);
    }
    if let Type::InvStruct(s) = b {
        return union_inv_struct(s, a).map(U::One);
    }
    let (Type::Instance(x), Type::Instance(y)) = (a, b) else { return None };
    if !Rc::ptr_eq(&x.descriptor, &y.descriptor) {
        return None;
    }
    if x.fields.is_empty() {
        return Some(U::One(a.clone()));
    }
    let fields = x.fields.iter().zip(&y.fields).map(|(p, q)| union(&[p.clone(), q.clone()])).collect();
    Some(U::One(Type::instance(&x.descriptor, fields)))
}

fn union_into_set(set: &mut Vec<Type>, mut item: Type, f: fn(&Type, &Type) -> Option<U>) {
    let mut did_change = true;
    while did_change {
        did_change = false;
        let mut i = 0usize;
        while i < set.len() {
            let Some(u) = f(&set[i], &item) else {
                i += 1;
                continue;
            };
            set.remove(i);
            did_change = true;
            match u {
                U::Many(items) => {
                    let mut it = items.into_iter();
                    item = it.next().unwrap();
                    for v in it {
                        union_into_set(set, v, f);
                    }
                    break;
                }
                U::One(t) => {
                    item = t;
                    // re-check from the same index (`i -= 1` then `i += 1`)
                }
            }
        }
    }
    set.push(item);
}

#[derive(Default)]
struct UnionBuilder {
    number: Vec<Type>,
    string: Vec<Type>,
    structs: Vec<Type>,
}

impl UnionBuilder {
    fn from_items(items: &[Type]) -> Self {
        let mut u = Self::default();
        for t in items {
            match t.underlying() {
                Underlying::Number => u.number.push(t.clone()),
                Underlying::String => u.string.push(t.clone()),
                Underlying::Struct => u.structs.push(t.clone()),
                _ => {}
            }
        }
        u
    }

    fn add(&mut self, item: &Type) {
        match item.underlying() {
            Underlying::Number => union_into_set(&mut self.number, item.clone(), union_number),
            Underlying::String => union_into_set(&mut self.string, item.clone(), union_string),
            Underlying::Struct => union_into_set(&mut self.structs, item.clone(), union_struct),
            Underlying::Union => {
                if let Type::Union(items) = item {
                    for t in items.iter() {
                        self.add(t);
                    }
                }
            }
            _ => {}
        }
    }

    fn result(self) -> Type {
        if self.number.len() == 1
            && matches!(self.number[0], Type::Number)
            && self.string.len() == 1
            && matches!(self.string[0], Type::String)
            && self.structs.len() == 1
            && matches!(self.structs[0], Type::Struct)
        {
            return Type::Any;
        }
        let mut all = self.number;
        all.extend(self.string);
        all.extend(self.structs);
        let items = canonicalize(all);
        match items.len() {
            0 => Type::Never,
            1 => items.into_iter().next().unwrap(),
            _ => Type::Union(Rc::new(items)),
        }
    }
}

pub fn union(types: &[Type]) -> Type {
    match types.len() {
        0 => return Type::Never,
        1 => return types[0].clone(),
        _ => {}
    }
    let mut items: Vec<&Type> = Vec::new();
    let mut start_union = None;
    for t in types {
        match t {
            Type::Any => return Type::Any,
            Type::Never => continue,
            Type::Union(_) => start_union = Some(items.len()),
            _ => {}
        }
        items.push(t);
    }
    match items.len() {
        0 => return Type::Never,
        1 => return items[0].clone(),
        _ => {}
    }
    let mut u = match start_union {
        Some(i) => {
            let Type::Union(inner) = items.remove(i) else { unreachable!() };
            UnionBuilder::from_items(inner)
        }
        None => UnionBuilder::default(),
    };
    for t in items {
        u.add(t);
    }
    u.result()
}

pub fn union2(a: &Type, b: &Type) -> Type {
    union(&[a.clone(), b.clone()])
}
