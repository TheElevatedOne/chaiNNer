//! Navi intrinsic functions (port of `builtin/*.ts`). `number::pow` is kept
//! exact for literals and falls back to `number` otherwise.

use super::intersection::intersect2;
use super::scope::Scope;
use super::types::*;
use super::union::union;
use super::without::{value_equal, without};
use std::rc::Rc;

type R = Result<Type, String>;

pub const NAN: Type = Type::NumLit(f64::NAN);
pub const INF: Type = Type::NumLit(f64::INFINITY);
pub const NEG_INF: Type = Type::NumLit(f64::NEG_INFINITY);
pub const ZERO: Type = Type::NumLit(0.0);

fn lit(n: f64) -> Type {
    Type::NumLit(n)
}

fn values(t: &Type) -> Vec<Type> {
    match t {
        Type::Never => vec![],
        Type::Union(items) => items.to_vec(),
        other => vec![other.clone()],
    }
}

pub fn wrap_unary(a: &Type, f: impl Fn(&Type) -> Type) -> Type {
    match a {
        Type::Never => Type::Never,
        Type::Union(items) => union(&items.iter().map(&f).collect::<Vec<_>>()),
        other => f(other),
    }
}

pub fn wrap_binary(a: &Type, b: &Type, f: impl Fn(&Type, &Type) -> Type) -> Type {
    if a.is_never() || b.is_never() {
        return Type::Never;
    }
    let mut items = Vec::new();
    for x in values(a) {
        for y in values(b) {
            items.push(f(&x, &y));
        }
    }
    union(&items)
}

fn wrap_n(args: &[Type], f: &dyn Fn(&[Type]) -> Type) -> Type {
    if args.iter().any(Type::is_never) {
        return Type::Never;
    }
    let lists: Vec<Vec<Type>> = args.iter().map(values).collect();
    let mut items = Vec::new();
    let mut idx = vec![0usize; lists.len()];
    'outer: loop {
        let cur: Vec<Type> = idx.iter().zip(&lists).map(|(&i, l)| l[i].clone()).collect();
        items.push(f(&cur));
        for k in (0..idx.len()).rev() {
            idx[k] += 1;
            if idx[k] < lists[k].len() {
                continue 'outer;
            }
            idx[k] = 0;
        }
        break;
    }
    union(&items)
}

fn reduce(neutral: Type, args: &[Type], f: impl Fn(&Type, &Type) -> Type + Copy) -> Type {
    if args.is_empty() {
        return neutral;
    }
    let mut r = args[0].clone();
    for a in &args[1..] {
        r = wrap_binary(&r, a, f);
    }
    r
}

fn complexity(n: &Type) -> u32 {
    match n {
        Type::Never => 0,
        Type::NumLit(_) => 10,
        Type::IntInterval { .. } => 20,
        Type::NonIntInterval { .. } => 21,
        Type::Interval { .. } => 30,
        Type::Number => 40,
        Type::Union(items) => 5 + items.iter().map(complexity).max().unwrap_or(0),
        _ => 0,
    }
}

fn assoc_reduce(neutral: Type, args: &[Type], f: fn(&Type, &Type) -> Type) -> Type {
    match args.len() {
        0 => neutral,
        1 => args[0].clone(),
        2 => wrap_binary(&args[0], &args[1], f),
        _ => {
            let mut sorted = args.to_vec();
            sorted.sort_by_key(complexity);
            reduce(neutral, &sorted, f)
        }
    }
}

/// `fixRoundingError` from Navi: snaps results like 0.30000000000000004.
pub fn fix_rounding(n: f64) -> f64 {
    if !n.is_finite() {
        return n;
    }
    let exp15 = format!("{n:.15e}");
    let mantissa = exp15.split('e').next().unwrap_or("");
    let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    // /0{6}[0-3]\d[eE]/ at the end of the mantissa
    if digits.len() >= 8 {
        let tail = &digits[digits.len() - 8..];
        if tail[..6].chars().all(|c| c == '0') && matches!(tail.as_bytes()[6], b'0'..=b'3') {
            return format!("{n:.12e}").parse().unwrap_or(n);
        }
    }
    if is_int(n) {
        return n;
    }
    let s = js_number_string(n);
    let d: Vec<u8> = s.bytes().collect();
    if d.len() >= 8 {
        let tail = &d[d.len() - 8..];
        let nines = tail[..6].iter().all(|&c| c == b'9') && matches!(tail[6], b'6'..=b'9');
        let zeros = tail[..6].iter().all(|&c| c == b'0') && matches!(tail[6], b'0'..=b'3');
        if (nines || zeros) && tail[7].is_ascii_digit() {
            return format!("{:.*e}", 11, n).parse().unwrap_or(n);
        }
    }
    n
}

fn num_min(t: &Type) -> f64 {
    match *t {
        Type::NumLit(v) => v,
        Type::Interval { min, .. } | Type::IntInterval { min, .. } | Type::NonIntInterval { min, .. } => min,
        _ => f64::NEG_INFINITY,
    }
}
fn num_max(t: &Type) -> f64 {
    match *t {
        Type::NumLit(v) => v,
        Type::Interval { max, .. } | Type::IntInterval { max, .. } | Type::NonIntInterval { max, .. } => max,
        _ => f64::INFINITY,
    }
}
fn has(t: &Type, n: f64) -> bool {
    t.has_number(n)
}

fn is_small_int(t: &Type) -> bool {
    matches!(*t, Type::IntInterval { min, max } if max - min <= 10.0)
}

fn map_small_int(t: &Type, f: impl Fn(f64) -> Type) -> Type {
    let (min, max) = (num_min(t), num_max(t));
    let mut items = Vec::new();
    let mut i = min;
    while i <= max {
        items.push(f(i));
        i += 1.0;
    }
    union(&items)
}

fn handle_number_literals(v: &Type, default: Type, f: impl Fn(f64) -> Type) -> Type {
    match *v {
        Type::NumLit(n) => f(n),
        Type::IntInterval { min, max } if max - min <= 10.0 => map_small_int(v, f),
        _ => default,
    }
}

fn open_interval(min: f64, max: f64) -> Type {
    if min == max {
        return Type::Never;
    }
    if min + 1.0 == max && is_int(min) {
        return Type::NonIntInterval { min, max };
    }
    Type::Interval { min, max, bounds: EXCLUSIVE }
}

struct Pt {
    value: f64,
    exclusive: bool,
}

fn combine_range_points(points: &[Pt]) -> Type {
    let p: Vec<&Pt> = points.iter().filter(|p| !p.value.is_nan()).collect();
    if p.is_empty() {
        return Type::Never;
    }
    let (mut min, mut max) = (p[0].value, p[0].value);
    let (mut min_e, mut max_e) = (p[0].exclusive, p[0].exclusive);
    for q in &p[1..] {
        if q.value < min {
            min = q.value;
            min_e = q.exclusive;
        } else if q.value == min {
            min_e = min_e && q.exclusive;
        }
        if q.value > max {
            max = q.value;
            max_e = q.exclusive;
        } else if q.value == max {
            max_e = max_e && q.exclusive;
        }
    }
    interval(min, max, new_bounds(min_e, max_e))
}

fn has_literal(a: &Type, n: f64) -> bool {
    match a {
        Type::Never => false,
        Type::Union(items) => items.iter().any(|i| has_literal(i, n)),
        t => t.has_number(n),
    }
}

// ---------- add / negate ----------

fn add_literal(a: f64, b: &Type) -> Type {
    if a.is_nan() {
        return lit(a);
    }
    if let Type::NumLit(bv) = *b {
        return lit(fix_rounding(a + bv));
    }
    if a == f64::INFINITY {
        if matches!(b, Type::Number) || has(b, f64::NEG_INFINITY) {
            return union(&[NAN, INF]);
        }
        return lit(a);
    }
    if a == f64::NEG_INFINITY {
        if matches!(b, Type::Number) || has(b, f64::INFINITY) {
            return union(&[NAN, NEG_INF]);
        }
        return lit(a);
    }
    if matches!(b, Type::Number) {
        return Type::Number;
    }
    let min = fix_rounding(a + num_min(b));
    let max = fix_rounding(a + num_max(b));
    if min == max {
        return lit(min);
    }
    match *b {
        Type::IntInterval { .. } => {
            if is_int(a) {
                return Type::IntInterval { min, max };
            }
            if is_small_int(b) {
                return map_small_int(b, |i| lit(fix_rounding(i + a)));
            }
            closed_interval(min, max)
        }
        Type::NonIntInterval { .. } => {
            if is_int(a) {
                return Type::NonIntInterval { min, max };
            }
            open_interval(min, max)
        }
        Type::Interval { bounds, .. } => Type::Interval { min, max, bounds },
        _ => Type::Number,
    }
}

fn add_interval(a: &Type, b: &Type) -> Type {
    let min = fix_rounding(num_min(a) + num_min(b));
    let max = fix_rounding(num_max(a) + num_max(b));
    if min == max {
        return lit(min);
    }
    let min_incl = has(a, f64::NEG_INFINITY) || has(b, f64::NEG_INFINITY) || (has(a, num_min(a)) && has(b, num_min(b)));
    let max_incl = has(a, f64::INFINITY) || has(b, f64::INFINITY) || (has(a, num_max(a)) && has(b, num_max(b)));
    interval(min, max, new_bounds(!min_incl, !max_incl))
}

fn add_int_interval(a: &Type, b: &Type) -> Type {
    let (amin, amax) = (num_min(a), num_max(a));
    match *b {
        Type::IntInterval { min, max } => int_interval(amin + min, amax + max),
        Type::NonIntInterval { min, max } => non_int_interval(amin + min, amax + max),
        _ => {
            if num_max(b) - num_min(b) < 1.0 && is_small_int(a) {
                return map_small_int(a, |i| add_literal(i, b));
            }
            add_interval(b, a)
        }
    }
}

fn add2(a: &Type, b: &Type) -> Type {
    if let Type::NumLit(v) = *a {
        return add_literal(v, b);
    }
    if let Type::NumLit(v) = *b {
        return add_literal(v, a);
    }
    if matches!(a, Type::Number) || matches!(b, Type::Number) {
        return Type::Number;
    }
    if matches!(a, Type::IntInterval { .. }) {
        return add_int_interval(a, b);
    }
    if matches!(b, Type::IntInterval { .. }) {
        return add_int_interval(b, a);
    }
    add_interval(a, b)
}

pub fn add(args: &[Type]) -> Type {
    assoc_reduce(ZERO, args, add2)
}

pub fn negate(a: &Type) -> Type {
    wrap_unary(a, |n| match *n {
        Type::Number => Type::Number,
        Type::Interval { min, max, bounds } => Type::Interval {
            min: -max,
            max: -min,
            bounds: new_bounds(bounds & MAX_EXCLUSIVE != 0, bounds & MIN_EXCLUSIVE != 0),
        },
        Type::IntInterval { min, max } => Type::IntInterval { min: -max, max: -min },
        Type::NonIntInterval { min, max } => Type::NonIntInterval { min: -max, max: -min },
        Type::NumLit(v) => lit(-v),
        _ => Type::Never,
    })
}

pub fn subtract(a: &Type, b: &Type) -> Type {
    add(&[a.clone(), negate(b)])
}

// ---------- multiply / reciprocal ----------

fn multiply_literal(a: f64, b: &Type) -> Type {
    if a.is_nan() {
        return lit(a);
    }
    if a == 1.0 {
        return b.clone();
    }
    if a == -1.0 {
        return negate(b);
    }
    if let Type::NumLit(bv) = *b {
        return lit(fix_rounding(a * bv));
    }
    if a.is_infinite() {
        if matches!(b, Type::Number) {
            return union(&[NAN, NEG_INF, INF]);
        }
        let mut items = Vec::new();
        if has(b, 0.0) {
            items.push(NAN);
        }
        let (neg, pos) = if a > 0.0 { (NEG_INF, INF) } else { (INF, NEG_INF) };
        if num_min(b) < 0.0 {
            items.push(neg);
        }
        if num_max(b) > 0.0 {
            items.push(pos);
        }
        return union(&items);
    }
    if a == 0.0 {
        if matches!(b, Type::Number) || has(b, f64::NEG_INFINITY) || has(b, f64::INFINITY) {
            return union(&[NAN, ZERO]);
        }
        return ZERO;
    }
    if matches!(b, Type::Number) {
        return Type::Number;
    }
    let min = fix_rounding(num_min(b) * a);
    let max = fix_rounding(num_max(b) * a);
    if matches!(b, Type::IntInterval { .. }) {
        if is_small_int(b) {
            return map_small_int(b, |i| lit(fix_rounding(i * a)));
        }
        if is_int(a) {
            return if a < 0.0 { int_interval(max, min) } else { int_interval(min, max) };
        }
    }
    let min_e = !has(b, num_min(b));
    let max_e = !has(b, num_max(b));
    if a < 0.0 {
        interval(max, min, new_bounds(max_e, min_e))
    } else {
        interval(min, max, new_bounds(min_e, max_e))
    }
}

fn mul2(a: &Type, b: &Type) -> Type {
    if let Type::NumLit(v) = *a {
        return multiply_literal(v, b);
    }
    if let Type::NumLit(v) = *b {
        return multiply_literal(v, a);
    }
    if matches!(a, Type::Number) || matches!(b, Type::Number) {
        return Type::Number;
    }
    let (amin, amax, bmin, bmax) = (num_min(a), num_max(a), num_min(b), num_max(b));
    if matches!(a, Type::IntInterval { .. }) && matches!(b, Type::IntInterval { .. }) {
        let pts: Vec<f64> = [amin * bmin, amin * bmax, amax * bmin, amax * bmax]
            .into_iter()
            .map(fix_rounding)
            .filter(|x| !x.is_nan())
            .collect();
        let min = pts.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = pts.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        return int_interval(min, max);
    }
    let (ae0, ae1, be0, be1) = (!has(a, amin), !has(a, amax), !has(b, bmin), !has(b, bmax));
    let i = combine_range_points(&[
        Pt { value: fix_rounding(amin * bmin), exclusive: ae0 || be0 },
        Pt { value: fix_rounding(amin * bmax), exclusive: ae0 || be1 },
        Pt { value: fix_rounding(amax * bmin), exclusive: ae1 || be0 },
        Pt { value: fix_rounding(amax * bmax), exclusive: ae1 || be1 },
    ]);
    let has_nan = (has(a, 0.0) && (has(b, f64::INFINITY) || has(b, f64::NEG_INFINITY)))
        || (has(b, 0.0) && (has(a, f64::INFINITY) || has(a, f64::NEG_INFINITY)));
    if has_nan { union(&[NAN, i]) } else { i }
}

pub fn multiply(args: &[Type]) -> Type {
    assoc_reduce(lit(1.0), args, mul2)
}

fn reciprocal_literal(v: f64) -> Type {
    if v == 0.0 { union(&[NEG_INF, INF]) } else { lit(1.0 / v) }
}

struct Range {
    min: f64,
    max: f64,
    min_e: bool,
    max_e: bool,
}

impl Range {
    fn from(n: &Type) -> Range {
        match *n {
            Type::NumLit(v) => Range { min: v, max: v, min_e: false, max_e: false },
            _ => {
                let (min, max) = (num_min(n), num_max(n));
                Range { min, max, min_e: !has(n, min), max_e: !has(n, max) }
            }
        }
    }
    fn has(&self, n: f64) -> bool {
        if n == self.min && !self.min_e {
            return true;
        }
        if n == self.max && !self.max_e {
            return true;
        }
        self.min < n && n < self.max
    }
    fn some_less(&self, r: &Range) -> bool {
        self.min < r.max
    }
    fn some_less_equal(&self, r: &Range) -> bool {
        self.min < r.max || (self.min == r.max && !self.min_e && !r.max_e)
    }
}

fn reciprocal_positive(min: f64, max: f64, min_e: bool, max_e: bool) -> Type {
    interval(1.0 / max, 1.0 / (if min == 0.0 || min.is_nan() { 0.0 } else { min }), new_bounds(max_e, min_e))
}

fn reciprocal_interval(n: &Range) -> Type {
    if n.min == f64::NEG_INFINITY && n.max == f64::INFINITY {
        if n.min_e && n.max_e {
            return union(&[
                Type::Interval { min: f64::NEG_INFINITY, max: 0.0, bounds: MAX_EXCLUSIVE },
                Type::Interval { min: 0.0, max: f64::INFINITY, bounds: MIN_EXCLUSIVE },
            ]);
        }
        return REAL;
    }
    let mut items = Vec::new();
    if n.has(0.0) {
        items.push(NEG_INF);
        items.push(INF);
    }
    if n.max > 0.0 {
        items.push(reciprocal_positive(
            if n.min < 0.0 { 0.0 } else { n.min },
            n.max,
            if n.min < 0.0 { false } else { n.min_e },
            n.max_e,
        ));
    }
    if n.min < 0.0 {
        items.push(negate(&reciprocal_positive(
            if n.max > 0.0 { 0.0 } else { -n.max },
            -n.min,
            if n.max > 0.0 { false } else { n.max_e },
            n.min_e,
        )));
    }
    union(&items)
}

pub fn reciprocal(a: &Type) -> Type {
    wrap_unary(a, |n| match *n {
        Type::Number => Type::Number,
        Type::NumLit(v) => reciprocal_literal(v),
        Type::IntInterval { min, max } => {
            if is_small_int(n) {
                return map_small_int(n, reciprocal_literal);
            }
            let mut items = Vec::new();
            if has(n, 0.0) {
                items.push(NEG_INF);
                items.push(INF);
            }
            if min < 0.0 {
                if min == f64::NEG_INFINITY {
                    items.push(Type::Interval { min: 1.0 / (-1f64).min(max), max: 0.0, bounds: MAX_EXCLUSIVE });
                } else {
                    items.push(closed_interval(1.0 / (-1f64).min(max), 1.0 / min));
                }
            }
            if max > 0.0 {
                if max == f64::INFINITY {
                    items.push(Type::Interval { min: 0.0, max: 1.0 / 1f64.max(min), bounds: MIN_EXCLUSIVE });
                } else {
                    items.push(closed_interval(1.0 / max, 1.0 / 1f64.max(min)));
                }
            }
            union(&items)
        }
        _ => reciprocal_interval(&Range::from(n)),
    })
}

pub fn divide(a: &Type, b: &Type) -> Type {
    multiply(&[a.clone(), reciprocal(b)])
}

// ---------- rounding ----------

fn js_round(n: f64) -> f64 {
    (n + 0.5).floor()
}

fn int_result(min: f64, max: f64, r: &Range) -> Type {
    if min == max {
        return lit(min);
    }
    if min.is_finite() && max.is_finite() {
        return Type::IntInterval { min, max };
    }
    let mut items = vec![Type::IntInterval { min, max }];
    if min == f64::NEG_INFINITY && !r.min_e {
        items.push(NEG_INF);
    }
    if max == f64::INFINITY && !r.max_e {
        items.push(INF);
    }
    union(&items)
}

pub fn round(a: &Type) -> Type {
    wrap_unary(a, |n| match *n {
        Type::NumLit(v) => lit(js_round(v)),
        Type::IntInterval { .. } => n.clone(),
        Type::Number => union(&[NAN, NEG_INF, INF, INT]),
        _ => {
            let r = Range::from(n);
            let min = js_round(r.min);
            let mut max = js_round(r.max);
            let ends5 = r.max.is_finite() && !is_int(r.max) && (r.max - js_round(r.max)).abs() == 0.5;
            if r.max_e && ends5 {
                max -= 1.0;
            }
            int_result(min, max, &r)
        }
    })
}

pub fn floor(a: &Type) -> Type {
    wrap_unary(a, |n| match *n {
        Type::NumLit(v) => lit(v.floor()),
        Type::IntInterval { .. } => n.clone(),
        Type::Number => union(&[NAN, NEG_INF, INF, INT]),
        _ => {
            let r = Range::from(n);
            let min = r.min.floor();
            let mut max = r.max.floor();
            if r.max_e && is_int(r.max) {
                max -= 1.0;
            }
            int_result(min, max, &r)
        }
    })
}

pub fn ceil(a: &Type) -> Type {
    negate(&floor(&negate(a)))
}

// ---------- modulo ----------

fn modulo_literal(a: &Type, b: f64) -> Type {
    let bt = lit(b);
    let mut result = subtract(a, &multiply(&[bt.clone(), floor(&divide(a, &bt))]));
    if b > 0.0 {
        result = intersect2(&result, &Type::Interval { min: 0.0, max: b, bounds: MAX_EXCLUSIVE });
    }
    if b < 0.0 {
        result = intersect2(&result, &Type::Interval { min: b, max: 0.0, bounds: MIN_EXCLUSIVE });
    }
    result
}

fn modulo_non_trivial(a: &Type, b: &Type) -> Type {
    wrap_binary(a, b, |a, b| {
        if let Type::NumLit(v) = *b {
            return modulo_literal(a, v);
        }
        if is_small_int(b) {
            return map_small_int(b, |i| modulo_literal(a, i));
        }
        let mut result = subtract(a, &multiply(&[b.clone(), floor(&divide(a, b))]));
        if !matches!(b, Type::Number) {
            let (min, max) = (num_min(b), num_max(b));
            if min >= 0.0 && max > 0.0 {
                result = intersect2(&result, &Type::Interval { min: 0.0, max, bounds: MAX_EXCLUSIVE });
            } else if min < 0.0 && max <= 0.0 {
                result = intersect2(&result, &Type::Interval { min, max: 0.0, bounds: MIN_EXCLUSIVE });
            } else if min < 0.0 && max > 0.0 {
                result = intersect2(&result, &Type::Interval { min, max, bounds: EXCLUSIVE });
            }
        }
        result
    })
}

pub fn modulo(a: &Type, b: &Type) -> Type {
    let mut a = a.clone();
    let mut b = without(b, &ZERO);
    if a.is_never() || b.is_never() {
        return Type::Never;
    }
    let mut trivial = Vec::new();
    if has_literal(&a, f64::NAN) || has_literal(&a, f64::INFINITY) || has_literal(&a, f64::NEG_INFINITY) || has_literal(&b, f64::NAN) {
        trivial.push(NAN);
        a = without(&a, &union(&[NAN, NEG_INF, INF]));
        b = without(&b, &NAN);
        if a.is_never() || b.is_never() {
            return union(&trivial);
        }
    }
    if has_literal(&b, f64::INFINITY) {
        let pos = intersect2(&a, &Type::Interval { min: 0.0, max: f64::INFINITY, bounds: MAX_EXCLUSIVE });
        let neg = intersect2(&a, &Type::Interval { min: f64::NEG_INFINITY, max: 0.0, bounds: EXCLUSIVE });
        if !pos.is_never() {
            trivial.push(pos);
        }
        if !neg.is_never() {
            trivial.push(INF);
        }
        b = without(&b, &INF);
        if b.is_never() {
            return union(&trivial);
        }
    }
    if has_literal(&b, f64::NEG_INFINITY) {
        let pos = intersect2(&a, &Type::Interval { min: 0.0, max: f64::INFINITY, bounds: EXCLUSIVE });
        let neg = intersect2(&a, &Type::Interval { min: f64::NEG_INFINITY, max: 0.0, bounds: MIN_EXCLUSIVE });
        if !pos.is_never() {
            trivial.push(NEG_INF);
        }
        if !neg.is_never() {
            trivial.push(neg);
        }
        b = without(&b, &NEG_INF);
        if b.is_never() {
            return union(&trivial);
        }
    }
    trivial.push(modulo_non_trivial(&a, &b));
    union(&trivial)
}

// ---------- min / max ----------

fn min_get_max(a: f64, ae: bool, b: f64, be: bool) -> (f64, bool) {
    if a == b {
        (a, ae || be)
    } else if a < b {
        (a, ae)
    } else {
        (b, be)
    }
}

fn minimum_literal(a: f64, b: &Type) -> Type {
    if a.is_nan() {
        return lit(a);
    }
    if a == f64::INFINITY {
        return b.clone();
    }
    if let Type::NumLit(bv) = *b {
        return lit(a.min(bv));
    }
    if matches!(b, Type::Number) {
        return union(&[NAN, closed_interval(f64::NEG_INFINITY, a)]);
    }
    let (bmin, bmax) = (num_min(b), num_max(b));
    if a <= bmin {
        return lit(a);
    }
    if bmax <= a {
        return b.clone();
    }
    match *b {
        Type::IntInterval { .. } => {
            let ai = a.floor();
            if ai == a {
                return Type::IntInterval { min: bmin, max: ai };
            }
            union(&[int_interval(bmin, ai), lit(a)])
        }
        Type::NonIntInterval { .. } => {
            let ai = a.floor();
            if ai == a {
                return union(&[non_int_interval(bmin, ai), lit(ai)]);
            }
            if ai == bmin {
                return Type::Interval { min: bmin, max: a, bounds: MIN_EXCLUSIVE };
            }
            union(&[Type::NonIntInterval { min: bmin, max: ai }, Type::Interval { min: ai, max: a, bounds: MIN_EXCLUSIVE }])
        }
        Type::Interval { bounds, .. } => Type::Interval { min: bmin, max: a, bounds: new_bounds(bounds & MIN_EXCLUSIVE != 0, false) },
        _ => Type::Number,
    }
}

fn min2(a: &Type, b: &Type) -> Type {
    if let Type::NumLit(v) = *a {
        return minimum_literal(v, b);
    }
    if let Type::NumLit(v) = *b {
        return minimum_literal(v, a);
    }
    let min_number = |b: &Type| {
        if matches!(b, Type::Number) {
            return Type::Number;
        }
        let (max, me) = min_get_max(f64::INFINITY, false, num_max(b), !has(b, num_max(b)));
        union(&[NAN, Type::Interval { min: f64::NEG_INFINITY, max, bounds: new_bounds(false, me) }])
    };
    if matches!(a, Type::Number) {
        return min_number(b);
    }
    if matches!(b, Type::Number) {
        return min_number(a);
    }
    let int_first = |a: &Type, b: &Type| -> Type {
        let (amin, amax, bmin, bmax) = (num_min(a), num_max(a), num_min(b), num_max(b));
        if amax <= bmin {
            return a.clone();
        }
        if bmax <= amin {
            return b.clone();
        }
        match *b {
            Type::NonIntInterval { .. } => {
                let (max, me) = min_get_max(amax, !has(a, amax), bmax, true);
                if bmin < amin {
                    return union(&[
                        Type::NonIntInterval { min: bmin, max: amin },
                        Type::Interval { min: amin, max, bounds: new_bounds(false, me) },
                    ]);
                }
                if bmin == f64::NEG_INFINITY {
                    interval(bmin, max, new_bounds(true, me))
                } else {
                    union(&[int_interval(amin, bmin), interval(bmin, max, new_bounds(false, me))])
                }
            }
            Type::IntInterval { .. } => Type::IntInterval { min: amin.min(bmin), max: amax.min(bmax) },
            Type::Interval { bounds, .. } => {
                let (max, me) = min_get_max(amax, !has(a, amax), bmax, bounds & MAX_EXCLUSIVE != 0);
                if bmin <= amin {
                    let min_incl = has(a, bmin) || has(b, bmin);
                    return Type::Interval { min: bmin, max, bounds: new_bounds(!min_incl, me) };
                }
                union(&[int_interval(amin, bmin.floor()), interval(bmin, max, new_bounds(bounds & MIN_EXCLUSIVE != 0, me))])
            }
            _ => Type::Number,
        }
    };
    if matches!(a, Type::IntInterval { .. }) {
        return int_first(a, b);
    }
    if matches!(b, Type::IntInterval { .. }) {
        return int_first(b, a);
    }
    let non_int_first = |a: &Type, b: &Type| -> Type {
        let (amin, amax, bmin, bmax) = (num_min(a), num_max(a), num_min(b), num_max(b));
        if amax <= bmin {
            return a.clone();
        }
        if bmax <= amin {
            return b.clone();
        }
        match *b {
            Type::NonIntInterval { .. } => Type::NonIntInterval { min: amin.min(bmin), max: amax.min(bmax) },
            Type::Interval { bounds, .. } => {
                let bme = bounds & MIN_EXCLUSIVE != 0;
                let (max, me) = min_get_max(amax, true, bmax, bounds & MAX_EXCLUSIVE != 0);
                if bmin <= amin {
                    return interval(bmin, max, new_bounds(bme, me));
                }
                if is_int(bmin) {
                    union(&[non_int_interval(amin, bmin), interval(bmin, max, new_bounds(bme, me))])
                } else {
                    let bi = bmin.floor();
                    union(&[non_int_interval(amin, bi), interval(bi, max, new_bounds(true, me))])
                }
            }
            _ => Type::Number,
        }
    };
    if matches!(a, Type::NonIntInterval { .. }) {
        return non_int_first(a, b);
    }
    if matches!(b, Type::NonIntInterval { .. }) {
        return non_int_first(b, a);
    }
    // interval, interval
    let (Type::Interval { min: amin, max: amax, bounds: ab }, Type::Interval { min: bmin, max: bmax, bounds: bb }) = (a, b) else {
        return Type::Number;
    };
    if amax <= bmin {
        return a.clone();
    }
    if bmax <= amin {
        return b.clone();
    }
    let (max, me) = min_get_max(*amax, ab & MAX_EXCLUSIVE != 0, *bmax, bb & MAX_EXCLUSIVE != 0);
    let min = amin.min(*bmin);
    let min_incl = has(a, min) || has(b, min);
    Type::Interval { min, max, bounds: new_bounds(!min_incl, me) }
}

pub fn minimum(args: &[Type]) -> Type {
    reduce(INF, args, min2)
}

pub fn maximum(args: &[Type]) -> Type {
    reduce(NEG_INF, args, |a, b| negate(&wrap_binary(&negate(a), &negate(b), min2)))
}

// ---------- trig / exp / log / pow ----------

fn trig(a: &Type, f: fn(f64) -> f64, extrema: &[i32]) -> Type {
    let sine = Type::Interval { min: -1.0, max: 1.0, bounds: INCLUSIVE };
    wrap_unary(a, |a| match *a {
        Type::NumLit(v) => lit(f(v)),
        Type::Number => union(&[NAN, sine.clone()]),
        _ if is_small_int(a) => map_small_int(a, |i| lit(f(i))),
        _ => {
            let (amin, amax) = (num_min(a), num_max(a));
            let mut range = sine.clone();
            let tau = 2.0 * std::f64::consts::PI;
            if amax - amin < tau {
                let offset = (amax / tau).floor() * tau;
                let (min, max) = (amin - offset, amax - offset);
                let mut pts = vec![
                    Pt { value: f(min), exclusive: !has(a, amin) },
                    Pt { value: f(max), exclusive: !has(a, amax) },
                ];
                for &i in extrema {
                    let x = (i as f64 * std::f64::consts::PI) / 2.0;
                    if min < x && x < max {
                        pts.push(Pt { value: js_round(f(x)), exclusive: false });
                    }
                }
                range = combine_range_points(&pts);
            }
            if has(a, f64::NEG_INFINITY) || has(a, f64::INFINITY) {
                union(&[NAN, range])
            } else {
                range
            }
        }
    })
}

fn exp(a: &Type) -> Type {
    wrap_unary(a, |a| match *a {
        Type::Number => union(&[NAN, closed_interval(0.0, f64::INFINITY)]),
        Type::NumLit(v) => lit(fix_rounding(v.exp())),
        _ if is_small_int(a) => map_small_int(a, |i| lit(fix_rounding(i.exp()))),
        _ => closed_interval(fix_rounding(num_min(a).exp()), fix_rounding(num_max(a).exp())),
    })
}

fn log_lit(v: f64) -> Type {
    if v <= 0.0 { Type::Never } else { lit(fix_rounding(v.ln())) }
}

fn log(a: &Type) -> Type {
    wrap_unary(a, |a| match *a {
        Type::Number => Type::Number,
        Type::NumLit(v) => log_lit(v),
        _ if num_max(a) <= 0.0 => Type::Never,
        _ if is_small_int(a) => map_small_int(a, log_lit),
        _ => closed_interval(fix_rounding(num_min(a).max(0.0).ln()), fix_rounding(num_max(a).ln())),
    })
}

fn pow(a: &Type, b: &Type) -> Type {
    wrap_binary(a, b, |a, b| match (a, b) {
        (Type::NumLit(x), Type::NumLit(y)) => lit(fix_rounding(x.powf(*y))),
        _ => Type::Number,
    })
}

// ---------- comparison ----------

fn handle_nan(n: &Type) -> (bool, Option<Type>) {
    match *n {
        Type::IntInterval { .. } | Type::NonIntInterval { .. } | Type::Interval { .. } => (false, Some(n.clone())),
        Type::Number => (true, Some(REAL)),
        Type::NumLit(v) if v.is_nan() => (true, None),
        _ => (false, Some(n.clone())),
    }
}

fn compare(a: &Type, b: &Type, inclusive: bool) -> Type {
    let (t, f) = super::bool_types();
    let bool_t = union(&[t.clone(), f.clone()]);
    wrap_binary(a, b, |a, b| {
        let real = |a: &Type, b: &Type| {
            let (l, r) = (Range::from(a), Range::from(b));
            let (some, other) = if inclusive {
                (l.some_less_equal(&r), r.some_less(&l))
            } else {
                (l.some_less(&r), r.some_less_equal(&l))
            };
            if some {
                if other { bool_t.clone() } else { t.clone() }
            } else {
                f.clone()
            }
        };
        let (an, aw) = handle_nan(a);
        let (bn, bw) = handle_nan(b);
        if an || bn {
            if let (Some(x), Some(y)) = (&aw, &bw) {
                return union(&[f.clone(), real(x, y)]);
            }
            return f.clone();
        }
        real(aw.as_ref().unwrap(), bw.as_ref().unwrap())
    })
}

// ---------- strings ----------

fn char_len(s: &str) -> f64 {
    s.chars().count() as f64
}

fn to_string(a: &Type) -> Type {
    wrap_unary(a, |a| match a {
        Type::String | Type::StrLit(_) | Type::InvStrSet(_) => a.clone(),
        Type::NumLit(v) if is_int(*v) && v.abs() <= 9007199254740991.0 => Type::str_lit(&js_number_string(*v)),
        _ => Type::String,
    })
}

fn concat(args: &[Type]) -> Type {
    reduce(Type::str_lit(""), args, |a, b| match (a, b) {
        (Type::StrLit(x), Type::StrLit(y)) => Type::str_lit(&format!("{x}{y}")),
        _ => Type::String,
    })
}

fn string_len(a: &Type) -> Type {
    wrap_unary(a, |s| match s {
        Type::StrLit(v) => lit(char_len(v)),
        Type::InvStrSet(ex) if ex.contains("") => Type::IntInterval { min: 1.0, max: f64::INFINITY },
        _ => UINT,
    })
}

fn index_of(a: &Type, b: &Type) -> Type {
    wrap_binary(a, b, |text, needle| {
        if let Type::StrLit(n) = needle
            && n.is_empty()
        {
            return lit(0.0);
        }
        if let Type::StrLit(t) = text {
            if let Type::StrLit(n) = needle {
                return match t.find(&**n) {
                    None => NAN,
                    Some(i) => lit(char_len(&t[..i])),
                };
            }
            let max = (char_len(t) - 1.0).max(0.0);
            return union(&[int_interval(0.0, max), NAN]);
        }
        union(&[UINT, NAN])
    })
}

fn is_num(t: &Type, n: f64) -> bool {
    matches!(*t, Type::NumLit(v) if v == n)
}

fn string_slice(args: &[Type]) -> Type {
    wrap_n(args, &|a| {
        let (s, start, length) = (&a[0], &a[1], &a[2]);
        if is_num(length, 0.0) {
            return Type::str_lit("");
        }
        if is_num(start, 0.0) && is_num(length, f64::INFINITY) {
            return s.clone();
        }
        let Type::StrLit(sv) = s else { return Type::String };
        let chars: Vec<char> = sv.chars().collect();
        let n = chars.len() as f64;
        let (smin, smax) = (num_min(start), num_max(start));
        let min = (-n).max(smin.min(n));
        let mut max = (-n).max(smax.min(n));
        max = max.min(min + n);
        if max - min >= 10.0 {
            return Type::String;
        }
        let mut offsets: Vec<f64> = Vec::new();
        let mut i = min;
        while i <= max {
            offsets.push(if i < 0.0 { i + n } else { i });
            i += 1.0;
        }
        offsets.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut subs = std::collections::BTreeSet::new();
        for off in offsets {
            let rest = n - off;
            let lengths: Vec<f64> = match *length {
                Type::NumLit(l) => vec![l.min(rest)],
                Type::IntInterval { min, max } => {
                    let (lo, hi) = (min.min(rest), max.min(rest));
                    if hi - lo >= 10.0 {
                        return Type::String;
                    }
                    let mut v = Vec::new();
                    let mut k = lo;
                    while k <= hi {
                        v.push(k);
                        k += 1.0;
                    }
                    v
                }
                _ => return Type::String,
            };
            for l in lengths {
                let o = off as usize;
                let e = (off + l) as usize;
                subs.insert(chars[o.min(chars.len())..e.min(chars.len())].iter().collect::<String>());
            }
        }
        union(&subs.into_iter().map(|s| Type::str_lit(&s)).collect::<Vec<_>>())
    })
}

fn repeat(a: &Type, b: &Type) -> Type {
    wrap_binary(a, b, |text, count| {
        if let Type::StrLit(t) = text
            && t.is_empty()
        {
            return Type::str_lit("");
        }
        handle_number_literals(count, Type::String, |i| {
            if i == 0.0 {
                return Type::str_lit("");
            }
            if i == 1.0 {
                return text.clone();
            }
            match text {
                Type::StrLit(t) => Type::str_lit(&t.repeat(i as usize)),
                _ => Type::String,
            }
        })
    })
}

fn string_replace(args: &[Type]) -> Type {
    wrap_n(args, &|a| {
        let (s, old, new, count) = (&a[0], &a[1], &a[2], &a[3]);
        if is_num(count, 0.0) {
            return s.clone();
        }
        if let (Type::StrLit(o), Type::StrLit(n)) = (old, new)
            && o == n
        {
            return s.clone();
        }
        if let (Type::StrLit(sv), Type::StrLit(o), Type::StrLit(n)) = (s, old, new) {
            return handle_number_literals(count, Type::String, |c| Type::str_lit(&replace_n(sv, o, n, c)));
        }
        Type::String
    })
}

/// JS `s.replace(/old/gu, ...)` replacing the first `count` matches.
pub fn replace_n(s: &str, old: &str, new: &str, count: f64) -> String {
    if count == 0.0 {
        return s.to_string();
    }
    if old.is_empty() {
        // an empty pattern matches between every code point
        let mut out = String::new();
        let mut i = 0.0;
        for c in s.chars() {
            out.push_str(if i < count { new } else { "" });
            i += 1.0;
            out.push(c);
        }
        if i < count {
            out.push_str(new);
        }
        return out;
    }
    let mut out = String::new();
    let mut rest = s;
    let mut i = 0.0;
    while let Some(p) = rest.find(old) {
        out.push_str(&rest[..p]);
        out.push_str(if i < count { new } else { old });
        i += 1.0;
        rest = &rest[p + old.len()..];
    }
    out.push_str(rest);
    out
}

fn parse_int(a: &Type, b: &Type) -> Type {
    let range = union(&[INT, NAN]);
    wrap_binary(a, b, |s, base| {
        let Type::StrLit(sv) = s else { return range.clone() };
        let text = sv.trim().to_string();
        handle_number_literals(base, range.clone(), |n| {
            let negative = text.starts_with('-');
            let mut t = text.trim_start_matches(['+', '-']).to_string();
            if !text.is_empty() && (text.starts_with('+') || text.starts_with('-')) {
                t = text[1..].to_string();
            }
            let strip = |t: &str, p: &str| {
                if t.len() >= 2 && t[..2].eq_ignore_ascii_case(p) { t[2..].to_string() } else { t.to_string() }
            };
            if n == 2.0 {
                t = strip(&t, "0b");
            }
            if n == 8.0 {
                t = strip(&t, "0o");
            }
            if n == 16.0 {
                t = strip(&t, "0x");
            }
            let radix = n as u32;
            if t.is_empty() || !t.chars().all(|c| c.to_digit(36).is_some_and(|d| d < radix)) {
                return NAN;
            }
            let mut v = 0f64;
            for c in t.chars() {
                v = v * n + c.to_digit(36).unwrap() as f64;
            }
            lit(if negative { -v } else { v })
        })
    })
}

// ---------- bool / any ----------

fn bool_reduce(args: &[Type], and: bool) -> Type {
    let (t, f) = super::bool_types();
    reduce(t.clone(), args, |a, b| {
        let is_t = |x: &Type| matches!(x, Type::Instance(i) if i.descriptor.name == "true");
        let r = if and { is_t(a) && is_t(b) } else { is_t(a) || is_t(b) };
        if r { t.clone() } else { f.clone() }
    })
}

fn equal(a: &Type, b: &Type) -> Type {
    let (t, f) = super::bool_types();
    let eq = value_equal(a, b);
    match (eq.some_equal, eq.some_not_equal) {
        (true, true) => union(&[t, f]),
        (true, false) => t,
        (false, true) => f,
        (false, false) => Type::Never,
    }
}

/// Looks up an intrinsic by name.
pub fn intrinsic(name: &str) -> Option<super::scope::IntrinsicFn> {
    fn a0(x: &[Type]) -> &Type {
        &x[0]
    }
    Some(match name {
        "number::neg" => |_: &Rc<Scope>, x: &[Type]| -> R { Ok(negate(a0(x))) },
        "number::add" => |_, x| Ok(add(x)),
        "number::sub" => |_, x| Ok(subtract(&x[0], &x[1])),
        "number::mul" => |_, x| Ok(multiply(x)),
        "number::div" => |_, x| Ok(divide(&x[0], &x[1])),
        "number::rec" => |_, x| Ok(reciprocal(&x[0])),
        "number::mod" => |_, x| Ok(modulo(&x[0], &x[1])),
        "number::lte" => |_, x| Ok(compare(&x[0], &x[1], true)),
        "number::lt" => |_, x| Ok(compare(&x[0], &x[1], false)),
        "min" => |_, x| Ok(minimum(x)),
        "max" => |_, x| Ok(maximum(x)),
        "round" => |_, x| Ok(round(&x[0])),
        "floor" => |_, x| Ok(floor(&x[0])),
        "ceil" => |_, x| Ok(ceil(&x[0])),
        "number::sin" => |_, x| Ok(trig(&x[0], f64::sin, &[-3, -1, 1, 3])),
        "number::cos" => |_, x| Ok(trig(&x[0], f64::cos, &[-2, 0, 2])),
        "number::exp" => |_, x| Ok(exp(&x[0])),
        "number::log" => |_, x| Ok(log(&x[0])),
        "number::pow" => |_, x| Ok(pow(&x[0], &x[1])),
        "number::parseInt" => |_, x| Ok(parse_int(&x[0], &x[1])),
        "string::len" => |_, x| Ok(string_len(&x[0])),
        "string::concat" => |_, x| Ok(concat(x)),
        "string::indexOf" => |_, x| Ok(index_of(&x[0], &x[1])),
        "string::slice" => |_, x| Ok(string_slice(x)),
        "string::repeat" => |_, x| Ok(repeat(&x[0], &x[1])),
        "string::replace" => |_, x| Ok(string_replace(x)),
        "toString" => |_, x| Ok(to_string(&x[0])),
        "any::eq" => |_, x| Ok(equal(&x[0], &x[1])),
        "bool::and" => |_, x| Ok(bool_reduce(x, true)),
        "bool::or" => |_, x| Ok(bool_reduce(x, false)),
        _ => return None,
    })
}
