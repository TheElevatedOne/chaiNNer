//! Scopes and evaluation (port of Navi `scope.ts` and `evaluate.ts`).

use super::expr::*;
use super::intersection::intersect;
use super::types::*;
use super::union::union;
use super::without::{is_subset_of, without};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

pub type IntrinsicFn = fn(&Rc<Scope>, &[Type]) -> Result<Type, String>;

pub struct IntrinsicDef {
    pub name: String,
    pub parameters: Vec<(String, Expr)>,
    pub var_args: Option<(String, Expr)>,
    pub f: IntrinsicFn,
}

pub enum DefKind {
    Struct {
        def: Rc<StructDef>,
        descriptor: Option<Rc<StructDescriptor>>,
    },
    Function {
        def: Rc<FunctionDef>,
        params: Option<Vec<Type>>,
        assert: Option<Type>,
    },
    Variable {
        def: Rc<VariableDef>,
        assert: Option<Type>,
        value: Option<Type>,
    },
    Intrinsic {
        def: Rc<IntrinsicDef>,
        params: Option<Vec<Type>>,
        var_args: Option<Type>,
    },
    Parameter {
        decl: Type,
        value: Type,
    },
}

impl DefKind {
    fn kind_name(&self) -> &'static str {
        match self {
            DefKind::Struct { .. } => "struct",
            DefKind::Function { .. } => "function",
            DefKind::Variable { .. } => "variable",
            DefKind::Intrinsic { .. } => "intrinsic-function",
            DefKind::Parameter { .. } => "parameter",
        }
    }
}

pub struct Scope {
    pub name: String,
    pub parent: Option<Rc<Scope>>,
    defs: HashMap<String, RefCell<DefKind>>,
}

pub struct ScopeBuilder {
    name: String,
    parent: Option<Rc<Scope>>,
    defs: Vec<(String, DefKind)>,
    descriptors: HashMap<String, Rc<StructDescriptor>>,
}

impl ScopeBuilder {
    pub fn new(name: &str, parent: Option<&Rc<Scope>>) -> Self {
        Self {
            name: name.to_string(),
            parent: parent.cloned(),
            defs: Vec::new(),
            descriptors: HashMap::new(),
        }
    }

    fn add_kind(&mut self, name: &str, kind: DefKind) -> Result<(), String> {
        if let Some((_, cur)) = self.defs.iter().find(|(n, _)| n == name) {
            return Err(format!("The name \"{name}\" is already defined by a {} in {}.", cur.kind_name(), self.name));
        }
        self.defs.push((name.to_string(), kind));
        Ok(())
    }

    pub fn add(&mut self, d: Definition) -> Result<(), String> {
        let name = d.name().to_string();
        let kind = match d {
            Definition::Struct(def) => DefKind::Struct { def, descriptor: None },
            Definition::Function(def) => DefKind::Function { def, params: None, assert: None },
            Definition::Variable(def) => DefKind::Variable { def, assert: None, value: None },
        };
        self.add_kind(&name, kind)
    }

    pub fn add_intrinsic(&mut self, decl: IntrinsicDecl, f: IntrinsicFn) -> Result<(), String> {
        let name = decl.name.clone();
        let def = Rc::new(IntrinsicDef {
            name: decl.name,
            parameters: decl.parameters,
            var_args: decl.var_args,
            f,
        });
        self.add_kind(&name, DefKind::Intrinsic { def, params: None, var_args: None })
    }

    pub fn add_parameter(&mut self, name: &str, decl: Type) -> Result<(), String> {
        self.add_kind(name, DefKind::Parameter { value: decl.clone(), decl })
    }

    pub fn add_variable(&mut self, name: &str, value: Type) -> Result<(), String> {
        self.add(Definition::variable(name, Expr::Type(value)))
    }

    pub fn add_descriptor(&mut self, d: Rc<StructDescriptor>) {
        self.descriptors.insert(d.name.clone(), d);
    }

    pub fn create(self) -> Rc<Scope> {
        let descriptors = self.descriptors;
        let defs = self
            .defs
            .into_iter()
            .map(|(n, mut k)| {
                if let DefKind::Struct { descriptor, .. } = &mut k {
                    *descriptor = descriptors.get(&n).cloned();
                }
                (n, RefCell::new(k))
            })
            .collect();
        Rc::new(Scope {
            name: self.name,
            parent: self.parent,
            defs,
        })
    }
}

impl Scope {
    /// The scope (this or an ancestor) that defines `name`.
    fn resolve(self: &Rc<Self>, name: &str) -> Option<Rc<Scope>> {
        let mut s = Some(self.clone());
        while let Some(scope) = s {
            if scope.defs.contains_key(name) {
                return Some(scope);
            }
            s = scope.parent.clone();
        }
        None
    }

    fn def(&self, name: &str) -> &RefCell<DefKind> {
        &self.defs[name]
    }

    fn not_found(self: &Rc<Self>, name: &str) -> String {
        let mut all = Vec::new();
        let mut s = Some(self.clone());
        while let Some(scope) = s {
            all.extend(scope.defs.keys().cloned());
            s = scope.parent.clone();
        }
        let bigrams = |s: &str| -> std::collections::HashSet<String> {
            let c: Vec<char> = s.chars().collect();
            c.windows(2).map(|w| w.iter().collect()).collect()
        };
        let t = bigrams(name);
        let mut scored: Vec<(f64, String)> = all
            .into_iter()
            .map(|n| {
                let b = bigrams(&n);
                let score = if b.is_empty() || t.is_empty() {
                    0.0
                } else {
                    2.0 * b.intersection(&t).count() as f64 / (b.len() + t.len()) as f64
                };
                (score, n)
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let similar: Vec<String> = scored.into_iter().take(3).map(|s| s.1).collect();
        format!("Unable to resolve name '{name}'. Did you mean: {}?", similar.join(", "))
    }

    pub fn has(self: &Rc<Self>, name: &str) -> bool {
        self.resolve(name).is_some()
    }

    pub fn assign_parameter(&self, name: &str, value: Type) -> Result<(), String> {
        let Some(cell) = self.defs.get(name) else {
            return Err(format!("There is no parameter {name} in scope {}", self.name));
        };
        let mut d = cell.borrow_mut();
        match &mut *d {
            DefKind::Parameter { decl, value: v } => {
                if !is_subset_of(&value, decl) {
                    return Err(format!(
                        "Type cannot be assigned to parameter {name}. The type {value} is not a subset of {decl}"
                    ));
                }
                *v = value;
                Ok(())
            }
            other => Err(format!("{name} refers to a {} and not a parameter", other.kind_name())),
        }
    }

    /// The struct descriptor of a struct named `name` (`getStructDescriptor`).
    pub fn struct_descriptor(self: &Rc<Self>, name: &str) -> Result<Rc<StructDescriptor>, String> {
        match evaluate(&Expr::Named(name.to_string()), self)? {
            Type::Instance(i) => Ok(i.descriptor.clone()),
            t => Err(format!("{name} is not a struct but {t}")),
        }
    }
}

// ---------------- evaluation ----------------

fn ensure_descriptor(def_scope: &Rc<Scope>, name: &str) -> Result<Rc<StructDescriptor>, String> {
    let (def, cached) = match &*def_scope.def(name).borrow() {
        DefKind::Struct { def, descriptor } => (def.clone(), descriptor.clone()),
        _ => unreachable!(),
    };
    if let Some(d) = cached {
        return Ok(d);
    }
    let mut fields = Vec::new();
    for (fname, fexpr) in &def.fields {
        let t = evaluate(fexpr, def_scope)
            .map_err(|e| format!("Invalid structure definition: The structure definition for {name} is invalid. {e}"))?;
        if t.is_never() {
            return Err(format!(
                "Invalid structure definition field: The structure definition field {fname} for {name} is always `never`."
            ));
        }
        fields.push((fname.clone(), t));
    }
    let d = StructDescriptor::new(&def.name, fields);
    if let DefKind::Struct { descriptor, .. } = &mut *def_scope.def(name).borrow_mut() {
        *descriptor = Some(d.clone());
    }
    Ok(d)
}

fn spread_items(t: &Type) -> Vec<&Rc<Instance>> {
    match t {
        Type::Instance(i) => vec![i],
        Type::Union(items) => items
            .iter()
            .filter_map(|t| if let Type::Instance(i) = t { Some(i) } else { None })
            .collect(),
        _ => vec![],
    }
}

fn evaluate_struct_impl(
    name: &str,
    spread_exprs: &[Expr],
    field_exprs: &[(String, Expr)],
    scope: &Rc<Scope>,
    def_scope: &Rc<Scope>,
) -> Result<Type, String> {
    let descriptor = ensure_descriptor(def_scope, name)?;
    if spread_exprs.is_empty() && field_exprs.is_empty() {
        return Ok(descriptor.default_instance());
    }
    if let Some((f, _)) = field_exprs.iter().find(|(f, _)| descriptor.field_index(f).is_none()) {
        return Err(format!("Unknown struct field: The struct definition for {name} has no field {f}."));
    }
    let mut spreads: Vec<Type> = Vec::new();
    let mut has_never = false;
    for se in spread_exprs {
        let s = evaluate(se, scope)?;
        if descriptor.fields.is_empty() {
            return Err(format!("Invalid struct spread: The struct {name} has no fields and does not allow spread values."));
        }
        match &s {
            Type::Never => {
                has_never = true;
                continue;
            }
            Type::Any => return Err("Invalid struct spread: `any` cannot be used as a spread value.".into()),
            _ => {}
        }
        let items: Vec<&Type> = match &s {
            Type::Union(items) => items.iter().collect(),
            t => vec![t],
        };
        for item in items {
            match item {
                Type::Instance(i) => {
                    if !i.descriptor.fields.iter().any(|(f, _)| descriptor.field_index(f).is_some()) {
                        return Err(format!("Invalid struct spread: Fields of {item} do not overlap with the fields of {name}."));
                    }
                }
                _ => return Err(format!("Invalid struct spread: {item} cannot be used as a spread value.")),
            }
        }
        spreads.push(s);
    }
    if has_never {
        return Ok(Type::Never);
    }
    let mut fields = Vec::new();
    for (fname, ftype) in &descriptor.fields {
        let t = if let Some((_, e)) = field_exprs.iter().find(|(f, _)| f == fname) {
            let t = evaluate(e, scope)?;
            if t.is_never() {
                return Ok(Type::Never);
            }
            if !is_subset_of(&t, ftype) {
                return Err(format!(
                    "Incompatible field type: The type {t} of the {fname} field is not compatible with its type definition {ftype}."
                ));
            }
            t
        } else if !spreads.is_empty() {
            let mut t = Type::Never;
            let mut partial = true;
            for s in spreads.iter().rev() {
                if !partial {
                    break;
                }
                let mut parts = Vec::new();
                let mut p = false;
                for i in spread_items(s) {
                    match i.field(fname) {
                        Some(f) => parts.push(f.clone()),
                        None => p = true,
                    }
                }
                let ft = union(&parts);
                if !is_subset_of(&ft, ftype) {
                    return Err(format!(
                        "Invalid struct spread: The type {ft} of the {fname} field is not compatible with its type definition {ftype}."
                    ));
                }
                t = union(&[t, ft]);
                partial = p;
            }
            if partial {
                t = union(&[t, ftype.clone()]);
            }
            t
        } else {
            ftype.clone()
        };
        fields.push(t);
    }
    Ok(Type::instance(&descriptor, fields))
}

fn evaluate_variable(def_scope: &Rc<Scope>, name: &str) -> Result<Type, String> {
    let (def, cached) = match &*def_scope.def(name).borrow() {
        DefKind::Variable { def, value, .. } => (def.clone(), value.clone()),
        _ => unreachable!(),
    };
    if let Some(v) = cached {
        return Ok(v);
    }
    let value = evaluate(&def.value, def_scope)?;
    let assert = evaluate(&def.assert, def_scope)?;
    if !is_subset_of(&value, &assert) {
        return Err(format!("Incompatible variable type: The type {value} is not assignable to {assert}"));
    }
    if let DefKind::Variable { value: v, assert: a, .. } = &mut *def_scope.def(name).borrow_mut() {
        *v = Some(value.clone());
        *a = Some(assert);
    }
    Ok(value)
}

fn evaluate_named(name: &str, scope: &Rc<Scope>) -> Result<Type, String> {
    let def_scope = scope.resolve(name).ok_or_else(|| format!("Unknown named: {}", scope.not_found(name)))?;
    let kind = match &*def_scope.def(name).borrow() {
        DefKind::Parameter { value, .. } => return Ok(value.clone()),
        DefKind::Variable { .. } => 0,
        DefKind::Struct { .. } => 1,
        other => {
            return Err(format!(
                "Cannot reference function: The name {name} resolves to a {} and not a struct.",
                other.kind_name()
            ));
        }
    };
    if kind == 0 {
        evaluate_variable(&def_scope, name)
    } else {
        evaluate_struct_impl(name, &[], &[], scope, &def_scope)
    }
}

fn evaluate_struct(name: &str, spread: &[Expr], fields: &[(String, Expr)], scope: &Rc<Scope>) -> Result<Type, String> {
    let def_scope = scope.resolve(name).ok_or_else(|| format!("Unknown struct: {}", scope.not_found(name)))?;
    match &*def_scope.def(name).borrow() {
        DefKind::Struct { .. } => {}
        other => return Err(format!("Not a struct: {name} is a {}.", other.kind_name())),
    }
    evaluate_struct_impl(name, spread, fields, scope, &def_scope)
}

fn evaluate_field_access(of: &Expr, field: &str, scope: &Rc<Scope>) -> Result<Type, String> {
    let t = evaluate(of, scope)?;
    match &t {
        Type::Never => return Ok(Type::Never),
        Type::Any => return Err(format!("Invalid field access: The `any` type is not guaranteed to have a field `{field}`.")),
        _ => {}
    }
    let items: Vec<&Type> = match &t {
        Type::Union(items) => items.iter().collect(),
        other => vec![other],
    };
    let mut accessed = Vec::new();
    for item in items {
        match item {
            Type::Instance(i) => match i.field(field) {
                Some(f) => accessed.push(f.clone()),
                None => {
                    return Err(format!(
                        "Invalid field access: The {} structure does not define a field `{field}`.",
                        i.descriptor.name
                    ));
                }
            },
            other => return Err(format!("Invalid field access: `{other}` does not have a field `{field}`.")),
        }
    }
    Ok(union(&accessed))
}

fn evaluate_call(name: &str, args: &[Expr], scope: &Rc<Scope>) -> Result<Type, String> {
    let def_scope = scope.resolve(name).ok_or_else(|| format!("Unknown function: {}", scope.not_found(name)))?;

    enum F {
        User(Rc<FunctionDef>, Option<Vec<Type>>, Option<Type>),
        Intrinsic(Rc<IntrinsicDef>, Option<Vec<Type>>, Option<Type>),
    }
    let f = match &*def_scope.def(name).borrow() {
        DefKind::Function { def, params, assert } => F::User(def.clone(), params.clone(), assert.clone()),
        DefKind::Intrinsic { def, params, var_args } => F::Intrinsic(def.clone(), params.clone(), var_args.clone()),
        other => {
            return Err(format!(
                "Not a function: The name {name} resolves to a {} and not a function.",
                other.kind_name()
            ));
        }
    };

    let (param_exprs, has_var_args) = match &f {
        F::User(d, ..) => (&d.parameters, false),
        F::Intrinsic(d, ..) => (&d.parameters, d.var_args.is_some()),
    };
    if has_var_args {
        if param_exprs.len() > args.len() {
            return Err(format!("{name} expected at least {} but got {}.", param_exprs.len(), args.len()));
        }
    } else if param_exprs.len() != args.len() {
        return Err(format!("{name} expected {} but got {}.", param_exprs.len(), args.len()));
    }

    let cached_params = match &f {
        F::User(_, p, _) | F::Intrinsic(_, p, _) => p.clone(),
    };
    let params = match cached_params {
        Some(p) => p,
        None => {
            let p: Vec<Type> = param_exprs.iter().map(|(_, e)| evaluate(e, &def_scope)).collect::<Result<_, _>>()?;
            match &mut *def_scope.def(name).borrow_mut() {
                DefKind::Function { params, .. } | DefKind::Intrinsic { params, .. } => *params = Some(p.clone()),
                _ => {}
            }
            p
        }
    };
    let var_args = match &f {
        F::Intrinsic(d, _, va) => match (&d.var_args, va) {
            (Some(_), Some(t)) => Some(t.clone()),
            (Some((_, e)), None) => {
                let t = evaluate(e, &def_scope)?;
                if let DefKind::Intrinsic { var_args, .. } = &mut *def_scope.def(name).borrow_mut() {
                    *var_args = Some(t.clone());
                }
                Some(t)
            }
            _ => None,
        },
        _ => None,
    };

    let arg_types: Vec<Type> = args.iter().map(|a| evaluate(a, scope)).collect::<Result<_, _>>()?;
    for (i, (e, d)) in arg_types.iter().zip(&params).enumerate() {
        if !is_subset_of(e, d) {
            return Err(format!(
                "Incompatible argument type: The supplied argument type {e} is not compatible with the definition type {d} (argument {i} of {name})."
            ));
        }
    }
    if let Some(va) = &var_args {
        for e in &arg_types[params.len()..] {
            if !is_subset_of(e, va) {
                return Err(format!(
                    "Incompatible argument type: The supplied argument type {e} is not compatible with the definition type {va} ({name})."
                ));
            }
        }
    }

    match f {
        F::User(def, _, assert) => {
            let mut b = ScopeBuilder::new("function scope", Some(&def_scope));
            for ((pname, _), t) in def.parameters.iter().zip(&arg_types) {
                b.add_variable(pname, t.clone())?;
            }
            let assert = match assert {
                Some(a) => a,
                None => {
                    let a = evaluate(&def.assert, &def_scope)?;
                    if let DefKind::Function { assert, .. } = &mut *def_scope.def(name).borrow_mut() {
                        *assert = Some(a.clone());
                    }
                    a
                }
            };
            let value = evaluate(&def.value, &b.create())?;
            if !is_subset_of(&value, &assert) {
                return Err(format!(
                    "Incompatible return type: The return value {value} is not allowed by the return type {assert} of {name}"
                ));
            }
            Ok(value)
        }
        F::Intrinsic(def, ..) => (def.f)(&def_scope, &arg_types),
    }
}

fn evaluate_match(of: &Expr, arms: &[MatchArm], scope: &Rc<Scope>) -> Result<Type, String> {
    let mut t = evaluate(of, scope)?;
    if t.is_never() {
        return Ok(Type::Never);
    }
    let mut results = Vec::new();
    for arm in arms {
        let arm_type = evaluate(&arm.pattern, scope)?;
        let narrowed = intersect(&[arm_type.clone(), t.clone()]);
        if !narrowed.is_never() {
            let arm_scope = match &arm.binding {
                None => scope.clone(),
                Some(b) => {
                    let mut sb = ScopeBuilder::new("match arm", Some(scope));
                    sb.add_variable(b, narrowed)?;
                    sb.create()
                }
            };
            results.push(evaluate(&arm.to, &arm_scope)?);
            t = without(&t, &arm_type);
        }
    }
    if !t.is_never() {
        return Err(format!(
            "Non-exhaustive match: The match expression does not cover all possible cases. `{t}` is not matched by any arm."
        ));
    }
    Ok(union(&results))
}

pub fn evaluate(e: &Expr, scope: &Rc<Scope>) -> Result<Type, String> {
    match e {
        Expr::Type(t) => Ok(t.clone()),
        Expr::Named(n) => evaluate_named(n, scope),
        Expr::Struct { name, spread, fields } => evaluate_struct(name, spread, fields, scope),
        Expr::Union(items) => {
            let ts: Vec<Type> = items.iter().map(|i| evaluate(i, scope)).collect::<Result<_, _>>()?;
            Ok(union(&ts))
        }
        Expr::Intersection(items) => {
            let ts: Vec<Type> = items.iter().map(|i| evaluate(i, scope)).collect::<Result<_, _>>()?;
            Ok(intersect(&ts))
        }
        Expr::FieldAccess(of, f) => evaluate_field_access(of, f, scope),
        Expr::Call(name, args) => evaluate_call(name, args, scope),
        Expr::Match(of, arms) => evaluate_match(of, arms, scope),
        Expr::Scope(defs, expr) => {
            let mut b = ScopeBuilder::new("scope expression", Some(scope));
            for d in defs {
                b.add(d.clone())?;
            }
            evaluate(expr, &b.create())
        }
    }
}
