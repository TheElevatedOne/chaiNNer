//! Node type functions (port of `src/common/types/function.ts`, `assign.ts`,
//! `nodes/parseFunctionDefinitions.ts`, `PassthroughMap.ts`).

use crate::navi::chainner::{chainner_scope, from_json};
use crate::navi::expr::{Definition, Expr, TopLevel};
use crate::navi::*;
use crate::schema::{InputId, NodeSchema, OutputId};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Param {
    Input(u32),
    IterInput(u32),
    Output(u32),
    IterOutput(u32),
}

impl Param {
    pub fn name(self) -> String {
        match self {
            Param::Input(i) => format!("Input{i}"),
            Param::IterInput(i) => format!("IterInput{i}"),
            Param::Output(i) => format!("Output{i}"),
            Param::IterOutput(i) => format!("IterOutput{i}"),
        }
    }
}

pub struct Desc {
    pub param: Param,
    /// `None` when the type doesn't reference any parameter.
    pub expression: Option<Expr>,
    pub default: Type,
    /// For iterator params: the inputs/outputs they cover.
    pub members: Vec<u32>,
    pub never_reason: Option<String>,
}

fn references(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Type(_) => {}
        Expr::Union(items) | Expr::Intersection(items) => items.iter().for_each(|i| references(i, out)),
        Expr::Named(n) => out.push(n.clone()),
        Expr::Struct { name, fields, .. } => {
            out.push(name.clone());
            fields.iter().for_each(|(_, t)| references(t, out));
        }
        Expr::FieldAccess(of, _) => references(of, out),
        Expr::Call(_, args) => args.iter().for_each(|a| references(a, out)),
        Expr::Match(of, arms) => {
            references(of, out);
            for a in arms {
                references(&a.pattern, out);
                references(&a.to, out);
            }
        }
        Expr::Scope(defs, e) => {
            for d in defs {
                match d {
                    Definition::Variable(v) => references(&v.value, out),
                    Definition::Struct(s) => s.fields.iter().for_each(|(_, t)| references(t, out)),
                    Definition::Function(f) => f.parameters.iter().for_each(|(_, t)| references(t, out)),
                }
            }
            references(e, out);
        }
    }
}

/// Orders items so that each comes after the items it references.
fn topo_order(items: &[(Param, Vec<Param>)]) -> Result<Vec<Param>, ()> {
    let mut order = Vec::new();
    let mut state: HashMap<Param, u8> = HashMap::new();
    fn visit(p: Param, items: &[(Param, Vec<Param>)], state: &mut HashMap<Param, u8>, order: &mut Vec<Param>) -> Result<(), ()> {
        match state.get(&p) {
            Some(2) => return Ok(()),
            Some(1) => return Err(()),
            _ => {}
        }
        state.insert(p, 1);
        if let Some((_, deps)) = items.iter().find(|(q, _)| *q == p) {
            for d in deps {
                if items.iter().any(|(q, _)| q == d) {
                    visit(*d, items, state, order)?;
                }
            }
        }
        state.insert(p, 2);
        order.push(p);
        Ok(())
    }
    for (p, _) in items {
        visit(*p, items, &mut state, &mut order)?;
    }
    Ok(order)
}

fn parse_json(e: &Value, label: &str) -> Result<Expr, String> {
    from_json(e).map_err(|err| format!("Unable to parse type of {label}:\nJSON: {e}\n{err}"))
}

pub struct Conversion {
    pub items: Vec<(Type, Expr)>,
    pub convertible: Type,
}

pub struct FunctionDefinition {
    pub schema: Rc<NodeSchema>,
    pub scope: Rc<Scope>,
    pub input_defaults: HashMap<InputId, Type>,
    pub input_order: Vec<Desc>,
    pub conversions: HashMap<InputId, Conversion>,
    pub output_defaults: HashMap<OutputId, Type>,
    pub output_order: Vec<Desc>,
    pub adapters: HashMap<InputId, Adapter>,
    pub nullable: HashSet<InputId>,
}

pub enum Adapter {
    Expr(Expr),
    Literal,
    Options(Vec<(Value, Type)>),
}

fn conversion_scope(parent: &Rc<Scope>, input: Type) -> Rc<Scope> {
    let mut b = ScopeBuilder::new("Conversion scope", Some(parent));
    b.add_parameter("Input", Type::Any).unwrap();
    let s = b.create();
    let _ = s.assign_parameter("Input", input);
    s
}

pub fn literal_of(v: &Value) -> Option<Type> {
    match v {
        Value::Number(n) => Some(Type::NumLit(n.as_f64()?)),
        Value::String(s) => Some(Type::str_lit(s)),
        _ => None,
    }
}

impl FunctionDefinition {
    pub fn new(schema: Rc<NodeSchema>, scope: &Rc<Scope>) -> Result<Self, String> {
        let s = &*schema;
        let name = |extra: &str| format!("{} (id: {}) > {extra}", s.name, s.schema_id);

        // ---- inputs ----
        let input_params: HashSet<String> = s
            .inputs
            .iter()
            .map(|i| Param::Input(i.id).name())
            .chain(s.iterator_inputs.iter().map(|i| Param::IterInput(i.id).name()))
            .collect();
        let mut exprs: HashMap<Param, (Expr, Vec<Param>)> = HashMap::new();
        let mut order_src = Vec::new();
        let parse_refs = |e: &Expr, valid: &HashSet<String>, params: &[Param]| -> Vec<Param> {
            let mut r = Vec::new();
            references(e, &mut r);
            r.into_iter()
                .filter(|n| valid.contains(n))
                .filter_map(|n| params.iter().find(|p| p.name() == n).copied())
                .collect()
        };
        let all_in: Vec<Param> = s
            .inputs
            .iter()
            .map(|i| Param::Input(i.id))
            .chain(s.iterator_inputs.iter().map(|i| Param::IterInput(i.id)))
            .collect();
        for i in &s.inputs {
            let e = parse_json(&i.ty, &name(&format!("{} (id: {})", i.label, i.id)))?;
            let refs = parse_refs(&e, &input_params, &all_in);
            order_src.push((Param::Input(i.id), refs.clone()));
            exprs.insert(Param::Input(i.id), (e, refs));
        }
        for it in &s.iterator_inputs {
            let e = parse_json(&it.sequence_type, &name(&format!("Iterator Input {}", it.id)))?;
            let refs = parse_refs(&e, &input_params, &all_in);
            order_src.push((Param::IterInput(it.id), refs.clone()));
            exprs.insert(Param::IterInput(it.id), (e, refs));
        }
        let order = topo_order(&order_src).map_err(|_| format!("The types of the inputs of {} has a cyclic dependency.", s.schema_id))?;
        let mut b = ScopeBuilder::new("evaluateInputs scope", Some(scope));
        for p in &all_in {
            b.add_parameter(&p.name(), Type::Any)?;
        }
        let in_scope = b.create();
        let mut input_order = Vec::new();
        let mut input_defaults = HashMap::new();
        for p in order {
            let (e, refs) = exprs.remove(&p).unwrap();
            let t = evaluate(&e, &in_scope).map_err(|err| format!("Unable to evaluate input type of {}: {err}", name(&p.name())))?;
            if t.is_never() {
                return Err(format!("The input type of {} is always 'never'.", name(&p.name())));
            }
            let members = match p {
                Param::IterInput(id) => s.iterator_inputs.iter().find(|i| i.id == id).map(|i| i.inputs.clone()).unwrap_or_default(),
                _ => vec![],
            };
            if let Param::Input(id) = p {
                input_defaults.insert(id, t.clone());
            }
            in_scope.assign_parameter(&p.name(), t.clone())?;
            input_order.push(Desc {
                param: p,
                expression: (!refs.is_empty()).then_some(e),
                default: t,
                members,
                never_reason: None,
            });
        }

        // ---- conversions ----
        let mut conversions = HashMap::new();
        for i in &s.inputs {
            if i.conversions.is_empty() {
                continue;
            }
            let mut items = Vec::new();
            for c in &i.conversions {
                let t = evaluate(&from_json(&c.ty)?, scope)?;
                if t.is_never() {
                    return Err("Conversion type cannot be never".into());
                }
                let conv = from_json(&c.convert)?;
                evaluate(&conv, &conversion_scope(scope, t.clone()))
                    .map_err(|e| format!("The conversion of input {} is invalid: {e}", name(&i.label)))?;
                items.push((t, conv));
            }
            let convertible = union(&items.iter().map(|(t, _)| t.clone()).collect::<Vec<_>>());
            conversions.insert(i.id, Conversion { items, convertible });
        }

        // ---- outputs ----
        let all_params: Vec<Param> = all_in
            .iter()
            .copied()
            .chain(s.outputs.iter().map(|o| Param::Output(o.id)))
            .chain(s.iterator_outputs.iter().map(|o| Param::IterOutput(o.id)))
            .collect();
        let valid_all: HashSet<String> = all_params.iter().map(|p| p.name()).collect();
        let mut out_src = Vec::new();
        let mut out_exprs: HashMap<Param, (Expr, Vec<Param>)> = HashMap::new();
        for o in &s.outputs {
            let e = parse_json(&o.ty, &name(&format!("{} (id: {})", o.label, o.id)))?;
            let refs = parse_refs(&e, &valid_all, &all_params);
            out_src.push((Param::Output(o.id), refs.clone()));
            out_exprs.insert(Param::Output(o.id), (e, refs));
        }
        for it in &s.iterator_outputs {
            let e = parse_json(&it.sequence_type, &name(&format!("Iterator output {}", it.id)))?;
            let refs = parse_refs(&e, &valid_all, &all_params);
            out_src.push((Param::IterOutput(it.id), refs.clone()));
            out_exprs.insert(Param::IterOutput(it.id), (e, refs));
        }
        let out_order = topo_order(&out_src).map_err(|_| format!("The types of the output of {} has a cyclic dependency.", s.schema_id))?;
        let mut b = ScopeBuilder::new("evaluateOutputs scope", Some(scope));
        for d in &input_order {
            b.add_parameter(&d.param.name(), d.default.clone())?;
        }
        for o in &s.outputs {
            b.add_parameter(&Param::Output(o.id).name(), Type::Any)?;
        }
        for o in &s.iterator_outputs {
            b.add_parameter(&Param::IterOutput(o.id).name(), Type::Any)?;
        }
        let out_scope = b.create();
        let error_t = super::error_type();
        let mut output_order = Vec::new();
        let mut output_defaults = HashMap::new();
        for p in out_order {
            let (e, refs) = out_exprs.remove(&p).unwrap();
            let t = evaluate(&e, &out_scope).map_err(|err| format!("Unable to evaluate output type of {}: {err}", name(&p.name())))?;
            let t = without(&t, &error_t);
            if t.is_never() {
                return Err(format!("The output type of {} is always 'never'.", name(&p.name())));
            }
            let (members, never_reason) = match p {
                Param::IterOutput(id) => (s.iterator_outputs.iter().find(|i| i.id == id).map(|i| i.outputs.clone()).unwrap_or_default(), None),
                Param::Output(id) => {
                    output_defaults.insert(id, t.clone());
                    (vec![], s.output(id).and_then(|o| o.never_reason.clone()))
                }
                _ => (vec![], None),
            };
            out_scope.assign_parameter(&p.name(), t.clone())?;
            output_order.push(Desc {
                param: p,
                expression: (!refs.is_empty()).then_some(e),
                default: t,
                members,
                never_reason,
            });
        }

        // ---- adapters ----
        let mut adapters = HashMap::new();
        for i in &s.inputs {
            if let Some(a) = i.adapt.as_ref().filter(|a| !a.is_null()) {
                let e = from_json(a)?;
                evaluate(&e, &conversion_scope(scope, union(&[Type::Number, Type::String])))
                    .map_err(|err| format!("The conversion of input {} is invalid: {err}", name(&i.label)))?;
                adapters.insert(i.id, Adapter::Expr(e));
                continue;
            }
            match i.kind.as_str() {
                "number" | "slider" | "text" | "static" => {
                    adapters.insert(i.id, Adapter::Literal);
                }
                "dropdown" => {
                    let mut opts = Vec::new();
                    for o in &i.options {
                        if let Some(t) = o.ty.as_ref().filter(|t| !t.is_null()) {
                            let ty = evaluate(&from_json(t)?, scope)
                                .map_err(|e| format!("Unable to evaluate type of option {} in {}: {e}", o.option, name(&i.label)))?;
                            opts.push((o.value.clone(), ty));
                        }
                    }
                    adapters.insert(i.id, Adapter::Options(opts));
                }
                _ => {}
            }
        }

        let nullable = s.inputs.iter().filter(|i| i.optional).map(|i| i.id).collect();
        Ok(Self {
            schema,
            scope: scope.clone(),
            input_defaults,
            input_order,
            conversions,
            output_defaults,
            output_order,
            adapters,
            nullable,
        })
    }

    pub fn adapt(&self, id: InputId, value: &Value) -> Option<Type> {
        match self.adapters.get(&id)? {
            Adapter::Literal => literal_of(value),
            Adapter::Options(opts) => opts.iter().find(|(v, _)| values_equal(v, value)).map(|(_, t)| t.clone()),
            Adapter::Expr(e) => {
                let t = evaluate(e, &conversion_scope(&self.scope, literal_of(value)?)).ok()?;
                (!t.is_never()).then_some(t)
            }
        }
    }

    pub fn convert_input(&self, id: InputId, t: &Type) -> Type {
        let Some(c) = self.conversions.get(&id) else { return t.clone() };
        let mut t = t.clone();
        let mut converted = Vec::new();
        for (ct, conv) in &c.items {
            let i = intersect2(ct, &t);
            if !i.is_never() {
                if let Ok(r) = evaluate(conv, &conversion_scope(&self.scope, i)) {
                    converted.push(r);
                }
                t = without(&t, ct);
            }
        }
        converted.push(t);
        union(&converted)
    }

    pub fn input_convertible_default(&self, id: InputId) -> Type {
        let d = self.input_defaults.get(&id).cloned().unwrap_or(Type::Never);
        match self.conversions.get(&id) {
            Some(c) => union2(&d, &c.convertible),
            None => d,
        }
    }

    pub fn can_assign_input(&self, id: InputId, t: &Type) -> bool {
        match self.input_defaults.get(&id) {
            Some(d) => assign(&self.convert_input(id, t), d).is_some(),
            None => false,
        }
    }

    pub fn has_input(&self, id: InputId) -> bool {
        self.input_defaults.contains_key(&id)
    }
}

/// JS `===` on JSON values of dropdown options (numbers compare numerically).
pub fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        _ => a == b,
    }
}

fn should_split(items: &[Type]) -> bool {
    let mut no_structs = true;
    for i in items {
        if i.underlying() == types::Underlying::Struct {
            no_structs = false;
            if matches!(i, Type::Instance(_)) {
                return true;
            }
        }
    }
    no_structs
}

fn split_type(t: &Type) -> Vec<Type> {
    if let Type::Union(items) = t
        && should_split(items)
    {
        let mut nums = Vec::new();
        let mut strs = Vec::new();
        let mut result = Vec::new();
        for i in items.iter() {
            match i.underlying() {
                types::Underlying::Number => nums.push(i.clone()),
                types::Underlying::String => strs.push(i.clone()),
                _ => result.push(i.clone()),
            }
        }
        for group in [nums, strs] {
            match group.len() {
                0 => {}
                1 => result.push(group.into_iter().next().unwrap()),
                _ => result.push(Type::Union(Rc::new(group))),
            }
        }
        return result;
    }
    vec![t.clone()]
}

/// `assign`: the assigned type, or `None` on an assignment error.
pub fn assign(t: &Type, def: &Type) -> Option<Type> {
    let split = split_type(t);
    if split.len() > 1 && split.iter().any(|i| is_disjoint_with(i, def)) {
        return None;
    }
    let i = intersect2(t, def);
    (!i.is_never()).then_some(i)
}

/// All function definitions of the node schemata (`parseFunctionDefinitions`).
pub fn parse_function_definitions(nodes: &[Rc<NodeSchema>]) -> (HashMap<String, Rc<FunctionDefinition>>, Vec<String>) {
    let parent = chainner_scope();
    let mut errors = Vec::new();
    let mut b = ScopeBuilder::new("main scope", Some(&parent));
    let mut seen = HashSet::new();
    for s in nodes {
        for i in &s.inputs {
            let Some(td) = &i.type_definitions else { continue };
            if !seen.insert(td.clone()) {
                continue;
            }
            match crate::navi::parse::parse_definitions(td) {
                Ok(defs) => {
                    for d in defs {
                        match d {
                            TopLevel::Definition(d) => {
                                if parent.has(d.name()) {
                                    errors.push(format!("Duplicate type definitions for {} in {}", d.name(), s.schema_id));
                                } else if let Err(e) = b.add(d) {
                                    errors.push(e);
                                }
                            }
                            TopLevel::Intrinsic(_) => errors.push("Intrinsic function definitions are not allowed.".into()),
                        }
                    }
                }
                Err(e) => errors.push(format!("Unable to add type definitions of {} > {}: {e}", s.schema_id, i.label)),
            }
        }
    }
    let scope = b.create();
    let mut out = HashMap::new();
    for s in nodes {
        match FunctionDefinition::new(s.clone(), &scope) {
            Ok(d) => {
                out.insert(s.schema_id.clone(), Rc::new(d));
            }
            Err(e) => errors.push(e),
        }
    }
    (out, errors)
}

/// `PassthroughMap`: output → input mapping for nodes that can be passed through.
pub fn passthrough_map(defs: &HashMap<String, Rc<FunctionDefinition>>) -> HashMap<String, HashMap<OutputId, InputId>> {
    let mut out = HashMap::new();
    for (id, def) in defs {
        let s = &def.schema;
        let mut mapping: HashMap<OutputId, InputId> = s.outputs.iter().filter_map(|o| Some((o.id, o.passthrough_of?))).collect();
        if mapping.is_empty() && s.outputs.len() == 1 {
            let o = &s.outputs[0];
            let guess = (|| {
                if s.has_side_effects || !o.has_handle || s.kind != crate::schema::NodeKind::RegularNode || s.inputs.is_empty() {
                    return None;
                }
                let c = &s.inputs[0];
                if !c.has_handle || c.optional || c.fused.as_ref().is_some_and(|f| f.output_id == o.id) {
                    return None;
                }
                let it = def.input_defaults.get(&c.id).cloned().unwrap_or(Type::Never);
                let ot = def.output_defaults.get(&o.id).cloned().unwrap_or(Type::Never);
                if is_disjoint_with(&it, &ot) {
                    return None;
                }
                Some(c.id)
            })();
            if let Some(i) = guess {
                mapping.insert(o.id, i);
            }
        }
        if !mapping.is_empty() && mapping.len() == s.outputs.len() {
            out.insert(id.clone(), mapping);
        }
    }
    out
}
