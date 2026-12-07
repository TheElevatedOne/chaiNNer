//! chaiNNer's use of Navi: per-node function instances, the chain's type state,
//! input conditions, node validity, connection checks and type display.

pub mod function;
pub mod pretty;

use crate::chain::{Chain, Node};
use crate::navi::chainner::{chainner_scope, from_json, named};
use crate::navi::*;
use crate::schema::{Condition, Group, GroupItem, InputId, NodeKind, NodeSchema, OutputId, SchemaMap};
use function::{FunctionDefinition, Param, assign};
use serde_json::Value;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

pub fn null_type() -> Type {
    named("null")
}
pub fn error_type() -> Type {
    named("Error")
}

pub fn without_null(t: &Type) -> Type {
    without(t, &null_type())
}

/// Splits `Error` instances off an output type, with their messages.
pub fn split_output_error(t: &Type) -> (Type, Option<String>) {
    let err = error_type();
    let e = intersect2(t, &err);
    if e.is_never() {
        return (t.clone(), None);
    }
    let pure = without(t, &err);
    let mut messages = Vec::new();
    if let Type::Instance(i) = &e
        && let Some(m) = i.field("message")
    {
        let items: Vec<Type> = match m {
            Type::Union(items) => items.to_vec(),
            o => vec![o.clone()],
        };
        for item in items {
            if let Type::StrLit(s) = item {
                messages.push(s.to_string());
            }
        }
    }
    if messages.is_empty() {
        messages.push("Unknown error".into());
    }
    (pure, Some(messages.join(" ")))
}

#[derive(Clone)]
pub struct InputError {
    pub input: InputId,
    pub input_type: Type,
    pub assigned: Type,
}

#[derive(Clone)]
pub struct FunctionInstance {
    pub definition: Rc<FunctionDefinition>,
    pub inputs: HashMap<InputId, Type>,
    pub outputs: HashMap<OutputId, Type>,
    pub input_errors: Vec<InputError>,
    pub output_errors: Vec<(OutputId, Option<String>)>,
    pub input_sequence: HashMap<InputId, Type>,
    pub output_sequence: HashMap<OutputId, Type>,
}

impl FunctionInstance {
    pub fn default_of(def: &Rc<FunctionDefinition>) -> Self {
        Self {
            definition: def.clone(),
            inputs: def.input_defaults.clone(),
            outputs: def.output_defaults.clone(),
            input_errors: vec![],
            output_errors: vec![],
            input_sequence: HashMap::new(),
            output_sequence: HashMap::new(),
        }
    }

    pub fn from_partial_inputs(
        def: &Rc<FunctionDefinition>,
        partial: &dyn Fn(InputId) -> Option<Type>,
        narrowing: Option<&HashMap<OutputId, Type>>,
        passthrough: Option<&HashMap<OutputId, InputId>>,
    ) -> Result<Self, String> {
        let mut b = ScopeBuilder::new("function instance", Some(&def.scope));
        for d in def.input_order.iter().chain(&def.output_order) {
            b.add_parameter(&d.param.name(), d.default.clone())?;
        }
        let scope = b.create();
        let mut inputs = HashMap::new();
        let mut input_errors = Vec::new();
        let mut input_seq = HashMap::new();
        for d in &def.input_order {
            let mut t = match &d.expression {
                Some(e) => evaluate(e, &scope)?,
                None => d.default.clone(),
            };
            if let Param::Input(id) = d.param
                && !t.is_never()
                && let Some(assigned) = partial(id)
            {
                let converted = def.convert_input(id, &assigned);
                match assign(&converted, &t) {
                    Some(n) => t = n,
                    None => {
                        input_errors.push(InputError { input: id, input_type: t.clone(), assigned });
                        t = Type::Never;
                    }
                }
            }
            if t.is_never() {
                t = d.default.clone();
            }
            match d.param {
                Param::Input(id) => {
                    inputs.insert(id, t.clone());
                }
                _ => {
                    for m in &d.members {
                        input_seq.insert(*m, t.clone());
                    }
                }
            }
            scope.assign_parameter(&d.param.name(), t)?;
        }
        let mut outputs = HashMap::new();
        let mut output_errors = Vec::new();
        let mut output_seq = HashMap::new();
        if let Some(pt) = passthrough {
            for d in &def.output_order {
                if let Param::Output(id) = d.param
                    && let Some(inp) = pt.get(&id)
                {
                    outputs.insert(id, inputs.get(inp).cloned().unwrap_or(Type::Never));
                    if let Some(l) = input_seq.get(inp) {
                        output_seq.insert(id, l.clone());
                    }
                }
            }
        } else {
            for d in &def.output_order {
                let mut t = match &d.expression {
                    Some(e) => {
                        let mut t = evaluate(e, &scope)?;
                        if let Param::Output(id) = d.param {
                            if t.is_never() {
                                output_errors.push((id, d.never_reason.clone()));
                            } else {
                                let (pure, msg) = split_output_error(&t);
                                t = pure;
                                if t.is_never() {
                                    output_errors.push((id, msg));
                                }
                            }
                        }
                        t
                    }
                    None => d.default.clone(),
                };
                if let Param::Output(id) = d.param
                    && let Some(n) = narrowing.and_then(|n| n.get(&id))
                {
                    t = intersect2(n, &t);
                }
                if t.is_never() {
                    t = d.default.clone();
                }
                match d.param {
                    Param::Output(id) => {
                        outputs.insert(id, t.clone());
                    }
                    _ => {
                        for m in &d.members {
                            output_seq.insert(*m, t.clone());
                        }
                    }
                }
                scope.assign_parameter(&d.param.name(), t)?;
            }
        }
        Ok(Self {
            definition: def.clone(),
            inputs,
            outputs,
            input_errors,
            output_errors,
            input_sequence: input_seq,
            output_sequence: output_seq,
        })
    }

    pub fn can_assign(&self, input: InputId, t: &Type) -> bool {
        self.definition.can_assign_input(input, t)
    }
}

/// Everything derived from the node schemata once per backend connection.
pub struct TypeContext {
    pub functions: HashMap<String, Rc<FunctionDefinition>>,
    pub passthrough: HashMap<String, HashMap<OutputId, InputId>>,
    pub errors: Vec<String>,
}

impl TypeContext {
    pub fn new(schemata: &SchemaMap) -> Self {
        let (functions, errors) = function::parse_function_definitions(&schemata.nodes);
        let passthrough = function::passthrough_map(&functions);
        Self { functions, passthrough, errors }
    }
}

/// Types of every node in a chain (`TypeState.create`).
#[derive(Default)]
pub struct TypeState {
    pub functions: HashMap<String, FunctionInstance>,
    pub evaluation_errors: HashMap<String, String>,
}

impl TypeState {
    pub fn create(chain: &Chain, ctx: &TypeContext, narrowing: &HashMap<String, HashMap<OutputId, Type>>) -> Self {
        let nodes: HashMap<&str, &Node> = chain.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
        let edges: HashMap<(&str, InputId), (&str, OutputId)> = chain
            .edges
            .iter()
            .map(|e| ((e.target.as_str(), e.target_input), (e.source.as_str(), e.source_output)))
            .collect();
        let state = RefCell::new(TypeState::default());
        let visiting = RefCell::new(HashSet::new());

        fn add<'a>(
            n: &'a Node,
            nodes: &HashMap<&str, &'a Node>,
            edges: &HashMap<(&str, InputId), (&'a str, OutputId)>,
            ctx: &TypeContext,
            narrowing: &HashMap<String, HashMap<OutputId, Type>>,
            state: &RefCell<TypeState>,
            visiting: &RefCell<HashSet<String>>,
        ) -> Option<FunctionInstance> {
            if let Some(f) = state.borrow().functions.get(&n.id) {
                return Some(f.clone());
            }
            if !visiting.borrow_mut().insert(n.id.clone()) {
                return None; // cycle
            }
            let def = ctx.functions.get(&n.schema_id)?;
            let pt = if n.is_passthrough { ctx.passthrough.get(&n.schema_id) } else { None };
            let partial = |id: InputId| -> Option<Type> {
                if let Some((src, out)) = edges.get(&(n.id.as_str(), id))
                    && let Some(sn) = nodes.get(src)
                    && let Some(f) = add(sn, nodes, edges, ctx, narrowing, state, visiting)
                    && let Some(t) = f.outputs.get(out)
                {
                    return Some(t.clone());
                }
                let v = n.input_data.get(&id);
                if let Some(v) = v
                    && let Some(t) = def.adapt(id, v)
                {
                    return Some(t);
                }
                if v.is_none() && def.nullable.contains(&id) {
                    return Some(null_type());
                }
                None
            };
            let inst = match FunctionInstance::from_partial_inputs(def, &partial, narrowing.get(&n.id), pt) {
                Ok(i) => i,
                Err(e) => {
                    state.borrow_mut().evaluation_errors.insert(n.id.clone(), e);
                    FunctionInstance::default_of(def)
                }
            };
            state.borrow_mut().functions.insert(n.id.clone(), inst.clone());
            Some(inst)
        }

        for n in &chain.nodes {
            add(n, &nodes, &edges, ctx, narrowing, &state, &visiting);
        }
        state.into_inner()
    }
}

// ---------------- conditions ----------------

thread_local! {
    static COND_TYPES: RefCell<HashMap<String, Type>> = RefCell::new(HashMap::new());
}

fn condition_type(e: &Value) -> Type {
    let key = e.to_string();
    if let Some(t) = COND_TYPES.with(|c| c.borrow().get(&key).cloned()) {
        return t;
    }
    let t = from_json(e).and_then(|x| evaluate(&x, &chainner_scope())).unwrap_or(Type::Any);
    COND_TYPES.with(|c| c.borrow_mut().insert(key, t.clone()));
    t
}

/// Group stacks: for each input, the conditions of the conditional groups it is in.
pub struct GroupStacks {
    pub input_groups: HashMap<InputId, Vec<Rc<Group>>>,
    pub input_conditions: HashMap<InputId, Vec<Condition>>,
    pub group_conditions: HashMap<u32, Vec<Condition>>,
}

pub fn group_stacks(schema: &NodeSchema) -> GroupStacks {
    let mut gs = GroupStacks {
        input_groups: HashMap::new(),
        input_conditions: HashMap::new(),
        group_conditions: HashMap::new(),
    };
    fn cond_of(g: &Group) -> Option<Condition> {
        serde_json::from_value(g.options.get("condition")?.clone()).ok()
    }
    fn rec(items: &[GroupItem], stack: &mut Vec<Rc<Group>>, conds: &mut Vec<Condition>, gs: &mut GroupStacks) {
        for i in items {
            match i {
                GroupItem::Input(id) => {
                    gs.input_groups.insert(*id, stack.clone());
                    gs.input_conditions.insert(*id, conds.clone());
                }
                GroupItem::Group(g) => {
                    gs.group_conditions.insert(g.id, conds.clone());
                    stack.push(g.clone());
                    let pushed = if g.kind == "conditional" {
                        if let Some(c) = cond_of(g) {
                            conds.push(c);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    rec(&g.items, stack, conds, gs);
                    stack.pop();
                    if pushed {
                        conds.pop();
                    }
                }
            }
        }
    }
    rec(&schema.group_layout, &mut vec![], &mut vec![], &mut gs);
    gs
}

pub fn group_condition(g: &Group) -> Option<Condition> {
    serde_json::from_value(g.options.get("condition")?.clone()).ok()
}

pub struct CondCtx<'a> {
    pub schema: &'a NodeSchema,
    pub node: &'a Node,
    pub stacks: &'a GroupStacks,
    pub input_type: &'a dyn Fn(InputId) -> Option<Type>,
    pub connected: &'a dyn Fn(InputId) -> bool,
}

pub fn test_condition(c: &Condition, cx: &CondCtx) -> bool {
    match c {
        Condition::And { items } => items.iter().all(|i| test_condition(i, cx)),
        Condition::Or { items } => items.iter().any(|i| test_condition(i, cx)),
        Condition::Not { condition } => !test_condition(condition, cx),
        Condition::Enum { input, values } => {
            let Some(v) = cx.node.input_data.get(input) else { return false };
            if !values.iter().any(|x| function::values_equal(x, v)) {
                return false;
            }
            cx.stacks
                .input_conditions
                .get(input)
                .map(|cs| cs.iter().all(|c| test_condition(c, cx)))
                .unwrap_or(true)
        }
        Condition::Type { input, condition, if_not_connected } => {
            let Some(it) = (cx.input_type)(*input) else { return false };
            if is_disjoint_with(&it, &condition_type(condition)) {
                return false;
            }
            if cx.node.input_data.get(input).is_none() && !(cx.connected)(*input) {
                return *if_not_connected;
            }
            true
        }
    }
}

/// Whether every conditional group around the input is satisfied.
pub fn input_visible(input: InputId, cx: &CondCtx) -> bool {
    cx.stacks
        .input_conditions
        .get(&input)
        .map(|cs| cs.iter().all(|c| test_condition(c, cx)))
        .unwrap_or(true)
}

// ---------------- validity ----------------

pub fn is_auto_iterable(schema: &NodeSchema) -> bool {
    schema.kind == NodeKind::RegularNode && schema.inputs.iter().any(|i| i.has_handle)
}

/// Sequence lineage: which generator a value comes from (`lineage.ts`).
pub struct Lineage<'a> {
    chain: &'a Chain,
    schemata: &'a SchemaMap,
    cache: RefCell<HashMap<String, Option<String>>>,
}

impl<'a> Lineage<'a> {
    pub fn new(chain: &'a Chain, schemata: &'a SchemaMap) -> Self {
        Self { chain, schemata, cache: RefCell::new(HashMap::new()) }
    }

    fn schema(&self, node: &str) -> Option<&Rc<NodeSchema>> {
        self.schemata.get(&self.chain.node(node)?.schema_id)
    }

    pub fn input_lineage(&self, node: &str) -> Option<String> {
        if let Some(c) = self.cache.borrow().get(node) {
            return c.clone();
        }
        // guard against cycles
        self.cache.borrow_mut().insert(node.to_string(), None);
        let Some(schema) = self.schema(node) else { return None };
        let r = match schema.kind {
            NodeKind::Generator => None,
            NodeKind::RegularNode => self
                .chain
                .edges
                .iter()
                .filter(|e| e.target == node)
                .find_map(|e| self.output_lineage(&e.source, e.source_output)),
            NodeKind::Collector => schema.iterator_inputs.first().and_then(|info| {
                info.inputs.iter().find_map(|i| {
                    let e = self.chain.edge_into(node, *i)?;
                    self.output_lineage(&e.source, e.source_output)
                })
            }),
        };
        self.cache.borrow_mut().insert(node.to_string(), r.clone());
        r
    }

    pub fn output_lineage(&self, node: &str, output: OutputId) -> Option<String> {
        let schema = self.schema(node)?;
        match schema.kind {
            NodeKind::RegularNode => self.input_lineage(node),
            NodeKind::Generator => schema
                .iterator_outputs
                .first()
                .filter(|i| i.outputs.contains(&output))
                .map(|_| node.to_string()),
            NodeKind::Collector => None,
        }
    }

    /// `None` = not connected, `Some(None)` = connected to a non-sequence.
    pub fn connected_output_lineage(&self, node: &str, input: InputId) -> Option<Option<String>> {
        let e = self.chain.edge_into(node, input)?;
        Some(self.output_lineage(&e.source, e.source_output))
    }
}

pub fn check_assigned_lineage(source: &Option<String>, input: InputId, schema: &NodeSchema) -> Result<(), String> {
    let label = schema.input(input).map(|i| i.label.as_str()).unwrap_or("?");
    match schema.kind {
        NodeKind::RegularNode => Ok(()),
        NodeKind::Generator => {
            if source.is_some() {
                Err(format!("Input {label} cannot be connected to a sequence."))
            } else {
                Ok(())
            }
        }
        NodeKind::Collector => {
            let iterated = schema.iterator_inputs.first().is_some_and(|i| i.inputs.contains(&input));
            if iterated && source.is_none() {
                Err(format!("Input {label} expects a sequence."))
            } else if !iterated && source.is_some() {
                Err(format!("Input {label} cannot be connected to a sequence."))
            } else {
                Ok(())
            }
        }
    }
}

/// `checkNodeValidity`.
pub fn check_node_validity(
    node: &Node,
    schema: &NodeSchema,
    chain: &Chain,
    inst: Option<&FunctionInstance>,
    lineage: Option<&Lineage>,
) -> Result<(), String> {
    let stacks = group_stacks(schema);
    let connected: HashSet<InputId> = chain.edges.iter().filter(|e| e.target == node.id).map(|e| e.target_input).collect();
    let input_type = |id: InputId| inst.and_then(|i| i.inputs.get(&id).cloned());
    let is_conn = |id: InputId| connected.contains(&id);
    let cx = CondCtx { schema, node, stacks: &stacks, input_type: &input_type, connected: &is_conn };
    let is_optional = |input: &crate::schema::Input| -> bool {
        if !input_visible(input.id, &cx) {
            return true;
        }
        if input.kind != "generic" || !input.optional {
            return input.optional;
        }
        // required groups
        let groups = stacks.input_groups.get(&input.id).cloned().unwrap_or_default();
        let mut conds = Vec::new();
        let mut require = false;
        for g in groups {
            if g.kind == "conditional" || g.kind == "required" {
                if let Some(c) = group_condition(&g) {
                    conds.push(c);
                }
                require |= g.kind == "required";
            }
        }
        if !require {
            return true;
        }
        !test_condition(&Condition::And { items: conds }, &cx)
    };
    let missing: Vec<&str> = schema
        .inputs
        .iter()
        .filter(|i| !is_optional(i) && !node.input_data.contains_key(&i.id) && !connected.contains(&i.id))
        .map(|i| i.label.as_str())
        .collect();
    if !missing.is_empty() {
        return Err(format!("Missing required input data: {}", missing.join(", ")));
    }
    if let Some(inst) = inst {
        if let Some(e) = inst.input_errors.first() {
            let label = schema.input(e.input).map(|i| i.label.as_str()).unwrap_or("?");
            let (d, a) = pretty::mismatch(&e.assigned, &without_null(&e.input_type));
            return Err(format!("Input {label} requires {d} but was connected with {a}."));
        }
        if let Some((_, msg)) = inst.output_errors.first() {
            return Err(format!("Some inputs are incompatible with each other. {}", msg.clone().unwrap_or_default()));
        }
    }
    if let Some(l) = lineage {
        for i in &schema.inputs {
            if let Some(src) = l.connected_output_lineage(&node.id, i.id) {
                check_assigned_lineage(&src, i.id, schema)?;
            }
        }
    }
    Ok(())
}

/// Whether `target` is reachable from `source` following edges (cycle check).
pub fn can_reach(from: &str, to: &str, chain: &Chain) -> bool {
    // does `to` lead back to `from`? (an edge from→to would then close a loop)
    let mut stack = vec![to.to_string()];
    let mut seen = HashSet::new();
    while let Some(n) = stack.pop() {
        if n == from {
            return true;
        }
        if !seen.insert(n.clone()) {
            continue;
        }
        for e in chain.edges.iter().filter(|e| e.source == n) {
            stack.push(e.target.clone());
        }
    }
    false
}

/// `canConnect`.
pub fn can_connect(
    chain: &Chain,
    schemata: &SchemaMap,
    ts: &TypeState,
    source: (&str, OutputId),
    target: (&str, InputId),
) -> Result<(), String> {
    if source.0 == target.0 {
        return Err("Cannot connect a node to itself.".into());
    }
    if can_reach(source.0, target.0, chain) {
        return Err("Connection would create an infinite loop.".into());
    }
    let (Some(sf), Some(tf)) = (ts.functions.get(source.0), ts.functions.get(target.0)) else {
        return Err("Invalid connection data.".into());
    };
    let schema = &tf.definition.schema;
    if let Some(ot) = sf.outputs.get(&source.1)
        && !tf.can_assign(target.1, ot)
    {
        let label = schema.input(target.1).map(|i| i.label.as_str()).unwrap_or("?");
        let it = without_null(tf.definition.input_defaults.get(&target.1).unwrap_or(&Type::Never));
        let (d, a) = pretty::mismatch(ot, &it);
        return Err(format!("Input {label} requires {d} but would be connected with {a}."));
    }
    let lineage = Lineage::new(chain, schemata);
    let src = lineage.output_lineage(source.0, source.1);
    check_assigned_lineage(&src, target.1, schema)
}
