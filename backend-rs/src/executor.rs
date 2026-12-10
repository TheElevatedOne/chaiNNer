//! Runs a chain: a port of the Python backend's `process.py` (regular nodes,
//! generators with their iterated sub-chains, collectors, events).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use serde_json::{Map, Value as Json, json};

use crate::broadcast;
use crate::node::{Aborted, Collector, Control, Ctx, Generated, Imp, implementation};
use crate::schema::{NodeSchema, SCHEMA};
use crate::value::{Args, Color, Value};

pub type NodeId = String;
pub type Outputs = Arc<Vec<Value>>;

/// Something that receives SSE events (`event`, `data`).
pub type Events = Arc<dyn Fn(&str, Json) + Send + Sync>;

static EXECUTION_NUMBER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------- chain

#[derive(Clone, Debug)]
pub enum Input {
    Edge { node: NodeId, output: usize },
    Value(Json),
}

pub struct ChainNode {
    pub id: NodeId,
    pub schema: &'static NodeSchema,
    pub imp: Imp,
    pub inputs: Vec<Input>,
}

pub struct Chain {
    pub order: Vec<NodeId>,
    pub nodes: HashMap<NodeId, ChainNode>,
    /// node → (target node, target input index)
    pub out_edges: HashMap<NodeId, Vec<(NodeId, usize, usize)>>,
}

impl Chain {
    /// Parses the `/run` request's `data` (Python's `chain/json.py`).
    pub fn parse(data: &Json) -> Result<Chain> {
        let list = data.as_array().ok_or_else(|| anyhow!("chain data must be a list"))?;
        let mut nodes = HashMap::new();
        let mut order = Vec::new();
        for n in list {
            let id = n["id"].as_str().ok_or_else(|| anyhow!("node without id"))?.to_string();
            let schema_id = n["schemaId"].as_str().unwrap_or("");
            let schema = SCHEMA.node(schema_id).ok_or_else(|| anyhow!("Unknown node {schema_id}"))?;
            let imp = implementation(schema_id).ok_or_else(|| {
                anyhow!("The node {} ({schema_id}) is not available in this backend yet.", schema.name)
            })?;
            let mut inputs = Vec::new();
            for i in n["inputs"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
                inputs.push(match i["type"].as_str() {
                    Some("edge") => Input::Edge {
                        node: i["id"].as_str().unwrap_or("").to_string(),
                        output: i["index"].as_u64().unwrap_or(0) as usize,
                    },
                    _ => Input::Value(i.get("value").cloned().unwrap_or(Json::Null)),
                });
            }
            inputs.resize(schema.inputs.len(), Input::Value(Json::Null));
            order.push(id.clone());
            nodes.insert(id.clone(), ChainNode { id, schema, imp, inputs });
        }
        let mut out_edges: HashMap<NodeId, Vec<(NodeId, usize, usize)>> = HashMap::new();
        for node in nodes.values() {
            for (index, input) in node.inputs.iter().enumerate() {
                if let Input::Edge { node: src, output } = input {
                    if !nodes.contains_key(src) {
                        bail!("Edge from unknown node {src}");
                    }
                    out_edges.entry(src.clone()).or_default().push((node.id.clone(), index, *output));
                }
            }
        }
        let mut chain = Chain { order, nodes, out_edges };
        chain.order = chain.topological_order()?;
        Ok(chain)
    }

    fn topological_order(&self) -> Result<Vec<NodeId>> {
        let mut visited = HashSet::new();
        let mut active = HashSet::new();
        let mut out = Vec::new();
        fn visit(c: &Chain, id: &NodeId, visited: &mut HashSet<NodeId>, active: &mut HashSet<NodeId>, out: &mut Vec<NodeId>) -> Result<()> {
            if visited.contains(id) {
                return Ok(());
            }
            if !active.insert(id.clone()) {
                bail!("The chain contains a cycle");
            }
            for input in &c.nodes[id].inputs {
                if let Input::Edge { node, .. } = input {
                    visit(c, node, visited, active, out)?;
                }
            }
            active.remove(id);
            visited.insert(id.clone());
            out.push(id.clone());
            Ok(())
        }
        for id in &self.order {
            visit(self, id, &mut visited, &mut active, &mut out)?;
        }
        Ok(out)
    }

    fn targets(&self, id: &str) -> &[(NodeId, usize, usize)] {
        self.out_edges.get(id).map(Vec::as_slice).unwrap_or(&[])
    }

    /// The nodes downstream of a generator's iterated outputs:
    /// (collectors, side-effect nodes, all iterated nodes).
    fn iterated_nodes(&self, gnode: &ChainNode) -> Result<(Vec<NodeId>, Vec<NodeId>, HashSet<NodeId>)> {
        let iter_outputs: HashSet<usize> = gnode.schema.iterated_output_indexes().into_iter().collect();
        let mut collectors = Vec::new();
        let mut outputs = Vec::new();
        let mut seen = HashSet::new();
        let mut stack: Vec<NodeId> = self
            .targets(&gnode.id)
            .iter()
            .filter(|(_, _, o)| iter_outputs.contains(o))
            .map(|(t, _, _)| t.clone())
            .collect();
        while let Some(id) = stack.pop() {
            if !seen.insert(id.clone()) {
                continue;
            }
            let n = &self.nodes[&id];
            match n.imp {
                Imp::Collector(_) => collectors.push(id.clone()),
                Imp::Generator(_) => bail!("Nested sequences are not supported"),
                Imp::Regular(_) => {
                    if n.schema.has_side_effects || run_all_nodes() {
                        outputs.push(id.clone());
                    }
                    stack.extend(self.targets(&id).iter().map(|(t, _, _)| t.clone()));
                }
            }
        }
        // stable order: topological
        let pos: HashMap<&NodeId, usize> = self.order.iter().enumerate().map(|(i, n)| (n, i)).collect();
        collectors.sort_by_key(|n| pos[n]);
        outputs.sort_by_key(|n| pos[n]);
        Ok((collectors, outputs, seen))
    }

    /// Which generator (if any) iterates each node.
    fn parent_iterators(&self) -> Result<HashMap<NodeId, NodeId>> {
        let mut map = HashMap::new();
        for id in &self.order {
            let n = &self.nodes[id];
            if matches!(n.imp, Imp::Generator(_)) {
                let (_, _, all) = self.iterated_nodes(n)?;
                for i in all {
                    map.insert(i, id.clone());
                }
            }
        }
        Ok(map)
    }
}

// ---------------------------------------------------------------- errors

/// An error raised by a node, with the inputs it was given.
#[derive(Debug)]
pub struct NodeError {
    pub node_id: NodeId,
    pub schema_id: String,
    pub inputs: Map<String, Json>,
    pub error: anyhow::Error,
}

impl std::fmt::Display for NodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.error)
    }
}

impl std::error::Error for NodeError {}

pub fn is_aborted(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.is::<Aborted>())
}

// ---------------------------------------------------------------- executor

pub struct Executor {
    pub chain: Chain,
    pub options: Json,
    pub control: Arc<Control>,
    pub events: Events,
    pub storage_dir: PathBuf,
    pub send_broadcast: bool,
    cache: RefCell<HashMap<NodeId, Outputs>>,
    execution_number: u64,
}

impl Executor {
    pub fn new(chain: Chain, options: Json, control: Arc<Control>, events: Events, storage_dir: PathBuf, send_broadcast: bool) -> Self {
        Self {
            chain,
            options,
            control,
            events,
            storage_dir,
            send_broadcast,
            cache: RefCell::new(HashMap::new()),
            execution_number: EXECUTION_NUMBER.fetch_add(1, Ordering::Relaxed) + 1,
        }
    }

    fn emit(&self, event: &str, data: Json) {
        (self.events)(event, data);
    }

    pub fn run(&self) -> Result<()> {
        let nodes: Vec<&NodeId> = self.chain.order.iter().collect();
        self.emit("chain-start", json!({ "nodes": nodes }));

        // generators, grouped when they feed the same nodes
        let mut groups: Vec<(HashSet<NodeId>, HashSet<NodeId>)> = Vec::new(); // (generators, outputs)
        for id in self.chain.order.clone() {
            let n = &self.chain.nodes[&id];
            if !matches!(n.imp, Imp::Generator(_)) {
                continue;
            }
            let (collectors, outputs, _) = self.chain.iterated_nodes(n)?;
            let outs: HashSet<NodeId> = collectors.into_iter().chain(outputs).collect();
            let mut gens: HashSet<NodeId> = [id.clone()].into();
            let mut merged_outs = outs;
            groups.retain(|(g, o)| {
                if o.is_disjoint(&merged_outs) {
                    true
                } else {
                    gens.extend(g.iter().cloned());
                    merged_outs.extend(o.iter().cloned());
                    false
                }
            });
            groups.push((gens, merged_outs));
        }
        for (gens, _) in groups {
            let mut gens: Vec<NodeId> = gens.into_iter().collect();
            let pos: HashMap<&NodeId, usize> = self.chain.order.iter().enumerate().map(|(i, n)| (n, i)).collect();
            gens.sort_by_key(|g| pos[g]);
            self.iterate_generators(&gens)?;
        }

        // everything that isn't iterated
        let parents = self.chain.parent_iterators()?;
        for id in self.chain.order.clone() {
            let n = &self.chain.nodes[&id];
            if !parents.contains_key(&id) && (n.schema.has_side_effects || run_all_nodes()) && matches!(n.imp, Imp::Regular(_)) {
                self.control.check()?;
                self.process(&id)?;
            }
        }
        self.cache.borrow_mut().clear();
        Ok(())
    }

    /// The outputs of a regular node (computed once, then cached).
    fn process(&self, id: &NodeId) -> Result<Outputs> {
        if let Some(v) = self.cache.borrow().get(id).cloned() {
            return Ok(v);
        }
        let (schema, imp) = {
            let n = &self.chain.nodes[id];
            (n.schema, n.imp)
        };
        let Imp::Regular(f) = imp else {
            bail!("A {} node was used before it ran", schema.kind);
        };
        let args = self.gather_inputs(id, &HashSet::new())?;
        self.control.check()?;
        self.emit("node-start", json!({ "nodeId": id }));
        let start = Instant::now();
        let einputs = error_inputs(schema, &args);
        let result = self.with_ctx(schema, id, |ctx| f(ctx, args));
        let output = match result {
            Ok(o) => o,
            Err(e) => return Err(self.node_error(id, einputs, e)),
        };
        let output = enforce_outputs(schema, output).map_err(|e| self.node_error(id, Map::new(), e))?;
        let time = start.elapsed().as_secs_f64();
        let output = Arc::new(output);
        self.broadcast(id, &output, None);
        self.emit("node-finish", json!({ "nodeId": id, "executionTime": time }));
        self.cache.borrow_mut().insert(id.clone(), output.clone());
        Ok(output)
    }

    fn node_error(&self, id: &NodeId, inputs: Map<String, Json>, e: anyhow::Error) -> anyhow::Error {
        if is_aborted(&e) || e.is::<NodeError>() {
            return e;
        }
        let node = &self.chain.nodes[id];
        anyhow::Error::new(NodeError { node_id: id.clone(), schema_id: node.schema.schema_id.clone(), inputs, error: e })
    }

    fn with_ctx<T>(&self, schema: &NodeSchema, id: &str, f: impl FnOnce(&Ctx) -> T) -> T {
        let settings = self.options.get(&schema.package).cloned().unwrap_or(Json::Object(Map::new()));
        let events = self.events.clone();
        let node_id = id.to_string();
        let progress = move |p: f64| {
            events("node-progress", json!({ "nodeId": node_id, "progress": p, "index": 0, "total": 0, "eta": 0 }));
        };
        let resolve = |i: usize| self.input_value(&node_id_owned(id), i);
        let ctx = Ctx { settings: &settings, control: &self.control, storage_dir: &self.storage_dir, progress: &progress, resolve: &resolve };
        f(&ctx)
    }

    /// Input values of a node; `skip` are input indexes to leave as None.
    fn gather_inputs(&self, id: &NodeId, skip: &HashSet<usize>) -> Result<Args> {
        let inputs = self.chain.nodes[id].inputs.clone();
        let schema = self.chain.nodes[id].schema;
        let mut values = Vec::with_capacity(inputs.len());
        for (index, _input) in inputs.iter().enumerate() {
            if skip.contains(&index) {
                values.push(Value::None);
                continue;
            }
            if schema.lazy.contains(&schema.inputs[index].id) {
                values.push(Value::Lazy);
                continue;
            }
            values.push(self.input_value(id, index)?);
        }
        Ok(Args::new(values, schema.labels()))
    }

    /// The (enforced) value of one input of a node.
    fn input_value(&self, id: &NodeId, index: usize) -> Result<Value> {
        let schema = self.chain.nodes[id].schema;
        let input = self.chain.nodes[id].inputs[index].clone();
        {
            let value = match &input {
                Input::Edge { node, output } => {
                    let outs = self.process(node)?;
                    outs.get(*output).cloned().unwrap_or(Value::None)
                }
                Input::Value(v) => self.json_input(schema, index, v),
            };
            enforce_input(schema, index, value).map_err(|e| self.node_error(id, Map::new(), e))
        }
    }

    fn json_input(&self, schema: &NodeSchema, index: usize, v: &Json) -> Value {
        let input = &schema.inputs[index];
        match input.kind.as_str() {
            "static" => match input.value.as_ref().and_then(Json::as_str) {
                Some("execution_number") => Value::Number(self.execution_number as f64),
                _ => Value::None,
            },
            "color" if !v.is_null() => Color::from_json(v).map(Value::Color).unwrap_or(Value::None),
            "directory" | "file" => match v {
                Json::String(s) if !s.is_empty() => Value::Path(PathBuf::from(s)),
                _ => Value::None,
            },
            _ => Value::from_json(v),
        }
    }

    // ------------------------------------------------------------ iteration

    fn iterate_generators(&self, gens: &[NodeId]) -> Result<()> {
        self.control.check()?;
        let mut generated: Vec<(NodeId, Generated, Vec<usize>)> = Vec::new();
        let mut collectors: Vec<(NodeId, Box<dyn Collector>, f64)> = Vec::new();
        let mut output_nodes: Vec<NodeId> = Vec::new();
        let mut iterated: HashSet<NodeId> = HashSet::new();

        for id in gens {
            let node = &self.chain.nodes[id];
            let Imp::Generator(f) = node.imp else { unreachable!() };
            let schema = node.schema;
            let args = self.gather_inputs(id, &HashSet::new())?;
            self.emit("node-start", json!({ "nodeId": id }));
            let einputs = error_inputs(schema, &args);
            let g = self.with_ctx(schema, id, |ctx| f(ctx, args)).map_err(|e| self.node_error(id, einputs, e))?;
            let partial = Arc::new(g.outputs.clone());
            self.broadcast(id, &partial, Some(g.expected_length));
            self.cache.borrow_mut().insert(id.clone(), partial);
            let (cols, outs, all) = self.chain.iterated_nodes(&self.chain.nodes[id])?;
            iterated.extend(all);
            for o in outs {
                if !output_nodes.contains(&o) {
                    output_nodes.push(o);
                }
            }
            for c in cols {
                if collectors.iter().any(|(n, _, _)| *n == c) {
                    continue;
                }
                let cnode = &self.chain.nodes[&c];
                let Imp::Collector(cf) = cnode.imp else { unreachable!() };
                let cschema = cnode.schema;
                let skip: HashSet<usize> = cschema.iterated_input_indexes().into_iter().collect();
                let args = self.gather_inputs(&c, &skip)?;
                self.emit("node-start", json!({ "nodeId": c }));
                let start = Instant::now();
                let einputs = error_inputs(cschema, &args);
                let col = self.with_ctx(cschema, &c, |ctx| cf(ctx, args)).map_err(|e| self.node_error(&c, einputs, e))?;
                collectors.push((c, col, start.elapsed().as_secs_f64()));
            }
            self.progress(id, &[], 0, g.expected_length);
            let iter_idx = schema.iterated_output_indexes();
            generated.push((id.clone(), g, iter_idx));
        }
        if collectors.is_empty() && output_nodes.is_empty() {
            return Ok(());
        }
        let lengths: HashSet<usize> = generated.iter().map(|(_, g, _)| g.expected_length).collect();
        if lengths.len() > 1 {
            bail!("Expected all connected iterators to have the same length");
        }
        let expected = lengths.into_iter().next().unwrap_or(0);
        let fail_fast = generated.iter().any(|(_, g, _)| g.fail_fast);
        let start = Instant::now();
        let mut times: Vec<f64> = Vec::new();
        let mut deferred: Vec<String> = Vec::new();
        let mut index = 0usize;

        loop {
            self.control.check()?;
            let item_start = Instant::now();
            // next item of every generator
            let mut stopped = 0;
            let mut item_error: Option<anyhow::Error> = None;
            let mut item_values: Vec<(NodeId, Vec<Value>)> = Vec::new();
            for (id, g, iter_idx) in generated.iter_mut() {
                match g.items.next() {
                    None => stopped += 1,
                    Some(Err(e)) => item_error = Some(self.node_error(id, Map::new(), e)),
                    Some(Ok(values)) => {
                        let mut outs = (*self.cache.borrow()[id]).clone();
                        for (k, v) in iter_idx.iter().zip(values) {
                            outs[*k] = v;
                        }
                        item_values.push((id.clone(), outs));
                    }
                }
            }
            if stopped >= generated.len() || (stopped > 0 && item_error.is_none() && item_values.is_empty()) {
                break;
            }
            let result: Result<()> = (|| {
                if let Some(e) = item_error {
                    return Err(e);
                }
                for (id, outs) in item_values {
                    let outs = Arc::new(outs);
                    self.broadcast(&id, &outs, None);
                    self.cache.borrow_mut().insert(id, outs);
                }
                for o in output_nodes.clone() {
                    self.process(&o)?;
                }
                for (cid, col, time) in collectors.iter_mut() {
                    self.control.check()?;
                    let schema = self.chain.nodes[cid].schema;
                    let idx = schema.iterated_input_indexes();
                    let all: HashSet<usize> = (0..schema.inputs.len()).filter(|i| !idx.contains(i)).collect();
                    let args = self.gather_inputs(cid, &all)?;
                    let values: Vec<Value> = idx.iter().map(|i| args.values[*i].clone()).collect();
                    let labels: Vec<String> = idx.iter().map(|i| schema.inputs[*i].label.clone()).collect();
                    let t = Instant::now();
                    let einputs = error_inputs(schema, &args);
                    self.with_ctx(schema, cid, |ctx| col.iterate(ctx, Args::new(values, labels)))
                        .map_err(|e| self.node_error(cid, einputs, e))?;
                    *time += t.elapsed().as_secs_f64();
                }
                Ok(())
            })();
            // forget the item's values (keep the generators' partial outputs)
            for id in &iterated {
                self.cache.borrow_mut().remove(id);
            }
            for (id, g, iter_idx) in &generated {
                let mut outs = (*self.cache.borrow()[id]).clone();
                for k in iter_idx {
                    outs[*k] = Value::None;
                }
                let _ = g;
                self.cache.borrow_mut().insert(id.clone(), Arc::new(outs));
            }
            if let Err(e) = result {
                if is_aborted(&e) || fail_fast {
                    return Err(e);
                }
                deferred.push(format!("{e:#}"));
            }
            index += 1;
            times.push(item_start.elapsed().as_secs_f64());
            for (id, _, _) in &generated {
                self.progress(id, &times, index, expected.max(index));
            }
        }

        let total = start.elapsed().as_secs_f64();
        for (id, _, _) in &generated {
            self.emit("node-progress", json!({ "nodeId": id, "progress": 1, "index": index, "total": index, "eta": 0 }));
            self.emit("node-finish", json!({ "nodeId": id, "executionTime": total }));
        }
        for (cid, col, time) in collectors {
            self.control.check()?;
            let schema = self.chain.nodes[&cid].schema;
            let t = Instant::now();
            let outs = self.with_ctx(schema, &cid, |ctx| col.complete(ctx)).map_err(|e| self.node_error(&cid, Map::new(), e))?;
            let outs = Arc::new(enforce_outputs(schema, outs)?);
            self.broadcast(&cid, &outs, None);
            self.emit("node-finish", json!({ "nodeId": cid, "executionTime": time + t.elapsed().as_secs_f64() }));
            self.cache.borrow_mut().insert(cid, outs);
        }
        if !deferred.is_empty() {
            bail!("Errors occurred during iteration:\n- {}", deferred.join("\n- "));
        }
        Ok(())
    }

    fn progress(&self, id: &str, times: &[f64], index: usize, total: usize) {
        let eta = eta(times, index, total);
        let progress = if total == 0 { 1.0 } else { index as f64 / total as f64 };
        self.emit("node-progress", json!({ "nodeId": id, "progress": progress, "index": index, "total": total, "eta": eta }));
    }

    fn broadcast(&self, id: &str, outputs: &[Value], sequence_length: Option<usize>) {
        if !self.send_broadcast || self.control.aborted.load(Ordering::Relaxed) {
            return;
        }
        let schema = self.chain.nodes[id].schema;
        if schema.outputs.is_empty() {
            return;
        }
        let (data, types) = broadcast::compute(schema, outputs);
        let sequence_types = match sequence_length {
            Some(len) => {
                let mut m = Map::new();
                for (i, _) in schema.iterator_outputs.iter().enumerate() {
                    m.insert(i.to_string(), json!({"type": "named", "name": "Sequence", "fields": {"length": len}}));
                }
                Json::Object(m)
            }
            None => json!({}),
        };
        self.emit("node-broadcast", json!({ "nodeId": id, "data": data, "types": types, "sequenceTypes": sequence_types }));
    }
}

fn node_id_owned(id: &str) -> NodeId {
    id.to_string()
}

/// Python's weighted ETA over the last 100 item times.
fn eta(times: &[f64], index: usize, total: usize) -> f64 {
    let times = &times[times.len().saturating_sub(100)..];
    if times.is_empty() {
        return 0.0;
    }
    let n = times.len();
    let (mut sum, mut wsum) = (0.0, 0.0);
    for (k, t) in times.iter().enumerate() {
        let i = (n - k) as f64;
        let w = (1.0 / i).max(0.9f64.powf(i));
        sum += t * w;
        wsum += w;
    }
    sum / wsum * total.saturating_sub(index) as f64
}

/// Python's `BaseInput.enforce` for the generic cases (numbers, text, paths).
fn enforce_input(schema: &NodeSchema, index: usize, value: Value) -> Result<Value> {
    let input = &schema.inputs[index];
    if value.is_none() {
        if !input.optional && !matches!(input.kind.as_str(), "static" | "text" | "generic") {
            // the front-end only lets required inputs be empty when invalid
        }
        return Ok(value);
    }
    let (what, got) = match &value {
        Value::Image(img) => ("Image", Some(img.channels)),
        Value::Color(c) => ("Color", Some(c.0.len())),
        _ => ("", None),
    };
    if let Some(c) = got {
        if let Some(allowed) = input.allowed_channels(what) {
            if !allowed.contains(&c) {
                let noun = if what == "Image" { "image" } else { "color" };
                bail!(
                    "The input {} only supports {} but was given {}.",
                    input.label,
                    format_channels(&allowed, noun, true),
                    format_channels(&[c], noun, false)
                );
            }
        }
    }
    if input.kind == "dropdown" {
        if let Some(opts) = &input.options {
            let ok = opts.iter().any(|o| match (&o["value"], &value) {
                (Json::String(a), Value::Str(b)) => a == b,
                (Json::Number(a), Value::Number(b)) => a.as_f64() == Some(*b),
                (Json::Bool(a), Value::Bool(b)) => a == b,
                _ => true,
            });
            if !ok {
                let shown = match &value {
                    Value::Number(n) => crate::broadcast::number_json(*n).to_string(),
                    Value::Str(s) => s.clone(),
                    v => format!("{v:?}"),
                };
                bail!("{shown} is not a valid option");
            }
        }
    }
    match input.kind.as_str() {
        "number" | "slider" => {
            let Value::Number(n) = value else { return Ok(value) };
            if n.is_nan() {
                bail!("NaN is not a valid number");
            }
            Ok(Value::Number(clamp_number(n, input.precision.unwrap_or(0), input.min, input.max)))
        }
        "file" => {
            if let Value::Path(p) = &value {
                if !p.exists() {
                    bail!("File {} does not exist", p.display());
                }
                if !p.is_file() {
                    bail!("The path {} is not a file", p.display());
                }
            }
            Ok(value)
        }
        _ => Ok(value),
    }
}

/// `format_image_with_channels` / `format_color_with_channels`.
fn format_channels(channels: &[usize], noun: &str, plural: bool) -> String {
    let join = |s: Vec<String>| match s.len() {
        1 => s[0].clone(),
        2 => format!("{} and {}", s[0], s[1]),
        _ => format!("{}, and {}", s[..s.len() - 1].join(", "), s[s.len() - 1]),
    };
    let name = |c: usize| match c {
        1 => Some("grayscale"),
        3 => Some("RGB"),
        4 => Some("RGBA"),
        _ => None,
    };
    if channels.iter().all(|c| name(*c).is_some()) {
        let j = join(channels.iter().map(|c| name(*c).unwrap().to_string()).collect());
        if plural { format!("{j} {noun}s") } else { format!("a {j} {noun}") }
    } else {
        let j = join(channels.iter().map(|c| c.to_string()).collect());
        match (plural, noun) {
            (true, "image") => format!("images with {j} channel(s)"),
            (true, _) => format!("color with {j} channel(s)"),
            (false, _) => format!("a{} {noun} with {j} channel(s)", if noun == "image" { "n" } else { "" }),
        }
    }
}

/// `clamp_number`: round to `precision` decimals, then clamp.
pub fn clamp_number(n: f64, precision: u32, min: Option<f64>, max: Option<f64>) -> f64 {
    let f = 10f64.powi(precision as i32);
    let mut v = (n * f).round() / f;
    if let Some(min) = min {
        v = v.max(min);
    }
    if let Some(max) = max {
        v = v.min(max);
    }
    v
}

fn enforce_outputs(schema: &NodeSchema, mut outputs: Vec<Value>) -> Result<Vec<Value>> {
    if outputs.len() != schema.outputs.len() {
        bail!(
            "Node {} returned {} outputs, expected {} (bug in the node)",
            schema.name,
            outputs.len(),
            schema.outputs.len()
        );
    }
    for (o, v) in schema.outputs.iter().zip(outputs.iter_mut()) {
        if let Value::Image(img) = v {
            // ImageOutput.enforce: normalize (clip) unless assume_normalized
            if !schema.unclipped.contains(&o.id) && img.data.iter().any(|x| !(0.0..=1.0).contains(x)) {
                *v = Value::image(img.clip());
            }
        }
        if let Value::Image(img) = v {
            if img.width == 0 || img.height == 0 {
                bail!(
                    "The output {} returned an empty image (w={} h={}). This is a bug in the implementation of the node.",
                    o.label,
                    img.width,
                    img.height
                );
            }
            if let Some(&want) = schema.out_channels.get(&o.id.to_string())
                && img.channels != want
            {
                bail!(
                    "The output {} was supposed to return {} but actually returned {}. This is a bug in the implementation of the node. Please report this bug.",
                    o.label,
                    format_channels(&[want], "image", false),
                    format_channels(&[img.channels], "image", false)
                );
            }
        }
    }
    Ok(outputs)
}

fn error_inputs(schema: &NodeSchema, args: &Args) -> Map<String, Json> {
    schema
        .inputs
        .iter()
        .zip(&args.values)
        .map(|(i, v)| (i.id.to_string(), v.to_error_json()))
        .collect()
}

/// Test hook (`CHAINNER_RUN_ALL_NODES=1`): run every node, not only those with
/// side effects, so the parity harness sees each node's broadcast.
fn run_all_nodes() -> bool {
    static V: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("CHAINNER_RUN_ALL_NODES").is_some_and(|v| v == "1"));
    *V
}
