//! The chain (nodes + edges), `.chn` save files and the `/run` request body.
//! `.chn` files stay compatible with the Electron app: same layout, same key
//! order, and the same MD5 checksum over `JSON.stringify(content)`.

use crate::schema::{InputId, NodeKind, NodeSchema, OutputId, SchemaMap};
use anyhow::{Context, Result, anyhow};
use base64::Engine;
use md5::{Digest, Md5};
use serde_json::{Map, Number, Value, json};
use std::collections::BTreeMap;

pub const NOTE_SCHEMA: &str = "chainner:utility:note";

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport {
    pub x: f64,
    pub y: f64,
    pub zoom: f64,
}

impl Default for Viewport {
    fn default() -> Self {
        Self { x: 0.0, y: 0.0, zoom: 1.0 }
    }
}

#[derive(Debug, Clone)]
pub struct Node {
    pub id: String,
    pub schema_id: String,
    pub kind: String,
    pub position: Point,
    pub input_data: BTreeMap<InputId, Value>,
    pub input_height: BTreeMap<InputId, f64>,
    pub output_height: BTreeMap<OutputId, f64>,
    pub node_width: Option<f64>,
    pub is_disabled: bool,
    pub is_locked: bool,
    pub is_collapsed: bool,
    pub is_passthrough: bool,
    pub node_name: Option<String>,
    pub selected: bool,
    /// Measured size (saved like ReactFlow does, used for viewport fitting).
    pub width: Option<f64>,
    pub height: Option<f64>,
}

impl Node {
    pub fn new(schema: &NodeSchema, position: Point) -> Self {
        let input_data = schema
            .inputs
            .iter()
            .filter_map(|i| Some((i.id, i.default_value()?)))
            .collect();
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            schema_id: schema.schema_id.clone(),
            kind: kind_name(schema.kind).to_string(),
            position,
            input_data,
            input_height: BTreeMap::new(),
            output_height: BTreeMap::new(),
            node_width: None,
            is_disabled: false,
            is_locked: false,
            is_collapsed: false,
            is_passthrough: false,
            node_name: None,
            selected: false,
            width: None,
            height: None,
        }
    }
}

pub fn kind_name(k: NodeKind) -> &'static str {
    match k {
        NodeKind::RegularNode => "regularNode",
        NodeKind::Generator => "generator",
        NodeKind::Collector => "collector",
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    pub id: String,
    pub source: String,
    pub source_output: OutputId,
    pub target: String,
    pub target_input: InputId,
}

impl Edge {
    pub fn new(source: &str, output: OutputId, target: &str, input: InputId) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            source: source.to_string(),
            source_output: output,
            target: target.to_string(),
            target_input: input,
        }
    }
    pub fn source_handle(&self) -> String {
        format!("{}-{}", self.source, self.source_output)
    }
    pub fn target_handle(&self) -> String {
        format!("{}-{}", self.target, self.target_input)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Chain {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    pub viewport: Viewport,
}

pub struct Loaded {
    pub chain: Chain,
    pub tampered_with: bool,
    /// Schema ids of nodes that are not available (kept in the chain).
    pub missing_nodes: Vec<String>,
}

/// UUID5 namespace used by the Electron app (`deriveUniqueId`).
const DERIVE_NS: &str = "48f168a5-48dc-48b3-a7c7-2c3eedb08602";

pub fn derive_unique_id(input: &str) -> String {
    let ns = uuid::Uuid::parse_str(DERIVE_NS).unwrap();
    uuid::Uuid::new_v5(&ns, input.as_bytes()).to_string()
}

impl Chain {
    pub fn node(&self, id: &str) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }
    pub fn node_mut(&mut self, id: &str) -> Option<&mut Node> {
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    /// The edge feeding the given input.
    pub fn edge_into(&self, node: &str, input: InputId) -> Option<&Edge> {
        self.edges
            .iter()
            .find(|e| e.target == node && e.target_input == input)
    }

    /// Adds an edge, replacing any edge into the same input.
    pub fn connect(&mut self, edge: Edge) {
        self.edges
            .retain(|e| !(e.target == edge.target && e.target_input == edge.target_input));
        self.edges.push(edge);
    }

    pub fn remove_nodes(&mut self, ids: &[String]) {
        self.nodes.retain(|n| !ids.contains(&n.id));
        self.edges
            .retain(|e| !ids.contains(&e.source) && !ids.contains(&e.target));
    }

    // ---------- save files ----------

    pub fn parse(text: &str, schemata: &SchemaMap) -> Result<Loaded> {
        let decoded;
        let text = if text.trim_start().starts_with('{') {
            text
        } else {
            decoded = String::from_utf8(
                base64::engine::general_purpose::STANDARD
                    .decode(text.trim())
                    .context("not JSON or base64")?,
            )?;
            &decoded
        };
        let raw: Value = serde_json::from_str(text).context("invalid JSON")?;
        let (version, mut content, checksum, migration) = match raw.get("version") {
            Some(v) => (
                v.as_str().unwrap_or("0.0.0").to_string(),
                raw.get("content").cloned().unwrap_or(Value::Null),
                raw.get("checksum").and_then(Value::as_str).map(String::from),
                raw.get("migration").and_then(Value::as_u64),
            ),
            None => ("0.0.0".to_string(), raw.clone(), None, None),
        };
        let tampered_with = match &checksum {
            Some(c) => *c != md5_hex(&js_stringify(&content)),
            None => version_gt(&version, "0.6.1") || migration.unwrap_or(0) > 4,
        };
        content = crate::migrations::migrate(&version, content, migration)?;
        let mut missing = Vec::new();
        let chain = Self::from_content(&content, schemata, &mut missing)?;
        Ok(Loaded {
            chain,
            tampered_with,
            missing_nodes: missing,
        })
    }

    fn from_content(content: &Value, schemata: &SchemaMap, missing: &mut Vec<String>) -> Result<Self> {
        let mut chain = Chain::default();
        if let Some(vp) = content.get("viewport") {
            chain.viewport = Viewport {
                x: f(vp.get("x")).unwrap_or(0.0),
                y: f(vp.get("y")).unwrap_or(0.0),
                zoom: f(vp.get("zoom")).unwrap_or(1.0),
            };
        }
        let nodes = content
            .get("nodes")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("save file has no nodes"))?;
        for n in nodes {
            let data = n.get("data").cloned().unwrap_or(Value::Null);
            let schema_id = s(data.get("schemaId")).unwrap_or_default();
            // unavailable nodes stay in the chain (shown with a warning,
            // saved unchanged, usable again once their package is installed)
            let mut input_data = id_map(data.get("inputData"), |v| (!v.is_null()).then(|| v.clone()));
            match schemata.get(&schema_id) {
                // like chaiNNer: inputs without a saved value get their default
                Some(schema) => {
                    for i in &schema.inputs {
                        if let Some(d) = i.default_value() {
                            input_data.entry(i.id).or_insert(d);
                        }
                    }
                }
                None => missing.push(schema_id.clone()),
            }
            let id = s(n.get("id")).ok_or_else(|| anyhow!("node without id"))?;
            let pos = n.get("position");
            chain.nodes.push(Node {
                id: id.clone(),
                kind: s(n.get("type")).unwrap_or_else(|| "regularNode".into()),
                schema_id,
                position: Point {
                    x: f(pos.and_then(|p| p.get("x"))).unwrap_or(0.0),
                    y: f(pos.and_then(|p| p.get("y"))).unwrap_or(0.0),
                },
                input_data,
                input_height: id_map(data.get("inputHeight"), Value::as_f64),
                output_height: id_map(data.get("outputHeight"), Value::as_f64),
                node_width: f(data.get("nodeWidth")),
                is_disabled: b(data.get("isDisabled")),
                is_locked: b(data.get("isLocked")),
                is_collapsed: b(data.get("isCollapsed")),
                is_passthrough: b(data.get("isPassthrough")),
                node_name: s(data.get("nodeName")),
                selected: b(n.get("selected")),
                width: f(n.get("width")),
                height: f(n.get("height")),
            });
        }
        let ids: std::collections::HashSet<&str> = chain.nodes.iter().map(|n| n.id.as_str()).collect();
        let mut edges = Vec::new();
        for e in content.get("edges").and_then(Value::as_array).into_iter().flatten() {
            let (Some(sh), Some(th)) = (s(e.get("sourceHandle")), s(e.get("targetHandle"))) else {
                continue;
            };
            let (Some((source, out)), Some((target, inp))) = (split_handle(&sh), split_handle(&th)) else {
                continue;
            };
            if !ids.contains(source.as_str()) || !ids.contains(target.as_str()) {
                continue;
            }
            edges.push(Edge {
                id: s(e.get("id")).unwrap_or_else(|| uuid::Uuid::new_v4().to_string()),
                source,
                source_output: out,
                target,
                target_input: inp,
            });
        }
        chain.edges = edges;
        Ok(chain)
    }

    /// `content` of a save file, laid out exactly like `SaveFile.stringify`.
    pub fn content_json(&self) -> Value {
        let nodes: Vec<Value> = self
            .nodes
            .iter()
            .map(|n| {
                let mut data = Map::new();
                data.insert("schemaId".into(), json!(n.schema_id));
                data.insert(
                    "inputData".into(),
                    Value::Object(
                        n.input_data
                            .iter()
                            .map(|(k, v)| (k.to_string(), js_value(v)))
                            .collect(),
                    ),
                );
                if !n.input_height.is_empty() {
                    data.insert("inputHeight".into(), num_map(&n.input_height));
                }
                if !n.output_height.is_empty() {
                    data.insert("outputHeight".into(), num_map(&n.output_height));
                }
                if let Some(w) = n.node_width {
                    data.insert("nodeWidth".into(), js_num(w));
                }
                data.insert("id".into(), json!(n.id));
                for (k, v) in [
                    ("isDisabled", n.is_disabled),
                    ("isLocked", n.is_locked),
                    ("isCollapsed", n.is_collapsed),
                    ("isPassthrough", n.is_passthrough),
                ] {
                    if v {
                        data.insert(k.into(), json!(true));
                    }
                }
                if let Some(name) = &n.node_name {
                    data.insert("nodeName".into(), json!(name));
                }
                let mut o = Map::new();
                o.insert("data".into(), Value::Object(data));
                o.insert("id".into(), json!(n.id));
                o.insert(
                    "position".into(),
                    json!({ "x": js_num(n.position.x), "y": js_num(n.position.y) }),
                );
                o.insert("type".into(), json!(n.kind));
                o.insert("selected".into(), json!(n.selected));
                if let Some(h) = n.height {
                    o.insert("height".into(), js_num(h));
                }
                if let Some(w) = n.width {
                    o.insert("width".into(), js_num(w));
                }
                Value::Object(o)
            })
            .collect();
        let edges: Vec<Value> = self
            .edges
            .iter()
            .map(|e| {
                let mut o = Map::new();
                o.insert("id".into(), json!(e.id));
                o.insert("sourceHandle".into(), json!(e.source_handle()));
                o.insert("targetHandle".into(), json!(e.target_handle()));
                o.insert("source".into(), json!(e.source));
                o.insert("target".into(), json!(e.target));
                o.insert("type".into(), json!("main"));
                o.insert("animated".into(), json!(false));
                o.insert("data".into(), json!({}));
                Value::Object(o)
            })
            .collect();
        json!({
            "nodes": nodes,
            "edges": edges,
            "viewport": {
                "x": js_num(self.viewport.x),
                "y": js_num(self.viewport.y),
                "zoom": js_num(self.viewport.zoom),
            },
        })
    }

    pub fn stringify(&self, version: &str) -> String {
        let content = self.content_json();
        let checksum = md5_hex(&js_stringify(&content));
        let mut o = Map::new();
        o.insert("version".into(), json!(version));
        o.insert("content".into(), content);
        o.insert("timestamp".into(), json!(iso_now()));
        o.insert("checksum".into(), json!(checksum));
        o.insert("migration".into(), json!(crate::migrations::CURRENT));
        serde_json::to_string(&Value::Object(o)).unwrap()
    }

    // ---------- backend ----------

    /// The `data` array of a `/run` request (`toBackendJson`).
    pub fn to_backend_json(&self, schemata: &SchemaMap, nodes: &[&Node]) -> Result<Value> {
        let mut out = Vec::new();
        for n in nodes {
            let schema = schemata
                .get(&n.schema_id)
                .ok_or_else(|| anyhow!("unknown node {}", n.schema_id))?;
            let inputs: Vec<Value> = schema
                .inputs
                .iter()
                .map(|i| match self.edge_into(&n.id, i.id) {
                    Some(e) => {
                        let src = self.node(&e.source).and_then(|s| schemata.get(&s.schema_id));
                        let index = src
                            .and_then(|s| s.outputs.iter().position(|o| o.id == e.source_output))
                            .unwrap_or(0);
                        json!({ "type": "edge", "id": e.source, "index": index })
                    }
                    None => json!({
                        "type": "value",
                        "value": n.input_data.get(&i.id).cloned().unwrap_or(Value::Null),
                    }),
                })
                .collect();
            out.push(json!({
                "id": n.id,
                "schemaId": n.schema_id,
                "inputs": inputs,
                "nodeType": n.kind,
            }));
        }
        Ok(Value::Array(out))
    }
}

fn split_handle(h: &str) -> Option<(String, u32)> {
    if h.len() < 38 {
        return None;
    }
    Some((h[..36].to_string(), h[37..].parse().ok()?))
}

fn id_map<T>(v: Option<&Value>, conv: impl Fn(&Value) -> Option<T>) -> BTreeMap<u32, T> {
    v.and_then(Value::as_object)
        .map(|o| {
            o.iter()
                .filter_map(|(k, v)| Some((k.parse().ok()?, conv(v)?)))
                .collect()
        })
        .unwrap_or_default()
}

fn f(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64)
}
fn s(v: Option<&Value>) -> Option<String> {
    v.and_then(Value::as_str).map(String::from)
}
fn b(v: Option<&Value>) -> bool {
    v.and_then(Value::as_bool).unwrap_or(false)
}

fn num_map(m: &BTreeMap<u32, f64>) -> Value {
    Value::Object(m.iter().map(|(k, v)| (k.to_string(), js_num(*v))).collect())
}

/// Numbers as JavaScript prints them: integral floats without `.0`.
pub fn js_num(v: f64) -> Value {
    if v.fract() == 0.0 && v.abs() < 9.0e15 {
        Value::Number(Number::from(v as i64))
    } else {
        Number::from_f64(v).map(Value::Number).unwrap_or(Value::Null)
    }
}

/// Normalises numbers in a value to JavaScript's representation.
pub fn js_value(v: &Value) -> Value {
    match v {
        Value::Number(n) => match n.as_f64() {
            Some(f) if !n.is_i64() && !n.is_u64() => js_num(f),
            _ => v.clone(),
        },
        Value::Array(a) => Value::Array(a.iter().map(js_value).collect()),
        Value::Object(o) => Value::Object(o.iter().map(|(k, v)| (k.clone(), js_value(v))).collect()),
        _ => v.clone(),
    }
}

/// `JSON.stringify`: like serde_json, except that objects list integer-like keys
/// first in ascending order (JavaScript property order) and numbers print like JS.
pub fn js_stringify(v: &Value) -> String {
    fn is_index(k: &str) -> bool {
        k == "0" || (!k.starts_with('0') && !k.is_empty() && k.len() < 10 && k.bytes().all(|b| b.is_ascii_digit()))
    }
    fn norm(v: &Value) -> Value {
        match v {
            Value::Object(o) => {
                let mut idx: Vec<(&String, &Value)> = o.iter().filter(|(k, _)| is_index(k)).collect();
                idx.sort_by_key(|(k, _)| k.parse::<u64>().unwrap());
                let rest = o.iter().filter(|(k, _)| !is_index(k));
                Value::Object(idx.into_iter().chain(rest).map(|(k, v)| (k.clone(), norm(v))).collect())
            }
            Value::Array(a) => Value::Array(a.iter().map(norm).collect()),
            other => js_value(other),
        }
    }
    serde_json::to_string(&norm(v)).unwrap()
}

pub fn md5_hex(s: &str) -> String {
    let d = Md5::digest(s.as_bytes());
    d.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn version_gt(a: &str, b: &str) -> bool {
    parse_ver(a) > parse_ver(b)
}

pub fn parse_ver(v: &str) -> (u64, u64, u64) {
    let mut it = v
        .split(|c: char| c == '.' || c == '-' || c == '+')
        .map(|p| p.parse::<u64>().unwrap_or(0));
    (
        it.next().unwrap_or(0),
        it.next().unwrap_or(0),
        it.next().unwrap_or(0),
    )
}

fn iso_now() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs() as i64;
    let ms = now.subsec_millis();
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // civil-from-days (Howard Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{ms:03}Z",
        rem / 3600,
        (rem / 60) % 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn js_key_order_and_numbers() {
        let v: Value = serde_json::from_str(r#"{"b":1.0,"10":2,"2":0.5,"a":[3.0]}"#).unwrap();
        assert_eq!(js_stringify(&v), r#"{"2":0.5,"10":2,"b":1,"a":[3]}"#);
    }

    #[test]
    fn derive_id_matches_uuid5() {
        assert_eq!(derive_unique_id("x").len(), 36);
    }
}
