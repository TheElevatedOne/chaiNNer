//! Node schemas, categories and packages, extracted from the Python backend by
//! `tools/dump_schema.py`, so the front-end sees exactly the same nodes.

use std::collections::HashMap;
use std::sync::LazyLock;

use serde::Deserialize;
use serde_json::{Map, Value as Json};

static NODES_JSON: &str = include_str!("../schema/nodes.json");
static PACKAGES_JSON: &str = include_str!("../schema/packages.json");

#[derive(Debug, Clone, Deserialize)]
pub struct InputSchema {
    pub id: u32,
    pub kind: String,
    pub label: String,
    #[serde(default)]
    pub optional: bool,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    #[serde(default)]
    pub precision: Option<u32>,
    #[serde(default)]
    pub value: Option<Json>,
    #[serde(rename = "type", default)]
    pub ty: Json,
    #[serde(default)]
    pub options: Option<Vec<Json>>,
}

impl InputSchema {
    /// Channel counts a `named` type (`Image`, `Color`) allows, if restricted.
    pub fn allowed_channels(&self, name: &str) -> Option<Vec<usize>> {
        fn find(j: &Json, name: &str) -> Option<Vec<usize>> {
            match j {
                Json::Object(o) => {
                    if o.get("type").and_then(|t| t.as_str()) == Some("named") && o.get("name").and_then(|n| n.as_str()) == Some(name) {
                        let c = o.get("fields")?.get("channels")?;
                        return match c {
                            Json::Number(n) => Some(vec![n.as_u64()? as usize]),
                            Json::Array(a) => a.iter().map(|v| v.as_u64().map(|x| x as usize)).collect(),
                            _ => None,
                        };
                    }
                    o.values().find_map(|v| find(v, name))
                }
                Json::Array(a) => a.iter().find_map(|v| find(v, name)),
                _ => None,
            }
        }
        find(&self.ty, name)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct OutputSchema {
    pub id: u32,
    pub kind: String,
    pub label: String,
    #[serde(rename = "type")]
    pub ty: Json,
}

#[derive(Debug, Clone, Deserialize)]
pub struct IteratorInput {
    pub inputs: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct IteratorOutput {
    pub outputs: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeSchema {
    pub schema_id: String,
    pub name: String,
    pub kind: String,
    pub inputs: Vec<InputSchema>,
    pub outputs: Vec<OutputSchema>,
    #[serde(default)]
    pub iterator_inputs: Vec<IteratorInput>,
    #[serde(default)]
    pub iterator_outputs: Vec<IteratorOutput>,
    #[serde(default)]
    pub has_side_effects: bool,
    #[serde(rename = "_package")]
    pub package: String,
    /// Inputs (ids) that are only evaluated when the node asks for them.
    #[serde(rename = "_lazy", default)]
    pub lazy: Vec<u32>,
    /// Outputs (ids) whose images are not clipped to 0..1.
    #[serde(rename = "_unclipped", default)]
    pub unclipped: Vec<u32>,
    /// Image outputs (id as string) with a fixed channel count.
    #[serde(rename = "_channels", default)]
    pub out_channels: std::collections::HashMap<String, usize>,
}

impl NodeSchema {
    pub fn input_index(&self, id: u32) -> Option<usize> {
        self.inputs.iter().position(|i| i.id == id)
    }

    pub fn output_index(&self, id: u32) -> Option<usize> {
        self.outputs.iter().position(|o| o.id == id)
    }

    /// Indexes of the outputs a generator yields per item.
    pub fn iterated_output_indexes(&self) -> Vec<usize> {
        self.iterator_outputs
            .first()
            .map(|it| it.outputs.iter().filter_map(|id| self.output_index(*id)).collect())
            .unwrap_or_default()
    }

    /// Indexes of the inputs a collector receives per item.
    pub fn iterated_input_indexes(&self) -> Vec<usize> {
        self.iterator_inputs
            .first()
            .map(|it| it.inputs.iter().filter_map(|id| self.input_index(*id)).collect())
            .unwrap_or_default()
    }

    pub fn labels(&self) -> Vec<String> {
        self.inputs.iter().map(|i| i.label.clone()).collect()
    }
}

pub struct Schema {
    /// `/nodes` entries in the Python backend's order (with `_package`).
    pub raw_nodes: Vec<Map<String, Json>>,
    pub categories: Json,
    pub packages: Vec<Json>,
    pub nodes: HashMap<String, NodeSchema>,
}

pub static SCHEMA: LazyLock<Schema> = LazyLock::new(|| {
    let mut root: Map<String, Json> = serde_json::from_str(NODES_JSON).expect("schema/nodes.json");
    let raw_nodes: Vec<Map<String, Json>> = serde_json::from_value(root.remove("nodes").unwrap()).unwrap();
    let nodes = raw_nodes
        .iter()
        .map(|n| {
            let s: NodeSchema = serde_json::from_value(Json::Object(n.clone())).expect("node schema");
            (s.schema_id.clone(), s)
        })
        .collect();
    Schema {
        raw_nodes,
        categories: root.remove("categories").unwrap_or(Json::Array(vec![])),
        packages: serde_json::from_str(PACKAGES_JSON).expect("schema/packages.json"),
        nodes,
    }
});

impl Schema {
    pub fn node(&self, id: &str) -> Option<&NodeSchema> {
        self.nodes.get(id)
    }

    /// The `/nodes` response for the implemented nodes.
    pub fn nodes_response(&self, implemented: impl Fn(&str) -> bool) -> Json {
        let nodes: Vec<Json> = self
            .raw_nodes
            .iter()
            .filter(|n| implemented(n["schemaId"].as_str().unwrap_or("")))
            .map(|n| {
                let mut n = n.clone();
                n.remove("_package");
                n.remove("_lazy");
                n.remove("_unclipped");
                n.remove("_channels");
                Json::Object(n)
            })
            .collect();
        serde_json::json!({
            "nodes": nodes,
            "categories": self.categories,
            "categoriesMissingNodes": [],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_loads() {
        assert!(SCHEMA.nodes.len() >= 160);
        let load = SCHEMA.node("chainner:image:load_images").unwrap();
        assert_eq!(load.kind, "generator");
        assert!(!load.iterated_output_indexes().is_empty());
    }
}
