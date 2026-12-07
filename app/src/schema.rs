//! Serde types for the backend's JSON API (`/nodes`, `/packages`, ...).
//! Field names follow `src/common/common-types.ts` of the Electron front-end.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::rc::Rc;

pub type InputId = u32;
pub type OutputId = u32;

/// A Navi expression as JSON (a string of Navi source or a structured object).
pub type ExpressionJson = Value;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodesResponse {
    pub nodes: Vec<NodeSchema>,
    pub categories: Vec<Category>,
    #[serde(default)]
    pub categories_missing_nodes: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Category {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub icon: String,
    #[serde(default)]
    pub color: String,
    #[serde(default)]
    pub install_hint: Option<String>,
    #[serde(default)]
    pub groups: Vec<NodeGroup>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeGroup {
    pub id: String,
    pub category: String,
    pub name: String,
    #[serde(default)]
    pub order: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum NodeKind {
    RegularNode,
    Generator,
    Collector,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeSchema {
    pub schema_id: String,
    pub name: String,
    pub category: String,
    pub node_group: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub see_also: Vec<String>,
    #[serde(default)]
    pub icon: String,
    pub kind: NodeKind,
    pub inputs: Vec<Input>,
    pub outputs: Vec<Output>,
    #[serde(default)]
    pub group_layout: Vec<GroupItem>,
    #[serde(default)]
    pub iterator_inputs: Vec<IteratorInputInfo>,
    #[serde(default)]
    pub iterator_outputs: Vec<IteratorOutputInfo>,
    #[serde(default)]
    pub key_info: Option<Value>,
    #[serde(default)]
    pub suggestions: Vec<SpecialSuggestion>,
    #[serde(default)]
    pub has_side_effects: bool,
    #[serde(default)]
    pub deprecated: bool,
    #[serde(default)]
    pub features: Vec<String>,
}

impl NodeSchema {
    pub fn input(&self, id: InputId) -> Option<&Input> {
        self.inputs.iter().find(|i| i.id == id)
    }
    pub fn output(&self, id: OutputId) -> Option<&Output> {
        self.outputs.iter().find(|o| o.id == id)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IteratorInputInfo {
    pub id: u32,
    pub inputs: Vec<InputId>,
    pub sequence_type: ExpressionJson,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IteratorOutputInfo {
    pub id: u32,
    pub outputs: Vec<OutputId>,
    pub sequence_type: ExpressionJson,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpecialSuggestion {
    pub query: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub parse_input: Option<InputId>,
    #[serde(default)]
    pub inputs: HashMap<String, Value>,
}

/// An entry of `groupLayout`: either an input id or a nested group.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum GroupItem {
    Input(InputId),
    Group(Rc<Group>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct Group {
    pub id: u32,
    pub kind: String,
    #[serde(default)]
    pub options: Value,
    #[serde(default)]
    pub items: Vec<GroupItem>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InputConversion {
    #[serde(rename = "type")]
    pub ty: ExpressionJson,
    pub convert: ExpressionJson,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Fusion {
    pub output_id: OutputId,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InputOption {
    pub option: String,
    pub value: Value,
    #[serde(default)]
    pub icon: Option<String>,
    #[serde(rename = "type", default)]
    pub ty: Option<ExpressionJson>,
    #[serde(default)]
    pub condition: Option<Condition>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DropdownGroup {
    #[serde(default)]
    pub label: Option<String>,
    pub start_at: Value,
}

/// One node input. All kinds share this struct; kind-specific fields are optional.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Input {
    pub id: InputId,
    #[serde(rename = "type")]
    pub ty: ExpressionJson,
    #[serde(default)]
    pub conversions: Vec<InputConversion>,
    #[serde(default)]
    pub adapt: Option<ExpressionJson>,
    #[serde(default)]
    pub type_definitions: Option<String>,
    pub kind: String,
    pub label: String,
    #[serde(default)]
    pub optional: bool,
    #[serde(default)]
    pub has_handle: bool,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub hint: bool,
    #[serde(default)]
    pub fused: Option<Fusion>,
    #[serde(default)]
    pub suggest: bool,

    // dropdown
    #[serde(default)]
    pub def: Option<Value>,
    #[serde(default)]
    pub options: Vec<InputOption>,
    #[serde(default)]
    pub preferred_style: Option<String>,
    #[serde(default)]
    pub label_style: Option<String>,
    #[serde(default)]
    pub groups: Vec<DropdownGroup>,

    // file
    #[serde(default)]
    pub file_kind: Option<String>,
    #[serde(default)]
    pub filetypes: Vec<String>,
    #[serde(default)]
    pub primary_input: bool,

    // text
    #[serde(default)]
    pub multiline: bool,
    #[serde(default)]
    pub min_length: Option<u32>,
    #[serde(default)]
    pub max_length: Option<u32>,
    #[serde(default)]
    pub placeholder: Option<String>,
    #[serde(default)]
    pub allow_empty_string: bool,
    #[serde(default)]
    pub invalid_pattern: Option<String>,

    // number / slider
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    #[serde(default)]
    pub precision: u32,
    #[serde(default)]
    pub controls_step: Option<f64>,
    #[serde(default)]
    pub unit: Option<String>,
    #[serde(default)]
    pub note_expression: Option<String>,
    #[serde(default)]
    pub hide_trailing_zeros: bool,
    #[serde(default)]
    pub ends: Option<(Option<String>, Option<String>)>,
    #[serde(default)]
    pub slider_step: Option<f64>,
    #[serde(default)]
    pub gradient: Option<Vec<String>>,
    #[serde(default)]
    pub scale: Option<String>,

    // color
    #[serde(default)]
    pub channels: Option<Vec<u32>>,

    // static
    #[serde(default)]
    pub value: Option<String>,
}

impl Input {
    pub fn label_style(&self) -> &str {
        self.label_style.as_deref().unwrap_or("default")
    }

    /// The default value the Electron front-end assigns to a fresh node
    /// (`getDefaultValue` in `src/common/util.ts`).
    pub fn default_value(&self) -> Option<Value> {
        match self.kind.as_str() {
            "number" | "slider" | "dropdown" | "color" => self.def.clone(),
            "text" => self.def.clone().filter(|v| !v.is_null()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Output {
    pub id: OutputId,
    #[serde(rename = "type")]
    pub ty: ExpressionJson,
    #[serde(default)]
    pub never_reason: Option<String>,
    pub label: String,
    pub kind: String,
    #[serde(default)]
    pub has_handle: bool,
    #[serde(default)]
    pub passthrough_of: Option<InputId>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub suggest: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum Condition {
    And {
        items: Vec<Condition>,
    },
    Or {
        items: Vec<Condition>,
    },
    Not {
        condition: Box<Condition>,
    },
    Enum {
        #[serde(rename = "enum")]
        input: InputId,
        values: Vec<Value>,
    },
    #[serde(rename_all = "camelCase")]
    Type {
        input: InputId,
        condition: ExpressionJson,
        if_not_connected: bool,
    },
}

// ---- packages ----

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PyPiPackage {
    pub display_name: String,
    pub pypi_name: String,
    pub version: String,
    #[serde(default)]
    pub find_link: Option<String>,
    #[serde(default)]
    pub size_estimate: f64,
    #[serde(default)]
    pub auto_update: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Feature {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DropdownSettingOption {
    pub label: String,
    pub value: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Setting {
    #[serde(rename = "type")]
    pub ty: String,
    pub key: String,
    pub label: String,
    #[serde(default)]
    pub description: String,
    pub default: Value,
    #[serde(default)]
    pub disabled: bool,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    #[serde(default)]
    pub options: Vec<DropdownSettingOption>,
    #[serde(default)]
    pub small: bool,
    #[serde(default)]
    pub directory: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Package {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub icon: String,
    #[serde(default)]
    pub color: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub dependencies: Vec<PyPiPackage>,
    #[serde(default)]
    pub features: Vec<Feature>,
    #[serde(default)]
    pub settings: Vec<Setting>,
    #[serde(default)]
    pub disabled: bool,
    #[serde(default)]
    pub disabled_reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FeatureState {
    pub package_id: String,
    pub feature_id: String,
    pub enabled: bool,
    #[serde(default)]
    pub details: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PythonInfo {
    pub python: String,
    pub version: String,
}

/// All node schemata, indexed by id.
#[derive(Default)]
pub struct SchemaMap {
    pub nodes: Vec<Rc<NodeSchema>>,
    index: HashMap<String, usize>,
    pub categories: Vec<Category>,
    pub categories_missing_nodes: Vec<String>,
}

impl SchemaMap {
    pub fn new(resp: NodesResponse) -> Self {
        let nodes: Vec<Rc<NodeSchema>> = resp.nodes.into_iter().map(Rc::new).collect();
        let index = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.schema_id.clone(), i))
            .collect();
        Self {
            nodes,
            index,
            categories: resp.categories,
            categories_missing_nodes: resp.categories_missing_nodes,
        }
    }

    pub fn get(&self, id: &str) -> Option<&Rc<NodeSchema>> {
        self.index.get(id).map(|&i| &self.nodes[i])
    }

    pub fn category(&self, id: &str) -> Option<&Category> {
        self.categories.iter().find(|c| c.id == id)
    }
}
