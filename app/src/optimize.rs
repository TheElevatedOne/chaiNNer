//! Chain optimization before running (`src/common/nodes/optimize.ts`,
//! `disabled.ts`, `sideEffect.ts`).

use crate::chain::{Chain, Edge, Node};
use crate::schema::{InputId, OutputId, SchemaMap};
use std::collections::{HashMap, HashSet};

#[derive(Default, Debug)]
pub struct Report {
    pub removed_disabled: usize,
    pub removed_side_effect_free: usize,
}

fn trim(nodes: Vec<Node>, edges: &[Edge]) -> (Vec<Node>, Vec<Edge>) {
    let ids: HashSet<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
    let edges = edges
        .iter()
        .filter(|e| ids.contains(e.source.as_str()) && ids.contains(e.target.as_str()))
        .cloned()
        .collect();
    (nodes, edges)
}

/// Nodes that are disabled or fed (transitively) by a disabled node.
pub fn effectively_disabled(nodes: &[Node], edges: &[Edge]) -> HashSet<String> {
    let mut incoming: HashMap<&str, Vec<&str>> = HashMap::new();
    for e in edges {
        incoming.entry(e.target.as_str()).or_default().push(e.source.as_str());
    }
    let by_id: HashMap<&str, &Node> = nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let mut cache: HashMap<String, bool> = HashMap::new();
    fn rec(
        id: &str,
        by_id: &HashMap<&str, &Node>,
        incoming: &HashMap<&str, Vec<&str>>,
        cache: &mut HashMap<String, bool>,
        depth: usize,
    ) -> bool {
        if let Some(&c) = cache.get(id) {
            return c;
        }
        if depth > 10_000 {
            return false;
        }
        let r = by_id.get(id).is_some_and(|n| n.is_disabled)
            || incoming
                .get(id)
                .is_some_and(|srcs| srcs.iter().any(|s| by_id.contains_key(s) && rec(s, by_id, incoming, cache, depth + 1)));
        cache.insert(id.to_string(), r);
        r
    }
    nodes
        .iter()
        .filter(|n| rec(&n.id, &by_id, &incoming, &mut cache, 0))
        .map(|n| n.id.clone())
        .collect()
}

fn with_side_effects(nodes: &[Node], edges: &[Edge], schemata: &SchemaMap) -> HashSet<String> {
    let mut outgoing: HashMap<&str, Vec<&str>> = HashMap::new();
    let ids: HashSet<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
    for e in edges {
        if ids.contains(e.source.as_str()) && ids.contains(e.target.as_str()) {
            outgoing.entry(e.source.as_str()).or_default().push(e.target.as_str());
        }
    }
    let by_id: HashMap<&str, &Node> = nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let mut cache: HashMap<String, bool> = HashMap::new();
    fn rec(
        id: &str,
        by_id: &HashMap<&str, &Node>,
        outgoing: &HashMap<&str, Vec<&str>>,
        schemata: &SchemaMap,
        cache: &mut HashMap<String, bool>,
    ) -> bool {
        if let Some(&c) = cache.get(id) {
            return c;
        }
        cache.insert(id.to_string(), false);
        let n = by_id[id];
        let r = schemata.get(&n.schema_id).is_some_and(|s| s.has_side_effects)
            || outgoing.get(id).is_some_and(|t| t.iter().any(|t| rec(t, by_id, outgoing, schemata, cache)));
        cache.insert(id.to_string(), r);
        r
    }
    nodes
        .iter()
        .filter(|n| rec(&n.id, &by_id, &outgoing, schemata, &mut cache))
        .map(|n| n.id.clone())
        .collect()
}

fn pass(nodes: Vec<Node>, edges: Vec<Edge>, schemata: &SchemaMap, passthrough: &HashMap<String, HashMap<OutputId, InputId>>, report: &mut Report) -> (Vec<Node>, Vec<Edge>) {
    // remove disabled
    let disabled = effectively_disabled(&nodes, &edges);
    let (nodes, edges) = if disabled.is_empty() {
        (nodes, edges)
    } else {
        report.removed_disabled += disabled.len();
        let kept = nodes.into_iter().filter(|n| !disabled.contains(&n.id)).collect();
        trim(kept, &edges)
    };

    // remove passthrough nodes: re-route their outputs to the source of the mapped input
    let mut input_to_output: HashMap<(String, InputId), (String, OutputId)> = HashMap::new();
    for n in &nodes {
        if n.is_passthrough
            && let Some(map) = passthrough.get(&n.schema_id)
        {
            for (o, i) in map {
                input_to_output.insert((n.id.clone(), *i), (n.id.clone(), *o));
            }
        }
    }
    let edges = if input_to_output.is_empty() {
        edges
    } else {
        let mut remap: HashMap<(String, OutputId), (String, OutputId)> = HashMap::new();
        for e in &edges {
            if let Some(pt) = input_to_output.get(&(e.target.clone(), e.target_input)) {
                remap.insert(pt.clone(), (e.source.clone(), e.source_output));
            }
        }
        edges
            .into_iter()
            .map(|mut e| {
                if let Some((s, o)) = remap.get(&(e.source.clone(), e.source_output)) {
                    e.source = s.clone();
                    e.source_output = *o;
                }
                e
            })
            .collect()
    };

    // remove side-effect-free nodes
    let effect = with_side_effects(&nodes, &edges, schemata);
    let total = nodes.len();
    let with_effect: Vec<Node> = nodes.into_iter().filter(|n| effect.contains(&n.id)).collect();
    // remove unused side-effect nodes that require a connection
    let (_, trimmed) = trim(with_effect.clone(), &edges);
    let connected: HashSet<&str> = trimmed.iter().flat_map(|e| [e.source.as_str(), e.target.as_str()]).collect();
    let kept: Vec<Node> = with_effect
        .iter()
        .filter(|n| {
            if connected.contains(n.id.as_str()) {
                return true;
            }
            let Some(s) = schemata.get(&n.schema_id) else { return false };
            if !s.has_side_effects {
                return true;
            }
            !s.inputs.iter().any(|i| !i.optional && i.default_value().is_none())
        })
        .cloned()
        .collect();
    report.removed_side_effect_free += total - kept.len();
    trim(kept, &edges)
}

pub fn optimize(chain: &Chain, schemata: &SchemaMap, passthrough: &HashMap<String, HashMap<OutputId, InputId>>) -> (Vec<Node>, Vec<Edge>, Report) {
    let mut report = Report::default();
    let (mut nodes, mut edges) = pass(chain.nodes.clone(), chain.edges.clone(), schemata, passthrough, &mut report);
    for _ in 1..10 {
        let mut r2 = Report::default();
        let (n2, e2) = pass(nodes.clone(), edges.clone(), schemata, passthrough, &mut r2);
        if n2.len() == nodes.len() && e2.len() == edges.len() {
            break;
        }
        nodes = n2;
        edges = e2;
        report.removed_disabled += r2.removed_disabled;
        report.removed_side_effect_free += r2.removed_side_effect_free;
    }
    (nodes, edges, report)
}
