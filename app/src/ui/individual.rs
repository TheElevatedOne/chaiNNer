//! Running nodes on their own as soon as their inputs change (`useRunNode.ts`,
//! `useAutomaticFeatures.ts`): a valid node with side effects, no incoming
//! connections and no static inputs (Load Image, Load Model, ...) runs right
//! away, so its preview and output types (image size, model scale) show up
//! before the chain is run. The backend keeps the outputs for the next run.

use std::collections::{HashMap, HashSet};

use serde_json::{Value, json};

use super::{App, Msg, Phase};

#[derive(Default)]
pub struct IndividualState {
    /// node → the validity + input values it last ran (or was skipped) with
    last: HashMap<String, String>,
    /// nodes that ran at least once (their backend cache needs clearing)
    ran: HashSet<String>,
}

pub fn tick(app: &mut App) {
    if !matches!(app.phase, Phase::Ready) || app.types_dirty {
        return;
    }
    let Some(client) = app.client.clone() else { return };
    let mut clear: Vec<String> = Vec::new();
    let mut runs: Vec<(String, Value)> = Vec::new();
    let present: HashSet<&str> = app.chain.nodes.iter().map(|n| n.id.as_str()).collect();
    for id in app.individual.ran.iter() {
        if !present.contains(id.as_str()) {
            clear.push(id.clone());
        }
    }
    for n in &app.chain.nodes {
        let Some(schema) = app.schemata.get(&n.schema_id) else { continue };
        let incoming = app.chain.edges.iter().any(|e| e.target == n.id);
        let automatic = schema.has_side_effects && !incoming && !schema.inputs.iter().any(|i| i.kind == "static");
        if !automatic {
            if incoming && app.individual.ran.contains(&n.id) {
                clear.push(n.id.clone());
            }
            app.individual.last.remove(&n.id);
            continue;
        }
        let valid = !app.type_state.evaluation_errors.contains_key(&n.id)
            && crate::typing::check_node_validity(n, schema, &app.chain, app.type_state.functions.get(&n.id), None).is_ok();
        let inputs: Vec<Value> = schema.inputs.iter().map(|i| n.input_data.get(&i.id).cloned().unwrap_or(Value::Null)).collect();
        let key = format!("{valid};{}", Value::Array(inputs.clone()));
        if app.individual.last.get(&n.id) == Some(&key) {
            continue;
        }
        app.individual.last.insert(n.id.clone(), key);
        if valid {
            runs.push((n.id.clone(), json!({ "schemaId": n.schema_id, "id": n.id, "inputs": inputs })));
        }
    }
    for id in clear {
        app.individual.ran.remove(&id);
        app.individual.last.remove(&id);
        let c = client.clone();
        std::thread::spawn(move || {
            let _ = c.clear_cache_individual(&id);
        });
    }
    if runs.is_empty() {
        return;
    }
    let options = app.settings.package_options(&app.packages);
    for (id, mut body) in runs {
        app.individual.ran.insert(id.clone());
        body["options"] = options.clone();
        let (tx, ctx) = app.send();
        let c = client.clone();
        std::thread::spawn(move || {
            let r = c.run_individual(&body).map_err(|e| format!("{e:#}"));
            let _ = tx.send(Msg::Individual(id, r));
            ctx.request_repaint();
        });
    }
}

pub fn done(app: &mut App, id: &str, r: Result<Value, String>) {
    let error = match r {
        Ok(v) if v.get("success").and_then(Value::as_bool) == Some(true) => return,
        Ok(v) => v.get("error").and_then(Value::as_str).unwrap_or("").to_string(),
        Err(e) => e,
    };
    let name = app
        .chain
        .node(id)
        .and_then(|n| n.node_name.clone().or_else(|| app.schemata.get(&n.schema_id).map(|s| s.name.clone())))
        .unwrap_or_default();
    let error = if error.is_empty() { "Preview failed to load, probably unsupported file type.".to_string() } else { error };
    app.status = format!("{name}: {error}");
}
