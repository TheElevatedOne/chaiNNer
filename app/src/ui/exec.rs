//! Running chains (`ExecutionContext.tsx`): run/pause/stop and the backend's
//! SSE events (progress, timings, broadcast output data and types).

use super::{App, Msg};
use crate::backend::client::RunResponse;
use crate::navi::Type;
use crate::schema::OutputId;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Status {
    #[default]
    Ready,
    Running,
    Paused,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NodeStatus {
    Running,
    Done,
}

#[derive(Default)]
pub struct ExecState {
    pub status: Status,
    pub active_nodes: HashSet<String>,
    pub node_status: HashMap<String, NodeStatus>,
    pub node_progress: HashMap<String, f64>,
    pub node_time: HashMap<String, f64>,
    pub generators: HashSet<String>,
    pub autorun_started: bool,
    /// Stop was pressed (the /run reply that follows is not a normal finish)
    pub stopped: bool,
}

impl ExecState {
    pub fn is_running(&self) -> bool {
        self.status != Status::Ready
    }
}

pub fn run(app: &mut App) {
    match app.exec.status {
        Status::Running => {}
        Status::Paused => control(app, "resume"),
        Status::Ready => run_nodes(app),
    }
}

fn run_nodes(app: &mut App) {
    let Some(client) = app.client.clone() else { return };
    app.recompute_types();
    let schemata = app.schemata.clone();
    let (nodes, edges, report) = crate::optimize::optimize(&app.chain, &schemata, &app.types.passthrough);
    if nodes.is_empty() {
        let msg = if report.removed_side_effect_free > 0 {
            "There are no nodes that have an effect. Try to view or output images/files."
        } else if report.removed_disabled > 0 {
            "All nodes are disabled. There are no nodes to run."
        } else {
            "There are no nodes to run."
        };
        app.alert("Error", msg);
        return;
    }
    let mut invalid = Vec::new();
    {
        let lineage = crate::typing::Lineage::new(&app.chain, &schemata);
        for n in &nodes {
            let Some(schema) = schemata.get(&n.schema_id) else {
                invalid.push(format!(
                    "• {}: this node is not available in this version of chaiNNer (from the \"{}\" package); delete it to run the chain",
                    n.schema_id,
                    super::schema_package(&n.schema_id)
                ));
                continue;
            };
            let cat = schemata.category(&schema.category).map(|c| c.name.clone()).unwrap_or_else(|| schema.category.clone());
            let missing = schema.features.iter().find_map(|f| {
                let st = app.features.iter().find(|s| s.feature_id == *f);
                match st {
                    Some(s) if s.enabled => None,
                    Some(s) => Some(s.details.clone().unwrap_or_else(|| format!("The feature {f} is not enabled."))),
                    None => Some(format!("The feature {f} is not available.")),
                }
            });
            let validity = if let Some(m) = missing {
                Err(m)
            } else if let Some(e) = app.type_state.evaluation_errors.get(&n.id) {
                Err(e.clone())
            } else {
                crate::typing::check_node_validity(n, schema, &app.chain, app.type_state.functions.get(&n.id), Some(&lineage))
            };
            if let Err(e) = validity {
                invalid.push(format!("• {cat}: {}: {e}", schema.name));
            }
        }
    }
    if !invalid.is_empty() {
        app.alert("Error", &format!("There are invalid nodes in the editor. Please fix them before running.\n{}", invalid.join("\n")));
        return;
    }
    app.exec.node_status.clear();
    app.exec.node_progress.clear();
    app.exec.node_time.clear();
    app.exec.active_nodes = nodes.iter().map(|n| n.id.clone()).collect();
    app.exec.generators = nodes
        .iter()
        .filter(|n| schemata.get(&n.schema_id).is_some_and(|s| s.kind == crate::schema::NodeKind::Generator))
        .map(|n| n.id.clone())
        .collect();
    let sub = crate::chain::Chain { nodes: nodes.clone(), edges, viewport: Default::default() };
    let refs: Vec<&crate::chain::Node> = sub.nodes.iter().collect();
    let data = match sub.to_backend_json(&schemata, &refs) {
        Ok(d) => d,
        Err(e) => return app.alert("Error", &format!("An unexpected error occurred: {e:#}")),
    };
    let options = app.settings.package_options(&app.packages);
    app.exec.status = Status::Running;
    app.exec.stopped = false;
    app.status = "Running...".into();
    let (tx, ctx) = app.send();
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let r = client.run(data, options).map_err(|e| format!("{e:#}"));
        let _ = tx.send(Msg::RunDone(r, start.elapsed().as_secs_f64()));
        ctx.request_repaint();
    });
}

pub fn run_done(app: &mut App, r: Result<RunResponse, String>, secs: f64) {
    match r {
        Ok(RunResponse::Error { message, source, exception }) => {
            let mut text = message.clone();
            if !exception.is_empty() && exception != message {
                text = format!("{message}\n\n{exception}");
            }
            if let Some(s) = &source {
                if let Some(n) = app.chain.node(&s.node_id)
                    && let Some(sc) = app.schemata.get(&n.schema_id)
                {
                    text = format!("An error occurred in a {} node:\n\n{text}", n.node_name.clone().unwrap_or_else(|| sc.name.clone()));
                }
                if !s.inputs.is_empty() {
                    text.push_str("\n\nInput values:");
                    for (k, v) in &s.inputs {
                        text.push_str(&format!("\n• {k}: {v}"));
                    }
                }
            }
            app.status = "Error".into();
            app.alert("Error", &text);
        }
        Ok(RunResponse::AlreadyRunning { .. }) => app.alert("Error", "Cannot start because a previous executor is still running."),
        Ok(_) if app.exec.stopped => app.status = "Stopped".into(),
        Ok(_) => app.status = format!("Finished in {secs:.2} s"),
        Err(e) => app.alert("Error", &format!("An unexpected error occurred: {e}")),
    }
    reset(app);
}

/// The backend process died: whatever was running is gone.
pub fn backend_died(app: &mut App) {
    if app.exec.status != Status::Ready {
        app.status = "Error".into();
    }
    reset(app);
}

fn reset(app: &mut App) {
    app.exec.active_nodes.clear();
    app.exec.node_status.clear();
    app.exec.node_progress.clear();
    for g in std::mem::take(&mut app.exec.generators) {
        app.narrowing.remove(&g);
    }
    app.exec.status = Status::Ready;
    app.types_dirty = true;
}

fn control(app: &mut App, what: &'static str) {
    let Some(c) = app.client.clone() else { return };
    let (tx, ctx) = app.send();
    std::thread::spawn(move || {
        let r = match what {
            "pause" => c.pause(),
            "resume" => c.resume(),
            _ => c.kill(),
        }
        .map_err(|e| format!("{e:#}"));
        let _ = tx.send(Msg::Control(what, r));
        ctx.request_repaint();
    });
}

pub fn pause(app: &mut App) {
    if app.exec.status == Status::Running {
        control(app, "pause");
    }
}

pub fn stop(app: &mut App) {
    if app.exec.status != Status::Ready {
        app.exec.stopped = true;
        control(app, "kill");
    }
}

pub fn control_done(app: &mut App, what: &str, r: Result<RunResponse, String>) {
    match r {
        Ok(RunResponse::Error { exception, message, .. }) => {
            app.alert("Error", if exception.is_empty() { &message } else { &exception });
        }
        Ok(RunResponse::NoExecutor) => {}
        Ok(_) => match what {
            "pause" => {
                app.exec.status = Status::Paused;
                app.status = "Paused".into();
            }
            "resume" => {
                app.exec.status = Status::Running;
                app.status = "Running...".into();
            }
            _ => {
                app.status = "Stopped".into();
                reset(app);
            }
        },
        Err(e) => app.alert("Error", &format!("An unexpected error occurred: {e}")),
    }
}

/// Listens to `/sse` on a thread (reconnecting).
pub fn listen_events(app: &App) {
    let Some(client) = app.client.clone() else { return };
    let (tx, ctx) = app.send();
    std::thread::spawn(move || {
        loop {
            let (tx2, ctx2) = (tx.clone(), ctx.clone());
            let r = client.listen("/sse", move |ev, data| {
                ctx2.request_repaint();
                tx2.send(Msg::Sse(ev.to_string(), data)).is_ok()
            });
            if r.is_ok() && tx.send(Msg::Sse("keep-alive".into(), Value::Null)).is_err() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    });
}

fn node_id(data: &Value) -> String {
    data.get("nodeId").and_then(Value::as_str).unwrap_or("").to_string()
}

pub fn handle_event(app: &mut App, ev: &str, data: &Value) {
    match ev {
        "chain-start" => {
            if let Some(ns) = data.get("nodes").and_then(Value::as_array) {
                app.exec.active_nodes = ns.iter().filter_map(|v| v.as_str().map(String::from)).collect();
            }
        }
        "node-start" => {
            app.exec.node_status.insert(node_id(data), NodeStatus::Running);
        }
        "node-progress" => {
            let id = node_id(data);
            let p = data.get("progress").and_then(Value::as_f64).unwrap_or(0.0);
            app.exec.node_status.insert(id.clone(), NodeStatus::Running);
            app.exec.node_progress.insert(id, p);
            let i = data.get("index").and_then(Value::as_u64).unwrap_or(0);
            let t = data.get("total").and_then(Value::as_u64).unwrap_or(0);
            let eta = data.get("eta").and_then(Value::as_f64).unwrap_or(0.0);
            if t > 0 {
                app.status = format!("Running... {i}/{t} (ETA {eta:.0} s)");
            }
        }
        "node-finish" => {
            let id = node_id(data);
            app.exec.node_status.insert(id.clone(), NodeStatus::Done);
            app.exec.node_progress.remove(&id);
            if let Some(t) = data.get("executionTime").and_then(Value::as_f64) {
                app.exec.node_time.insert(id.clone(), t);
            }
            if !app.exec.generators.contains(&id) {
                app.exec.active_nodes.remove(&id);
            }
        }
        "node-broadcast" => {
            let id = node_id(data);
            if let Some(d) = data.get("data") {
                if let Some(o) = d.as_object() {
                    for (k, v) in o {
                        if let (Ok(oid), Some(img)) = (k.parse::<OutputId>(), preview_image(v)) {
                            let tex = app.ctx.load_texture(format!("preview-{id}-{k}"), img, egui::TextureOptions::LINEAR);
                            app.previews.insert((id.clone(), oid), tex);
                        }
                    }
                }
                app.output_data.insert(id.clone(), d.clone());
            }
            if let Some(types) = data.get("types").and_then(Value::as_object) {
                let scope = crate::navi::chainner::chainner_scope();
                let mut m: HashMap<OutputId, Type> = HashMap::new();
                for (k, v) in types {
                    if v.is_null() {
                        continue;
                    }
                    let (Ok(oid), Ok(expr)) = (k.parse::<OutputId>(), crate::navi::chainner::from_json(v)) else { continue };
                    if let Ok(t) = crate::navi::scope::evaluate(&expr, &scope) {
                        m.insert(oid, t);
                    }
                }
                if !m.is_empty() {
                    app.narrowing.insert(id, m);
                    app.types_dirty = true;
                }
            }
        }
        "execution-error" => {
            // the /run response carries the same error and is shown in detail there
            let msg = data.get("message").and_then(Value::as_str).unwrap_or("Error");
            app.status = format!("Error: {msg}");
        }
        "backend-status" | "package-install-status" => {
            if let Some(m) = data.get("message").and_then(Value::as_str) {
                app.status = m.to_string();
            }
        }
        _ => {}
    }
}

/// The largest preview of a `large-image` broadcast, decoded.
fn preview_image(v: &Value) -> Option<egui::ColorImage> {
    let previews = v.get("previews")?.as_array()?;
    let best = previews.iter().max_by_key(|p| p.get("width").and_then(Value::as_u64).unwrap_or(0))?;
    let url = best.get("url")?.as_str()?;
    let b64 = url.split_once("base64,")?.1;
    use base64::Engine;
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64).ok()?;
    let img = image::load_from_memory(&bytes).ok()?.to_rgba8();
    let size = [img.width() as usize, img.height() as usize];
    Some(egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw()))
}
