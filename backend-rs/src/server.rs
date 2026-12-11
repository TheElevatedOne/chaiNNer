//! The HTTP API of the Python backend (`server_host.py` + `server.py`).

use std::collections::HashMap;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::extract::{Json as JsonBody, Query, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures::Stream;
use serde_json::{Value as Json, json};
use tokio::sync::broadcast;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::BroadcastStream;

use crate::executor::{Chain, Events, Executor, NodeError, is_aborted};
use crate::node::{Control, implementation};
use crate::schema::SCHEMA;

pub struct AppState {
    pub events: broadcast::Sender<(String, Json)>,
    pub setup_events: broadcast::Sender<(String, Json)>,
    pub running: Mutex<Option<Arc<Control>>>,
    /// nodes run individually: their running executors and their last outputs
    pub individual: Mutex<HashMap<String, Arc<Control>>>,
    pub individual_cache: Mutex<HashMap<String, crate::executor::Outputs>>,
    pub storage_dir: PathBuf,
    pub shutdown: tokio::sync::Notify,
    pub system: Mutex<sysinfo::System>,
}

type Shared = Arc<AppState>;

pub fn router(state: Shared) -> Router {
    Router::new()
        .route("/health", get(|| async { axum::Json(json!({"status": "ok"})) }))
        .route("/status", get(|| async { axum::Json(json!({"ready": true, "worker": {"ready": true}})) }))
        .route("/nodes", get(nodes))
        .route("/packages", get(packages))
        .route("/installed-dependencies", get(|| async { axum::Json(json!({})) }))
        .route("/features", get(features))
        .route("/python-info", get(python_info))
        .route("/system-usage", get(system_usage))
        .route("/run", post(run))
        .route("/run/individual", post(run_individual))
        .route("/clear-cache/individual", post(clear_cache_individual))
        .route("/pause", post(pause))
        .route("/resume", post(resume))
        .route("/kill", post(kill))
        .route("/packages/install", post(|| async { axum::Json(json!({"type": "success"})) }))
        .route("/packages/uninstall", post(|| async { axum::Json(json!({"type": "success"})) }))
        .route("/sse", get(sse))
        .route("/setup-sse", get(setup_sse))
        .route("/shutdown", post(shutdown))
        .with_state(state)
}

/// Package feature states (the External package's Stable Diffusion connection check).
async fn features() -> axum::Json<serde_json::Value> {
    let v = tokio::task::spawn_blocking(crate::nodes::external::features).await.unwrap_or_default();
    axum::Json(serde_json::Value::Array(v))
}

async fn nodes() -> axum::Json<Json> {
    axum::Json(SCHEMA.nodes_response(|id| implementation(id).is_some()))
}

#[derive(serde::Deserialize)]
struct PackagesQuery {
    #[serde(rename = "hideInternal")]
    hide_internal: Option<String>,
}

async fn packages(Query(q): Query<PackagesQuery>) -> axum::Json<Json> {
    let hide = q.hide_internal.as_deref().unwrap_or("true") == "true";
    let list: Vec<Json> = SCHEMA
        .packages
        .iter()
        .filter(|p| !(hide && p["name"] == "chaiNNer_standard"))
        .map(|p| {
            let mut p = p.clone();
            // everything is built in: there is nothing to install
            p["dependencies"] = json!([]);
            crate::nodes::package_settings(&mut p);
            p
        })
        .collect();
    axum::Json(Json::Array(list))
}

async fn python_info() -> axum::Json<Json> {
    axum::Json(json!({"python": "", "version": format!("Rust backend {}", env!("CARGO_PKG_VERSION"))}))
}

async fn system_usage(State(s): State<Shared>) -> axum::Json<Json> {
    let (cpu, ram) = {
        let mut sys = s.system.lock().unwrap();
        sys.refresh_cpu_usage();
        sys.refresh_memory();
        let ram = if sys.total_memory() > 0 { sys.used_memory() as f64 / sys.total_memory() as f64 * 100.0 } else { 0.0 };
        (sys.global_cpu_usage() as f64, ram)
    };
    let mut stats = vec![json!({"label": "CPU", "percent": cpu}), json!({"label": "RAM", "percent": ram})];
    let vram = crate::gpu::vram_usage();
    for (i, (used, total)) in vram.iter().enumerate() {
        let label = if vram.len() > 1 { format!("VRAM {i}") } else { "VRAM".into() };
        stats.push(json!({"label": label, "percent": *used as f64 / *total as f64 * 100.0}));
    }
    axum::Json(Json::Array(stats))
}

fn json_response(status: StatusCode, body: Json) -> Response {
    (status, axum::Json(body)).into_response()
}

async fn run(State(s): State<Shared>, JsonBody(body): JsonBody<Json>) -> Response {
    let control = {
        let mut running = s.running.lock().unwrap();
        if running.is_some() {
            return json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"type": "already-running", "message": "Cannot run another executor while the first one is still running."}),
            );
        }
        let c = Arc::new(Control::default());
        *running = Some(c.clone());
        c
    };
    let sender = s.events.clone();
    let events: Events = Arc::new(move |event: &str, data: Json| {
        let _ = sender.send((event.to_string(), data));
    });
    let storage = s.storage_dir.clone();
    let events2 = events.clone();
    let cache = s.individual_cache.lock().unwrap().clone();
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        let chain = Chain::parse(&body["data"])?;
        let options = body.get("options").cloned().unwrap_or(json!({}));
        let send_broadcast = body.get("sendBroadcastData").and_then(Json::as_bool).unwrap_or(true);
        let executor = Executor::new(chain, options, control, events2, storage, send_broadcast).with_static(cache);
        executor.run()
    })
    .await;
    *s.running.lock().unwrap() = None;
    match result {
        Ok(Ok(())) => json_response(StatusCode::OK, json!({"type": "success"})),
        Ok(Err(e)) if is_aborted(&e) => json_response(StatusCode::OK, json!({"type": "success"})),
        Ok(Err(e)) => {
            let error = error_data(&e);
            eprintln!("[ERROR] {:#}", e);
            events("execution-error", error.clone());
            let mut resp = json!({"type": "error", "message": "Error running nodes!", "exception": error["exception"]});
            resp["source"] = error["source"].clone();
            json_response(StatusCode::INTERNAL_SERVER_ERROR, resp)
        }
        Err(join) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"type": "error", "message": "Error running nodes!", "exception": join.to_string(), "source": null}),
        ),
    }
}

fn error_data(e: &anyhow::Error) -> Json {
    let source = e.downcast_ref::<NodeError>().map(|n| {
        json!({"nodeId": n.node_id, "schemaId": n.schema_id, "inputs": n.inputs})
    });
    let exception = match e.downcast_ref::<NodeError>() {
        Some(n) => format!("{:#}", n.error),
        None => format!("{e:#}"),
    };
    json!({
        "message": "Error running nodes!",
        "source": source,
        "exception": exception,
        "exceptionTrace": format!("{e:?}"),
    })
}

/// Runs one node with the given input values (`{schemaId, id, inputs, options}`),
/// e.g. Load Image as soon as a file is picked, for its preview and output types.
async fn run_individual(State(s): State<Shared>, JsonBody(body): JsonBody<Json>) -> Response {
    let id = body["id"].as_str().unwrap_or("").to_string();
    let schema_id = body["schemaId"].as_str().unwrap_or("").to_string();
    s.individual_cache.lock().unwrap().remove(&id);
    let control = Arc::new(Control::default());
    // a newer run of the same node replaces the old one
    if let Some(old) = s.individual.lock().unwrap().insert(id.clone(), control.clone()) {
        old.aborted.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    let sender = s.events.clone();
    let events: Events = Arc::new(move |event: &str, data: Json| {
        if matches!(event, "node-finish" | "node-broadcast" | "execution-error") {
            let _ = sender.send((event.to_string(), data));
        }
    });
    let storage = s.storage_dir.clone();
    let (id2, control2) = (id.clone(), control.clone());
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<Option<crate::executor::Outputs>> {
        let inputs: Vec<Json> = body["inputs"].as_array().cloned().unwrap_or_default().into_iter().map(|v| json!({"type": "value", "value": v})).collect();
        let chain = Chain::parse(&json!([{ "id": id2, "schemaId": schema_id, "inputs": inputs }]))?;
        let options = body.get("options").cloned().unwrap_or(json!({}));
        let executor = Executor::new(chain, options, control2, events, storage, true);
        executor.run_single(&id2)
    })
    .await;
    {
        let mut running = s.individual.lock().unwrap();
        if running.get(&id).is_some_and(|c| Arc::ptr_eq(c, &control)) {
            running.remove(&id);
        }
    }
    match result {
        Ok(Ok(out)) => {
            if let Some(out) = out
                && !control.aborted.load(std::sync::atomic::Ordering::Relaxed)
            {
                s.individual_cache.lock().unwrap().insert(id, out);
            }
            json_response(StatusCode::OK, json!({"success": true, "data": null}))
        }
        Ok(Err(e)) if is_aborted(&e) => json_response(StatusCode::OK, json!({"success": true, "data": null})),
        Ok(Err(e)) => {
            let msg = match e.downcast_ref::<NodeError>() {
                Some(n) => format!("{:#}", n.error),
                None => format!("{e:#}"),
            };
            json_response(StatusCode::OK, json!({"success": false, "error": msg}))
        }
        Err(join) => json_response(StatusCode::OK, json!({"success": false, "error": join.to_string()})),
    }
}

async fn clear_cache_individual(State(s): State<Shared>, JsonBody(body): JsonBody<Json>) -> Response {
    if let Some(id) = body["id"].as_str() {
        s.individual_cache.lock().unwrap().remove(id);
    }
    json_response(StatusCode::OK, json!({"success": true, "data": null}))
}

fn with_running(s: &Shared, f: impl FnOnce(&Control)) -> Response {
    match s.running.lock().unwrap().as_ref() {
        Some(c) => {
            f(c);
            json_response(StatusCode::OK, json!({"type": "success"}))
        }
        None => json_response(StatusCode::BAD_REQUEST, json!({"type": "no-executor"})),
    }
}

async fn pause(State(s): State<Shared>) -> Response {
    with_running(&s, |c| c.paused.store(true, std::sync::atomic::Ordering::Relaxed))
}

async fn resume(State(s): State<Shared>) -> Response {
    with_running(&s, |c| c.paused.store(false, std::sync::atomic::Ordering::Relaxed))
}

async fn kill(State(s): State<Shared>) -> Response {
    with_running(&s, |c| {
        c.aborted.store(true, std::sync::atomic::Ordering::Relaxed);
        c.paused.store(false, std::sync::atomic::Ordering::Relaxed);
    })
}

fn event_stream(rx: broadcast::Receiver<(String, Json)>) -> impl Stream<Item = Result<Event, Infallible>> {
    BroadcastStream::new(rx).filter_map(|m| m.ok()).map(|(name, data)| Ok(Event::default().event(name).data(data.to_string())))
}

async fn sse(State(s): State<Shared>) -> impl IntoResponse {
    Sse::new(event_stream(s.events.subscribe())).keep_alive(KeepAlive::default())
}

async fn setup_sse(State(s): State<Shared>) -> impl IntoResponse {
    let rx = s.setup_events.subscribe();
    let started = futures::stream::once(async { Ok(Event::default().event("backend-started").data("null")) });
    Sse::new(started.chain(event_stream(rx))).keep_alive(KeepAlive::default())
}

async fn shutdown(State(s): State<Shared>) -> axum::Json<Json> {
    s.shutdown.notify_one();
    axum::Json(json!({"type": "success"}))
}
