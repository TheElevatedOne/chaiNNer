//! Blocking HTTP client for the Python backend (`src/common/Backend.ts`).
//! Calls are made on worker threads; results reach GTK through channels.

use crate::schema::{FeatureState, NodesResponse, Package, PythonInfo};
use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::time::Duration;

#[derive(Clone)]
pub struct Client {
    pub url: String,
    agent: ureq::Agent,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum RunResponse {
    Success,
    Error {
        message: String,
        #[serde(default)]
        source: Option<ExceptionSource>,
        #[serde(default)]
        exception: String,
    },
    AlreadyRunning {
        #[serde(default)]
        message: String,
    },
    NoExecutor,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExceptionSource {
    pub node_id: String,
    pub schema_id: String,
    #[serde(default)]
    pub inputs: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StatusResponse {
    pub ready: bool,
}

impl Client {
    pub fn new(url: impl Into<String>) -> Self {
        let config = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(5)))
            .build();
        Self {
            url: url.into(),
            agent: config.into(),
        }
    }

    fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        let mut resp = self
            .agent
            .get(&format!("{}{}", self.url, path))
            .call()
            .with_context(|| format!("GET {path}"))?;
        let status = resp.status();
        let body = resp.body_mut().read_to_string()?;
        if !status.is_success() && serde_json::from_str::<T>(&body).is_err() {
            return Err(anyhow!("GET {path}: HTTP {status}: {}", server_error(&body)));
        }
        serde_json::from_str(&body).with_context(|| format!("GET {path}: bad JSON"))
    }

    fn post<T: DeserializeOwned>(&self, path: &str, body: &Value) -> Result<T> {
        let mut resp = self
            .agent
            .post(&format!("{}{}", self.url, path))
            .header("Content-Type", "application/json")
            .send(serde_json::to_vec(body)?)
            .with_context(|| format!("POST {path}"))?;
        let status = resp.status();
        let text = resp.body_mut().read_to_string()?;
        // Like axios in the Electron app: error bodies are returned as data when they parse.
        match serde_json::from_str(&text) {
            Ok(v) => Ok(v),
            Err(e) if status.is_success() => Err(anyhow!("POST {path}: bad JSON: {e}")),
            Err(_) => Err(anyhow!("POST {path}: HTTP {status}: {}", server_error(&text))),
        }
    }

    pub fn health(&self) -> bool {
        self.agent
            .get(&format!("{}/health", self.url))
            .call()
            .map(|r| r.status().is_success())
            .unwrap_or(false)
    }

    pub fn status(&self) -> Result<StatusResponse> {
        self.get("/status")
    }
    /// `/nodes` as JSON (`Send`, unlike the parsed schemata).
    pub fn nodes_json(&self) -> Result<Value> {
        self.get("/nodes")
    }
    pub fn nodes(&self) -> Result<NodesResponse> {
        self.get("/nodes")
    }
    pub fn packages(&self, hide_internal: bool) -> Result<Vec<Package>> {
        self.get(&format!("/packages?hideInternal={hide_internal}"))
    }
    pub fn installed_dependencies(&self) -> Result<serde_json::Map<String, Value>> {
        self.get("/installed-dependencies")
    }
    pub fn features(&self) -> Result<Vec<FeatureState>> {
        self.get("/features")
    }
    pub fn python_info(&self) -> Result<PythonInfo> {
        self.get("/python-info")
    }
    pub fn system_usage(&self) -> Result<Vec<UsageEntry>> {
        self.get("/system-usage")
    }

    pub fn run(&self, data: Value, options: Value) -> Result<RunResponse> {
        self.post(
            "/run",
            &json!({ "data": data, "options": options, "sendBroadcastData": true }),
        )
    }
    pub fn run_individual(&self, body: &Value) -> Result<Value> {
        self.post("/run/individual", body)
    }
    pub fn clear_cache_individual(&self, id: &str) -> Result<Value> {
        self.post("/clear-cache/individual", &json!({ "id": id }))
    }
    pub fn pause(&self) -> Result<RunResponse> {
        self.post("/pause", &json!({}))
    }
    pub fn resume(&self) -> Result<RunResponse> {
        self.post("/resume", &json!({}))
    }
    pub fn kill(&self) -> Result<RunResponse> {
        self.post("/kill", &json!({}))
    }
    pub fn install_packages(&self, ids: &[String]) -> Result<Value> {
        self.post("/packages/install", &json!({ "packages": ids }))
    }
    pub fn uninstall_packages(&self, ids: &[String]) -> Result<Value> {
        self.post("/packages/uninstall", &json!({ "packages": ids }))
    }
    pub fn shutdown(&self) {
        let _ = self
            .agent
            .post(&format!("{}/shutdown", self.url))
            .send_empty();
    }

    /// Reads a server-sent-event stream (`/sse` or `/setup-sse`), calling `on_event`
    /// for each event until the connection closes or `on_event` returns false.
    pub fn listen(&self, path: &str, mut on_event: impl FnMut(&str, Value) -> bool) -> Result<()> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(true)
            .timeout_global(None)
            .build()
            .into();
        let resp = agent.get(&format!("{}{}", self.url, path)).call()?;
        let reader = BufReader::new(resp.into_body().into_reader());
        let mut event = String::new();
        let mut data = String::new();
        for line in reader.lines() {
            let line = line?;
            if line.is_empty() {
                if !data.is_empty() {
                    let value = serde_json::from_str(&data).unwrap_or(Value::String(data.clone()));
                    let name = if event.is_empty() { "message" } else { &event };
                    if !on_event(name, value) {
                        return Ok(());
                    }
                }
                event.clear();
                data.clear();
            } else if let Some(v) = line.strip_prefix("event:") {
                event = v.trim().to_string();
            } else if let Some(v) = line.strip_prefix("data:") {
                if !data.is_empty() {
                    data.push('\n');
                }
                data.push_str(v.strip_prefix(' ').unwrap_or(v));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct UsageEntry {
    pub label: String,
    pub percent: f64,
}

fn server_error(body: &str) -> String {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| {
            let m = v.get("message")?.as_str()?.to_string();
            let d = v.get("description").and_then(Value::as_str).unwrap_or("");
            Some(if d.is_empty() { m } else { format!("{m}: {d}") })
        })
        .unwrap_or_else(|| body.chars().take(300).collect())
}
