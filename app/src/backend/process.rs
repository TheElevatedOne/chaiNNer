//! Finding and spawning the processing backend (`chainner-backend`, the Rust
//! rewrite of chaiNNer's Python backend; same HTTP API).

use crate::config::Paths;
use anyhow::{Context, Result, anyhow};
use std::io::{BufRead, BufReader, Read};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

#[cfg(target_os = "windows")]
const BIN: &str = "chainner-backend.exe";
#[cfg(not(target_os = "windows"))]
const BIN: &str = "chainner-backend";

/// The backend binary: `$CHAINNER_BACKEND` (the binary or its directory), next to this
/// executable, the installed `lib` location, then the development build in this repo.
pub fn backend_binary() -> Result<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(p) = std::env::var_os("CHAINNER_BACKEND") {
        let p = PathBuf::from(p);
        candidates.push(if p.is_dir() { p.join(BIN) } else { p });
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join(BIN));
        candidates.push(dir.join("../lib/chainner-rs").join(BIN));
    }
    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../backend-rs/target");
    candidates.push(dev.join("release").join(BIN));
    candidates.push(dev.join("debug").join(BIN));
    candidates
        .iter()
        .find(|p| p.is_file())
        .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
        .ok_or_else(|| anyhow!("Unable to find the backend ({BIN}) in {candidates:?}"))
}

pub fn free_port() -> Result<u16> {
    let l = TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

/// A backend process owned by this app.
pub struct BackendProcess {
    child: Mutex<Option<Child>>,
    pub port: u16,
    /// Path of the backend binary.
    pub binary: PathBuf,
    /// The last lines of unformatted output, for error reports.
    pub tail: Arc<Mutex<Vec<String>>>,
}

impl BackendProcess {
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn spawn(paths: &Paths) -> Result<Self> {
        let binary = backend_binary()?;
        let port = free_port()?;
        std::fs::create_dir_all(&paths.backend_storage)?;
        std::fs::create_dir_all(&paths.logs)?;
        let mut cmd = Command::new(&binary);
        cmd.arg(port.to_string())
            .arg("--storage-dir")
            .arg(&paths.backend_storage)
            .arg("--logs-dir")
            .arg(&paths.logs)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in crate::gpu_env::extra_env() {
            cmd.env(k, v);
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning {}", binary.display()))?;
        let tail = Arc::new(Mutex::new(Vec::new()));
        // the whole output of this session, for bug reports
        // (the previous session's log, e.g. of a crash, is kept as backend.old.log)
        let log_path = paths.logs.join("backend.log");
        let _ = std::fs::rename(&log_path, paths.logs.join("backend.old.log"));
        let log = std::fs::File::create(&log_path).ok().map(|f| Arc::new(Mutex::new(f)));
        for stream in [
            child.stdout.take().map(|s| Box::new(s) as Box<dyn Read + Send>),
            child.stderr.take().map(|s| Box::new(s) as Box<dyn Read + Send>),
        ]
        .into_iter()
        .flatten()
        {
            let (tail, log) = (tail.clone(), log.clone());
            std::thread::spawn(move || log_backend_output(stream, &tail, log.as_deref()));
        }
        Ok(Self {
            child: Mutex::new(Some(child)),
            port,
            binary,
            tail,
        })
    }

    pub fn is_running(&self) -> bool {
        let mut guard = self.child.lock().unwrap();
        match guard.as_mut() {
            Some(c) => matches!(c.try_wait(), Ok(None)),
            None => false,
        }
    }

    pub fn kill(&self) {
        if let Some(mut c) = self.child.lock().unwrap().take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for BackendProcess {
    fn drop(&mut self) {
        self.kill();
    }
}

/// Backend log records look like `[12:00:00] [1234] [LEVEL] message`. DEBUG and INFO
/// go to the backend's own log files; the rest is passed on to stderr.
fn log_backend_output(stream: Box<dyn Read + Send>, tail: &Mutex<Vec<String>>, log: Option<&Mutex<std::fs::File>>) {
    // `[time] [pid] [LEVEL] msg` (Python backend) or `[LEVEL] msg`
    let re = regex::Regex::new(r"^\s*(?:\[[^\[\]]*\] \[\d*\] )?\[(\w+)\] (.*)$").unwrap();
    for line in BufReader::new(stream).lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        if let Some(f) = log {
            use std::io::Write;
            let _ = writeln!(f.lock().unwrap(), "{line}");
        }
        let verbose = std::env::var_os("CHAINNER_VERBOSE").is_some();
        if let Some(c) = re.captures(&line) {
            let level = &c[1];
            if verbose || !matches!(level, "DEBUG" | "INFO") {
                eprintln!("Backend: [{level}] {}", &c[2]);
            }
        } else if verbose {
            eprintln!("Backend: {line}");
        }
        let mut t = tail.lock().unwrap();
        t.push(line);
        let len = t.len();
        if len > 40 {
            t.drain(..len - 40);
        }
    }
}

