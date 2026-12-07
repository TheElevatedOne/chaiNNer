//! Finding Python, installing the integrated Python, and spawning the backend
//! (`src/main/backend/*.ts` and `src/main/python/*.ts` of the Electron app).

use crate::config::Paths;
use crate::schema::PythonInfo;
use anyhow::{Context, Result, anyhow};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

/// python-build-standalone, the same build the Electron app downloads.
const PBS: &str = "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-";
#[cfg(target_os = "windows")]
const INTEGRATED_TARGET: &str = "x86_64-pc-windows-msvc-shared-install_only.tar.gz";
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const INTEGRATED_TARGET: &str = "aarch64-apple-darwin-install_only.tar.gz";
#[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
const INTEGRATED_TARGET: &str = "x86_64-apple-darwin-install_only.tar.gz";
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
const INTEGRATED_TARGET: &str = "x86_64-unknown-linux-gnu-install_only.tar.gz";
const INTEGRATED_VERSION: &str = "3.11.5";
#[cfg(target_os = "windows")]
const INTEGRATED_REL: &str = "python/python.exe";
#[cfg(not(target_os = "windows"))]
const INTEGRATED_REL: &str = "python/bin/python3.11";

pub fn backend_script() -> Result<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(p) = std::env::var_os("CHAINNER_BACKEND") {
        candidates.push(PathBuf::from(p).join("run.py"));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("../share/chainner-rs/backend/src/run.py"));
        candidates.push(dir.join("backend/src/run.py"));
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../backend/src/run.py"));
    candidates
        .iter()
        .find(|p| p.is_file())
        .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
        .ok_or_else(|| anyhow!("Unable to find the backend (run.py) in {candidates:?}"))
}

fn parse_version(s: &str) -> Option<(u32, u32, u32)> {
    let v = s.trim().strip_prefix("Python ").unwrap_or(s.trim());
    let mut it = v.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty());
    Some((
        it.next()?.parse().ok()?,
        it.next()?.parse().ok()?,
        it.next().and_then(|s| s.parse().ok()).unwrap_or(0),
    ))
}

/// `python --version` of the given interpreter, if it is >= 3.10.
pub fn check_python(python: &str) -> Option<PythonInfo> {
    let out = Command::new(python).arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(if out.stdout.is_empty() {
        &out.stderr
    } else {
        &out.stdout
    })
    .to_string();
    let (a, b, c) = parse_version(&text)?;
    ((a, b) >= (3, 10)).then(|| PythonInfo {
        python: python.to_string(),
        version: format!("{a}.{b}.{c}"),
    })
}

pub fn integrated_python_path(paths: &Paths) -> PathBuf {
    paths.python_dir.join(INTEGRATED_REL)
}

/// Downloads and extracts the integrated Python unless the right version is there.
pub fn ensure_integrated_python(
    paths: &Paths,
    progress: &dyn Fn(&str, f64),
) -> Result<PythonInfo> {
    let exe = integrated_python_path(paths);
    if exe.is_file()
        && let Some(info) = check_python(&exe.to_string_lossy())
        && info.version == INTEGRATED_VERSION
    {
        return Ok(info);
    }
    let _ = std::fs::remove_dir_all(paths.python_dir.join("python"));
    std::fs::create_dir_all(&paths.python_dir)?;

    progress("Downloading Integrated Python...", 0.0);
    let agent: ureq::Agent = ureq::Agent::config_builder().build().into();
    let resp = agent.get(&format!("{PBS}{INTEGRATED_TARGET}")).call().context("downloading Python")?;
    let total: f64 = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok()?.parse().ok())
        .unwrap_or(0.0);
    let tar_path = paths.python_dir.join("python.tar.gz");
    {
        let mut reader = resp.into_body().into_reader();
        let mut file = std::fs::File::create(&tar_path)?;
        let mut buf = vec![0u8; 1 << 16];
        let mut read = 0f64;
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            read += n as f64;
            if total > 0.0 {
                progress("Downloading Integrated Python...", read / total);
            }
        }
    }
    progress("Extracting downloaded files...", 0.0);
    let file = std::fs::File::open(&tar_path)?;
    tar::Archive::new(flate2::read::GzDecoder::new(file)).unpack(&paths.python_dir)?;
    std::fs::remove_file(&tar_path)?;
    progress("Extracting downloaded files...", 1.0);
    check_python(&exe.to_string_lossy()).ok_or_else(|| anyhow!("Integrated Python is broken"))
}

/// The first usable system Python (the configured one, then `python3`, `python`).
pub fn system_python(configured: Option<&str>) -> Option<PythonInfo> {
    configured
        .into_iter()
        .chain(["python3", "python"])
        .find_map(check_python)
}

pub fn free_port() -> Result<u16> {
    let l = TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

/// A backend process owned by this app.
pub struct BackendProcess {
    child: Mutex<Option<Child>>,
    pub port: u16,
    pub python: PythonInfo,
    /// The last lines of unformatted output, for error reports.
    pub tail: Arc<Mutex<Vec<String>>>,
}

impl BackendProcess {
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn spawn(python: PythonInfo, paths: &Paths) -> Result<Self> {
        let script = backend_script()?;
        let port = free_port()?;
        std::fs::create_dir_all(&paths.backend_storage)?;
        std::fs::create_dir_all(&paths.logs)?;
        let mut cmd = Command::new(&python.python);
        cmd.arg(&script)
            .arg(port.to_string())
            .arg("--storage-dir")
            .arg(&paths.backend_storage)
            .arg("--logs-dir")
            .arg(&paths.logs)
            .current_dir(script.parent().unwrap_or(Path::new(".")))
            .env("PYTHONIOENCODING", "utf-8")
            // the backend must not see a venv we were started from
            .env_remove("PYTHONHOME")
            .env_remove("PYTHONPATH")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in crate::gpu_env::extra_env() {
            cmd.env(k, v);
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning {}", python.python))?;
        let tail = Arc::new(Mutex::new(Vec::new()));
        for stream in [
            child.stdout.take().map(|s| Box::new(s) as Box<dyn Read + Send>),
            child.stderr.take().map(|s| Box::new(s) as Box<dyn Read + Send>),
        ]
        .into_iter()
        .flatten()
        {
            let tail = tail.clone();
            std::thread::spawn(move || log_backend_output(stream, &tail));
        }
        Ok(Self {
            child: Mutex::new(Some(child)),
            port,
            python,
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
fn log_backend_output(stream: Box<dyn Read + Send>, tail: &Mutex<Vec<String>>) {
    let re = regex::Regex::new(r"^\s*\[[^\[\]]*\] \[\d*\] \[(\w+)\] (.*)$").unwrap();
    for line in BufReader::new(stream).lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        let verbose = std::env::var_os("CHAINNER_VERBOSE").is_some();
        if let Some(c) = re.captures(&line) {
            let level = &c[1];
            if verbose || !matches!(level, "DEBUG" | "INFO") {
                eprintln!("Backend: [{level}] {}", &c[2]);
            }
        } else {
            if verbose {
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
}

