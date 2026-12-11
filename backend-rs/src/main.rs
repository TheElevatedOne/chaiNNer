//! chaiNNer's processing backend in Rust. Speaks the same HTTP/SSE API as the
//! Python backend it replaces (`backend/src/run.py` on the `main` branch).

mod ai;
mod ncnn;
mod onnx;
mod broadcast;
mod executor;
mod gpu;
mod image;
mod mathexpr;
mod node;
mod nodes;
mod ops;
mod pyrandom;
mod schema;
mod server;
mod util;
mod value;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const HELP: &str = "\
Usage: chainner-backend [PORT] [OPTIONS]

chaiNNer's processing backend (Rust). Serves the same HTTP API as the Python
backend on 127.0.0.1:PORT (default 8000).

Options:
  --storage-dir DIR   Directory for downloaded models and caches
  --logs-dir DIR      Accepted for compatibility with run.py (logs go to stderr)
  --list-missing      Print the nodes that are not implemented yet and exit
  --ai-selftest       Run a tiny model on the GPU and CPU backends and exit
  --version           Print the version
  -h, --help          Show this help
";

fn main() -> anyhow::Result<()> {
    exit_on_device_loss();
    // CubeCL's default ("balanced") autotune intermittently picks kernels that
    // give wrong results in some fused graphs (seen in RIFE alignment); the
    // minimal level has been reliable. Set CUBECL_AUTOTUNE_LEVEL to override.
    if std::env::var_os("CUBECL_AUTOTUNE_LEVEL").is_none() {
        // SAFETY: called first thing in main, before any other thread exists.
        unsafe { std::env::set_var("CUBECL_AUTOTUNE_LEVEL", "minimal") };
    }
    // Batching several kernels into one wgpu submission (default 32) intermittently
    // corrupts results (RIFE alignment, timing-dependent); one task per submission has
    // been reliable at a small speed cost. Set CUBECL_WGPU_MAX_TASKS to override.
    if std::env::var_os("CUBECL_WGPU_MAX_TASKS").is_none() {
        // SAFETY: as above.
        unsafe { std::env::set_var("CUBECL_WGPU_MAX_TASKS", "1") };
    }
    let mut port: u16 = 8000;
    let mut storage_dir: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(());
            }
            "--trace" => {
                // debug: --trace MODEL H W
                let path = PathBuf::from(args.next().unwrap_or_default());
                let h: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(64);
                let w: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(h);
                let m = ai::archs::load(ai::statedict::load_file(&path)?)?;
                let g = ai::export::trace(&m, h, w, burn::tensor::DType::F32)?;
                println!("{}", ai::export::summary(&g.0));
                return Ok(());
            }
            "--export" => {
                // debug: --export MODEL OUT.onnx [fp16] [opset]
                let path = PathBuf::from(args.next().unwrap_or_default());
                let out = PathBuf::from(args.next().unwrap_or_default());
                let fp16 = args.next().is_some_and(|v| v == "1");
                let opset: i64 = args.next().and_then(|v| v.parse().ok()).unwrap_or(14);
                let m = ai::archs::load(ai::statedict::load_file(&path)?)?;
                let b = ai::export::to_onnx(&m, &ai::export::ExportOptions { fp16, opset, input_name: "input", output_name: "output" })?;
                std::fs::write(&out, b)?;
                return Ok(());
            }
            "--ai-selftest" => {
                let gpu = ai::device::smoke(&ai::device::gpu(0));
                let cpu = ai::device::smoke(&ai::device::cpu());
                println!("gpu {gpu} cpu {cpu} (expected 100)");
                return Ok(());
            }
            "--version" => {
                println!("chainner-backend {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "--list-missing" => {
                let missing: Vec<&String> = schema::SCHEMA
                    .raw_nodes
                    .iter()
                    .filter_map(|n| n["schemaId"].as_str())
                    .filter(|id| node::implementation(id).is_none())
                    .map(|id| &schema::SCHEMA.nodes[id].schema_id)
                    .collect();
                for id in &missing {
                    println!("{id}");
                }
                eprintln!("{} of {} nodes implemented", schema::SCHEMA.nodes.len() - missing.len(), schema::SCHEMA.nodes.len());
                return Ok(());
            }
            "--storage-dir" => storage_dir = args.next().map(PathBuf::from),
            "--logs-dir" => {
                args.next();
            }
            // flags of run.py without meaning here
            "--close-after-start" | "--install-builtin-packages" | "--error-on-failed-node" => {}
            p if p.parse::<u16>().is_ok() => port = p.parse().unwrap(),
            other => anyhow::bail!("unknown argument {other}\n\n{HELP}"),
        }
    }
    let storage_dir = storage_dir.unwrap_or_else(|| std::env::temp_dir().join("chaiNNer-backend"));
    let _ = std::fs::create_dir_all(&storage_dir);

    let (events, _) = tokio::sync::broadcast::channel(4096);
    let (setup_events, _) = tokio::sync::broadcast::channel(64);
    let state = Arc::new(server::AppState {
        events,
        setup_events,
        running: Mutex::new(None),
        individual: Mutex::new(Default::default()),
        individual_cache: Mutex::new(Default::default()),
        storage_dir,
        shutdown: tokio::sync::Notify::new(),
        system: Mutex::new(sysinfo::System::new()),
    });
    // fail at start, not at the first request, if the schema is broken
    let implemented = node::REGISTRY.map.len();
    eprintln!("[INFO] chainner-backend {}: {} of {} nodes", env!("CARGO_PKG_VERSION"), implemented, schema::SCHEMA.nodes.len());

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
        eprintln!("[INFO] Listening on http://127.0.0.1:{port}");
        let st = state.clone();
        axum::serve(listener, server::router(state))
            .with_graceful_shutdown(async move {
                tokio::select! {
                    _ = st.shutdown.notified() => {}
                    _ = tokio::signal::ctrl_c() => {}
                }
            })
            .await?;
        anyhow::Ok(())
    })
}

/// A lost GPU device (a driver reset, e.g. after the watchdog killed a long kernel)
/// can't be recovered: wgpu and CubeCL panic on their own threads and later GPU
/// calls may wait forever. Exit instead, so the app restarts the backend.
fn exit_on_device_loss() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default(info);
        let msg = info
            .payload()
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| info.payload().downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        let lost = ["device is lost", "Device lost", "DeviceLost", "BufferAsyncError"];
        if lost.iter().any(|l| msg.contains(l)) {
            eprintln!("[ERROR] The GPU device was lost (the driver reset it). Exiting; restart chaiNNer's backend.");
            // let a pending error response go out first
            std::thread::spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(1500));
                std::process::exit(3);
            });
        }
    }));
}
