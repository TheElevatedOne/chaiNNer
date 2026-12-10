//! chaiNNer: native, cross-platform front-end (egui/wgpu) for the chaiNNer
//! processing backend (backend-rs).

mod backend;
mod chain;
mod config;
mod gpu_env;
mod migrations;
mod navi;
mod optimize;
mod schema;
mod typing;
mod ui;

use std::path::PathBuf;

const HELP: &str = "\
Usage: chainner-rs [OPTIONS] [CHAIN.chn]

chaiNNer-rs: node-based image processing and AI upscaling (native front-end for the
chaiNNer processing backend, chainner-backend). CHAIN.chn is opened at start.

Options:
  --backend URL        Use an already running backend instead of starting one
  --profile DIR        Use DIR for settings and data (throwaway profile)
  --screenshot FILE    Start, wait until the nodes are loaded (and the chain is
                       open), save the window as PNG FILE and quit
  --run                With --screenshot: run the chain first
  --self-test          Run internal checks (no window), then exit
  --version            Print the version
  -h, --help           Show this help

Environment: CHAINNER_PROFILE (like --profile), CHAINNER_BACKEND (the chainner-backend
binary or its directory), CHAINNER_VERBOSE=1 (all backend log lines),
HSA_OVERRIDE_GFX_VERSION (AMD ROCm; set automatically for RDNA 2/3 cards).
";

fn parse_args() -> Result<ui::Options, String> {
    let mut o = ui::Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().ok_or_else(|| format!("{name} needs a value"));
        match a.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            "--version" => {
                println!("chainner-rs {}", ui::VERSION);
                std::process::exit(0);
            }
            "--backend" => o.backend_url = Some(value("--backend")?),
            "--profile" => o.profile = Some(PathBuf::from(value("--profile")?)),
            "--screenshot" => o.screenshot = Some(PathBuf::from(value("--screenshot")?)),
            "--run" => o.autorun = true,
            "--self-test" => std::process::exit(self_test()),
            s if s.starts_with('-') => return Err(format!("Unknown option: {s}")),
            s => o.open = Some(PathBuf::from(s)),
        }
    }
    if o.profile.is_none()
        && let Some(p) = std::env::var_os("CHAINNER_PROFILE")
    {
        o.profile = Some(PathBuf::from(p));
    }
    Ok(o)
}

fn main() -> std::process::ExitCode {
    let opts = match parse_args() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("chainner-rs: {e}\nTry --help.");
            return std::process::ExitCode::from(2);
        }
    };
    let paths = config::Paths::new(opts.profile.clone());
    let size = config::Settings::load(&paths).last_window_size;
    let viewport = egui::ViewportBuilder::default()
        .with_title("chaiNNer-rs")
        .with_app_id(ui::APP_ID)
        .with_inner_size([size.width.max(800) as f32, size.height.max(500) as f32])
        .with_min_inner_size([800.0, 500.0])
        .with_maximized(size.maximized)
        .with_drag_and_drop(true);
    let native = eframe::NativeOptions { viewport, ..Default::default() };
    match eframe::run_native("chaiNNer-rs", native, Box::new(move |cc| Ok(Box::new(ui::App::new(cc, opts))))) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("chainner-rs: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

/// Internal checks that need no backend and no window.
fn self_test() -> i32 {
    let mut failures = 0;
    let mut check = |name: &str, ok: bool| {
        println!("{} {name}", if ok { "ok  " } else { "FAIL" });
        if !ok {
            failures += 1;
        }
    };
    let g = navi::global_scope();
    check("navi arithmetic", navi::eval_str("1 + 2 * 3", &g).map(|t| t.to_string()).ok().as_deref() == Some("7"));
    let c = navi::chainner::chainner_scope();
    check("chaiNNer scope", navi::eval_str("Image { channels: 3 }", &c).is_ok());
    let text = chain::Chain::default().stringify(ui::CHAIN_VERSION);
    let map = schema::SchemaMap::default();
    check("chain round trip", chain::Chain::parse(&text, &map).is_ok_and(|l| !l.tampered_with && l.chain.nodes.is_empty()));
    check("backend binary found", backend::process::backend_binary().is_ok());
    if failures == 0 { 0 } else { 1 }
}

#[cfg(test)]
mod schema_tests {
    /// Evaluates the types of every node of a real `/nodes` dump
    /// (set CHAINNER_NODES_JSON to the file).
    #[test]
    fn all_nodes_typecheck() {
        let Some(path) = std::env::var_os("CHAINNER_NODES_JSON") else { return };
        let text = std::fs::read_to_string(path).unwrap();
        let resp: crate::schema::NodesResponse = serde_json::from_str(&text).unwrap();
        let n = resp.nodes.len();
        let map = crate::schema::SchemaMap::new(resp);
        let ctx = crate::typing::TypeContext::new(&map);
        for e in &ctx.errors {
            eprintln!("ERR {e}\n");
        }
        assert!(ctx.errors.is_empty(), "{} errors", ctx.errors.len());
        assert_eq!(ctx.functions.len(), n);
    }
}

#[cfg(test)]
mod sample_chain {
    /// Writes a small chain (noise → blur → view) to CHAINNER_SAMPLE_OUT, using
    /// the schemata of CHAINNER_NODES_JSON. Used for headless screenshots.
    #[test]
    fn write_sample_chain() {
        let (Some(nodes), Some(out)) = (std::env::var_os("CHAINNER_NODES_JSON"), std::env::var_os("CHAINNER_SAMPLE_OUT")) else {
            return;
        };
        let resp: crate::schema::NodesResponse = serde_json::from_str(&std::fs::read_to_string(nodes).unwrap()).unwrap();
        let map = crate::schema::SchemaMap::new(resp);
        let mk = |id: &str, x: f64, y: f64| crate::chain::Node::new(map.get(id).unwrap(), crate::chain::Point { x, y });
        let noise = mk("chainner:image:create_noise", 0.0, 0.0);
        let blur = mk("chainner:image:blur", 340.0, 60.0);
        let view = mk("chainner:image:view", 680.0, 0.0);
        let mut chain = crate::chain::Chain::default();
        chain.edges.push(crate::chain::Edge::new(&noise.id, 0, &blur.id, 0));
        chain.edges.push(crate::chain::Edge::new(&blur.id, 0, &view.id, 0));
        chain.nodes = vec![noise, blur, view];
        std::fs::write(out, chain.stringify(crate::ui::CHAIN_VERSION)).unwrap();
    }
}
