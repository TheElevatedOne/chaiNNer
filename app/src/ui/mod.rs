//! The application: state, backend startup, messages from worker threads,
//! files, shortcuts and the window layout (menu, header, node selector,
//! chain editor, status bar).

pub mod dialogs;
pub mod editor;
pub mod exec;
pub mod header;
pub mod history;
pub mod individual;
pub mod inputs;
pub mod node;
pub mod palette;
pub mod search;
pub mod theme;

use crate::backend::client::{Client, RunResponse, UsageEntry};
use crate::backend::process::BackendProcess;
use crate::chain::{Chain, Edge, Loaded, Point};
use crate::config::{Paths, Settings};
use crate::navi::Type;
use crate::schema::{FeatureState, InputId, NodesResponse, OutputId, Package, SchemaMap};
use crate::typing::{TypeContext, TypeState};
use egui::{Key, KeyboardShortcut, Modifiers};
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

/// Wayland app_id / X11 WM_CLASS (matches `data/chainner.desktop`).
pub const APP_ID: &str = "chainner";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The chaiNNer version written into saved chains (keeps files readable by upstream).
pub const CHAIN_VERSION: &str = "0.26.1";

#[derive(Default, Clone)]
pub struct Options {
    pub backend_url: Option<String>,
    pub open: Option<PathBuf>,
    pub profile: Option<PathBuf>,
    pub screenshot: Option<PathBuf>,
    pub autorun: bool,
}

/// What a file dialog was opened for.
#[derive(Clone, Debug)]
pub enum FilePurpose {
    Open,
    SaveAs { then: Option<Pending> },
    ExportPng,
    Input { node: String, input: InputId, kind: String },
    StartupTemplate,
}

/// An action that waits for "unsaved changes?" to be answered.
#[derive(Clone, Debug)]
pub enum Pending {
    New,
    Open,
    OpenPath(PathBuf),
    Quit,
}

/// Results from worker threads.
pub enum Msg {
    Splash(String, Option<f32>),
    Started { client: Client, process: Option<Arc<BackendProcess>> },
    Loaded { nodes: Value, packages: Vec<Package>, features: Vec<FeatureState> },
    Failed(String),
    Sse(String, Value),
    SetupSse(String, Value),
    Usage(Vec<UsageEntry>),
    RunDone(Result<RunResponse, String>, f64),
    Control(&'static str, Result<RunResponse, String>),
    FileChosen(FilePurpose, Option<PathBuf>),
    Deps(serde_json::Map<String, Value>),
    Installed(Result<(), String>),
    Screenshot(Arc<egui::ColorImage>),
    Individual(String, Result<Value, String>),
}

pub enum Phase {
    Starting { message: String, progress: Option<f32> },
    Ready,
    Failed(String),
}

pub struct Alert {
    pub title: String,
    pub text: String,
    pub buttons: Vec<&'static str>,
    pub on_answer: Option<Box<dyn FnOnce(&mut App, usize)>>,
}

pub struct App {
    pub ctx: egui::Context,
    pub paths: Paths,
    pub opts: Options,
    pub settings: Settings,
    pub tx: Sender<Msg>,
    rx: Receiver<Msg>,
    pub phase: Phase,
    pub client: Option<Client>,
    pub process: Option<Arc<BackendProcess>>,
    pub schemata: Rc<SchemaMap>,
    pub types: Rc<TypeContext>,
    pub packages: Vec<Package>,
    pub features: Vec<FeatureState>,
    pub chain: Chain,
    pub type_state: TypeState,
    pub individual: individual::IndividualState,
    /// Output types reported by the backend while running (`node-broadcast`).
    pub narrowing: HashMap<String, HashMap<OutputId, Type>>,
    pub output_data: HashMap<String, Value>,
    pub previews: HashMap<(String, OutputId), egui::TextureHandle>,
    pub history: history::History,
    pub file: Option<PathBuf>,
    pub modified: bool,
    pub exec: exec::ExecState,
    pub editor: editor::EditorState,
    pub palette: palette::PaletteState,
    pub dialogs: dialogs::Dialogs,
    pub alerts: Vec<Alert>,
    pub status: String,
    pub usage: Vec<UsageEntry>,
    pub clipboard: Option<Chain>,
    quit_confirmed: bool,
    screenshot_state: Option<(std::time::Instant, bool)>,
    /// the backend died and is being restarted (keep the open chain)
    restarting: bool,
    backend_checked: std::time::Instant,
    pub types_dirty: bool,
}

fn spawn<F: FnOnce() + Send + 'static>(f: F) {
    std::thread::spawn(f);
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, opts: Options) -> Self {
        theme::apply(&cc.egui_ctx);
        let paths = Paths::new(opts.profile.clone());
        let settings = Settings::load(&paths);
        let (tx, rx) = channel();
        let mut app = Self {
            ctx: cc.egui_ctx.clone(),
            paths,
            opts,
            settings,
            tx,
            rx,
            phase: Phase::Starting { message: "Starting up...".into(), progress: None },
            client: None,
            process: None,
            schemata: Rc::new(SchemaMap::default()),
            types: Rc::new(TypeContext::new(&SchemaMap::default())),
            packages: Vec::new(),
            features: Vec::new(),
            chain: Chain::default(),
            type_state: TypeState::default(),
            individual: Default::default(),
            narrowing: HashMap::new(),
            output_data: HashMap::new(),
            previews: HashMap::new(),
            history: history::History::default(),
            file: None,
            modified: false,
            exec: exec::ExecState::default(),
            editor: editor::EditorState::default(),
            palette: palette::PaletteState::default(),
            dialogs: dialogs::Dialogs::default(),
            alerts: Vec::new(),
            status: String::new(),
            usage: Vec::new(),
            clipboard: None,
            quit_confirmed: false,
            screenshot_state: None,
            restarting: false,
            backend_checked: std::time::Instant::now(),
            types_dirty: false,
        };
        app.history.reset(&app.chain);
        app.start_backend();
        app
    }

    pub fn send(&self) -> (Sender<Msg>, egui::Context) {
        (self.tx.clone(), self.ctx.clone())
    }

    pub fn alert(&mut self, title: &str, text: &str) {
        self.alerts.push(Alert { title: title.into(), text: text.into(), buttons: vec!["OK"], on_answer: None });
    }

    pub fn ask(&mut self, title: &str, text: &str, buttons: Vec<&'static str>, f: impl FnOnce(&mut App, usize) + 'static) {
        self.alerts.push(Alert { title: title.into(), text: text.into(), buttons, on_answer: Some(Box::new(f)) });
    }

    // ---------------- backend ----------------

    /// Restarts the backend this app started if it exited (a crash, or a lost GPU
    /// device after a driver reset), keeping the open chain.
    fn watch_backend(&mut self) {
        if !matches!(self.phase, Phase::Ready) || self.backend_checked.elapsed().as_secs() < 1 {
            return;
        }
        self.backend_checked = std::time::Instant::now();
        let Some(p) = self.process.clone() else { return };
        if p.is_running() {
            return;
        }
        let tail = p.tail.lock().unwrap().iter().rev().take(12).rev().cloned().collect::<Vec<_>>().join("\n");
        exec::backend_died(self);
        self.individual = Default::default();
        self.client = None;
        self.process = None;
        self.restarting = true;
        self.phase = Phase::Starting { message: "Restarting the backend...".into(), progress: None };
        self.alert(
            "Error",
            &format!("The backend stopped unexpectedly and was restarted. If it happened while upscaling, try a smaller tile size.\n\nLast output (full log: {}):\n{tail}", self.paths.logs.join("backend.old.log").display()),
        );
        self.start_backend();
    }

    fn start_backend(&mut self) {
        let (tx, ctx) = self.send();
        let url = self.opts.backend_url.clone();
        let paths = self.paths.clone();
        spawn(move || {
            let send = |m: Msg| {
                let _ = tx.send(m);
                ctx.request_repaint();
            };
            let (client, process) = match url {
                Some(u) => (Client::new(u), None),
                None => {
                    send(Msg::Splash("Starting backend...".into(), Some(0.5)));
                    match BackendProcess::spawn(&paths) {
                        Ok(p) => {
                            let p = Arc::new(p);
                            (Client::new(p.url()), Some(p))
                        }
                        Err(e) => {
                            send(Msg::Failed(format!("Unable to start the backend: {e:#}")));
                            return;
                        }
                    }
                }
            };
            // setup progress (dependency installation on first start)
            {
                let (c, tx, ctx) = (client.clone(), tx.clone(), ctx.clone());
                spawn(move || {
                    for _ in 0..600 {
                        if c.health() {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(200));
                    }
                    let _ = c.listen("/setup-sse", |ev, data| {
                        ctx.request_repaint();
                        tx.send(Msg::SetupSse(ev.to_string(), data)).is_ok()
                    });
                });
            }
            send(Msg::Splash("Waiting for the backend to be ready...".into(), None));
            loop {
                if client.status().is_ok_and(|s| s.ready) {
                    break;
                }
                if let Some(p) = &process
                    && !p.is_running()
                {
                    let tail = p.tail.lock().unwrap().join("\n");
                    send(Msg::Failed(format!("The backend process exited.\n\n{tail}")));
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(300));
            }
            send(Msg::Splash("Loading nodes...".into(), Some(0.9)));
            send(Msg::Started { client: client.clone(), process });
            send(load_all(&client));
        });
    }

    pub fn reload_nodes(&mut self) {
        let Some(client) = self.client.clone() else { return };
        let (tx, ctx) = self.send();
        spawn(move || {
            let _ = tx.send(load_all(&client));
            ctx.request_repaint();
        });
    }

    fn on_loaded(&mut self, nodes: Value, packages: Vec<Package>, features: Vec<FeatureState>) {
        let nodes: NodesResponse = match serde_json::from_value(nodes) {
            Ok(n) => n,
            Err(e) => {
                self.phase = Phase::Failed(format!("Invalid /nodes response: {e}"));
                return;
            }
        };
        let schemata = Rc::new(SchemaMap::new(nodes));
        let types = Rc::new(TypeContext::new(&schemata));
        for e in &types.errors {
            eprintln!("chainner-rs: type error: {e}");
        }
        self.schemata = schemata;
        self.types = types;
        self.packages = packages;
        self.features = features;
        self.types_dirty = true;
        if !matches!(self.phase, Phase::Ready) {
            self.phase = Phase::Ready;
            self.status = "Ready".into();
            exec::listen_events(self);
            header::start_usage_polling(self);
            if std::mem::take(&mut self.restarting) {
                self.status = "The backend was restarted".into();
            } else if let Some(p) = self.opts.open.clone() {
                self.open_path(&p);
            } else if !self.settings.startup_template.is_empty() {
                let t = PathBuf::from(&self.settings.startup_template);
                self.open_path(&t);
                self.file = None;
            }
            if self.opts.screenshot.is_some() {
                self.screenshot_state = Some((std::time::Instant::now(), false));
                // CHAINNER_SHOT_DIALOG: open a dialog for the screenshot (testing)
                match std::env::var("CHAINNER_SHOT_DIALOG").as_deref() {
                    Ok("settings") => self.dialogs.settings = true,
                    Ok("settings-python") => {
                        self.dialogs.settings = true;
                        self.dialogs.settings_tab = 2;
                    }
                    Ok("deps") => self.dialogs.open_deps(self.client.clone(), self.send()),
                    Ok("docs") => self.dialogs.open_docs(&self.chain, Some("chainner:image:blur".into())),
                    Ok("about") => self.dialogs.about = true,
                    Ok("search") => self.editor.search = Some(search::SearchState::new(egui::pos2(600.0, 200.0), egui::pos2(0.0, 0.0), None)),
                    _ => {}
                }
            }
        }
    }

    fn handle(&mut self, msg: Msg) {
        match msg {
            Msg::Splash(m, p) => {
                if let Phase::Starting { message, progress } = &mut self.phase {
                    *message = m;
                    if p.is_some() {
                        *progress = p;
                    }
                }
            }
            Msg::Started { client, process } => {
                self.client = Some(client);
                self.process = process;
            }
            Msg::Loaded { nodes, packages, features } => self.on_loaded(nodes, packages, features),
            Msg::Failed(e) => self.phase = Phase::Failed(e),
            Msg::Sse(ev, data) => exec::handle_event(self, &ev, &data),
            Msg::SetupSse(ev, data) => {
                let m = data.get("message").and_then(Value::as_str).unwrap_or("").to_string();
                let p = data.get("progress").and_then(Value::as_f64).map(|p| p as f32);
                match (&mut self.phase, ev.as_str()) {
                    (Phase::Starting { message, progress }, "backend-status") => {
                        *message = m;
                        if p.is_some() {
                            *progress = p;
                        }
                    }
                    _ => {
                        self.status = m.clone();
                        self.dialogs.install_status = Some((m, p.unwrap_or(0.0)));
                    }
                }
            }
            Msg::Usage(u) => self.usage = u,
            Msg::RunDone(r, t) => exec::run_done(self, r, t),
            Msg::Individual(id, r) => individual::done(self, &id, r),
            Msg::Control(what, r) => exec::control_done(self, what, r),
            Msg::FileChosen(purpose, path) => self.file_chosen(purpose, path),
            Msg::Deps(d) => self.dialogs.installed = Some(d),
            Msg::Installed(r) => dialogs::install_done(self, r),
            Msg::Screenshot(img) => {
                if let Some(p) = self.opts.screenshot.clone() {
                    let [w, h] = img.resolution();
                    let bytes: Vec<u8> = img.pixels().iter().flat_map(|c| c.to_array()).collect();
                    match image::RgbaImage::from_raw(w as u32, h as u32, bytes).map(|i| i.save(&p)) {
                        Some(Ok(())) => {}
                        Some(Err(e)) => eprintln!("chainner-rs: could not save {}: {e}", p.display()),
                        None => eprintln!("chainner-rs: bad screenshot buffer"),
                    }
                    self.quit_confirmed = true;
                    self.ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }
    }

    // ---------------- chain state ----------------

    pub fn recompute_types(&mut self) {
        self.type_state = TypeState::create(&self.chain, &self.types, &self.narrowing);
        self.types_dirty = false;
    }

    /// Records an undo step after an edit.
    pub fn commit(&mut self) {
        self.history.push(&self.chain);
        self.modified = true;
        self.types_dirty = true;
    }

    pub fn commit_keyed(&mut self, key: String) {
        self.history.push_keyed(&self.chain, Some(key));
        self.modified = true;
        self.types_dirty = true;
    }

    pub fn set_chain(&mut self, chain: Chain) {
        self.chain = chain;
        self.narrowing.clear();
        self.output_data.clear();
        self.previews.clear();
        self.history.reset(&self.chain);
        self.editor = editor::EditorState::default();
        if self.chain.viewport.zoom <= 0.0 {
            self.chain.viewport.zoom = 1.0;
        }
        self.types_dirty = true;
    }

    pub fn undo(&mut self) {
        if let Some(c) = self.history.undo() {
            self.restore(c);
        }
    }

    pub fn redo(&mut self) {
        if let Some(c) = self.history.redo() {
            self.restore(c);
        }
    }

    fn restore(&mut self, c: Chain) {
        let vp = self.chain.viewport;
        self.chain = c;
        self.chain.viewport = vp;
        self.modified = true;
        self.types_dirty = true;
    }

    pub fn add_node(&mut self, schema_id: &str, mut at: Point) -> Option<String> {
        let schema = self.schemata.get(schema_id).cloned()?;
        if self.settings.snap_to_grid {
            let g = self.settings.snap_to_grid_amount.max(1) as f64;
            at.x = (at.x / g).round() * g;
            at.y = (at.y / g).round() * g;
        }
        let mut node = crate::chain::Node::new(&schema, at);
        node.selected = true;
        let id = node.id.clone();
        for n in self.chain.nodes.iter_mut() {
            n.selected = false;
        }
        self.chain.nodes.push(node);
        self.commit();
        Some(id)
    }

    pub fn connect(&mut self, src: (String, OutputId), tgt: (String, InputId)) -> bool {
        if self.types_dirty {
            self.recompute_types();
        }
        match crate::typing::can_connect(&self.chain, &self.schemata, &self.type_state, (&src.0, src.1), (&tgt.0, tgt.1)) {
            Ok(()) => {
                self.chain.connect(Edge::new(&src.0, src.1, &tgt.0, tgt.1));
                self.commit();
                true
            }
            Err(m) => {
                self.status = m;
                false
            }
        }
    }

    pub fn selected_ids(&self) -> Vec<String> {
        self.chain.nodes.iter().filter(|n| n.selected).map(|n| n.id.clone()).collect()
    }

    pub fn delete_selection(&mut self) {
        let ids: Vec<String> = self.chain.nodes.iter().filter(|n| n.selected && !n.is_locked).map(|n| n.id.clone()).collect();
        let edges = std::mem::take(&mut self.editor.selected_edges);
        if ids.is_empty() && edges.is_empty() {
            return;
        }
        self.chain.remove_nodes(&ids);
        self.chain.edges.retain(|e| !edges.contains(&e.id));
        self.commit();
    }

    fn sub_chain(&self, ids: &[String]) -> Chain {
        Chain {
            nodes: self.chain.nodes.iter().filter(|n| ids.contains(&n.id)).cloned().collect(),
            edges: self.chain.edges.iter().filter(|e| ids.contains(&e.source) && ids.contains(&e.target)).cloned().collect(),
            viewport: self.chain.viewport,
        }
    }

    pub fn copy_selection(&mut self) {
        let ids = self.selected_ids();
        if ids.is_empty() {
            return;
        }
        let sub = self.sub_chain(&ids);
        self.ctx.copy_text(serde_json::to_string(&sub.content_json()).unwrap_or_default());
        self.clipboard = Some(sub);
    }

    pub fn paste_text(&mut self, text: &str) {
        let parsed = serde_json::from_str::<Value>(text).ok().and_then(|v| {
            let wrapped = serde_json::json!({ "version": CHAIN_VERSION, "content": v, "migration": crate::migrations::CURRENT });
            Chain::parse(&wrapped.to_string(), &self.schemata).ok().map(|l| l.chain)
        });
        if let Some(sub) = parsed.or_else(|| self.clipboard.clone()) {
            let at = self.editor.pointer_scene;
            self.insert_subchain(sub, Some(at), false);
        }
    }

    pub fn duplicate(&mut self, with_input_edges: bool) {
        let ids = self.selected_ids();
        if ids.is_empty() {
            return;
        }
        let sub = self.sub_chain(&ids);
        let extra: Vec<Edge> = if with_input_edges {
            self.chain.edges.iter().filter(|e| ids.contains(&e.target) && !ids.contains(&e.source)).cloned().collect()
        } else {
            vec![]
        };
        let map = self.insert_subchain(sub, None, true);
        for mut e in extra {
            if let Some(t) = map.get(&e.target) {
                e.target = t.clone();
                e.id = uuid::Uuid::new_v4().to_string();
                self.chain.connect(e);
            }
        }
        self.commit();
    }

    /// Inserts copies of nodes with fresh ids; returns old → new ids.
    pub fn insert_subchain(&mut self, sub: Chain, at: Option<Point>, offset: bool) -> HashMap<String, String> {
        let mut map = HashMap::new();
        let (minx, miny) = sub.nodes.iter().fold((f64::INFINITY, f64::INFINITY), |(x, y), n| (x.min(n.position.x), y.min(n.position.y)));
        for n in self.chain.nodes.iter_mut() {
            n.selected = false;
        }
        for mut n in sub.nodes {
            let id = uuid::Uuid::new_v4().to_string();
            map.insert(n.id.clone(), id.clone());
            n.id = id;
            n.selected = true;
            if let Some(p) = at {
                n.position = Point { x: p.x + n.position.x - minx, y: p.y + n.position.y - miny };
            } else if offset {
                n.position.x += 50.0;
                n.position.y += 50.0;
            }
            self.chain.nodes.push(n);
        }
        for mut e in sub.edges {
            if let (Some(s), Some(t)) = (map.get(&e.source), map.get(&e.target)) {
                e.source = s.clone();
                e.target = t.clone();
                e.id = uuid::Uuid::new_v4().to_string();
                self.chain.edges.push(e);
            }
        }
        self.commit();
        map
    }

    // ---------------- files ----------------

    /// Runs `p` now, or after asking about unsaved changes.
    pub fn guarded(&mut self, p: Pending) {
        if !self.modified {
            self.do_pending(p);
            return;
        }
        self.ask(
            "Unsaved changes",
            "The current chain has unsaved changes. Do you want to save them?",
            vec!["Cancel", "Discard", "Save"],
            move |app, i| match i {
                1 => app.do_pending(p),
                2 => {
                    if app.save(false, Some(p.clone())) {
                        app.do_pending(p);
                    }
                }
                _ => {}
            },
        );
    }

    fn do_pending(&mut self, p: Pending) {
        match p {
            Pending::New => {
                self.set_chain(Chain::default());
                self.file = None;
                self.modified = false;
            }
            Pending::Open => self.pick_file(FilePurpose::Open, false, Some(("Chain File", &["chn"])), None),
            Pending::OpenPath(p) => self.open_path(&p),
            Pending::Quit => {
                self.quit_confirmed = true;
                self.ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }

    /// Opens a native file dialog on a worker thread.
    pub fn pick_file(&self, purpose: FilePurpose, save: bool, filter: Option<(&str, &[&str])>, start: Option<PathBuf>) {
        let (tx, ctx) = self.send();
        let filter = filter.map(|(n, e)| (n.to_string(), e.iter().map(|s| s.to_string()).collect::<Vec<_>>()));
        let dir = matches!(purpose, FilePurpose::Input { ref kind, .. } if kind == "directory");
        let name = match &purpose {
            FilePurpose::SaveAs { .. } => Some("chain.chn"),
            FilePurpose::ExportPng => Some("chain.png"),
            _ => None,
        };
        spawn(move || {
            let mut d = rfd::FileDialog::new();
            if let Some((n, e)) = &filter {
                d = d.add_filter(n, e);
            }
            if let Some(s) = start.filter(|p| p.is_dir()) {
                d = d.set_directory(s);
            }
            if let Some(n) = name {
                d = d.set_file_name(n);
            }
            let r = if dir {
                d.pick_folder()
            } else if save {
                d.save_file()
            } else {
                d.pick_file()
            };
            let _ = tx.send(Msg::FileChosen(purpose, r));
            ctx.request_repaint();
        });
    }

    fn file_chosen(&mut self, purpose: FilePurpose, path: Option<PathBuf>) {
        let Some(path) = path else { return };
        match purpose {
            FilePurpose::Open => self.open_path(&path),
            FilePurpose::SaveAs { then } => {
                let mut p = path;
                if p.extension().is_none() {
                    p.set_extension("chn");
                }
                if self.write_chain(&p)
                    && let Some(t) = then
                {
                    self.do_pending(t);
                }
            }
            FilePurpose::ExportPng => {
                self.editor.export_to = Some(path);
                self.ctx.request_repaint();
            }
            FilePurpose::Input { node, input, kind } => {
                let dir = if kind == "directory" { path.clone() } else { path.parent().map(|p| p.to_path_buf()).unwrap_or_default() };
                self.settings.last_directories.insert(kind, Value::String(dir.to_string_lossy().into_owned()));
                self.settings.save(&self.paths);
                if let Some(n) = self.chain.node_mut(&node) {
                    n.input_data.insert(input, Value::String(path.to_string_lossy().into_owned()));
                }
                self.commit();
            }
            FilePurpose::StartupTemplate => {
                self.settings.startup_template = path.to_string_lossy().into_owned();
                self.settings.save(&self.paths);
            }
        }
    }

    pub fn open_path(&mut self, path: &std::path::Path) {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => return self.alert("Unable to open file", &format!("{}: {e}", path.display())),
        };
        match Chain::parse(&text, &self.schemata) {
            Ok(Loaded { chain, tampered_with, missing_nodes }) => {
                self.set_chain(chain);
                self.file = Some(path.to_path_buf());
                self.modified = false;
                self.settings.add_recent(&path.to_string_lossy());
                self.settings.save(&self.paths);
                if tampered_with {
                    self.alert(
                        "File has been modified",
                        "The file has been modified outside of chaiNNer. The modifications may cause chaiNNer to behave unexpectedly or to crash.",
                    );
                }
                if !missing_nodes.is_empty() {
                    let text = missing_nodes_text(&missing_nodes);
                    self.alert("Missing nodes", &text);
                }
            }
            Err(e) => self.alert("Unable to open file", &format!("{}: {e:#}", path.display())),
        }
    }

    /// Saves to the current file; returns false if a save dialog was opened instead.
    pub fn save(&mut self, save_as: bool, then: Option<Pending>) -> bool {
        match (save_as, self.file.clone()) {
            (false, Some(p)) => self.write_chain(&p),
            _ => {
                let start = self.file.as_ref().and_then(|f| f.parent().map(|p| p.to_path_buf()));
                self.pick_file(FilePurpose::SaveAs { then }, true, Some(("Chain File", &["chn"])), start);
                false
            }
        }
    }

    fn write_chain(&mut self, path: &std::path::Path) -> bool {
        self.editor.store_sizes(&mut self.chain);
        let text = self.chain.stringify(CHAIN_VERSION);
        if let Err(e) = std::fs::write(path, text) {
            self.alert("Unable to save", &format!("{}: {e}", path.display()));
            return false;
        }
        self.file = Some(path.to_path_buf());
        self.modified = false;
        self.settings.add_recent(&path.to_string_lossy());
        self.settings.save(&self.paths);
        self.status = format!("Saved {}", path.display());
        true
    }

    pub fn title(&self) -> String {
        let name = self
            .file
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Untitled".into());
        format!("{}{name} - chaiNNer-rs", if self.modified { "*" } else { "" })
    }

    // ---------------- shortcuts ----------------

    fn shortcuts(&mut self, ctx: &egui::Context) {
        let text_focused = ctx.memory(|m| m.focused().is_some()) && ctx.egui_wants_keyboard_input();
        let sc = |m: Modifiers, k: Key| KeyboardShortcut::new(m, k);
        let c = Modifiers::COMMAND;
        let cs = Modifiers::COMMAND | Modifiers::SHIFT;
        let hit = |s: KeyboardShortcut| ctx.input_mut(|i| i.consume_shortcut(&s));
        if hit(sc(c, Key::N)) {
            self.guarded(Pending::New);
        }
        if hit(sc(c, Key::O)) {
            self.guarded(Pending::Open);
        }
        if hit(sc(cs, Key::S)) {
            self.save(true, None);
        } else if hit(sc(c, Key::S)) {
            self.save(false, None);
        }
        if hit(sc(cs, Key::P)) {
            self.editor.export_clipboard = true;
        } else if hit(sc(c, Key::P)) {
            self.pick_file(FilePurpose::ExportPng, true, Some(("PNG Image", &["png"])), None);
        }
        if hit(sc(c, Key::Q)) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if hit(sc(Modifiers::NONE, Key::F5)) {
            exec::run(self);
        }
        if hit(sc(Modifiers::NONE, Key::F6)) {
            exec::pause(self);
        }
        if hit(sc(Modifiers::NONE, Key::F7)) {
            exec::stop(self);
        }
        if hit(sc(Modifiers::NONE, Key::F1)) {
            self.dialogs.open_docs(&self.chain, None);
        }
        if hit(sc(cs, Key::F)) {
            editor::format_chain(self);
        }
        if hit(sc(c, Key::Num0)) {
            self.editor.fit_pending = true;
        }
        for (i, k) in [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5, Key::Num6, Key::Num7, Key::Num8, Key::Num9].into_iter().enumerate() {
            if hit(sc(c, k))
                && let Some(p) = self.settings.recent_files.get(i).cloned()
            {
                self.guarded(Pending::OpenPath(PathBuf::from(p)));
            }
        }
        if text_focused {
            return;
        }
        if hit(sc(cs, Key::Z)) || hit(sc(c, Key::Y)) {
            self.redo();
        } else if hit(sc(c, Key::Z)) {
            self.undo();
        }
        if hit(sc(cs, Key::D)) {
            self.duplicate(true);
        } else if hit(sc(c, Key::D)) {
            self.duplicate(false);
        }
        if hit(sc(c, Key::A)) {
            for n in self.chain.nodes.iter_mut() {
                n.selected = true;
            }
        }
        if hit(sc(Modifiers::NONE, Key::Delete)) || hit(sc(Modifiers::NONE, Key::Backspace)) {
            self.delete_selection();
        }
        // copy/cut/paste arrive as events
        let events = ctx.input(|i| i.events.clone());
        for e in events {
            match e {
                egui::Event::Copy => self.copy_selection(),
                egui::Event::Cut => {
                    self.copy_selection();
                    self.delete_selection();
                }
                egui::Event::Paste(t) => self.paste_text(&t),
                _ => {}
            }
        }
    }
}

/// The package a schema id belongs to (`chainner:pytorch:upscale` → "pytorch").
pub fn schema_package(schema_id: &str) -> &str {
    schema_id.split(':').nth(1).unwrap_or(schema_id)
}

fn missing_nodes_text(ids: &[String]) -> String {
    let mut by_pkg: std::collections::BTreeMap<&str, Vec<&str>> = std::collections::BTreeMap::new();
    for id in ids {
        let v = by_pkg.entry(schema_package(id)).or_default();
        if !v.contains(&id.as_str()) {
            v.push(id);
        }
    }
    let mut text = format!(
        "{} node(s) of this chain are not available in this version of chaiNNer (for example the TensorRT nodes). They stay in the chain, marked with a warning, and the chain can't run until you delete them.\n",
        ids.len()
    );
    for (pkg, nodes) in by_pkg {
        text.push_str(&format!("\n• {pkg}: {}", nodes.iter().map(|n| n.rsplit(':').next().unwrap_or(n)).collect::<Vec<_>>().join(", ")));
    }
    text
}

fn load_all(client: &Client) -> Msg {
    let r = (|| -> Result<Msg, String> {
        let nodes = client.nodes_json().map_err(|e| format!("{e:#}"))?;
        let packages = client.packages(false).map_err(|e| format!("{e:#}"))?;
        let features = client.features().unwrap_or_default();
        Ok(Msg::Loaded { nodes, packages, features })
    })();
    r.unwrap_or_else(Msg::Failed)
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        while let Ok(m) = self.rx.try_recv() {
            self.handle(m);
        }
        // closing with unsaved changes
        if ctx.input(|i| i.viewport().close_requested()) {
            if self.modified && !self.quit_confirmed {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.guarded(Pending::Quit);
            } else {
                self.on_close(&ctx);
            }
        }
        self.watch_backend();
        if self.types_dirty {
            self.recompute_types();
        }
        individual::tick(self);
        ctx.send_viewport_cmd(egui::ViewportCommand::Title(self.title()));
        if matches!(self.phase, Phase::Ready) && self.alerts.is_empty() {
            self.shortcuts(&ctx);
        }

        header::menu_bar(self, ui);
        header::header(self, ui);
        egui::Panel::bottom("status")
            .frame(egui::Frame::new().fill(theme::G900).inner_margin(egui::Margin::symmetric(8, 2)))
            .show(ui, |ui| {
                ui.label(egui::RichText::new(&self.status).small().color(theme::G400));
            });
        match &self.phase {
            Phase::Ready => {
                palette::panel(self, ui);
                egui::CentralPanel::default()
                    .frame(egui::Frame::new().fill(theme::EDITOR_BG))
                    .show(ui, |ui| editor::show(self, ui));
            }
            Phase::Starting { message, progress } => {
                let (m, p) = (message.clone(), *progress);
                egui::CentralPanel::default().show(ui, |ui| splash(ui, &m, p, None));
            }
            Phase::Failed(e) => {
                let e = e.clone();
                egui::CentralPanel::default().show(ui, |ui| splash(ui, "Unable to start the backend", None, Some(&e)));
            }
        }
        dialogs::show(self, &ctx);

        if let Some((t, sent)) = self.screenshot_state {
            // t: when the editor was ready, or when the last run ended
            ctx.request_repaint();
            if t.elapsed().as_millis() > 700 && !self.editor.fitted_once && !self.chain.nodes.is_empty() {
                self.editor.fit_pending = true;
                self.editor.fitted_once = true;
            }
            if self.opts.autorun && t.elapsed().as_millis() > 1200 && !self.exec.autorun_started {
                self.exec.autorun_started = true;
                exec::run(self);
            }
            if self.exec.is_running() {
                self.screenshot_state = Some((std::time::Instant::now(), false));
            } else if !sent && (!self.opts.autorun || self.exec.autorun_started) && t.elapsed().as_millis() > 2500 {
                self.screenshot_state = Some((t, true));
                let (tx, c2) = self.send();
                ctx.request_screenshot(move |img| {
                    let _ = tx.send(Msg::Screenshot(img));
                    c2.request_repaint();
                });
            }
        }
    }

    fn on_exit(&mut self) {
        self.shutdown_backend();
    }
}

impl App {
    fn on_close(&mut self, ctx: &egui::Context) {
        let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
        self.settings.last_window_size.maximized = maximized;
        if !maximized && let Some(r) = ctx.input(|i| i.viewport().inner_rect) {
            self.settings.last_window_size.width = r.width() as i32;
            self.settings.last_window_size.height = r.height() as i32;
        }
        self.settings.save(&self.paths);
    }

    pub fn shutdown_backend(&mut self) {
        if let Some(p) = self.process.take() {
            if let Some(c) = &self.client {
                c.shutdown();
            }
            std::thread::sleep(std::time::Duration::from_millis(300));
            p.kill();
        }
    }
}

fn splash(ui: &mut egui::Ui, message: &str, progress: Option<f32>, error: Option<&str>) {
    ui.vertical_centered(|ui| {
        ui.add_space(ui.available_height() * 0.3);
        ui.label(egui::RichText::new("chaiNNer").size(36.0).strong().color(theme::G100));
        ui.add_space(12.0);
        ui.label(egui::RichText::new(message).color(theme::G300));
        ui.add_space(8.0);
        match error {
            Some(e) => {
                egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                    ui.label(egui::RichText::new(e).monospace().color(theme::RED));
                });
            }
            None => {
                let bar = egui::ProgressBar::new(progress.unwrap_or(0.0)).desired_width(360.0);
                ui.add(if progress.is_none() { bar.animate(true) } else { bar });
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(50));
            }
        }
    });
}
