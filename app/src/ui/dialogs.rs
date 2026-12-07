//! Modal dialogs: alerts, rename, settings, dependency manager, node docs, about.

use super::{App, FilePurpose, Msg, theme};
use crate::backend::client::Client;
use crate::chain::Chain;
use crate::schema::Setting;
use egui::{Id, RichText, Ui};
use serde_json::{Map, Value};
use std::sync::mpsc::Sender;

#[derive(Default)]
pub struct Dialogs {
    pub settings: bool,
    pub settings_tab: usize,
    pub about: bool,
    pub docs: Option<DocsState>,
    pub deps: bool,
    pub installed: Option<Map<String, Value>>,
    pub install_status: Option<(String, f32)>,
    pub installing: Option<String>,
}

pub struct DocsState {
    pub selected: Option<String>,
    pub query: String,
}

impl Dialogs {
    pub fn open_docs(&mut self, chain: &Chain, schema: Option<String>) {
        let selected = schema.or_else(|| chain.nodes.iter().find(|n| n.selected).map(|n| n.schema_id.clone()));
        self.docs = Some(DocsState { selected, query: String::new() });
    }

    pub fn open_deps(&mut self, client: Option<Client>, (tx, ctx): (Sender<Msg>, egui::Context)) {
        self.deps = true;
        self.installed = None;
        refresh_installed(client, tx, ctx);
    }
}

fn refresh_installed(client: Option<Client>, tx: Sender<Msg>, ctx: egui::Context) {
    let Some(c) = client else { return };
    std::thread::spawn(move || {
        if let Ok(d) = c.installed_dependencies() {
            let _ = tx.send(Msg::Deps(d));
            ctx.request_repaint();
        }
    });
}

fn modal_frame() -> egui::Frame {
    egui::Frame::new().fill(theme::G800).stroke(egui::Stroke::new(1.0, theme::G700)).corner_radius(theme::RADIUS).inner_margin(18)
}

pub fn show(app: &mut App, ctx: &egui::Context) {
    alerts(app, ctx);
    rename(app, ctx);
    if app.dialogs.settings {
        settings(app, ctx);
    }
    if app.dialogs.deps {
        deps(app, ctx);
    }
    if app.dialogs.docs.is_some() {
        docs(app, ctx);
    }
    if app.dialogs.about {
        about(app, ctx);
    }
}

fn alerts(app: &mut App, ctx: &egui::Context) {
    if app.alerts.is_empty() {
        return;
    }
    let mut answer = None;
    let a = &app.alerts[0];
    let resp = egui::Modal::new(Id::unique("alert")).frame(modal_frame()).show(ctx, |ui| {
        ui.set_max_width(520.0);
        ui.label(RichText::new(&a.title).heading().color(theme::G100));
        ui.add_space(8.0);
        egui::ScrollArea::vertical().max_height(400.0).show(ui, |ui| {
            ui.add(egui::Label::new(RichText::new(&a.text).color(theme::G300)).selectable(true));
        });
        ui.add_space(12.0);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            for (i, b) in a.buttons.iter().enumerate().rev() {
                let btn = egui::Button::new(*b).min_size(egui::vec2(72.0, 26.0));
                let btn = if i + 1 == a.buttons.len() { btn.fill(theme::BLUE) } else { btn };
                if ui.add(btn).clicked() {
                    answer = Some(i);
                }
            }
        });
        if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            answer = Some(a.buttons.len() - 1);
        }
    });
    if resp.should_close() && answer.is_none() {
        answer = Some(0);
    }
    if let Some(i) = answer {
        let a = app.alerts.remove(0);
        if let Some(f) = a.on_answer {
            f(app, i);
        }
    }
}

fn rename(app: &mut App, ctx: &egui::Context) {
    let Some((id, mut name)) = app.editor.rename.take() else { return };
    let mut done = None;
    let resp = egui::Modal::new(Id::unique("rename")).frame(modal_frame()).show(ctx, |ui| {
        ui.label(RichText::new("Rename node").heading());
        let r = ui.text_edit_singleline(&mut name);
        r.request_focus();
        if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            done = Some(true);
        }
        ui.horizontal(|ui| {
            if ui.button("Cancel").clicked() {
                done = Some(false);
            }
            if ui.button("OK").clicked() {
                done = Some(true);
            }
        });
    });
    match done {
        Some(true) => {
            if let Some(n) = app.chain.node_mut(&id) {
                n.node_name = (!name.trim().is_empty()).then(|| name.trim().to_string());
            }
            app.commit();
        }
        Some(false) => {}
        None if resp.should_close() => {}
        None => app.editor.rename = Some((id, name)),
    }
}

fn row(ui: &mut Ui, label: &str, desc: &str, add: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.set_width(ui.available_width() - 180.0);
            ui.label(RichText::new(label).color(theme::G100));
            if !desc.is_empty() {
                ui.label(RichText::new(desc).small().color(theme::G400));
            }
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), add);
    });
    ui.add_space(6.0);
}

fn settings(app: &mut App, ctx: &egui::Context) {
    let mut open = true;
    let mut changed = false;
    egui::Window::new("Settings")
        .open(&mut open)
        .collapsible(false)
        .pivot(egui::Align2::CENTER_CENTER)
        .default_pos(ctx.content_rect().center())
        .default_size([640.0, 480.0])
        .frame(modal_frame())
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                for (i, t) in ["Appearance", "Environment", "Python", "Advanced"].iter().enumerate() {
                    ui.selectable_value(&mut app.dialogs.settings_tab, i, *t);
                }
            });
            ui.separator();
            egui::ScrollArea::vertical().show(ui, |ui| {
                let s = &mut app.settings;
                match app.dialogs.settings_tab {
                    0 => {
                        row(ui, "Chain animation", "Enable animations that show the processing state of the chain.", |ui| changed |= ui.checkbox(&mut s.animate_chain, "").changed());
                        row(ui, "Snap to grid", "Enable node grid snapping.", |ui| changed |= ui.checkbox(&mut s.snap_to_grid, "").changed());
                        row(ui, "Snap to grid amount", "The amount to snap the grid to.", |ui| {
                            changed |= ui.add(egui::DragValue::new(&mut s.snap_to_grid_amount).range(1..=45)).changed()
                        });
                        row(ui, "Viewport PNG export padding", "The padding for the viewport PNG export.", |ui| {
                            changed |= ui.add(egui::DragValue::new(&mut s.viewport_export_padding).range(0..=200)).changed()
                        });
                    }
                    1 => {
                        let mut pick = false;
                        row(ui, "Startup Template", "Set a chain template to use by default when chaiNNer starts up.", |ui| {
                            if ui.button("Clear").clicked() {
                                s.startup_template.clear();
                                changed = true;
                            }
                            if ui.button("Select Chain").clicked() {
                                pick = true;
                            }
                            ui.label(RichText::new(if s.startup_template.is_empty() { "None" } else { &s.startup_template }).small());
                        });
                        if pick {
                            app.pick_file(FilePurpose::StartupTemplate, false, Some(("Chain File", &["chn"])), None);
                        }
                        let dir = app.paths.config.clone();
                        row(ui, "Settings directory", &dir.to_string_lossy(), |ui| {
                            if ui.button("Open").clicked() {
                                ui.ctx().open_url(egui::OpenUrl::new_tab(format!("file://{}", dir.display())));
                            }
                        });
                    }
                    2 => {
                        let s = &mut app.settings;
                        row(ui, "Use system Python (requires restart)", "Use system Python for chaiNNer's processing instead of the bundled Python (not recommended).", |ui| {
                            changed |= ui.checkbox(&mut s.use_system_python, "").changed()
                        });
                        row(ui, "System Python location (optional)", "Path to the Python executable to use.", |ui| {
                            changed |= ui.add(egui::TextEdit::singleline(&mut s.system_python_location).hint_text("python3").desired_width(170.0)).changed()
                        });
                        if let Some(p) = &app.process {
                            ui.label(RichText::new(format!("Python {} ({})", p.python.version, p.python.python)).small().color(theme::G400));
                        }
                        let packages = app.packages.clone();
                        for pkg in packages.iter().filter(|p| !p.settings.is_empty()) {
                            ui.add_space(8.0);
                            let title = if pkg.id == "chaiNNer_standard" { "Batch processing" } else { pkg.name.as_str() };
                            ui.label(RichText::new(title).strong().color(theme::G100));
                            ui.separator();
                            for st in &pkg.settings {
                                changed |= package_setting(ui, app, &pkg.id, st);
                            }
                        }
                    }
                    _ => {
                        let s = &mut app.settings;
                        row(ui, "Enable experimental features", "Enable experimental features to try them out before they are finalized.", |ui| {
                            changed |= ui.checkbox(&mut s.experimental_features, "").changed()
                        });
                    }
                }
            });
        });
    if changed {
        app.settings.save(&app.paths);
    }
    app.dialogs.settings = open;
}

fn package_setting(ui: &mut Ui, app: &mut App, pid: &str, s: &Setting) -> bool {
    let current = app.settings.package_settings.get(pid).and_then(|o| o.get(&s.key)).cloned().unwrap_or_else(|| s.default.clone());
    let mut new: Option<Value> = None;
    row(ui, &s.label, &s.description, |ui| {
        ui.add_enabled_ui(!s.disabled, |ui| match s.ty.as_str() {
            "toggle" => {
                let mut b = current.as_bool().unwrap_or(false);
                if ui.checkbox(&mut b, "").changed() {
                    new = Some(Value::Bool(b));
                }
            }
            "dropdown" => {
                let cur = s.options.iter().find(|o| Some(o.value.as_str()) == current.as_str()).map(|o| o.label.clone()).unwrap_or_default();
                egui::ComboBox::from_id_salt(("pkgset", pid, &s.key)).selected_text(cur).width(170.0).show_ui(ui, |ui| {
                    for o in &s.options {
                        if ui.selectable_label(Some(o.value.as_str()) == current.as_str(), &o.label).clicked() {
                            new = Some(Value::String(o.value.clone()));
                        }
                    }
                });
            }
            "number" => {
                let mut v = current.as_f64().unwrap_or(0.0);
                let int = s.min.is_none_or(|m| m.fract() == 0.0) && s.max.is_none_or(|m| m.fract() == 0.0);
                let mut drag = egui::DragValue::new(&mut v).range(s.min.unwrap_or(0.0)..=s.max.unwrap_or(1e9));
                if int {
                    drag = drag.fixed_decimals(0).speed(0.1);
                }
                if ui.add(drag).changed() {
                    new = Some(crate::chain::js_num(v));
                }
            }
            _ => {
                let mut t = current.as_str().unwrap_or("").to_string();
                if ui.add(egui::TextEdit::singleline(&mut t).desired_width(170.0)).changed() {
                    new = Some(Value::String(t));
                }
            }
        });
    });
    if let Some(v) = new {
        let e = app.settings.package_settings.entry(pid.to_string()).or_insert_with(|| Value::Object(Map::new()));
        if let Some(o) = e.as_object_mut() {
            o.insert(s.key.clone(), v);
        }
        return true;
    }
    false
}

fn human_size(bytes: f64) -> String {
    let mb = bytes / 1_000_000.0;
    if mb >= 1000.0 { format!("{:.1} GB", mb / 1000.0) } else { format!("{mb:.0} MB") }
}

fn deps(app: &mut App, ctx: &egui::Context) {
    let mut open = true;
    let mut action: Option<(String, bool)> = None;
    egui::Window::new("Dependency Manager")
        .open(&mut open)
        .collapsible(false)
        .pivot(egui::Align2::CENTER_CENTER)
        .default_pos(ctx.content_rect().center())
        .default_size([720.0, 540.0])
        .frame(modal_frame())
        .show(ctx, |ui| {
            if let Some(p) = &app.process {
                ui.label(RichText::new(format!("Python {} · {}", p.python.version, p.python.python)).small().color(theme::G400));
            }
            let gpu = crate::gpu_env::summary();
            if !gpu.is_empty() {
                ui.label(RichText::new(gpu).color(theme::G200));
            }
            if let Some(name) = &app.dialogs.installing {
                let (m, p) = app.dialogs.install_status.clone().unwrap_or_default();
                ui.label(format!("Working on {name}..."));
                ui.add(egui::ProgressBar::new(p).text(m).animate(true));
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
            }
            ui.separator();
            let Some(installed) = app.dialogs.installed.clone() else {
                ui.spinner();
                return;
            };
            egui::ScrollArea::vertical().show(ui, |ui| {
                for pkg in app.packages.iter().filter(|p| !p.dependencies.is_empty()) {
                    let missing: Vec<_> = pkg.dependencies.iter().filter(|d| installed.get(&d.pypi_name).and_then(Value::as_str) != Some(d.version.as_str())).collect();
                    let none = pkg.dependencies.iter().all(|d| !installed.contains_key(&d.pypi_name));
                    let size: f64 = missing.iter().map(|d| d.size_estimate).sum();
                    egui::Frame::new().fill(theme::G750).corner_radius(theme::RADIUS).inner_margin(10).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(theme::icon(&pkg.icon)).size(18.0).color(theme::parse_color(&pkg.color)));
                            ui.label(RichText::new(&pkg.name).strong().size(15.0).color(theme::G100));
                            let (state, color) = if none {
                                ("Not installed", theme::G400)
                            } else if missing.is_empty() {
                                ("Installed", theme::GREEN)
                            } else {
                                ("Update available", theme::YELLOW)
                            };
                            ui.label(RichText::new(state).small().color(color));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let busy = app.dialogs.installing.is_some();
                                let label = if missing.is_empty() { "Uninstall".to_string() } else if none { format!("Install ({})", human_size(size)) } else { format!("Update ({})", human_size(size)) };
                                let r = ui.add_enabled(!busy && !pkg.disabled, egui::Button::new(label));
                                let r = match &pkg.disabled_reason {
                                    Some(why) => r.on_disabled_hover_text(why),
                                    None => r,
                                };
                                if r.clicked() {
                                    action = Some((pkg.id.clone(), missing.is_empty()));
                                }
                            });
                        });
                        ui.label(RichText::new(&pkg.description).color(theme::G400));
                        let deps: Vec<String> = pkg
                            .dependencies
                            .iter()
                            .map(|d| match installed.get(&d.pypi_name).and_then(Value::as_str) {
                                Some(v) if v == d.version => format!("{} {v}", d.display_name),
                                Some(v) => format!("{} {v} → {}", d.display_name, d.version),
                                None => format!("{} {} (missing)", d.display_name, d.version),
                            })
                            .collect();
                        ui.label(RichText::new(deps.join(" · ")).small().color(theme::G500));
                        for f in &pkg.features {
                            let st = app.features.iter().find(|s| s.feature_id == f.id);
                            let ok = st.is_some_and(|s| s.enabled);
                            ui.label(
                                RichText::new(format!("{} {}: {}", if ok { "✔" } else { "✖" }, f.name, st.and_then(|s| s.details.clone()).unwrap_or_else(|| f.description.clone())))
                                    .small()
                                    .color(if ok { theme::G300 } else { theme::G500 }),
                            );
                        }
                    });
                    ui.add_space(6.0);
                }
            });
        });
    app.dialogs.deps = open;
    if let Some((id, uninstall)) = action {
        let name = app.packages.iter().find(|p| p.id == id).map(|p| p.name.clone()).unwrap_or_default();
        if uninstall {
            app.ask("Uninstall", &format!("Are you sure you want to uninstall {name}?"), vec!["Cancel", "Uninstall"], move |app, i| {
                if i == 1 {
                    install(app, id, name, true);
                }
            });
        } else {
            install(app, id, name, false);
        }
    }
}

fn install(app: &mut App, id: String, name: String, uninstall: bool) {
    let Some(c) = app.client.clone() else { return };
    app.dialogs.installing = Some(name);
    app.dialogs.install_status = Some((if uninstall { "Uninstalling..." } else { "Installing..." }.into(), 0.0));
    let (tx, ctx) = app.send();
    std::thread::spawn(move || {
        let ids = vec![id];
        let r = if uninstall { c.uninstall_packages(&ids) } else { c.install_packages(&ids) };
        let _ = tx.send(Msg::Installed(r.map(|_| ()).map_err(|e| format!("{e:#}"))));
        ctx.request_repaint();
    });
}

pub fn install_done(app: &mut App, r: Result<(), String>) {
    app.dialogs.installing = None;
    app.dialogs.install_status = None;
    match r {
        Ok(()) => {
            app.status = "Dependencies updated".into();
            app.reload_nodes();
            let (tx, ctx) = app.send();
            refresh_installed(app.client.clone(), tx, ctx);
        }
        Err(e) => app.alert("Error", &e),
    }
}

fn docs(app: &mut App, ctx: &egui::Context) {
    let mut open = true;
    let schemata = app.schemata.clone();
    let Some(st) = app.dialogs.docs.as_mut() else { return };
    egui::Window::new("Node Documentation")
        .open(&mut open)
        .collapsible(false)
        .pivot(egui::Align2::CENTER_CENTER)
        .default_pos(ctx.content_rect().center())
        .default_size([900.0, 600.0])
        .frame(modal_frame())
        .show(ctx, |ui| {
            egui::Panel::left("docs-list").resizable(true).default_size(240.0).show(ui, |ui| {
                ui.add(egui::TextEdit::singleline(&mut st.query).hint_text("🔍 Search...").desired_width(f32::INFINITY));
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let q = st.query.to_lowercase();
                    for cat in &schemata.categories {
                        let nodes: Vec<_> = schemata
                            .nodes
                            .iter()
                            .filter(|n| n.category == cat.id && !n.deprecated)
                            .filter(|n| q.is_empty() || format!("{} {} {}", n.name, cat.name, n.description).to_lowercase().contains(&q))
                            .collect();
                        if nodes.is_empty() {
                            continue;
                        }
                        ui.label(RichText::new(&cat.name).small().color(theme::parse_color(&cat.color)));
                        for n in nodes {
                            if ui.selectable_label(st.selected.as_deref() == Some(&n.schema_id), format!("{}  {}", theme::icon(&n.icon), n.name)).clicked() {
                                st.selected = Some(n.schema_id.clone());
                            }
                        }
                    }
                });
            });
            egui::CentralPanel::default().show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let Some(s) = st.selected.as_ref().and_then(|id| schemata.get(id)) else {
                        ui.label("Select a node.");
                        return;
                    };
                    let cat = schemata.category(&s.category);
                    ui.label(RichText::new(format!("{}  {}", theme::icon(&s.icon), s.name)).heading().color(cat.map(|c| theme::parse_color(&c.color)).unwrap_or(theme::G100)));
                    ui.label(RichText::new(format!("{} · {}", cat.map(|c| c.name.as_str()).unwrap_or(""), s.schema_id)).small().color(theme::G500));
                    ui.add_space(8.0);
                    ui.label(&s.description);
                    if !s.inputs.is_empty() {
                        ui.add_space(10.0);
                        ui.label(RichText::new("Inputs").strong().color(theme::G100));
                        for i in &s.inputs {
                            let mut t = format!("• {}{}", i.label, if i.optional { " (optional)" } else { "" });
                            if let Some(d) = &i.description {
                                t.push_str(&format!(": {d}"));
                            }
                            ui.label(t);
                            if !i.options.is_empty() {
                                ui.label(RichText::new(format!("    Options: {}", i.options.iter().map(|o| o.option.as_str()).collect::<Vec<_>>().join(", "))).small().color(theme::G400));
                            }
                            if i.kind == "file" && !i.filetypes.is_empty() {
                                ui.label(RichText::new(format!("    Supported: {}", i.filetypes.join(", "))).small().color(theme::G400));
                            }
                        }
                    }
                    if !s.outputs.is_empty() {
                        ui.add_space(10.0);
                        ui.label(RichText::new("Outputs").strong().color(theme::G100));
                        for o in &s.outputs {
                            ui.label(match &o.description {
                                Some(d) => format!("• {}: {d}", o.label),
                                None => format!("• {}", o.label),
                            });
                        }
                    }
                    let also: Vec<_> = s.see_also.iter().filter_map(|x| schemata.get(x)).collect();
                    if !also.is_empty() {
                        ui.add_space(10.0);
                        ui.label(RichText::new("See also").strong().color(theme::G100));
                        ui.horizontal_wrapped(|ui| {
                            for n in also {
                                if ui.link(&n.name).clicked() {
                                    st.selected = Some(n.schema_id.clone());
                                }
                            }
                        });
                    }
                });
            });
        });
    if !open {
        app.dialogs.docs = None;
    }
}

fn about(app: &mut App, ctx: &egui::Context) {
    let mut open = true;
    egui::Window::new("About").open(&mut open).collapsible(false).pivot(egui::Align2::CENTER_CENTER).default_pos(ctx.content_rect().center()).resizable(false).frame(modal_frame()).show(ctx, |ui| {
        ui.label(RichText::new("chaiNNer-rs").heading().color(theme::G100));
        ui.label(format!("Version {}", super::VERSION));
        ui.add_space(8.0);
        ui.label("A node-based image processing and AI upscaling GUI.\nRust front-end (egui) for the chaiNNer Python backend.");
        ui.add_space(8.0);
        ui.label(RichText::new(format!(
            "Based on chaiNNer by the chaiNNer-org contributors (GPL-3.0).\nType system: port of Navi (MIT).\nChains are saved in chaiNNer {} format.",
            super::CHAIN_VERSION
        ))
        .small()
        .color(theme::G400));
    });
    app.dialogs.about = open;
}
