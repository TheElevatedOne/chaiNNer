//! Menu bar and header: app info, run/pause/stop, system usage, docs,
//! dependency manager and settings.

use super::exec::Status;
use super::{App, FilePurpose, Msg, Pending, exec, theme};
use egui::{Color32, CornerRadius, RichText, Ui, vec2};
use std::path::PathBuf;

pub fn menu_bar(app: &mut App, ui: &mut Ui) {
    egui::Panel::top("menu")
        .frame(egui::Frame::new().fill(theme::G900).inner_margin(egui::Margin::symmetric(6, 2)))
        .show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.add(egui::Button::new("New").shortcut_text("Ctrl+N")).clicked() {
                        app.guarded(Pending::New);
                    }
                    if ui.add(egui::Button::new("Open...").shortcut_text("Ctrl+O")).clicked() {
                        app.guarded(Pending::Open);
                    }
                    ui.menu_button("Open Recent", |ui| {
                        if app.settings.recent_files.is_empty() {
                            ui.label(RichText::new("No entries").color(theme::G500));
                        }
                        for (i, r) in app.settings.recent_files.clone().iter().enumerate() {
                            let b = egui::Button::new(r).shortcut_text(if i < 9 { format!("Ctrl+{}", i + 1) } else { String::new() });
                            if ui.add(b).clicked() {
                                app.guarded(Pending::OpenPath(PathBuf::from(r)));
                            }
                        }
                        ui.separator();
                        if ui.button("Clear Recently Opened").clicked() {
                            app.settings.recent_files.clear();
                            app.settings.save(&app.paths);
                        }
                    });
                    ui.separator();
                    if ui.add(egui::Button::new("Save").shortcut_text("Ctrl+S")).clicked() {
                        app.save(false, None);
                    }
                    if ui.add(egui::Button::new("Save As...").shortcut_text("Ctrl+Shift+S")).clicked() {
                        app.save(true, None);
                    }
                    if ui.add(egui::Button::new("Export viewport as PNG").shortcut_text("Ctrl+P")).clicked() {
                        app.pick_file(FilePurpose::ExportPng, true, Some(("PNG Image", &["png"])), None);
                    }
                    if ui.add(egui::Button::new("Export viewport to clipboard").shortcut_text("Ctrl+Shift+P")).clicked() {
                        app.editor.export_clipboard = true;
                    }
                    ui.separator();
                    if ui.add(egui::Button::new("Quit").shortcut_text("Ctrl+Q")).clicked() {
                        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                });
                ui.menu_button("Edit", |ui| {
                    if ui.add(egui::Button::new("Undo").shortcut_text("Ctrl+Z")).clicked() {
                        app.undo();
                    }
                    if ui.add(egui::Button::new("Redo").shortcut_text("Ctrl+Y")).clicked() {
                        app.redo();
                    }
                    ui.separator();
                    if ui.add(egui::Button::new("Cut").shortcut_text("Ctrl+X")).clicked() {
                        app.copy_selection();
                        app.delete_selection();
                    }
                    if ui.add(egui::Button::new("Copy").shortcut_text("Ctrl+C")).clicked() {
                        app.copy_selection();
                    }
                    if ui.add(egui::Button::new("Paste").shortcut_text("Ctrl+V")).clicked() {
                        if let Some(c) = app.clipboard.clone() {
                            let at = app.editor.pointer_scene;
                            app.insert_subchain(c, Some(at), false);
                        }
                    }
                    if ui.add(egui::Button::new("Delete").shortcut_text("Del")).clicked() {
                        app.delete_selection();
                    }
                    if ui.add(egui::Button::new("Select All").shortcut_text("Ctrl+A")).clicked() {
                        for n in app.chain.nodes.iter_mut() {
                            n.selected = true;
                        }
                    }
                    ui.separator();
                    if ui.add(egui::Button::new("Duplicate").shortcut_text("Ctrl+D")).clicked() {
                        app.duplicate(false);
                    }
                    if ui.add(egui::Button::new("Duplicate with Connections").shortcut_text("Ctrl+Shift+D")).clicked() {
                        app.duplicate(true);
                    }
                    if ui.add(egui::Button::new("Format Chain").shortcut_text("Ctrl+Shift+F")).clicked() {
                        super::editor::format_chain(app);
                    }
                    ui.separator();
                    if ui.button("Settings").clicked() {
                        app.dialogs.settings = true;
                    }
                });
                ui.menu_button("View", |ui| {
                    let r = app.editor.canvas_rect;
                    if ui.button("Zoom In").clicked() {
                        super::editor::zoom_at(app, r, r.center(), 1.2);
                    }
                    if ui.button("Zoom Out").clicked() {
                        super::editor::zoom_at(app, r, r.center(), 1.0 / 1.2);
                    }
                    if ui.add(egui::Button::new("Fit View").shortcut_text("Ctrl+0")).clicked() {
                        app.editor.fit_pending = true;
                    }
                    ui.separator();
                    if ui.button("Reload Nodes").clicked() {
                        app.reload_nodes();
                    }
                });
                ui.menu_button("Run", |ui| {
                    if ui.add(egui::Button::new("Run").shortcut_text("F5")).clicked() {
                        exec::run(app);
                    }
                    if ui.add(egui::Button::new("Pause").shortcut_text("F6")).clicked() {
                        exec::pause(app);
                    }
                    if ui.add(egui::Button::new("Stop").shortcut_text("F7")).clicked() {
                        exec::stop(app);
                    }
                    ui.separator();
                    if ui.button("Manage Dependencies").clicked() {
                        app.dialogs.open_deps(app.client.clone(), app.send());
                    }
                });
                ui.menu_button("Help", |ui| {
                    if ui.add(egui::Button::new("Node Documentation").shortcut_text("F1")).clicked() {
                        app.dialogs.open_docs(&app.chain, None);
                    }
                    for (label, url) in [
                        ("Open chaiNNer's Homepage", "https://chainner.app/"),
                        ("Open chaiNNer's GitHub page", "https://github.com/chaiNNer-org/chaiNNer"),
                        ("Join chaiNNer's Discord server", "https://discord.gg/pzvAKPKyHM"),
                    ] {
                        if ui.button(label).clicked() {
                            ui.ctx().open_url(egui::OpenUrl::new_tab(url));
                        }
                    }
                    ui.separator();
                    if ui.button("Open logs folder").clicked() {
                        let _ = std::fs::create_dir_all(&app.paths.logs);
                        ui.ctx().open_url(egui::OpenUrl::new_tab(format!("file://{}", app.paths.logs.display())));
                    }
                    if ui.button("About").clicked() {
                        app.dialogs.about = true;
                    }
                });
            });
        });
}

fn exec_button(ui: &mut Ui, icon: &str, color: Color32, enabled: bool, tip: &str) -> bool {
    let b = egui::Button::new(RichText::new(icon).size(18.0).color(if enabled { color } else { theme::G600 }))
        .min_size(vec2(40.0, 30.0))
        .fill(theme::G700)
        .corner_radius(CornerRadius::same(6));
    ui.add_enabled(enabled, b).on_hover_text(tip).clicked()
}

pub fn header(app: &mut App, ui: &mut Ui) {
    egui::Panel::top("header")
        .exact_size(52.0)
        .frame(egui::Frame::new().fill(theme::WINDOW_BG).inner_margin(egui::Margin::symmetric(8, 6)))
        .show(ui, |ui| {
            let full = ui.max_rect();
            egui::Frame::new().fill(theme::HEADER_BG).corner_radius(CornerRadius::same(theme::RADIUS)).inner_margin(egui::Margin::symmetric(12, 4)).show(ui, |ui| {
                ui.set_width(full.width() - 24.0);
                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new("⛓").size(20.0).color(theme::BLUE300));
                    ui.label(RichText::new("chaiNNer").size(18.0).strong().color(theme::G100));
                    ui.label(RichText::new(format!("rs {}", super::VERSION)).small().color(theme::G500));

                    let status = app.exec.status;
                    let center = full.center().x;
                    let cur = ui.cursor().left();
                    ui.add_space((center - cur - 70.0).max(8.0));
                    let ready = matches!(app.phase, super::Phase::Ready);
                    if exec_button(ui, "▶", theme::GREEN, ready && matches!(status, Status::Ready | Status::Paused), "Run (F5)") {
                        exec::run(app);
                    }
                    if exec_button(ui, "⏸", theme::YELLOW, status == Status::Running, "Pause (F6)") {
                        exec::pause(app);
                    }
                    if exec_button(ui, "⏹", theme::RED, status != Status::Ready, "Stop (F7)") {
                        exec::stop(app);
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let ib = |ui: &mut Ui, s: &str, tip: &str| ui.add(egui::Button::new(RichText::new(s).size(16.0)).frame(false)).on_hover_text(tip).clicked();
                        if ib(ui, "⚙", "Settings") {
                            app.dialogs.settings = true;
                        }
                        if ib(ui, "📦", "Manage Dependencies") {
                            app.dialogs.open_deps(app.client.clone(), app.send());
                        }
                        if ib(ui, "❓", "Node Documentation (F1)") {
                            app.dialogs.open_docs(&app.chain, None);
                        }
                        ui.add_space(8.0);
                        for u in app.usage.iter().rev() {
                            usage_gauge(ui, &u.label, u.percent as f32);
                        }
                    });
                });
            });
        });
}

/// A small ring gauge like chaiNNer's SystemStats.
fn usage_gauge(ui: &mut Ui, label: &str, percent: f32) {
    let (rect, resp) = ui.allocate_exact_size(vec2(34.0, 34.0), egui::Sense::hover());
    let p = ui.painter();
    let c = rect.center();
    let r = 13.0;
    p.circle_stroke(c, r, egui::Stroke::new(3.0, theme::G700));
    let f = (percent / 100.0).clamp(0.0, 1.0);
    let color = if f > 0.9 { theme::RED } else if f > 0.7 { theme::YELLOW } else { theme::BLUE300 };
    let n = (64.0 * f).ceil() as usize;
    if n > 0 {
        let pts: Vec<egui::Pos2> = (0..=n)
            .map(|i| {
                let a = -std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * f * i as f32 / n as f32;
                c + vec2(a.cos(), a.sin()) * r
            })
            .collect();
        p.add(egui::Shape::line(pts, egui::Stroke::new(3.0, color)));
    }
    p.text(c, egui::Align2::CENTER_CENTER, label, egui::FontId::proportional(8.5), theme::G300);
    resp.on_hover_text(format!("{label}: {percent:.1}%"));
}

/// Polls `/system-usage` every 3 s.
pub fn start_usage_polling(app: &App) {
    let Some(c) = app.client.clone() else { return };
    let (tx, ctx) = app.send();
    std::thread::spawn(move || {
        loop {
            if let Ok(u) = c.system_usage() {
                if tx.send(Msg::Usage(u)).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
            std::thread::sleep(std::time::Duration::from_secs(3));
        }
    });
}
