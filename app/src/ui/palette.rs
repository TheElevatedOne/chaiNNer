//! The node selector panel (`NodeSelectorPanel`): search, favourites and the
//! categories with their node groups. Drag a node onto the editor, or double
//! click it to add it in the middle of the view.

use super::{App, theme};
use crate::chain::Point;
use crate::schema::NodeSchema;
use egui::{Color32, CornerRadius, Id, RichText, Sense, Ui, vec2};
use std::rc::Rc;

#[derive(Default)]
pub struct PaletteState {
    pub query: String,
}

enum Act {
    Add(String),
    ToggleFav(String),
    Docs(String),
}

pub fn panel(app: &mut App, ui: &mut Ui) {
    let mut acts = Vec::new();
    egui::Panel::left("node-selector")
        .resizable(true)
        .default_size(270.0)
        .min_size(200.0)
        .frame(egui::Frame::new().fill(theme::SELECTOR_BG).inner_margin(8))
        .show(ui, |ui| {
            ui.add(egui::TextEdit::singleline(&mut app.palette.query).hint_text("🔍 Search...").desired_width(f32::INFINITY));
            ui.add_space(6.0);
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| list(app, ui, &mut acts));
        });
    for a in acts {
        match a {
            Act::Add(id) => {
                let c = app.editor.canvas_rect.center();
                let vp = app.chain.viewport;
                let x = (c.x - app.editor.canvas_rect.left() - vp.x as f32) / vp.zoom as f32 - 130.0;
                let y = (c.y - app.editor.canvas_rect.top() - vp.y as f32) / vp.zoom as f32 - 60.0;
                app.add_node(&id, Point { x: x as f64, y: y as f64 });
            }
            Act::ToggleFav(id) => {
                let f = &mut app.settings.favorite_nodes;
                if let Some(i) = f.iter().position(|x| *x == id) {
                    f.remove(i);
                } else {
                    f.push(id);
                }
                app.settings.save(&app.paths);
            }
            Act::Docs(id) => app.dialogs.open_docs(&app.chain, Some(id)),
        }
    }
}

fn matches(s: &NodeSchema, cat: &str, q: &str) -> bool {
    if q.is_empty() {
        return true;
    }
    let hay = format!("{} {} {} {}", s.name, cat, s.node_group, s.description).to_lowercase();
    q.to_lowercase().split_whitespace().all(|w| hay.contains(w))
}

fn list(app: &App, ui: &mut Ui, acts: &mut Vec<Act>) {
    let q = app.palette.query.trim().to_string();
    let searching = !q.is_empty();
    let schemata = app.schemata.clone();

    let favs: Vec<&Rc<NodeSchema>> = app.settings.favorite_nodes.iter().filter_map(|id| schemata.get(id)).collect();
    if !favs.is_empty() && !searching {
        section(ui, "fav", "★", "Favorites", theme::YELLOW, true, |ui| {
            for s in favs {
                repr(app, ui, s, acts);
            }
        });
    }
    for cat in &schemata.categories {
        let groups: Vec<(&crate::schema::NodeGroup, Vec<&Rc<NodeSchema>>)> = cat
            .groups
            .iter()
            .map(|g| {
                let mut nodes: Vec<&Rc<NodeSchema>> = schemata.nodes.iter().filter(|n| n.node_group == g.id && !n.deprecated && matches(n, &cat.name, &q)).collect();
                nodes.sort_by_key(|n| (g.order.iter().position(|o| *o == n.schema_id).unwrap_or(usize::MAX), n.name.to_lowercase()));
                (g, nodes)
            })
            .filter(|(_, n)| !n.is_empty())
            .collect();
        let missing = schemata.categories_missing_nodes.contains(&cat.id);
        if groups.is_empty() && (searching || !missing) {
            continue;
        }
        let accent = theme::parse_color(&cat.color);
        section(ui, &cat.id, theme::icon(&cat.icon), &cat.name, accent, searching, |ui| {
            for (g, nodes) in &groups {
                ui.label(RichText::new(&g.name).small().color(theme::G500));
                for s in nodes {
                    repr(app, ui, s, acts);
                }
            }
            if missing && !searching {
                ui.label(
                    RichText::new(cat.install_hint.clone().unwrap_or_else(|| "Some nodes of this category are not available. Install the missing dependencies in the dependency manager.".into()))
                        .small()
                        .color(theme::G400),
                );
            }
        });
    }
}

fn section(ui: &mut Ui, id: &str, icon: &str, title: &str, accent: Color32, open: bool, body: impl FnOnce(&mut Ui)) {
    let id = Id::unique(("cat", id));
    let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, false);
    if open {
        state.set_open(true);
    }
    state
        .show_header(ui, |ui| {
            ui.label(RichText::new(icon).color(accent).size(15.0));
            ui.label(RichText::new(title).strong().color(theme::G200));
        })
        .body(|ui| body(ui));
}

fn repr(app: &App, ui: &mut Ui, s: &Rc<NodeSchema>, acts: &mut Vec<Act>) {
    let accent = app.schemata.category(&s.category).map(|c| theme::parse_color(&c.color)).unwrap_or(theme::G500);
    let id = Id::unique(("repr", &s.schema_id));
    let desired = vec2(ui.available_width(), 26.0);
    let resp = ui
        .dnd_drag_source(id, s.schema_id.clone(), |ui| {
            let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
            let hovered = ui.rect_contains_pointer(rect);
            let p = ui.painter();
            p.rect_filled(rect, CornerRadius::same(6), if hovered { theme::SELECTOR_HOVER } else { theme::SELECTOR_NODE_BG });
            p.rect_filled(egui::Rect::from_min_size(rect.min, vec2(26.0, rect.height())), CornerRadius { nw: 6, sw: 6, ne: 0, se: 0 }, accent.gamma_multiply(0.85));
            p.text(egui::pos2(rect.left() + 13.0, rect.center().y), egui::Align2::CENTER_CENTER, theme::icon(&s.icon), egui::FontId::proportional(13.0), theme::G900);
            let star = if app.settings.favorite_nodes.contains(&s.schema_id) { " ★" } else { "" };
            p.text(
                egui::pos2(rect.left() + 34.0, rect.center().y),
                egui::Align2::LEFT_CENTER,
                format!("{}{star}", s.name),
                egui::FontId::proportional(13.0),
                theme::G200,
            );
        })
        .response;
    let resp = ui.interact(resp.rect, id.with("click"), Sense::click());
    let first = s.description.split("\n\n").next().unwrap_or("").to_string();
    let resp = resp.on_hover_text(format!("{}\n\n{first}", s.name));
    if resp.double_clicked() {
        acts.push(Act::Add(s.schema_id.clone()));
    }
    let fav = app.settings.favorite_nodes.contains(&s.schema_id);
    resp.context_menu(|ui| {
        if ui.button(if fav { "Remove from Favorites" } else { "Add to Favorites" }).clicked() {
            acts.push(Act::ToggleFav(s.schema_id.clone()));
            ui.close();
        }
        if ui.button("Open Documentation").clicked() {
            acts.push(Act::Docs(s.schema_id.clone()));
            ui.close();
        }
    });
    ui.add_space(2.0);
}
