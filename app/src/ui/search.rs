//! The pane node search menu (`PaneNodeSearchMenu.tsx`): right click on the
//! pane, or drop a connection on it. From a connection only nodes that can
//! take it are listed, and the new node gets connected.

use super::editor::HandleRef;
use super::{App, theme};
use crate::chain::Point;
use crate::schema::NodeSchema;
use crate::typing::without_null;
use egui::{Id, Key, Pos2, RichText};

pub struct SearchState {
    pub screen: Pos2,
    pub at: Pos2,
    pub from: Option<HandleRef>,
    pub query: String,
    pub selected: usize,
    pub opened: bool,
}

impl SearchState {
    pub fn new(screen: Pos2, at: Pos2, from: Option<HandleRef>) -> Self {
        Self { screen, at, from, query: String::new(), selected: 0, opened: false }
    }
}

/// For a connection from `from`: the matching handle on a new node of `schema`.
fn compatible(app: &App, schema: &NodeSchema, from: &HandleRef) -> Option<HandleRef> {
    let def = app.types.functions.get(&schema.schema_id)?;
    match from {
        HandleRef::Output(node, out) => {
            let t = without_null(app.type_state.functions.get(node)?.outputs.get(out)?);
            schema.inputs.iter().filter(|i| i.has_handle).find(|i| def.can_assign_input(i.id, &t)).map(|i| HandleRef::Input(String::new(), i.id))
        }
        HandleRef::Input(node, input) => {
            let target = app.type_state.functions.get(node)?;
            schema
                .outputs
                .iter()
                .filter(|o| o.has_handle)
                .find(|o| def.output_defaults.get(&o.id).is_some_and(|t| target.definition.can_assign_input(*input, t)))
                .map(|o| HandleRef::Output(String::new(), o.id))
        }
    }
}

pub fn show(app: &mut App, ctx: &egui::Context) {
    let Some(mut st) = app.editor.search.take() else { return };
    let q = st.query.to_lowercase();
    let mut items: Vec<(std::rc::Rc<NodeSchema>, Option<HandleRef>, bool)> = Vec::new();
    for cat in &app.schemata.categories {
        for s in app.schemata.nodes.iter().filter(|s| s.category == cat.id && !s.deprecated) {
            let handle = match &st.from {
                Some(f) => match compatible(app, s, f) {
                    Some(h) => Some(h),
                    None => continue,
                },
                None => None,
            };
            let hay = format!("{} {} {}", s.name, cat.name, s.node_group).to_lowercase();
            if !q.split_whitespace().all(|w| hay.contains(w)) {
                continue;
            }
            let fav = app.settings.favorite_nodes.contains(&s.schema_id);
            items.push((s.clone(), handle, fav));
        }
    }
    items.sort_by_key(|(s, _, fav)| (!fav, !s.name.to_lowercase().starts_with(&q)));
    st.selected = st.selected.min(items.len().saturating_sub(1));

    let mut chosen: Option<usize> = None;
    let mut close = ctx.input(|i| i.key_pressed(Key::Escape));
    if ctx.input(|i| i.key_pressed(Key::ArrowDown)) {
        st.selected = (st.selected + 1).min(items.len().saturating_sub(1));
    }
    if ctx.input(|i| i.key_pressed(Key::ArrowUp)) {
        st.selected = st.selected.saturating_sub(1);
    }
    let area = egui::Area::new(Id::unique("node-search"))
        .order(egui::Order::Foreground)
        .fixed_pos(st.screen)
        .constrain(true)
        .show(ctx, |ui| {
            egui::Frame::popup(ui.style()).fill(theme::G750).show(ui, |ui| {
                ui.set_width(300.0);
                let r = ui.add(egui::TextEdit::singleline(&mut st.query).hint_text("Search...").desired_width(f32::INFINITY));
                if !st.opened {
                    r.request_focus();
                    st.opened = true;
                }
                if r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) && !items.is_empty() {
                    chosen = Some(st.selected);
                }
                if r.changed() {
                    st.selected = 0;
                }
                egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                    if items.is_empty() {
                        ui.label(RichText::new("No compatible nodes").color(theme::G500));
                    }
                    let mut last_cat = String::new();
                    for (i, (s, _, fav)) in items.iter().enumerate() {
                        let cat = if *fav { "Favorites".to_string() } else { app.schemata.category(&s.category).map(|c| c.name.clone()).unwrap_or_default() };
                        if cat != last_cat {
                            ui.label(RichText::new(&cat).small().color(theme::G500));
                            last_cat = cat;
                        }
                        let accent = app.schemata.category(&s.category).map(|c| theme::parse_color(&c.color)).unwrap_or(theme::G400);
                        let resp = ui.selectable_label(i == st.selected, RichText::new(format!("{}  {}", theme::icon(&s.icon), s.name)).color(if i == st.selected { theme::G000 } else { theme::G200 }));
                        ui.painter().rect_filled(egui::Rect::from_min_size(resp.rect.left_top(), egui::vec2(3.0, resp.rect.height())), 1.0, accent);
                        if i == st.selected {
                            resp.scroll_to_me(None);
                        }
                        if resp.clicked() {
                            chosen = Some(i);
                        }
                    }
                });
            });
        });
    if area.response.clicked_elsewhere() && st.opened && !area.response.contains_pointer() && ctx.input(|i| i.pointer.any_pressed()) {
        close = true;
    }
    if let Some(i) = chosen {
        let (s, handle, _) = items[i].clone();
        let at = Point { x: st.at.x as f64, y: st.at.y as f64 };
        if let Some(id) = app.add_node(&s.schema_id, at) {
            app.recompute_types();
            match (&st.from, handle) {
                (Some(HandleRef::Output(n, o)), Some(HandleRef::Input(_, i))) => {
                    app.connect((n.clone(), *o), (id, i));
                }
                (Some(HandleRef::Input(n, i)), Some(HandleRef::Output(_, o))) => {
                    app.connect((id, o), (n.clone(), *i));
                }
                _ => {}
            }
        }
        return;
    }
    if !close {
        app.editor.search = Some(st);
    }
}
