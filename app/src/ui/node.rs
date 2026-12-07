//! One node in the chain editor (`components/node/*`): header with icon and
//! name in the category colour, input and output rows with typed handles,
//! image previews, and the validity/timer footer.

use super::editor::{Action, EditorState, HandleRef};
use super::inputs::{self, InputEvent};
use super::{App, theme};
use crate::chain::{NOTE_SCHEMA, Node};
use crate::schema::{GroupItem, InputId, NodeSchema};
use crate::typing::{self, pretty};
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Ui, UiBuilder, Vec2, pos2, vec2};
use std::collections::HashMap;

pub const DEFAULT_WIDTH: f32 = 260.0;
const HANDLE_R: f32 = 6.0;
const PAD: f32 = 8.0;

fn input_order(schema: &NodeSchema) -> Vec<InputId> {
    fn flatten(items: &[GroupItem], out: &mut Vec<InputId>) {
        for i in items {
            match i {
                GroupItem::Input(id) => out.push(*id),
                GroupItem::Group(g) => flatten(&g.items, out),
            }
        }
    }
    let mut order = Vec::new();
    flatten(&schema.group_layout, &mut order);
    for i in &schema.inputs {
        if !order.contains(&i.id) {
            order.push(i.id);
        }
    }
    order
}

/// Paints a handle: a circle (square for sequences) split into the type colours.
pub fn paint_handle(p: &egui::Painter, c: Pos2, colors: &[&str], sequence: bool, highlight: Option<bool>, ring: Color32) {
    let n = colors.len().max(1);
    let r = HANDLE_R;
    if sequence {
        let rect = Rect::from_center_size(c, vec2(2.0 * r, 2.0 * r));
        if n == 1 {
            p.rect_filled(rect, CornerRadius::same(2), theme::parse_color(colors[0]));
        } else {
            let w = rect.width() / n as f32;
            for (i, col) in colors.iter().enumerate() {
                let rr = Rect::from_min_size(pos2(rect.left() + w * i as f32, rect.top()), vec2(w, rect.height()));
                p.rect_filled(rr, CornerRadius::ZERO, theme::parse_color(col));
            }
        }
        p.rect_stroke(rect, CornerRadius::same(2), Stroke::new(2.0, ring), StrokeKind::Outside);
    } else {
        if n == 1 {
            p.circle_filled(c, r, theme::parse_color(colors[0]));
        } else {
            for (i, col) in colors.iter().enumerate() {
                let a0 = -std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * i as f32 / n as f32;
                let a1 = -std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * (i + 1) as f32 / n as f32;
                let mut pts = vec![c];
                for k in 0..=12 {
                    let a = a0 + (a1 - a0) * k as f32 / 12.0;
                    pts.push(c + vec2(a.cos(), a.sin()) * r);
                }
                p.add(Shape::convex_polygon(pts, theme::parse_color(col), Stroke::NONE));
            }
        }
        p.circle_stroke(c, r + 1.0, Stroke::new(2.0, ring));
    }
    match highlight {
        Some(true) => {
            p.circle_stroke(c, r + 3.5, Stroke::new(1.5, theme::G100));
        }
        Some(false) => {
            p.circle_filled(c, r + 2.0, Color32::from_black_alpha(150));
        }
        None => {}
    }
}

pub struct Ctx<'a> {
    pub app: &'a App,
    pub lineage: &'a typing::Lineage<'a>,
    pub connecting: Option<&'a HandleRef>,
}

/// Lays out and paints one node; records its handles and rect, and pushes
/// the user's actions.
pub fn show(ui: &mut Ui, cx: &Ctx, ed: &mut EditorState, node: &Node, actions: &mut Vec<Action>) {
    let app = cx.app;
    let Some(schema) = app.schemata.get(&node.schema_id).cloned() else {
        return show_missing(ui, cx, ed, node, actions);
    };
    let category = app.schemata.category(&schema.category);
    let accent = category.map(|c| theme::parse_color(&c.color)).unwrap_or(theme::G500);
    let pos = pos2(node.position.x as f32, node.position.y as f32);
    let width = node.node_width.map(|w| w as f32).unwrap_or(DEFAULT_WIDTH).max(200.0);
    let chain = &app.chain;
    let ts = &app.type_state;
    let inst = ts.functions.get(&node.id);
    let connected: Vec<InputId> = chain.edges.iter().filter(|e| e.target == node.id).map(|e| e.target_input).collect();
    let is_note = node.schema_id == NOTE_SCHEMA;

    let builder = UiBuilder::new()
        .max_rect(Rect::from_min_size(pos, vec2(width, 10_000.0)))
        .id_salt(("node", &node.id))
        .sense(Sense::click_and_drag());
    let mut handle_rows: Vec<(HandleRef, f32, bool)> = Vec::new(); // (handle, y, visible)

    let resp = ui.scope_builder(builder, |ui| {
        let bg_idx = ui.painter().add(Shape::Noop);
        ui.set_width(width);
        ui.spacing_mut().item_spacing = vec2(6.0, 4.0);

        // ---- header ----
        let header_h = 30.0;
        let (hrect, _) = ui.allocate_exact_size(vec2(width, header_h), Sense::hover());
        let title = node.node_name.clone().unwrap_or_else(|| schema.name.clone()).to_uppercase();
        let p = ui.painter();
        let icon_pos = pos2(hrect.left() + PAD + 8.0, hrect.center().y);
        p.text(icon_pos, Align2::CENTER_CENTER, theme::icon(&schema.icon), FontId::proportional(14.0), accent);
        p.text(
            pos2(hrect.center().x + 6.0, hrect.center().y),
            Align2::CENTER_CENTER,
            &title,
            FontId::proportional(12.5),
            theme::G100,
        );
        // collapse toggle
        let tog = Rect::from_center_size(pos2(hrect.right() - PAD - 6.0, hrect.center().y), vec2(16.0, 16.0));
        let tr = ui.interact(tog, ui.scope_id().with("collapse"), Sense::click());
        ui.painter().text(
            tog.center(),
            Align2::CENTER_CENTER,
            if node.is_collapsed { "⏵" } else { "⏷" },
            FontId::proportional(14.0),
            if tr.hovered() { theme::G100 } else { theme::G400 },
        );
        if tr.clicked() {
            actions.push(Action::ToggleCollapse(node.id.clone()));
        }
        ui.painter().line_segment(
            [pos2(hrect.left(), hrect.bottom() - 1.0), pos2(hrect.right(), hrect.bottom() - 1.0)],
            Stroke::new(3.0, accent),
        );

        // ---- body ----
        let stacks = typing::group_stacks(&schema);
        let input_type = |id: InputId| inst.and_then(|i| i.inputs.get(&id).cloned());
        let is_conn = |id: InputId| connected.contains(&id);
        let condcx = typing::CondCtx { schema: &schema, node, stacks: &stacks, input_type: &input_type, connected: &is_conn };
        let mut body_top = ui.cursor().top();
        if !node.is_collapsed {
            ui.add_space(4.0);
            let inner = Rect::from_min_max(pos2(hrect.left() + PAD + 4.0, ui.cursor().top()), pos2(hrect.right() - PAD - 4.0, 10_000.0));
            ui.scope_builder(UiBuilder::new().max_rect(inner), |ui| {
                ui.set_width(inner.width());
                for id in input_order(&schema) {
                    let Some(input) = schema.input(id) else { continue };
                    let visible = typing::input_visible(id, &condcx);
                    if !visible {
                        if input.has_handle {
                            handle_rows.push((HandleRef::Input(node.id.clone(), id), 0.0, false));
                        }
                        continue;
                    }
                    let top = ui.cursor().top();
                    let conn = connected.contains(&id);
                    ui.scope(|ui| {
                        if conn || !inputs::has_widget(input) {
                            let text = if input.optional { format!("{} (optional)", input.label) } else { input.label.clone() };
                            ui.label(RichText::new(text).size(12.0).color(theme::G300));
                        } else if let Some(ev) = inputs::show(ui, input, node.input_data.get(&id)) {
                            actions.push(match ev {
                                InputEvent::Set(v) => Action::SetInput(node.id.clone(), id, Some(v)),
                                InputEvent::Clear => Action::SetInput(node.id.clone(), id, None),
                                InputEvent::Pick => Action::PickFile(node.id.clone(), id),
                            });
                        }
                    })
                    .response
                    .on_hover_text(input.description.clone().unwrap_or_default());
                    let bottom = ui.min_rect().bottom();
                    if input.has_handle {
                        // centre of the first line of the row
                        let y = (top + 10.0).min((top + bottom) / 2.0);
                        handle_rows.push((HandleRef::Input(node.id.clone(), id), y, true));
                    }
                }
                for o in &schema.outputs {
                    let top = ui.cursor().top();
                    let t = inst.and_then(|i| i.outputs.get(&o.id).cloned());
                    ui.allocate_ui_with_layout(vec2(ui.available_width(), 18.0), egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new(&o.label).size(12.0).color(theme::G300));
                        if let Some(t) = &t {
                            let tag = type_tag(t);
                            if !tag.is_empty() {
                                egui::Frame::new()
                                    .fill(theme::TAG_BG)
                                    .corner_radius(CornerRadius::same(4))
                                    .inner_margin(egui::Margin::symmetric(4, 1))
                                    .show(ui, |ui| ui.label(RichText::new(tag).size(10.5).color(theme::TAG_FG)))
                                    .response
                                    .on_hover_text(pretty::pretty(t, true));
                            }
                        }
                        if let Some(v) = app.output_data.get(&node.id).and_then(|d| d.get(o.id.to_string())) {
                            let text = match v {
                                serde_json::Value::String(s) => s.clone(),
                                serde_json::Value::Number(n) => n.to_string(),
                                serde_json::Value::Bool(b) => b.to_string(),
                                _ => String::new(),
                            };
                            if !text.is_empty() {
                                ui.add(egui::Label::new(RichText::new(&text).size(11.0).color(theme::G400)).truncate()).on_hover_text(&text);
                            }
                        }
                    })
                    .response
                    .on_hover_text(o.description.clone().unwrap_or_default());
                    let line_bottom = ui.min_rect().bottom();
                    if o.has_handle {
                        handle_rows.push((HandleRef::Output(node.id.clone(), o.id), (top + line_bottom) / 2.0, true));
                    }
                    if o.kind == "large-image"
                        && let Some(tex) = app.previews.get(&(node.id.clone(), o.id))
                    {
                        let size = tex.resolution_vec2();
                        let w = ui.available_width();
                        let h = (w * size.y / size.x).min(w);
                        let w2 = h * size.x / size.y;
                        ui.vertical_centered(|ui| {
                            ui.add(egui::Image::new((tex.id(), vec2(w2, h))).corner_radius(4));
                        });
                    }
                }
                if is_note && schema.inputs.is_empty() {
                    ui.label("");
                }
            });
            ui.add_space(4.0);
            body_top = ui.cursor().top();
        }

        // ---- footer: validity and timer ----
        let validity = if is_note {
            Ok(())
        } else if let Some(m) = missing_feature(app, &schema) {
            Err(m)
        } else if let Some(e) = ts.evaluation_errors.get(&node.id) {
            Err(e.clone())
        } else {
            typing::check_node_validity(node, &schema, chain, inst, Some(cx.lineage))
        };
        let footer_h = 22.0;
        let (frect, _) = ui.allocate_exact_size(vec2(width, footer_h), Sense::hover());
        let _ = body_top;
        let p = ui.painter().clone();
        let fr = Rect::from_min_max(pos2(frect.left() + 1.0, frect.top()), pos2(frect.right() - 1.0, frect.bottom() - 1.0));
        let (bg, fg) = match &validity {
            Ok(()) => (theme::NODE_FOOTER_BG, theme::G300),
            Err(_) => (theme::RED600, theme::G100),
        };
        p.rect_filled(fr, CornerRadius { nw: 0, ne: 0, sw: theme::RADIUS - 1, se: theme::RADIUS - 1 }, bg);
        let fresp = ui.interact(fr, ui.scope_id().with("footer"), Sense::hover());
        let status_text = match &validity {
            Ok(()) if node.is_disabled => "🚫 Disabled".to_string(),
            Ok(()) if node.is_passthrough => "⏭ Skipped".to_string(),
            Ok(()) => "✔".to_string(),
            Err(_) => "⚠ Invalid".to_string(),
        };
        p.text(pos2(fr.left() + PAD, fr.center().y), Align2::LEFT_CENTER, status_text, FontId::proportional(11.0), fg);
        if let Err(e) = &validity {
            fresp.on_hover_text(e);
        }
        if let Some(t) = app.exec.node_time.get(&node.id) {
            p.text(
                pos2(fr.right() - PAD, fr.center().y),
                Align2::RIGHT_CENTER,
                format!("⏱ {}", fmt_time(*t)),
                FontId::proportional(11.0),
                if matches!(validity, Ok(())) { theme::G500 } else { theme::G100 },
            );
        }
        // progress while running
        if app.exec.node_status.get(&node.id) == Some(&super::exec::NodeStatus::Running) {
            let pr = Rect::from_min_size(pos2(frect.left(), frect.top() - 3.0), vec2(width, 3.0));
            p.rect_filled(pr, CornerRadius::ZERO, theme::G700);
            let f = app.exec.node_progress.get(&node.id).copied().unwrap_or_else(|| {
                let t = ui.input(|i| i.time) as f32;
                (t * 0.8).fract() as f64
            }) as f32;
            p.rect_filled(Rect::from_min_size(pr.min, vec2(width * f, 3.0)), CornerRadius::ZERO, theme::GREEN);
            ui.ctx().request_repaint();
        }

        // ---- frame ----
        let rect = Rect::from_min_size(pos, vec2(width, ui.min_rect().height()));
        let border = if node.selected { Stroke::new(2.0, accent) } else { Stroke::new(1.0, theme::NODE_BORDER) };
        let fill = if node.is_disabled { theme::G800 } else { theme::NODE_BG };
        ui.painter().set(
            bg_idx,
            Shape::Vec(vec![
                Shape::rect_filled(rect.translate(vec2(0.0, 4.0)).expand(2.0), CornerRadius::same(theme::RADIUS + 2), Color32::from_black_alpha(60)),
                Shape::rect_filled(rect, CornerRadius::same(theme::RADIUS), fill),
                Shape::rect_stroke(rect, CornerRadius::same(theme::RADIUS), border, StrokeKind::Outside),
            ]),
        );
        if node.is_disabled {
            ui.painter().rect_filled(rect, CornerRadius::same(theme::RADIUS), Color32::from_black_alpha(90));
        }
        rect
    });
    let rect = resp.inner;
    let r = resp.response;
    ed.node_rects.insert(node.id.clone(), rect);

    // ---- handles ----
    let header_y = rect.top() + 15.0;
    let colors_in = |id: InputId| -> Vec<&'static str> {
        let def = inst.map(|i| i.definition.input_convertible_default(id)).unwrap_or(crate::navi::Type::Any);
        pretty::type_colors(&typing::without_null(&def))
    };
    for (h, y, visible) in handle_rows {
        let visible = visible && !node.is_collapsed;
        let y = if visible { y } else { header_y };
        let (c, colors, seq, conn) = match &h {
            HandleRef::Input(_, id) => {
                let seq = chain.edge_into(&node.id, *id).is_some_and(|e| cx.lineage.output_lineage(&e.source, e.source_output).is_some());
                (pos2(rect.left(), y), colors_in(*id), seq, connected.contains(id))
            }
            HandleRef::Output(_, id) => {
                let t = inst.and_then(|i| i.outputs.get(id));
                let colors = t.map(pretty::type_colors).unwrap_or(vec![pretty::DEFAULT_COLOR]);
                let seq = cx.lineage.output_lineage(&node.id, *id).is_some();
                let conn = chain.edges.iter().any(|e| e.source == node.id && e.source_output == *id);
                (pos2(rect.right(), y), colors, seq, conn)
            }
        };
        ed.handles.insert(h.clone(), c);
        if !visible {
            continue;
        }
        let _ = conn;
        let hr = ui.interact(Rect::from_center_size(c, vec2(18.0, 18.0)), ui.scope_id().with(("handle", &h)), Sense::drag());
        let highlight = cx.connecting.map(|from| super::editor::connection_valid(app, from, &h));
        let ring = if hr.hovered() { theme::G100 } else { theme::NODE_BG };
        paint_handle(ui.painter(), c, &colors, seq, highlight, ring);
        if hr.drag_started() {
            actions.push(Action::BeginConnect(h.clone()));
        }
        if hr.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }
    }

    // ---- interaction on the node body ----
    if r.drag_started_by(egui::PointerButton::Primary) {
        let toggle = ui.input(|i| i.modifiers.command || i.modifiers.shift);
        actions.push(Action::PressNode(node.id.clone(), toggle));
    } else if r.clicked() {
        let toggle = ui.input(|i| i.modifiers.command || i.modifiers.shift);
        actions.push(Action::PressNode(node.id.clone(), toggle));
        actions.push(Action::ClickNode(node.id.clone(), toggle));
    }
    if r.dragged_by(egui::PointerButton::Primary) {
        let d = r.drag_delta();
        if d != Vec2::ZERO {
            actions.push(Action::Move(d));
        }
    }
    if r.drag_stopped() {
        actions.push(Action::MoveEnd);
    }
    let id = node.id.clone();
    let can_skip = app.types.passthrough.contains_key(&schema.schema_id);
    r.context_menu(|ui| {
        let mut act = |ui: &mut Ui, label: &str, a: &'static str| {
            if ui.button(label).clicked() {
                actions.push(Action::Menu(id.clone(), a));
                ui.close();
            }
        };
        act(ui, "Copy", "copy");
        act(ui, "Duplicate", "duplicate");
        ui.separator();
        act(ui, "Reset Inputs", "reset-inputs");
        act(ui, "Reset Connections", "reset-connections");
        act(ui, "Reset All", "reset-all");
        ui.separator();
        act(ui, if node.is_disabled { "Enable" } else { "Disable" }, "toggle-disable");
        if can_skip {
            act(ui, if node.is_passthrough { "Don't Skip" } else { "Skip" }, "toggle-skip");
        }
        act(ui, if node.is_locked { "Unlock" } else { "Lock" }, "toggle-lock");
        act(ui, "Rename...", "rename");
        ui.separator();
        act(ui, "Delete", "delete");
        act(ui, "Open Documentation", "docs");
    });
}

/// A node whose schema the backend doesn't have (package not installed):
/// kept with its data and connections, drawn with a warning.
fn show_missing(ui: &mut Ui, cx: &Ctx, ed: &mut EditorState, node: &Node, actions: &mut Vec<Action>) {
    let app = cx.app;
    let pos = pos2(node.position.x as f32, node.position.y as f32);
    let width = node.node_width.map(|w| w as f32).unwrap_or(DEFAULT_WIDTH).max(200.0);
    let package = super::schema_package(&node.schema_id).to_string();
    let name = node.node_name.clone().unwrap_or_else(|| {
        node.schema_id.rsplit(':').next().unwrap_or(&node.schema_id).replace('_', " ")
    });
    let builder = UiBuilder::new()
        .max_rect(Rect::from_min_size(pos, vec2(width, 10_000.0)))
        .id_salt(("node", &node.id))
        .sense(Sense::click_and_drag());
    let resp = ui.scope_builder(builder, |ui| {
        let bg_idx = ui.painter().add(Shape::Noop);
        ui.set_width(width);
        let (hrect, _) = ui.allocate_exact_size(vec2(width, 30.0), Sense::hover());
        let p = ui.painter();
        p.text(pos2(hrect.left() + PAD + 8.0, hrect.center().y), Align2::CENTER_CENTER, "⚠", FontId::proportional(14.0), theme::YELLOW);
        p.text(hrect.center(), Align2::CENTER_CENTER, name.to_uppercase(), FontId::proportional(12.5), theme::G100);
        p.line_segment([pos2(hrect.left(), hrect.bottom() - 1.0), pos2(hrect.right(), hrect.bottom() - 1.0)], Stroke::new(3.0, theme::YELLOW));
        ui.add_space(6.0);
        let inner = Rect::from_min_max(pos2(hrect.left() + PAD + 4.0, ui.cursor().top()), pos2(hrect.right() - PAD - 4.0, 10_000.0));
        ui.scope_builder(UiBuilder::new().max_rect(inner), |ui| {
            ui.label(RichText::new("This node is not available.").color(theme::YELLOW));
            ui.label(RichText::new(format!("Package: {package}\nNode: {}", node.schema_id)).small().color(theme::G400));
            ui.label(RichText::new("Install the package to use it again. Its settings and connections are kept.").small().color(theme::G400));
            if ui.button("Manage Dependencies").clicked() {
                actions.push(Action::OpenDeps);
            }
        });
        ui.add_space(8.0);
        let rect = Rect::from_min_size(pos, vec2(width, ui.min_rect().height()));
        let border = if node.selected { Stroke::new(2.0, theme::YELLOW) } else { Stroke::new(1.0, theme::YELLOW.gamma_multiply(0.5)) };
        ui.painter().set(
            bg_idx,
            Shape::Vec(vec![
                Shape::rect_filled(rect, CornerRadius::same(theme::RADIUS), theme::NODE_BG),
                Shape::rect_stroke(rect, CornerRadius::same(theme::RADIUS), border, StrokeKind::Outside),
            ]),
        );
        rect
    });
    let rect = resp.inner;
    let r = resp.response;
    ed.node_rects.insert(node.id.clone(), rect);
    // handles where the chain has connections
    let mut ins: Vec<InputId> = app.chain.edges.iter().filter(|e| e.target == node.id).map(|e| e.target_input).collect();
    let mut outs: Vec<u32> = app.chain.edges.iter().filter(|e| e.source == node.id).map(|e| e.source_output).collect();
    ins.sort();
    ins.dedup();
    outs.sort();
    outs.dedup();
    for (k, i) in ins.iter().enumerate() {
        let c = pos2(rect.left(), rect.top() + 48.0 + 16.0 * k as f32);
        ed.handles.insert(HandleRef::Input(node.id.clone(), *i), c);
        paint_handle(ui.painter(), c, &[pretty::DEFAULT_COLOR], false, None, theme::NODE_BG);
    }
    for (k, o) in outs.iter().enumerate() {
        let c = pos2(rect.right(), rect.top() + 48.0 + 16.0 * k as f32);
        ed.handles.insert(HandleRef::Output(node.id.clone(), *o), c);
        paint_handle(ui.painter(), c, &[pretty::DEFAULT_COLOR], false, None, theme::NODE_BG);
    }
    let toggle = ui.input(|i| i.modifiers.command || i.modifiers.shift);
    if r.drag_started_by(egui::PointerButton::Primary) || r.clicked() {
        actions.push(Action::PressNode(node.id.clone(), toggle));
    }
    if r.dragged_by(egui::PointerButton::Primary) && r.drag_delta() != Vec2::ZERO {
        actions.push(Action::Move(r.drag_delta()));
    }
    if r.drag_stopped() {
        actions.push(Action::MoveEnd);
    }
    let id = node.id.clone();
    r.context_menu(|ui| {
        if ui.button("Delete").clicked() {
            actions.push(Action::Menu(id.clone(), "delete"));
            ui.close();
        }
        if ui.button("Manage Dependencies").clicked() {
            actions.push(Action::OpenDeps);
            ui.close();
        }
    });
}

fn fmt_time(t: f64) -> String {
    if t < 1.0 { format!("{:.0} ms", t * 1000.0) } else if t < 60.0 { format!("{t:.2} s") } else { format!("{:.0}m {:.0}s", (t / 60.0).floor(), t % 60.0) }
}

fn missing_feature(app: &App, schema: &NodeSchema) -> Option<String> {
    schema.features.iter().find_map(|f| {
        let st = app.features.iter().find(|s| s.feature_id == *f);
        match st {
            Some(s) if s.enabled => None,
            Some(s) => Some(s.details.clone().unwrap_or_else(|| format!("The feature {f} is not enabled."))),
            None => Some(format!("The feature {f} is not available.")),
        }
    })
}

/// The short type tag next to outputs (`TypeTag.tsx`).
pub fn type_tag(t: &crate::navi::Type) -> String {
    use crate::navi::Type;
    let num = |t: &Type| match *t {
        Type::NumLit(v) => Some(crate::navi::types::format_number(v)),
        _ => None,
    };
    match t {
        Type::Instance(i) => match i.descriptor.name.as_str() {
            "Image" => {
                let mut parts = Vec::new();
                if let (Some(w), Some(h)) = (num(&i.fields[0]), num(&i.fields[1])) {
                    parts.push(format!("{w}x{h}"));
                }
                match num(&i.fields[2]).as_deref() {
                    Some("1") => parts.push("Gray".into()),
                    Some("3") => parts.push("RGB".into()),
                    Some("4") => parts.push("RGBA".into()),
                    _ => {}
                }
                parts.join(" ")
            }
            "PyTorchModel" | "NcnnNetwork" | "OnnxModel" | "TensorRTEngine" => num(&i.fields[0]).map(|s| format!("{s}x")).unwrap_or_default(),
            "Color" => match num(&i.fields[0]).as_deref() {
                Some("1") => "Gray".into(),
                Some("3") => "RGB".into(),
                Some("4") => "RGBA".into(),
                _ => String::new(),
            },
            _ => String::new(),
        },
        Type::NumLit(v) => crate::navi::types::format_number(*v),
        Type::StrLit(s) if s.chars().count() <= 24 => format!("\"{s}\""),
        _ => String::new(),
    }
}

pub type Handles = HashMap<HandleRef, Pos2>;
