//! The chain editor: an infinite pannable/zoomable canvas (like Blender's node
//! editor or ReactFlow). Nodes are laid out in a transformed egui layer, edges
//! are bezier curves painted below them.

use super::node::{self, DEFAULT_WIDTH};
use super::{App, FilePurpose, Msg, search, theme};
use crate::chain::{Chain, Edge, Point};
use crate::schema::{InputId, OutputId};
use egui::emath::TSTransform;
use egui::{Color32, CornerRadius, Id, LayerId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, UiBuilder, Vec2, pos2, vec2};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

pub const MIN_ZOOM: f32 = 0.125;
pub const MAX_ZOOM: f32 = 4.0;
const CONNECTION_RADIUS: f32 = 22.0;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum HandleRef {
    Output(String, OutputId),
    Input(String, InputId),
}

impl HandleRef {
    pub fn node(&self) -> &str {
        match self {
            HandleRef::Output(n, _) | HandleRef::Input(n, _) => n,
        }
    }
}

#[derive(Clone)]
enum Drag {
    Connect { from: HandleRef },
    Select { start: Pos2, additive: bool },
    Moving,
}

/// What nodes asked for this frame (applied after drawing).
pub enum Action {
    PressNode(String, bool),
    ClickNode(String, bool),
    Move(Vec2),
    MoveEnd,
    SetInput(String, InputId, Option<serde_json::Value>),
    PickFile(String, InputId),
    BeginConnect(HandleRef),
    ToggleCollapse(String),
    Menu(String, &'static str),
    OpenDeps,
}

pub struct EditorState {
    pub handles: HashMap<HandleRef, Pos2>,
    pub node_rects: HashMap<String, Rect>,
    drag: Option<Drag>,
    pub selected_edges: HashSet<String>,
    pub search: Option<search::SearchState>,
    pub fit_pending: bool,
    pub fitted_once: bool,
    pub pointer_scene: Point,
    pub export_to: Option<PathBuf>,
    pub export_clipboard: bool,
    pub canvas_rect: Rect,
    pub rename: Option<(String, String)>,
}

impl Default for EditorState {
    fn default() -> Self {
        Self {
            handles: HashMap::new(),
            node_rects: HashMap::new(),
            drag: None,
            selected_edges: HashSet::new(),
            search: None,
            fit_pending: false,
            fitted_once: false,
            pointer_scene: Point::default(),
            export_to: None,
            export_clipboard: false,
            canvas_rect: Rect::NOTHING,
            rename: None,
        }
    }
}

impl EditorState {
    pub fn store_sizes(&self, chain: &mut Chain) {
        for n in chain.nodes.iter_mut() {
            if let Some(r) = self.node_rects.get(&n.id) {
                n.width = Some(r.width() as f64);
                n.height = Some(r.height() as f64);
            }
        }
    }
}

fn transform(app: &App, rect: Rect) -> TSTransform {
    let vp = app.chain.viewport;
    TSTransform::new(rect.min.to_vec2() + vec2(vp.x as f32, vp.y as f32), vp.zoom as f32)
}

fn set_transform(app: &mut App, rect: Rect, t: TSTransform) {
    let o = t.translation - rect.min.to_vec2();
    app.chain.viewport.x = o.x as f64;
    app.chain.viewport.y = o.y as f64;
    app.chain.viewport.zoom = t.scaling as f64;
}

/// ReactFlow's bezier edge path.
fn control_offset(d: f32) -> f32 {
    if d >= 0.0 { 0.5 * d } else { 0.25 * 25.0 * (-d).sqrt() }
}

pub fn bezier(s: Pos2, t: Pos2) -> [Pos2; 4] {
    [s, pos2(s.x + control_offset(t.x - s.x), s.y), pos2(t.x - control_offset(t.x - s.x), t.y), t]
}

fn sample(b: &[Pos2; 4], n: usize) -> Vec<Pos2> {
    (0..=n)
        .map(|i| {
            let t = i as f32 / n as f32;
            let u = 1.0 - t;
            let p = b[0].to_vec2() * (u * u * u) + b[1].to_vec2() * (3.0 * u * u * t) + b[2].to_vec2() * (3.0 * u * t * t) + b[3].to_vec2() * (t * t * t);
            p.to_pos2()
        })
        .collect()
}

pub fn connection_valid(app: &App, from: &HandleRef, to: &HandleRef) -> bool {
    let (src, tgt) = match (from, to) {
        (HandleRef::Output(sn, so), HandleRef::Input(tn, ti)) | (HandleRef::Input(tn, ti), HandleRef::Output(sn, so)) => ((sn.as_str(), *so), (tn.as_str(), *ti)),
        _ => return false,
    };
    crate::typing::can_connect(&app.chain, &app.schemata, &app.type_state, src, tgt).is_ok()
}

fn edge_color(app: &App, e: &Edge) -> Color32 {
    let c = app
        .type_state
        .functions
        .get(&e.source)
        .and_then(|f| f.outputs.get(&e.source_output))
        .map(|t| crate::typing::pretty::type_colors(t)[0])
        .unwrap_or(crate::typing::pretty::DEFAULT_COLOR);
    theme::parse_color(c)
}

pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let rect = ui.max_rect();
    let ctx = ui.ctx().clone();
    app.editor.canvas_rect = rect;
    let bg = ui.interact(rect, Id::unique("chain-pane"), Sense::click_and_drag());

    // fit view (needs node sizes from the last frame)
    if app.editor.fit_pending {
        if app.chain.nodes.is_empty() {
            app.editor.fit_pending = false;
        } else if app.chain.nodes.iter().all(|n| app.editor.node_rects.contains_key(&n.id)) {
            fit_view(app, rect);
            app.editor.fit_pending = false;
        } else {
            ctx.request_repaint();
        }
    }

    let mut t = transform(app, rect);
    let pointer = ctx.input(|i| i.pointer.latest_pos());
    let over_canvas = pointer.is_some_and(|p| rect.contains(p)) && ctx.layer_id_at(pointer.unwrap()).is_none_or(|l| l.order == egui::Order::Background || l.order == egui::Order::Middle);
    if let Some(p) = pointer {
        let s = t.inverse() * p;
        app.editor.pointer_scene = Point { x: s.x as f64, y: s.y as f64 };
    }

    // ---- zoom (wheel / pinch) and pan (middle drag, touchpad) ----
    if over_canvas && app.editor.search.is_none() && !ctx.any_popup_open() {
        let (zoom, scroll, cmd) = ctx.input(|i| (i.zoom_delta(), i.smooth_scroll_delta, i.modifiers.command));
        let mut factor = zoom;
        let mut pan = Vec2::ZERO;
        if scroll != Vec2::ZERO {
            if scroll.x != 0.0 && !cmd {
                pan = scroll; // touchpad two-finger scroll pans
            } else {
                factor *= (scroll.y * 0.0025).exp();
            }
        }
        if factor != 1.0
            && let Some(p) = pointer
        {
            let new = (t.scaling * factor).clamp(MIN_ZOOM, MAX_ZOOM);
            let f = new / t.scaling;
            t = TSTransform::from_translation(p.to_vec2()) * TSTransform::from_scaling(f) * TSTransform::from_translation(-p.to_vec2()) * t;
            t.scaling = new;
        }
        t.translation += pan;
    }
    if bg.dragged_by(egui::PointerButton::Middle) || (bg.dragged_by(egui::PointerButton::Primary) && app.editor.drag.is_none()) {
        t.translation += bg.drag_delta();
    }
    set_transform(app, rect, t);

    // ---- background: dot grid ----
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::ZERO, theme::EDITOR_BG);
    let gap = 16.0 * t.scaling;
    if gap >= 8.0 {
        let r = (t.scaling * 1.0).clamp(0.6, 1.6);
        let ox = (t.translation.x - rect.left()).rem_euclid(gap);
        let oy = (t.translation.y - rect.top()).rem_euclid(gap);
        let mut shapes = Vec::new();
        let mut x = rect.left() + ox;
        while x < rect.right() {
            let mut y = rect.top() + oy;
            while y < rect.bottom() {
                shapes.push(Shape::circle_filled(pos2(x, y), r, theme::DOTS));
                y += gap;
            }
            x += gap;
        }
        painter.extend(shapes);
    }

    // ---- scene layer with nodes and edges ----
    let layer = LayerId::new(ui.layer_id().order, Id::unique("chain-scene"));
    ctx.set_sublayer(ui.layer_id(), layer);
    ctx.set_transform_layer(layer, t);
    let mut sui = ui.new_child(UiBuilder::new().layer_id(layer).max_rect(Rect::from_min_size(Pos2::ZERO, Vec2::splat(1e6))));
    sui.set_clip_rect(t.inverse() * rect);
    let edges_idx = sui.painter().add(Shape::Noop);

    let mut ed = std::mem::take(&mut app.editor);
    ed.handles.clear();
    let mut actions = Vec::new();
    {
        let lineage = crate::typing::Lineage::new(&app.chain, &app.schemata);
        let connecting = match &ed.drag {
            Some(Drag::Connect { from }) => Some(from.clone()),
            _ => None,
        };
        let cx = node::Ctx { app, lineage: &lineage, connecting: connecting.as_ref() };
        let mut order: Vec<usize> = (0..app.chain.nodes.len()).collect();
        order.sort_by_key(|&i| app.chain.nodes[i].selected);
        let view = t.inverse() * rect;
        for i in order {
            let n = &app.chain.nodes[i];
            // skip nodes far outside the view (cheap culling with last frame's size)
            if let Some(r) = ed.node_rects.get(&n.id) {
                let r = Rect::from_min_size(pos2(n.position.x as f32, n.position.y as f32), r.size());
                if !view.expand(200.0).intersects(r) && ed.drag.is_none() {
                    // keep handles for edges
                    keep_offscreen_handles(app, &mut ed, n, r);
                    continue;
                }
            }
            node::show(&mut sui, &cx, &mut ed, n, &mut actions);
        }
    }

    // ---- edges ----
    let running = app.exec.is_running() && app.settings.animate_chain;
    let time = ctx.input(|i| i.time) as f32;
    let mut edge_shapes = Vec::new();
    for e in &app.chain.edges {
        let (Some(&s), Some(&tg)) = (
            ed.handles.get(&HandleRef::Output(e.source.clone(), e.source_output)),
            ed.handles.get(&HandleRef::Input(e.target.clone(), e.target_input)),
        ) else {
            continue;
        };
        let pts = sample(&bezier(s, tg), 48);
        let color = edge_color(app, e);
        let selected = ed.selected_edges.contains(&e.id);
        let width = if selected { 4.0 } else { 2.0 };
        if selected {
            edge_shapes.push(Shape::line(pts.clone(), Stroke::new(width + 3.0, color.gamma_multiply(0.35))));
        }
        let active = running && (app.exec.active_nodes.contains(&e.source) || app.exec.active_nodes.contains(&e.target));
        if active {
            edge_shapes.push(Shape::line(pts.clone(), Stroke::new(width, color.gamma_multiply(0.35))));
            edge_shapes.extend(Shape::dashed_line_with_offset(&pts, Stroke::new(width, color), &[10.0], &[6.0], -(time * 40.0) % 16.0));
            ctx.request_repaint();
        } else {
            edge_shapes.push(Shape::line(pts, Stroke::new(width, color)));
        }
    }
    // connection being dragged
    if let Some(Drag::Connect { from }) = &ed.drag
        && let (Some(&h), Some(p)) = (ed.handles.get(from), pointer)
    {
        let p = t.inverse() * p;
        let b = match from {
            HandleRef::Output(..) => bezier(h, p),
            HandleRef::Input(..) => bezier(p, h),
        };
        edge_shapes.push(Shape::line(sample(&b, 32), Stroke::new(2.0, theme::G300)));
    }
    sui.painter().set(edges_idx, Shape::Vec(edge_shapes));
    app.editor = ed;

    apply_actions(app, actions);

    // ---- pane interaction ----
    let shift = ctx.input(|i| i.modifiers.shift);
    if bg.drag_started_by(egui::PointerButton::Primary) && shift && app.editor.drag.is_none() {
        if let Some(p) = bg.interact_pointer_pos() {
            app.editor.drag = Some(Drag::Select { start: t.inverse() * p, additive: true });
        }
    }
    if let Some(Drag::Select { start, additive }) = app.editor.drag.clone()
        && let Some(p) = pointer
    {
        let end = t.inverse() * p;
        let sel = Rect::from_two_pos(start, end);
        let sp = ui.painter_at(rect);
        sp.rect(t * sel, CornerRadius::ZERO, theme::BLUE.gamma_multiply(0.12), Stroke::new(1.0, theme::BLUE300), StrokeKind::Inside);
        if !ctx.input(|i| i.pointer.primary_down()) {
            for n in app.chain.nodes.iter_mut() {
                let r = app.editor.node_rects.get(&n.id).copied().unwrap_or(Rect::from_min_size(Pos2::ZERO, vec2(DEFAULT_WIDTH, 100.0)));
                let r = Rect::from_min_size(pos2(n.position.x as f32, n.position.y as f32), r.size());
                if sel.intersects(r) {
                    n.selected = true;
                } else if !additive {
                    n.selected = false;
                }
            }
            app.editor.drag = None;
        }
    }
    if bg.clicked() {
        let edge = pointer.and_then(|p| edge_at(app, t.inverse() * p, 6.0 / t.scaling));
        for n in app.chain.nodes.iter_mut() {
            n.selected = false;
        }
        app.editor.selected_edges.clear();
        if let Some(e) = edge {
            app.editor.selected_edges.insert(e);
        }
        app.editor.search = None;
    }
    if bg.secondary_clicked()
        && let Some(p) = pointer
    {
        app.editor.search = Some(search::SearchState::new(p, t.inverse() * p, None));
    }
    // releasing a connection
    if let Some(Drag::Connect { from }) = app.editor.drag.clone()
        && !ctx.input(|i| i.pointer.primary_down())
    {
        app.editor.drag = None;
        if let Some(p) = pointer {
            let sp = t.inverse() * p;
            let want_input = matches!(from, HandleRef::Output(..));
            let target = app
                .editor
                .handles
                .iter()
                .filter(|(h, _)| matches!(h, HandleRef::Input(..)) == want_input && h.node() != from.node())
                .map(|(h, q)| (h.clone(), q.distance(sp)))
                .filter(|(_, d)| *d <= CONNECTION_RADIUS / t.scaling.min(1.0))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|x| x.0);
            match (target, &from) {
                (Some(HandleRef::Input(tn, ti)), HandleRef::Output(sn, so)) => {
                    app.connect((sn.clone(), *so), (tn, ti));
                }
                (Some(HandleRef::Output(sn, so)), HandleRef::Input(tn, ti)) => {
                    app.connect((sn, so), (tn.clone(), *ti));
                }
                _ if rect.contains(p) => app.editor.search = Some(search::SearchState::new(p, sp, Some(from))),
                _ => {}
            }
        }
    }
    if matches!(app.editor.drag, Some(Drag::Connect { .. })) {
        ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
        ctx.request_repaint();
    }

    // ---- drops: nodes from the selector, files from the OS ----
    if let Some(p) = pointer
        && rect.contains(p)
        && ctx.input(|i| i.pointer.any_released())
        && let Some(id) = egui::DragAndDrop::take_payload::<String>(&ctx)
    {
        let at = t.inverse() * p;
        app.add_node(&id, Point { x: at.x as f64, y: at.y as f64 });
    }
    let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
    if !dropped.is_empty() {
        let at = app.editor.pointer_scene;
        drop_files(app, &dropped, at);
    }

    search::show(app, &ctx);
    controls(app, &ctx, rect);
    export(app, &ctx, rect);
}

fn keep_offscreen_handles(app: &App, ed: &mut EditorState, n: &crate::chain::Node, r: Rect) {
    for e in &app.chain.edges {
        if e.source == n.id {
            ed.handles.insert(HandleRef::Output(n.id.clone(), e.source_output), pos2(r.right(), r.top() + 15.0));
        }
        if e.target == n.id {
            ed.handles.insert(HandleRef::Input(n.id.clone(), e.target_input), pos2(r.left(), r.top() + 15.0));
        }
    }
    ed.node_rects.insert(n.id.clone(), r);
}

fn edge_at(app: &App, p: Pos2, tol: f32) -> Option<String> {
    let mut best: Option<(f32, String)> = None;
    for e in &app.chain.edges {
        let (Some(&s), Some(&t)) = (
            app.editor.handles.get(&HandleRef::Output(e.source.clone(), e.source_output)),
            app.editor.handles.get(&HandleRef::Input(e.target.clone(), e.target_input)),
        ) else {
            continue;
        };
        for q in sample(&bezier(s, t), 48) {
            let d = q.distance(p);
            if d < tol && best.as_ref().is_none_or(|b| d < b.0) {
                best = Some((d, e.id.clone()));
            }
        }
    }
    best.map(|b| b.1)
}

fn apply_actions(app: &mut App, actions: Vec<Action>) {
    for a in actions {
        match a {
            Action::PressNode(id, toggle) => {
                let was = app.chain.node(&id).is_some_and(|n| n.selected);
                for n in app.chain.nodes.iter_mut() {
                    if n.id == id {
                        n.selected = if toggle { !was } else { true };
                    } else if !toggle && !was {
                        n.selected = false;
                    }
                }
                app.editor.selected_edges.clear();
                app.editor.search = None;
            }
            Action::ClickNode(id, toggle) => {
                if !toggle {
                    for n in app.chain.nodes.iter_mut() {
                        n.selected = n.id == id;
                    }
                }
            }
            Action::Move(d) => {
                app.editor.drag = Some(Drag::Moving);
                for n in app.chain.nodes.iter_mut().filter(|n| n.selected && !n.is_locked) {
                    n.position.x += d.x as f64;
                    n.position.y += d.y as f64;
                }
            }
            Action::MoveEnd => {
                if matches!(app.editor.drag, Some(Drag::Moving)) {
                    app.editor.drag = None;
                    if app.settings.snap_to_grid {
                        let g = app.settings.snap_to_grid_amount.max(1) as f64;
                        for n in app.chain.nodes.iter_mut().filter(|n| n.selected && !n.is_locked) {
                            n.position.x = (n.position.x / g).round() * g;
                            n.position.y = (n.position.y / g).round() * g;
                        }
                    }
                    app.commit();
                }
            }
            Action::SetInput(node, input, v) => {
                if let Some(n) = app.chain.node_mut(&node) {
                    match v {
                        Some(v) => {
                            n.input_data.insert(input, v);
                        }
                        None => {
                            n.input_data.remove(&input);
                        }
                    }
                }
                app.commit_keyed(format!("{node}:{input}"));
            }
            Action::PickFile(node, input) => {
                let Some(schema) = app.chain.node(&node).and_then(|n| app.schemata.get(&n.schema_id)).cloned() else { continue };
                let Some(i) = schema.input(input) else { continue };
                let kind = if i.kind == "directory" { "directory".to_string() } else { i.file_kind.clone().unwrap_or_else(|| "file".into()) };
                let current = app.chain.node(&node).and_then(|n| n.input_data.get(&input)).and_then(|v| v.as_str()).map(PathBuf::from);
                let start = current
                    .and_then(|p| if p.is_dir() { Some(p) } else { p.parent().map(|x| x.to_path_buf()) })
                    .or_else(|| app.settings.last_directories.get(&kind).and_then(|v| v.as_str()).map(PathBuf::from));
                let exts: Vec<String> = i.filetypes.iter().map(|t| t.trim_start_matches('.').to_string()).collect();
                let ext_refs: Vec<&str> = exts.iter().map(String::as_str).collect();
                let label = i.label.clone();
                let filter = (i.kind != "directory" && !exts.is_empty()).then_some((label.as_str(), ext_refs.as_slice()));
                app.pick_file(FilePurpose::Input { node, input, kind }, false, filter, start);
            }
            Action::BeginConnect(h) => {
                // dragging a connected input picks up its edge
                let from = if let HandleRef::Input(n, i) = &h
                    && let Some(e) = app.chain.edge_into(n, *i).cloned()
                {
                    app.chain.edges.retain(|x| x.id != e.id);
                    app.commit();
                    HandleRef::Output(e.source, e.source_output)
                } else {
                    h
                };
                app.editor.drag = Some(Drag::Connect { from });
            }
            Action::ToggleCollapse(id) => {
                if let Some(n) = app.chain.node_mut(&id) {
                    n.is_collapsed = !n.is_collapsed;
                }
                app.commit();
            }
            Action::Menu(id, what) => node_menu(app, &id, what),
            Action::OpenDeps => {
                let (c, send) = (app.client.clone(), app.send());
                app.dialogs.open_deps(c, send);
            }
        }
    }
}

fn node_menu(app: &mut App, id: &str, what: &str) {
    match what {
        "copy" | "duplicate" => {
            for n in app.chain.nodes.iter_mut() {
                n.selected = n.id == id;
            }
            if what == "copy" {
                app.copy_selection();
            } else {
                app.duplicate(false);
            }
        }
        "delete" => {
            app.chain.remove_nodes(&[id.to_string()]);
            app.commit();
        }
        "docs" => {
            let sid = app.chain.node(id).map(|n| n.schema_id.clone());
            app.dialogs.open_docs(&app.chain, sid);
        }
        "rename" => {
            let name = app
                .chain
                .node(id)
                .map(|n| n.node_name.clone().unwrap_or_else(|| app.schemata.get(&n.schema_id).map(|s| s.name.clone()).unwrap_or_default()))
                .unwrap_or_default();
            app.editor.rename = Some((id.to_string(), name));
        }
        _ => {
            let Some(schema) = app.chain.node(id).and_then(|n| app.schemata.get(&n.schema_id)).cloned() else { return };
            if matches!(what, "reset-connections" | "reset-all") {
                app.chain.edges.retain(|e| e.target != id);
            }
            let Some(n) = app.chain.node_mut(id) else { return };
            match what {
                "reset-inputs" | "reset-all" => {
                    n.input_data = schema.inputs.iter().filter_map(|i| Some((i.id, i.default_value()?))).collect();
                }
                "toggle-disable" => n.is_disabled = !n.is_disabled,
                "toggle-skip" => n.is_passthrough = !n.is_passthrough,
                "toggle-lock" => n.is_locked = !n.is_locked,
                _ => {}
            }
            app.commit();
        }
    }
}

pub fn fit_view(app: &mut App, rect: Rect) {
    let mut b: Option<Rect> = None;
    for n in &app.chain.nodes {
        let size = app.editor.node_rects.get(&n.id).map(|r| r.size()).unwrap_or(vec2(DEFAULT_WIDTH, 100.0));
        let r = Rect::from_min_size(pos2(n.position.x as f32, n.position.y as f32), size);
        b = Some(b.map_or(r, |o| o.union(r)));
    }
    let Some(b) = b else { return };
    let pad = 0.9;
    let zoom = ((rect.width() * pad) / b.width()).min((rect.height() * pad) / b.height()).clamp(MIN_ZOOM, 1.5);
    let t = TSTransform::new(rect.center().to_vec2() - b.center().to_vec2() * zoom, zoom);
    set_transform(app, rect, t);
}

/// Lays the chain out left to right by dependency depth (Format Chain).
pub fn format_chain(app: &mut App) {
    let sizes: HashMap<String, Vec2> = app.editor.node_rects.iter().map(|(k, r)| (k.clone(), r.size())).collect();
    let chain = &mut app.chain;
    let mut depth: HashMap<String, usize> = HashMap::new();
    for _ in 0..=chain.nodes.len() {
        let mut changed = false;
        for e in &chain.edges {
            let d = depth.get(&e.source).copied().unwrap_or(0) + 1;
            if depth.get(&e.target).copied().unwrap_or(0) < d {
                depth.insert(e.target.clone(), d);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let max_depth = depth.values().copied().max().unwrap_or(0);
    let mut columns: Vec<Vec<usize>> = vec![Vec::new(); max_depth + 1];
    for (i, n) in chain.nodes.iter().enumerate() {
        columns[depth.get(&n.id).copied().unwrap_or(0)].push(i);
    }
    let (ox, oy) = chain.nodes.iter().fold((f64::INFINITY, f64::INFINITY), |(x, y), n| (x.min(n.position.x), y.min(n.position.y)));
    let mut x = if ox.is_finite() { ox } else { 0.0 };
    for col in columns.iter_mut() {
        col.sort_by(|a, b| chain.nodes[*a].position.y.total_cmp(&chain.nodes[*b].position.y));
        let mut y = if oy.is_finite() { oy } else { 0.0 };
        let mut width: f64 = 0.0;
        for &i in col.iter() {
            let s = sizes.get(&chain.nodes[i].id).copied().unwrap_or(vec2(DEFAULT_WIDTH, 100.0));
            chain.nodes[i].position = Point { x, y };
            y += s.y as f64 + 40.0;
            width = width.max(s.x as f64);
        }
        x += width + 80.0;
    }
    app.commit();
}

/// `.chn` opens; other files create the node whose primary file input takes them.
pub fn drop_files(app: &mut App, paths: &[PathBuf], at: Point) {
    for (k, p) in paths.iter().enumerate() {
        let ext = p.extension().map(|e| format!(".{}", e.to_string_lossy().to_lowercase())).unwrap_or_default();
        if ext == ".chn" {
            app.guarded(super::Pending::OpenPath(p.clone()));
            return;
        }
        let target = app.schemata.nodes.iter().find_map(|s| {
            s.inputs
                .iter()
                .find(|i| i.kind == "file" && i.primary_input && i.filetypes.iter().any(|t| t.eq_ignore_ascii_case(&ext)))
                .map(|i| (s.schema_id.clone(), i.id))
        });
        match target {
            Some((sid, iid)) => {
                let pos = Point { x: at.x + 30.0 * k as f64, y: at.y + 30.0 * k as f64 };
                if let Some(nid) = app.add_node(&sid, pos)
                    && let Some(n) = app.chain.node_mut(&nid)
                {
                    n.input_data.insert(iid, serde_json::Value::String(p.to_string_lossy().into_owned()));
                }
            }
            None => app.status = format!("No node can load {ext} files"),
        }
    }
}

fn controls(app: &mut App, ctx: &egui::Context, rect: Rect) {
    egui::Area::new(Id::unique("canvas-controls"))
        .order(egui::Order::Foreground)
        .fixed_pos(pos2(rect.left() + 10.0, rect.bottom() - 10.0))
        .pivot(egui::Align2::LEFT_BOTTOM)
        .show(ctx, |ui| {
            egui::Frame::new().fill(theme::CONTROLS_BG).corner_radius(CornerRadius::same(6)).inner_margin(4).show(ui, |ui| {
                ui.vertical(|ui| {
                    let b = |ui: &mut egui::Ui, s: &str, tip: &str| ui.add_sized([26.0, 24.0], egui::Button::new(s).frame(false)).on_hover_text(tip).clicked();
                    let c = rect.center();
                    if b(ui, "➕", "Zoom in") {
                        zoom_at(app, rect, c, 1.2);
                    }
                    if b(ui, "➖", "Zoom out") {
                        zoom_at(app, rect, c, 1.0 / 1.2);
                    }
                    if b(ui, "⛶", "Fit view (Ctrl+0)") {
                        app.editor.fit_pending = true;
                    }
                    if b(ui, "📷", "Export viewport as PNG (Ctrl+P)") {
                        app.pick_file(FilePurpose::ExportPng, true, Some(("PNG Image", &["png"])), None);
                    }
                });
            });
            ui.label(egui::RichText::new(format!("{:.0}%", app.chain.viewport.zoom * 100.0)).small().color(theme::G500));
        });
}

pub fn zoom_at(app: &mut App, rect: Rect, p: Pos2, factor: f32) {
    let t = transform(app, rect);
    let new = (t.scaling * factor).clamp(MIN_ZOOM, MAX_ZOOM);
    let f = new / t.scaling;
    let mut t = TSTransform::from_translation(p.to_vec2()) * TSTransform::from_scaling(f) * TSTransform::from_translation(-p.to_vec2()) * t;
    t.scaling = new;
    set_transform(app, rect, t);
}

/// Viewport export: screenshot of the next frame, cropped to the editor.
fn export(app: &mut App, ctx: &egui::Context, rect: Rect) {
    let to_file = app.editor.export_to.take();
    let to_clip = std::mem::take(&mut app.editor.export_clipboard);
    if to_file.is_none() && !to_clip {
        return;
    }
    let ppp = ctx.pixels_per_point();
    let (tx, c2) = app.send();
    ctx.request_screenshot(move |img| {
        let crop = img.region(&rect, Some(ppp));
        if to_clip {
            c2.copy_image(crop);
            let _ = tx.send(Msg::Splash("Viewport copied to the clipboard".into(), None));
        } else if let Some(p) = to_file {
            let [w, h] = crop.resolution();
            let bytes: Vec<u8> = crop.pixels().iter().flat_map(|c| c.to_array()).collect();
            let r = image::RgbaImage::from_raw(w as u32, h as u32, bytes).map(|i| i.save(&p));
            if !matches!(r, Some(Ok(()))) {
                eprintln!("chainner-rs: export to {} failed", p.display());
            }
        }
        c2.request_repaint();
    });
}
