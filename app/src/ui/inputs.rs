//! Input widgets per input kind (`components/inputs/*`), drawn inside nodes.

use super::theme;
use crate::schema::Input;
use egui::{Color32, RichText, Ui};
use serde_json::{Value, json};

/// What an input widget did this frame.
pub enum InputEvent {
    Set(Value),
    Clear,
    Pick,
}

fn label(ui: &mut Ui, input: &Input) {
    let text = if input.optional { format!("{} (optional)", input.label) } else { input.label.clone() };
    ui.label(RichText::new(text).size(12.0).color(theme::G300));
}

fn fmt_num(v: f64, precision: u32, hide_zeros: bool) -> String {
    let s = format!("{v:.*}", precision as usize);
    if hide_zeros && s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

fn round_to(v: f64, precision: u32) -> f64 {
    let p = 10f64.powi(precision as i32);
    (v * p).round() / p
}

/// Parses `ColorJson` (stored as a JSON string) into RGBA.
pub fn parse_color(v: &Value) -> Option<[f32; 4]> {
    let c: Value = match v {
        Value::String(s) => serde_json::from_str(s).ok()?,
        o => o.clone(),
    };
    let vals: Vec<f32> = c.get("values")?.as_array()?.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect();
    match c.get("kind")?.as_str()? {
        "grayscale" => Some([vals[0], vals[0], vals[0], 1.0]),
        "rgb" => Some([vals[0], vals[1], vals[2], 1.0]),
        "rgba" => Some([vals[0], vals[1], vals[2], vals[3]]),
        _ => None,
    }
}

fn color_json(c: [f32; 4], channels: &[u32]) -> Value {
    let r = |x: f32| (x as f64 * 1e4).round() / 1e4;
    let want = |n: u32| channels.is_empty() || channels.contains(&n);
    let j = if want(4) && (c[3] < 1.0 || !want(3)) {
        json!({"kind": "rgba", "values": [r(c[0]), r(c[1]), r(c[2]), r(c[3])]})
    } else if want(3) {
        json!({"kind": "rgb", "values": [r(c[0]), r(c[1]), r(c[2])]})
    } else {
        json!({"kind": "grayscale", "values": [r(0.3 * c[0] + 0.5 * c[1] + 0.2 * c[2])]})
    };
    Value::String(j.to_string())
}

/// Draws the widget of an unconnected input. `value` is the stored value.
pub fn show(ui: &mut Ui, input: &Input, value: Option<&Value>) -> Option<InputEvent> {
    let mut ev = None;
    match (input.kind.as_str(), input.preferred_style.as_deref()) {
        ("number", _) => {
            ui.horizontal(|ui| {
                label(ui, input);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let mut v = value.or(input.def.as_ref()).and_then(Value::as_f64).unwrap_or(0.0);
                    let min = input.min.unwrap_or(f64::NEG_INFINITY);
                    let max = input.max.unwrap_or(f64::INFINITY);
                    let step = input.controls_step.unwrap_or(if input.precision == 0 { 1.0 } else { 10f64.powi(-(input.precision as i32)) });
                    let (p, hz) = (input.precision, input.hide_trailing_zeros);
                    let mut dv = egui::DragValue::new(&mut v)
                        .range(min..=max)
                        .speed(step.max(0.01) * 0.25)
                        .max_decimals(p as usize)
                        .custom_formatter(move |n, _| fmt_num(n, p, hz));
                    if let Some(u) = &input.unit {
                        dv = dv.suffix(format!(" {u}"));
                    }
                    if ui.add_sized([96.0, 20.0], dv).changed() {
                        ev = Some(InputEvent::Set(crate::chain::js_num(round_to(v, p))));
                    }
                });
            });
        }
        ("slider", _) => {
            label(ui, input);
            ui.horizontal(|ui| {
                let mut v = value.or(input.def.as_ref()).and_then(Value::as_f64).unwrap_or(0.0);
                let min = input.min.unwrap_or(0.0);
                let max = input.max.unwrap_or(100.0);
                if let Some((Some(a), _)) = &input.ends {
                    ui.label(RichText::new(a).small().color(theme::G400));
                }
                ui.spacing_mut().slider_width = (ui.available_width() - 70.0).max(60.0);
                let mut s = egui::Slider::new(&mut v, min..=max).fixed_decimals(input.precision as usize).trailing_fill(true);
                if let Some(st) = input.slider_step.or(input.controls_step) {
                    s = s.step_by(st);
                }
                if matches!(input.scale.as_deref(), Some("log") | Some("log-offset")) && min > 0.0 {
                    s = s.logarithmic(true);
                }
                if let Some(u) = &input.unit {
                    s = s.suffix(format!(" {u}"));
                }
                if ui.add(s).changed() {
                    ev = Some(InputEvent::Set(crate::chain::js_num(round_to(v, input.precision))));
                }
                if let Some((_, Some(b))) = &input.ends {
                    ui.label(RichText::new(b).small().color(theme::G400));
                }
            });
        }
        ("dropdown", Some("checkbox")) => {
            let yes = input.options.first().map(|o| o.value.clone()).unwrap_or(json!(1));
            let no = input.options.get(1).map(|o| o.value.clone()).unwrap_or(json!(0));
            let mut on = value.is_some_and(|v| *v == yes);
            if ui.checkbox(&mut on, RichText::new(&input.label).size(12.0)).changed() {
                ev = Some(InputEvent::Set(if on { yes } else { no }));
            }
        }
        ("dropdown", Some("tabs" | "icons")) if input.options.len() <= 6 => {
            label(ui, input);
            ui.horizontal_wrapped(|ui| {
                for o in &input.options {
                    if ui.selectable_label(value == Some(&o.value), &o.option).clicked() {
                        ev = Some(InputEvent::Set(o.value.clone()));
                    }
                }
            });
        }
        ("dropdown", Some("anchor")) if input.options.len() == 9 => {
            label(ui, input);
            egui::Grid::new(("anchor", input.id)).spacing([2.0, 2.0]).show(ui, |ui| {
                for (i, o) in input.options.iter().enumerate() {
                    let sel = value == Some(&o.value);
                    if ui.selectable_label(sel, if sel { "⏺" } else { "⚪" }).on_hover_text(&o.option).clicked() {
                        ev = Some(InputEvent::Set(o.value.clone()));
                    }
                    if i % 3 == 2 {
                        ui.end_row();
                    }
                }
            });
        }
        ("dropdown", _) => {
            ui.horizontal(|ui| {
                label(ui, input);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let current = input.options.iter().find(|o| Some(&o.value) == value).map(|o| o.option.clone()).unwrap_or_default();
                    egui::ComboBox::from_id_salt(("dd", input.id))
                        .selected_text(current)
                        .width(ui.available_width().max(80.0))
                        .show_ui(ui, |ui| {
                            for o in &input.options {
                                if ui.selectable_label(value == Some(&o.value), &o.option).clicked() {
                                    ev = Some(InputEvent::Set(o.value.clone()));
                                }
                            }
                        });
                });
            });
        }
        ("text", _) => {
            label(ui, input);
            let mut t = match value {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Number(n)) => n.to_string(),
                _ => String::new(),
            };
            let mut te = if input.multiline { egui::TextEdit::multiline(&mut t).desired_rows(4) } else { egui::TextEdit::singleline(&mut t) };
            te = te.desired_width(f32::INFINITY);
            if let Some(p) = &input.placeholder {
                te = te.hint_text(p);
            }
            if let Some(m) = input.max_length {
                te = te.char_limit(m as usize);
            }
            if ui.add(te).changed() {
                ev = Some(if t.is_empty() && !input.allow_empty_string { InputEvent::Clear } else { InputEvent::Set(Value::String(t)) });
            }
        }
        ("color", _) => {
            ui.horizontal(|ui| {
                label(ui, input);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let mut c = value.or(input.def.as_ref()).and_then(parse_color).unwrap_or([0.5, 0.5, 0.5, 1.0]);
                    let channels = input.channels.clone().unwrap_or_default();
                    let alpha = channels.is_empty() || channels.contains(&4);
                    let changed = if alpha {
                        ui.color_edit_button_rgba_unmultiplied(&mut c).changed()
                    } else {
                        let mut rgb = [c[0], c[1], c[2]];
                        let ch = ui.color_edit_button_rgb(&mut rgb).changed();
                        c = [rgb[0], rgb[1], rgb[2], 1.0];
                        ch
                    };
                    if changed {
                        ev = Some(InputEvent::Set(color_json(c, &channels)));
                    }
                });
            });
        }
        ("file" | "directory", _) => {
            label(ui, input);
            ui.horizontal(|ui| {
                let mut t = value.and_then(Value::as_str).unwrap_or("").to_string();
                let pick = ui.button(if input.kind == "directory" { "📁" } else { "📂" }).on_hover_text("Browse...");
                let hint = if input.kind == "directory" { "Select a directory..." } else { "Select a file..." };
                let r = ui.add(egui::TextEdit::singleline(&mut t).hint_text(hint).desired_width(f32::INFINITY));
                if r.changed() {
                    ev = Some(if t.is_empty() { InputEvent::Clear } else { InputEvent::Set(Value::String(t.clone())) });
                }
                if !t.is_empty() {
                    r.on_hover_text(&t);
                }
                if pick.clicked() {
                    ev = Some(InputEvent::Pick);
                }
            });
        }
        ("static", _) => {
            ui.horizontal(|ui| {
                label(ui, input);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new("(set when run)").small().color(theme::G500));
                });
            });
        }
        _ => label(ui, input),
    }
    ev
}

/// Whether the kind has a widget (generic inputs only have a handle).
pub fn has_widget(input: &Input) -> bool {
    input.kind != "generic"
}

pub fn dim(c: Color32) -> Color32 {
    c.gamma_multiply(0.6)
}
