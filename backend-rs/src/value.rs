//! Values that flow between nodes.

use std::any::Any;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value as Json, json};

use crate::image::Image;

/// A colour, values in BGR(A) order like the Python backend's `Color`.
#[derive(Clone, Debug, PartialEq)]
pub struct Color(pub Vec<f32>);

impl Color {
    pub fn from_json(v: &Json) -> Result<Color> {
        let parsed;
        let v = match v {
            Json::String(s) => {
                parsed = serde_json::from_str::<Json>(s).context("invalid color")?;
                &parsed
            }
            v => v,
        };
        let kind = v["kind"].as_str().unwrap_or("");
        let values: Vec<f32> = v["values"]
            .as_array()
            .ok_or_else(|| anyhow!("invalid color"))?
            .iter()
            .map(|x| x.as_f64().unwrap_or(0.0).clamp(0.0, 1.0) as f32)
            .collect();
        Ok(match (kind, values.len()) {
            ("grayscale", 1) => Color(values),
            ("rgb", 3) => Color(vec![values[2], values[1], values[0]]),
            ("rgba", 4) => Color(vec![values[2], values[1], values[0], values[3]]),
            _ => bail!("Unknown color kind {kind}"),
        })
    }

    pub fn to_json(&self) -> Json {
        let v = &self.0;
        match v.len() {
            1 => json!({"kind": "grayscale", "values": [v[0]]}),
            3 => json!({"kind": "rgb", "values": [v[2], v[1], v[0]]}),
            _ => json!({"kind": "rgba", "values": [v[2], v[1], v[0], v[3]]}),
        }
    }

    pub fn channels(&self) -> usize {
        self.0.len()
    }

    pub fn to_image(&self, width: usize, height: usize) -> Image {
        Image::filled(width, height, &self.0)
    }
}

/// An opaque value (AI model, audio stream, ...) owned by a package.
pub trait Opaque: Any + Send + Sync + fmt::Debug {
    fn as_any(&self) -> &dyn Any;
}

impl<T: Any + Send + Sync + fmt::Debug> Opaque for T {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Clone, Debug, Default)]
pub enum Value {
    #[default]
    None,
    Bool(bool),
    Number(f64),
    Str(String),
    Path(PathBuf),
    Image(Arc<Image>),
    Color(Color),
    Opaque(Arc<dyn Opaque>),
    /// A lazy input that has not been evaluated (see `Ctx::input`).
    Lazy,
}

impl Value {
    pub fn image(img: Image) -> Value {
        Value::Image(Arc::new(img))
    }

    pub fn from_json(v: &Json) -> Value {
        match v {
            Json::Null => Value::None,
            Json::Bool(b) => Value::Bool(*b),
            Json::Number(n) => Value::Number(n.as_f64().unwrap_or(0.0)),
            Json::String(s) => Value::Str(s.clone()),
            other => Value::Str(other.to_string()),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Value::None => "none",
            Value::Bool(_) => "bool",
            Value::Number(_) => "number",
            Value::Str(_) => "string",
            Value::Path(_) => "path",
            Value::Image(_) => "image",
            Value::Color(_) => "color",
            Value::Opaque(_) => "object",
            Value::Lazy => "lazy value",
        }
    }

    pub fn is_none(&self) -> bool {
        matches!(self, Value::None)
    }

    /// How the value is shown in error messages (`inputs` of an execution error).
    pub fn to_error_json(&self) -> Json {
        match self {
            Value::None => Json::Null,
            Value::Bool(b) => json!(b),
            Value::Number(n) => json!(n),
            Value::Str(s) => json!(s),
            Value::Path(p) => json!(p.to_string_lossy()),
            Value::Image(i) => json!({"type": "Image", "width": i.width, "height": i.height, "channels": i.channels}),
            Value::Color(c) => json!({"type": "Color", "channels": c.channels()}),
            Value::Opaque(_) | Value::Lazy => Json::Null,
        }
    }
}

/// The inputs of a node, in schema order, with typed accessors.
pub struct Args {
    pub values: Vec<Value>,
    pub labels: Vec<String>,
}

impl Args {
    pub fn new(values: Vec<Value>, labels: Vec<String>) -> Self {
        Self { values, labels }
    }

    fn label(&self, i: usize) -> &str {
        self.labels.get(i).map(String::as_str).unwrap_or("?")
    }

    fn get(&self, i: usize) -> &Value {
        self.values.get(i).unwrap_or(&Value::None)
    }

    pub fn raw(&self, i: usize) -> &Value {
        self.get(i)
    }

    pub fn take(&mut self, i: usize) -> Value {
        std::mem::take(&mut self.values[i])
    }

    pub fn is_none(&self, i: usize) -> bool {
        self.get(i).is_none()
    }

    pub fn image(&self, i: usize) -> Result<Arc<Image>> {
        match self.get(i) {
            Value::Image(img) => Ok(img.clone()),
            Value::Color(c) => Ok(Arc::new(c.to_image(1, 1))),
            v => bail!("Input '{}' expected an image, got {}", self.label(i), v.kind()),
        }
    }

    pub fn opt_image(&self, i: usize) -> Result<Option<Arc<Image>>> {
        if self.is_none(i) { Ok(None) } else { self.image(i).map(Some) }
    }

    pub fn f64(&self, i: usize) -> Result<f64> {
        match self.get(i) {
            Value::Number(n) => Ok(*n),
            Value::Bool(b) => Ok(*b as u8 as f64),
            Value::Str(s) => s.parse().map_err(|_| anyhow!("Input '{}' expected a number", self.label(i))),
            v => bail!("Input '{}' expected a number, got {}", self.label(i), v.kind()),
        }
    }

    pub fn opt_f64(&self, i: usize) -> Result<Option<f64>> {
        if self.is_none(i) { Ok(None) } else { self.f64(i).map(Some) }
    }

    pub fn f32(&self, i: usize) -> Result<f32> {
        Ok(self.f64(i)? as f32)
    }

    pub fn i64(&self, i: usize) -> Result<i64> {
        Ok(self.f64(i)?.round() as i64)
    }

    pub fn usize(&self, i: usize) -> Result<usize> {
        Ok(self.f64(i)?.round().max(0.0) as usize)
    }

    pub fn bool(&self, i: usize) -> Result<bool> {
        match self.get(i) {
            Value::Bool(b) => Ok(*b),
            Value::Number(n) => Ok(*n != 0.0),
            Value::Str(s) => Ok(s == "true" || s == "1"),
            v => bail!("Input '{}' should have been either True or False, got {}", self.label(i), v.kind()),
        }
    }

    pub fn str(&self, i: usize) -> Result<String> {
        match self.get(i) {
            Value::Str(s) => Ok(s.clone()),
            Value::Number(n) => Ok(crate::util::js_number_string(*n)),
            Value::Bool(b) => Ok(if *b { "True".into() } else { "False".into() }),
            Value::Path(p) => Ok(p.to_string_lossy().into_owned()),
            v => bail!("Input '{}' expected text, got {}", self.label(i), v.kind()),
        }
    }

    pub fn opt_str(&self, i: usize) -> Result<Option<String>> {
        if self.is_none(i) { Ok(None) } else { self.str(i).map(Some) }
    }

    /// Dropdown values: numbers or strings, compared as strings.
    pub fn choice(&self, i: usize) -> Result<String> {
        self.str(i)
    }

    pub fn path(&self, i: usize) -> Result<PathBuf> {
        match self.get(i) {
            Value::Path(p) => Ok(p.clone()),
            Value::Str(s) if !s.is_empty() => Ok(PathBuf::from(s)),
            _ => bail!("Input '{}' requires a path", self.label(i)),
        }
    }

    pub fn opt_path(&self, i: usize) -> Result<Option<PathBuf>> {
        match self.get(i) {
            Value::None => Ok(None),
            Value::Str(s) if s.is_empty() => Ok(None),
            _ => self.path(i).map(Some),
        }
    }

    pub fn color(&self, i: usize) -> Result<Color> {
        match self.get(i) {
            Value::Color(c) => Ok(c.clone()),
            Value::Str(s) => Color::from_json(&Json::String(s.clone())),
            v => bail!("Input '{}' expected a color, got {}", self.label(i), v.kind()),
        }
    }

    pub fn opaque<T: 'static>(&self, i: usize) -> Result<&T> {
        match self.get(i) {
            Value::Opaque(o) => (**o)
                .as_any()
                .downcast_ref::<T>()
                .ok_or_else(|| anyhow!("Input '{}' got the wrong kind of value", self.label(i))),
            v => bail!("Input '{}' expected a model, got {}", self.label(i), v.kind()),
        }
    }

    pub fn opaque_arc(&self, i: usize) -> Result<Arc<dyn Opaque>> {
        match self.get(i) {
            Value::Opaque(o) => Ok(o.clone()),
            v => bail!("Input '{}' expected a model, got {}", self.label(i), v.kind()),
        }
    }
}
