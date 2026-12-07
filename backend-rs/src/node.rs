//! What a node implementation looks like, and the registry of implementations.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use anyhow::{Result, bail};
use serde_json::Value as Json;

use crate::value::{Args, Value};

/// Raised by `Ctx::check` when the run was stopped.
#[derive(Debug)]
pub struct Aborted;

impl std::fmt::Display for Aborted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Aborted")
    }
}

impl std::error::Error for Aborted {}

/// Pause/stop state shared by the executor and the nodes it runs.
#[derive(Default)]
pub struct Control {
    pub aborted: AtomicBool,
    pub paused: AtomicBool,
}

impl Control {
    /// Waits while paused; errors with `Aborted` when stopped.
    pub fn check(&self) -> Result<()> {
        loop {
            if self.aborted.load(Ordering::Relaxed) {
                bail!(Aborted);
            }
            if !self.paused.load(Ordering::Relaxed) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

/// What a node can see while it runs (Python's `NodeContext`).
pub struct Ctx<'a> {
    pub settings: &'a Json,
    pub control: &'a Control,
    pub storage_dir: &'a PathBuf,
    pub progress: &'a (dyn Fn(f64) + Sync),
    /// Evaluates a lazy input of the running node (by input index).
    pub resolve: &'a dyn Fn(usize) -> Result<Value>,
}

impl Ctx<'_> {
    pub fn check(&self) -> Result<()> {
        self.control.check()
    }

    /// Input `i`, evaluating it now if it is lazy.
    pub fn input(&self, a: &Args, i: usize) -> Result<Value> {
        match a.raw(i) {
            Value::Lazy => (self.resolve)(i),
            v => Ok(v.clone()),
        }
    }

    /// Lazy image input `i`.
    pub fn image(&self, a: &Args, i: usize) -> Result<std::sync::Arc<crate::image::Image>> {
        match self.input(a, i)? {
            Value::Image(img) => Ok(img),
            Value::Color(c) => Ok(std::sync::Arc::new(c.to_image(1, 1))),
            v => bail!("Input '{}' expected an image, got {}", a.labels.get(i).map(String::as_str).unwrap_or("?"), v.kind()),
        }
    }

    pub fn aborted(&self) -> bool {
        self.control.aborted.load(Ordering::Relaxed)
    }

    pub fn set_progress(&self, p: f64) {
        (self.progress)(p.clamp(0.0, 1.0));
    }

    pub fn setting_bool(&self, key: &str, default: bool) -> bool {
        self.settings.get(key).and_then(Json::as_bool).unwrap_or(default)
    }

    pub fn setting_f64(&self, key: &str, default: f64) -> f64 {
        match self.settings.get(key) {
            Some(Json::Number(n)) => n.as_f64().unwrap_or(default),
            Some(Json::String(s)) => s.parse().unwrap_or(default),
            _ => default,
        }
    }

    pub fn setting_str(&self, key: &str, default: &str) -> String {
        match self.settings.get(key) {
            Some(Json::String(s)) => s.clone(),
            Some(Json::Number(n)) => n.to_string(),
            _ => default.to_string(),
        }
    }
}

/// The items of a generator node (Load Images, Load Video, ...).
pub struct Generated {
    /// All outputs of the node; the iterated ones are `None` here.
    pub outputs: Vec<Value>,
    pub expected_length: usize,
    /// One entry per item: the values of the iterated outputs, in schema order.
    pub items: Box<dyn Iterator<Item = Result<Vec<Value>>> + Send>,
    pub fail_fast: bool,
}

/// The state of a collector node (Merge Spritesheet, Save Video, ...).
pub trait Collector: Send {
    /// Called per item with the iterated inputs, in schema order.
    fn iterate(&mut self, ctx: &Ctx, inputs: Args) -> Result<()>;
    fn complete(self: Box<Self>, ctx: &Ctx) -> Result<Vec<Value>>;
}

pub type RegularFn = fn(&Ctx, Args) -> Result<Vec<Value>>;
pub type GeneratorFn = fn(&Ctx, Args) -> Result<Generated>;
pub type CollectorFn = fn(&Ctx, Args) -> Result<Box<dyn Collector>>;

#[derive(Clone, Copy)]
pub enum Imp {
    Regular(RegularFn),
    Generator(GeneratorFn),
    Collector(CollectorFn),
}

#[derive(Default)]
pub struct Registry {
    pub map: HashMap<&'static str, Imp>,
}

impl Registry {
    pub fn regular(&mut self, id: &'static str, f: RegularFn) {
        self.add(id, Imp::Regular(f));
    }

    pub fn generator(&mut self, id: &'static str, f: GeneratorFn) {
        self.add(id, Imp::Generator(f));
    }

    pub fn collector(&mut self, id: &'static str, f: CollectorFn) {
        self.add(id, Imp::Collector(f));
    }

    fn add(&mut self, id: &'static str, imp: Imp) {
        if crate::schema::SCHEMA.node(id).is_none() {
            panic!("node {id} is not in schema/nodes.json");
        }
        if self.map.insert(id, imp).is_some() {
            panic!("node {id} registered twice");
        }
    }
}

pub static REGISTRY: LazyLock<Registry> = LazyLock::new(|| {
    let mut r = Registry::default();
    crate::nodes::register(&mut r);
    r
});

pub fn implementation(id: &str) -> Option<Imp> {
    REGISTRY.map.get(id).copied()
}

/// Shorthand for node outputs.
pub fn out(values: impl IntoIterator<Item = Value>) -> Result<Vec<Value>> {
    Ok(values.into_iter().collect())
}

pub type SharedValue = Arc<Value>;
