//! Settings (`~/.config/chaiNNer-rs/settings.json`) and data paths.
//! The keys mirror `src/common/settings/settings.ts` of the Electron app, minus
//! the theme/language/hardware-acceleration options that GTK handles.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::PathBuf;

pub const APP_DIR: &str = "chaiNNer-rs";

#[derive(Debug, Clone)]
pub struct Paths {
    pub config: PathBuf,
    pub data: PathBuf,
    pub python_dir: PathBuf,
    pub backend_storage: PathBuf,
    pub logs: PathBuf,
}

impl Paths {
    /// `$CHAINNER_PROFILE` (or `--profile DIR`) puts everything in one throwaway directory.
    pub fn new(profile: Option<PathBuf>) -> Self {
        let profile = profile.or_else(|| std::env::var_os("CHAINNER_PROFILE").map(PathBuf::from));
        let (config, data) = match profile {
            Some(p) => (p.join("config"), p.join("data")),
            None => (
                dirs::config_dir().unwrap_or_else(|| PathBuf::from(".")).join(APP_DIR),
                dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join(APP_DIR),
            ),
        };
        Self {
            python_dir: data.join("python"),
            backend_storage: data.join("backend-storage"),
            logs: data.join("logs"),
            config,
            data,
        }
    }

    pub fn settings_file(&self) -> PathBuf {
        self.config.join("settings.json")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct WindowSize {
    pub maximized: bool,
    pub width: i32,
    pub height: i32,
}

impl Default for WindowSize {
    fn default() -> Self {
        Self {
            maximized: false,
            width: 1280,
            height: 720,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    pub use_system_python: bool,
    pub system_python_location: String,
    pub startup_template: String,
    pub animate_chain: bool,
    pub snap_to_grid: bool,
    pub snap_to_grid_amount: u32,
    pub viewport_export_padding: u32,
    pub show_minimap: bool,
    pub experimental_features: bool,
    pub last_window_size: WindowSize,
    pub favorite_nodes: Vec<String>,
    pub package_settings: Map<String, Value>,
    pub recent_files: Vec<String>,
    pub last_directories: Map<String, Value>,
    pub node_selector_collapsed: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            use_system_python: false,
            system_python_location: String::new(),
            startup_template: String::new(),
            animate_chain: true,
            snap_to_grid: false,
            snap_to_grid_amount: 16,
            viewport_export_padding: 20,
            show_minimap: false,
            experimental_features: false,
            last_window_size: WindowSize::default(),
            favorite_nodes: Vec::new(),
            package_settings: Map::new(),
            recent_files: Vec::new(),
            last_directories: Map::new(),
            node_selector_collapsed: false,
        }
    }
}

impl Settings {
    pub fn load(paths: &Paths) -> Self {
        std::fs::read_to_string(paths.settings_file())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, paths: &Paths) {
        let _ = std::fs::create_dir_all(&paths.config);
        let tmp = paths.settings_file().with_extension("json.tmp");
        if let Ok(s) = serde_json::to_string_pretty(self)
            && std::fs::write(&tmp, s).is_ok()
        {
            let _ = std::fs::rename(&tmp, paths.settings_file());
        }
    }

    pub fn add_recent(&mut self, path: &str) {
        self.recent_files.retain(|p| p != path);
        self.recent_files.insert(0, path.to_string());
        self.recent_files.truncate(10);
    }

    /// The `options` object sent with `/run`: package id → setting key → value,
    /// with defaults filled in from the package list.
    pub fn package_options(&self, packages: &[crate::schema::Package]) -> Value {
        let mut out = Map::new();
        for p in packages {
            let stored = self.package_settings.get(&p.id).and_then(Value::as_object);
            let mut m = Map::new();
            for s in &p.settings {
                let v = stored
                    .and_then(|o| o.get(&s.key))
                    .cloned()
                    .unwrap_or_else(|| s.default.clone());
                m.insert(s.key.clone(), v);
            }
            out.insert(p.id.clone(), Value::Object(m));
        }
        Value::Object(out)
    }
}
