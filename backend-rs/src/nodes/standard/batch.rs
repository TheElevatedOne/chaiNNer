//! image/batch processing: Load Images, Merge Spritesheet, Split Spritesheet.

use std::cmp::Ordering;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Result, bail};

use super::io::{read_image, split_file_path};
use crate::image::Image;
use crate::node::{Collector, Ctx, Generated, Registry, out};
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.generator("chainner:image:load_images", load_images);
    r.collector("chainner:image:merge_spritesheet", merge_spritesheet);
    r.generator("chainner:image:split_spritesheet", split_spritesheet);
}

/// The extensions Load Images picks up (those `read_image` can decode).
pub const IMAGE_EXTENSIONS: &[&str] = &[
    ".bmp", ".dds", ".dib", ".exr", ".hdr", ".ico", ".jfif", ".jpe", ".jpeg", ".jpg", ".pbm", ".pgm", ".png", ".pnm",
    ".ppm", ".qoi", ".tga", ".tif", ".tiff", ".webp",
];

/// chaiNNer's `alphanumeric_sort` key comparison (case-insensitive, numbers
/// compared by value).
pub fn alphanumeric_cmp(a: &str, b: &str) -> Ordering {
    fn parts(s: &str) -> Vec<(String, Option<u128>)> {
        let mut out = Vec::new();
        let mut text = String::new();
        let mut num = String::new();
        for c in s.to_uppercase().chars() {
            if c.is_ascii_digit() {
                if !text.is_empty() || out.is_empty() && num.is_empty() {
                    out.push((std::mem::take(&mut text), None));
                }
                num.push(c);
            } else {
                if !num.is_empty() {
                    out.push((String::new(), Some(num.parse().unwrap_or(u128::MAX))));
                    num.clear();
                }
                text.push(c);
            }
        }
        if !num.is_empty() {
            out.push((String::new(), Some(num.parse().unwrap_or(u128::MAX))));
        }
        out.push((text, None));
        out
    }
    let (pa, pb) = (parts(a), parts(b));
    for (x, y) in pa.iter().zip(&pb) {
        let o = match (x.1, y.1) {
            (Some(m), Some(n)) => m.cmp(&n),
            _ => x.0.cmp(&y.0),
        };
        if o != Ordering::Equal {
            return o;
        }
    }
    pa.len().cmp(&pb.len())
}

/// Files under `dir` matching `pattern` (wcmatch-style glob: `**`, braces),
/// with a supported image extension, sorted like chaiNNer.
pub fn list_glob(dir: &Path, pattern: &str, extensions: &[&str]) -> Result<Vec<PathBuf>> {
    let glob = globset::GlobBuilder::new(pattern).literal_separator(true).backslash_escape(true).build()?.compile_matcher();
    let mut files: Vec<PathBuf> = walkdir::WalkDir::new(dir)
        .follow_links(true)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .filter(|e| {
            let rel = e.path().strip_prefix(dir).unwrap_or(e.path());
            let ext = split_file_path(rel).2.to_lowercase();
            extensions.contains(&ext.as_str()) && glob.is_match(rel)
        })
        .map(|e| e.into_path())
        .collect();
    files.sort_by(|a, b| alphanumeric_cmp(&a.to_string_lossy(), &b.to_string_lossy()));
    Ok(files)
}

/// `os.path.relpath(path, start)` for a path inside `start`.
pub fn relpath(path: &Path, start: &Path) -> String {
    match path.strip_prefix(start) {
        Ok(r) if r.as_os_str().is_empty() => ".".into(),
        Ok(r) => r.to_string_lossy().into_owned(),
        Err(_) => path.to_string_lossy().into_owned(),
    }
}

fn load_images(_: &Ctx, a: Args) -> Result<Generated> {
    let dir = a.path(0)?;
    let recursive = a.bool(2)?;
    let pattern = if a.bool(1)? { a.str(3)? } else if recursive { "**/*".into() } else { "*".into() };
    let mut files = list_glob(&dir, &pattern, IMAGE_EXTENSIONS)?;
    if files.is_empty() {
        bail!("{} has no valid images.", dir.display());
    }
    if a.bool(4)? {
        files.truncate(a.usize(5)?);
    }
    let fail_fast = a.bool(6)?;
    let len = files.len();
    let root = dir.clone();
    let items = files.into_iter().enumerate().map(move |(i, path)| {
        let img = read_image(&path)?;
        let (img_dir, name, _) = split_file_path(&path);
        Ok(vec![Value::image(img), Value::Str(relpath(&img_dir, &root)), Value::Str(name), Value::Number(i as f64)])
    });
    Ok(Generated {
        outputs: vec![Value::None, Value::Path(dir), Value::None, Value::None, Value::None],
        expected_length: len,
        items: Box::new(items),
        fail_fast,
    })
}

struct MergeSpritesheet {
    rows: usize,
    columns: usize,
    column_major: bool,
    tiles: Vec<Arc<Image>>,
}

impl Collector for MergeSpritesheet {
    fn iterate(&mut self, _: &Ctx, a: Args) -> Result<()> {
        self.tiles.push(a.image(0)?);
        Ok(())
    }

    fn complete(self: Box<Self>, _: &Ctx) -> Result<Vec<Value>> {
        let t: Vec<&Image> = self.tiles.iter().map(|t| t.as_ref()).collect();
        let (outer, inner) = if self.column_major { (self.columns, self.rows) } else { (self.rows, self.columns) };
        let mut lines = Vec::new();
        for i in 0..outer {
            let part = &t[(i * inner).min(t.len())..((i + 1) * inner).min(t.len())];
            lines.push(if self.column_major { Image::vconcat(part)? } else { Image::hconcat(part)? });
        }
        let refs: Vec<&Image> = lines.iter().collect();
        let img = if self.column_major { Image::hconcat(&refs)? } else { Image::vconcat(&refs)? };
        out([Value::image(img)])
    }
}

fn merge_spritesheet(_: &Ctx, a: Args) -> Result<Box<dyn Collector>> {
    Ok(Box::new(MergeSpritesheet { rows: a.usize(1)?, columns: a.usize(2)?, column_major: a.i64(3)? == 1, tiles: Vec::new() }))
}

fn split_spritesheet(_: &Ctx, a: Args) -> Result<Generated> {
    let sheet = a.image(0)?;
    let (rows, columns) = (a.usize(1)?, a.usize(2)?);
    if rows == 0 || sheet.height % rows != 0 {
        bail!("Height of sprite sheet must be a multiple of the number of rows");
    }
    if columns == 0 || sheet.width % columns != 0 {
        bail!("Width of sprite sheet must be a multiple of the number of columns");
    }
    let (h, w) = (sheet.height / rows, sheet.width / columns);
    let column_major = a.i64(3)? == 1;
    let n = rows * columns;
    let items = (0..n).map(move |i| {
        let (row, col) = if column_major { (i % rows, i / rows) } else { (i / columns, i % columns) };
        Ok(vec![Value::image(sheet.crop(col * w, row * h, w, h)), Value::Number(i as f64)])
    });
    Ok(Generated { outputs: vec![Value::None, Value::None], expected_length: n, items: Box::new(items), fail_fast: true })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_sort() {
        let mut v = vec!["img10.png", "img2.png", "Img1.png", "a/b.png"];
        v.sort_by(|a, b| alphanumeric_cmp(a, b));
        assert_eq!(v, vec!["a/b.png", "Img1.png", "img2.png", "img10.png"]);
    }
}
