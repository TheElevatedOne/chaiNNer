//! image/input & output: Load Image, Save Image, View Image.

use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:load", load);
    r.regular("chainner:image:save", save);
    r.regular("chainner:image:view", view);
    r.regular("chainner:image:preview", view);
}

/// Python's `split_file_path`: (directory, stem, extension with dot).
pub fn split_file_path(p: &Path) -> (PathBuf, String, String) {
    let dir = p.parent().map(Path::to_path_buf).unwrap_or_default();
    let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    match name.rfind('.') {
        Some(i) if i > 0 => (dir, name[..i].to_string(), name[i..].to_string()),
        _ => (dir, name, String::new()),
    }
}

/// Reads an image file into chaiNNer's format (BGR(A), f32, 0..1 for
/// integer formats; HDR/EXR keep their range).
pub fn read_image(path: &Path) -> Result<Image> {
    let reader = ::image::ImageReader::open(path)
        .with_context(|| format!("Could not open {}", path.display()))?
        .with_guessed_format()?;
    let mut decoder_limits = ::image::Limits::default();
    decoder_limits.max_alloc = None;
    let mut reader = reader;
    reader.limits(decoder_limits);
    let img = reader
        .decode()
        .map_err(|e| anyhow::anyhow!("The image \"{}\" you are trying to read cannot be read by chaiNNer: {e}", path.display()))?;
    Ok(Image::from_dynamic(&img))
}

fn load(_ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let path = a.path(0)?;
    let img = read_image(&path)?;
    let (dir, name, _) = split_file_path(&path);
    out([Value::image(img), Value::Path(dir), Value::Str(name)])
}

fn view(_ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    out([Value::Image(a.image(0)?)])
}

/// Python's `get_full_path`.
fn full_path(base: &Path, relative: Option<&str>, name: &str, ext: &str) -> PathBuf {
    let mut dir = base.to_path_buf();
    if let Some(r) = relative.filter(|r| !r.is_empty() && *r != ".") {
        dir = dir.join(r);
    }
    let p = dir.join(format!("{name}.{ext}"));
    std::path::absolute(&p).unwrap_or(p)
}

fn save(ctx: &Ctx, a: Args) -> Result<Vec<Value>> {
    let base = a.path(1)?;
    let relative = a.opt_str(2)?;
    let name = a.str(3)?;
    let format = a.choice(4)?;
    let path = full_path(&base, relative.as_deref(), &name, &format);
    if path.exists() {
        if a.bool(19)? {
            return out([]);
        }
    } else if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let img = ctx.image(&a, 0)?;
    ctx.check()?;
    save_image(&img, &path, &format, &a)?;
    out([])
}

fn save_image(img: &Image, path: &Path, format: &str, a: &Args) -> Result<()> {
    use ::image::ImageFormat as F;
    let write = |dynamic: ::image::DynamicImage, f: F| -> Result<()> {
        dynamic.save_with_format(path, f).with_context(|| format!("Could not write {}", path.display()))
    };
    match format {
        "png" => {
            let d = if a.choice(5)? == "u16" { img.to_dynamic_u16() } else { img.to_dynamic_u8() };
            write(d, F::Png)
        }
        "jpg" => {
            let quality = a.usize(7)?.clamp(1, 100) as u8;
            let rgb = match img.channels {
                1 => ::image::DynamicImage::ImageLuma8(img.to_dynamic_u8().to_luma8()),
                _ => ::image::DynamicImage::ImageRgb8(img.to_dynamic_u8().to_rgb8()),
            };
            let file = BufWriter::new(File::create(path)?);
            let enc = ::image::codecs::jpeg::JpegEncoder::new_with_quality(file, quality);
            rgb.write_with_encoder(enc).context("Could not write JPEG")
        }
        "bmp" => write(img.to_dynamic_u8(), F::Bmp),
        "gif" => write(::image::DynamicImage::ImageRgba8(img.to_dynamic_u8().to_rgba8()), F::Gif),
        "tga" => write(img.to_dynamic_u8(), F::Tga),
        "webp" => {
            // lossless only for now
            let d = match img.channels {
                4 => ::image::DynamicImage::ImageRgba8(img.to_dynamic_u8().to_rgba8()),
                _ => ::image::DynamicImage::ImageRgb8(img.to_dynamic_u8().to_rgb8()),
            };
            write(d, F::WebP)
        }
        "tiff" => match a.choice(10)?.as_str() {
            "u16" => write(img.to_dynamic_u16(), F::Tiff),
            "f32" => write(img.to_dynamic_f32(), F::Tiff),
            _ => write(img.to_dynamic_u8(), F::Tiff),
        },
        other => bail!("Saving .{other} images is not supported by this backend yet."),
    }
}
