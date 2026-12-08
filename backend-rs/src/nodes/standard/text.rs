//! Text rendering: Text As Image, Add Caption. Pillow's basic layout (em-sized
//! fonts, `mm` anchor, multiline spacing) on ab_glyph with the same Roboto fonts.

use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use anyhow::{Result, bail};

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::util::round_half_even;
use crate::value::{Args, Value};

static REGULAR: &[u8] = include_bytes!("../../../fonts/Roboto/Roboto-Regular.ttf");
static ITALIC: &[u8] = include_bytes!("../../../fonts/Roboto/Roboto-Italic.ttf");
static BOLD: &[u8] = include_bytes!("../../../fonts/Roboto/Roboto-Bold.ttf");
static BOLD_ITALIC: &[u8] = include_bytes!("../../../fonts/Roboto/Roboto-BoldItalic.ttf");
static LIGHT: &[u8] = include_bytes!("../../../fonts/Roboto-Light.ttf");

pub fn register(r: &mut Registry) {
    r.regular("chainner:image:text_as_image", text_as_image);
    r.regular("chainner:image:caption", caption);
}

struct Face<'a> {
    font: FontRef<'a>,
    scale: PxScale,
}

impl<'a> Face<'a> {
    /// A FreeType-style font of `size` pixels per em.
    fn new(data: &'a [u8], size: f32) -> Result<Self> {
        let font = FontRef::try_from_slice(data)?;
        let upem = font.units_per_em().unwrap_or(2048.0);
        let scale = PxScale::from(size * font.height_unscaled() / upem);
        Ok(Face { font, scale })
    }

    fn advance(&self, text: &str) -> f32 {
        let sf = self.font.as_scaled(self.scale);
        text.chars().map(|c| sf.h_advance(sf.glyph_id(c))).sum()
    }

    /// Ink box (left, top, right, bottom) with the pen at (0, ascender).
    fn bbox(&self, text: &str) -> (f32, f32, f32, f32) {
        let sf = self.font.as_scaled(self.scale);
        let (mut l, mut t, mut r, mut b) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        let mut x = 0.0;
        for c in text.chars() {
            let g = sf.glyph_id(c).with_scale_and_position(self.scale, point(x, sf.ascent()));
            x += sf.h_advance(g.id);
            if let Some(o) = self.font.outline_glyph(g) {
                let bb = o.px_bounds();
                l = l.min(bb.min.x);
                t = t.min(bb.min.y);
                r = r.max(bb.max.x);
                b = b.max(bb.max.y);
            }
        }
        if l > r { (0.0, 0.0, 0.0, 0.0) } else { (l, t, r, b) }
    }

    fn size(&self, text: &str) -> (f32, f32) {
        let (l, t, r, b) = self.bbox(text);
        ((r - l).floor(), (b - t).floor())
    }

    /// Draws one line with Pillow's `mm` anchor; `put(x, y, coverage)`.
    fn draw_line(&self, text: &str, cx: f32, cy: f32, put: &mut impl FnMut(i64, i64, f32)) {
        let sf = self.font.as_scaled(self.scale);
        let mut x = cx - self.advance(text) / 2.0;
        let baseline = cy + (sf.ascent() + sf.descent()) / 2.0;
        for c in text.chars() {
            let g = sf.glyph_id(c).with_scale_and_position(self.scale, point(x, baseline));
            x += sf.h_advance(g.id);
            if let Some(o) = self.font.outline_glyph(g) {
                let bb = o.px_bounds();
                o.draw(|gx, gy, cov| put(bb.min.x as i64 + gx as i64, bb.min.y as i64 + gy as i64, cov));
            }
        }
    }

    /// Pillow's `multiline_text(..., anchor="mm", align=align)`.
    fn draw_multiline(&self, text: &str, cx: f32, cy: f32, align: &str, put: &mut impl FnMut(i64, i64, f32)) {
        let lines: Vec<&str> = text.split('\n').collect();
        let widths: Vec<f32> = lines.iter().map(|l| self.advance(l)).collect();
        let max_w = widths.iter().copied().fold(0.0, f32::max);
        let spacing = self.bbox("A").3 + 4.0;
        let mut top = cy - (lines.len() as f32 - 1.0) * spacing / 2.0;
        for (line, w) in lines.iter().zip(&widths) {
            let diff = max_w - w;
            let mut left = cx - diff / 2.0;
            match align {
                "center" => left += diff / 2.0,
                "right" => left += diff,
                _ => {}
            }
            self.draw_line(line, left, top, put);
            top += spacing;
        }
    }
}

fn text_as_image(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let text = a.str(0)?;
    let (bold, italic) = (a.bool(1)?, a.bool(2)?);
    let align = a.choice(3)?;
    let color = a.color(4)?;
    if color.channels() != 3 {
        bail!("The input Color only supports RGB colors but was given a {} color.", if color.channels() == 4 { "RGBA" } else { "Grayscale" });
    }
    let (width, height) = (a.usize(5)?, a.usize(6)?);
    let pos = a.choice(7)?;
    let data = match (bold, italic) {
        (false, false) => REGULAR,
        (false, true) => ITALIC,
        (true, false) => BOLD,
        (true, true) => BOLD_ITALIC,
    };
    let lines: Vec<&str> = text.split('\n').collect();
    let max_line = lines.iter().copied().fold("", |m, l| if l.chars().count() > m.chars().count() { l } else { m });
    let reference = Face::new(data, 100.0)?;
    let w_ref = reference.size(max_line).0;
    let h_ref = reference.size("[§]").1;
    if w_ref <= 0.0 || h_ref <= 0.0 {
        bail!("The text is empty.");
    }
    let w = (width as f64 * 100.0 / w_ref as f64) as i64;
    let h = (height as f64 * 100.0 / (h_ref as f64 * lines.len() as f64)) as i64;
    let face = Face::new(data, w.min(h).max(1) as f32)?;
    let (w_text, h_line) = face.size(max_line);
    let h_text = h_line * lines.len() as f32;
    let (fx, fy): ([f64; 2], [f64; 2]) = match pos.as_str() {
        "top_left" => ([0.0, 0.5], [0.0, 0.5]),
        "top_centered" => ([0.5, 0.0], [0.0, 0.5]),
        "top_right" => ([1.0, -0.5], [0.0, 0.5]),
        "centered_left" => ([0.0, 0.5], [0.5, 0.0]),
        "centered" => ([0.5, 0.0], [0.5, 0.0]),
        "centered_right" => ([1.0, -0.5], [0.5, 0.0]),
        "bottom_left" => ([0.0, 0.5], [1.0, -0.5]),
        "bottom_centered" => ([0.5, 0.0], [1.0, -0.5]),
        _ => ([1.0, -0.5], [1.0, -0.5]),
    };
    let x_ref = round_half_even(width as f64 * fx[0] + w_text as f64 * fx[1]);
    let y_ref = round_half_even(height as f64 * fy[0] + h_text as f64 * fy[1]);
    // ink: to_uint8(color.value), channels as given (BGR order), alpha 255 if missing
    let mut ink: Vec<f32> = color.0.iter().map(|v| (v * 255.0).round_ties_even().clamp(0.0, 255.0)).collect();
    if ink.len() == 1 {
        ink = vec![ink[0]; 3];
    }
    if ink.len() == 3 {
        ink.push(255.0);
    }
    let mut buf = vec![0u8; width * height * 4];
    let mut put = |x: i64, y: i64, cov: f32| {
        if x < 0 || y < 0 || x >= width as i64 || y >= height as i64 {
            return;
        }
        let m = (cov * 255.0).round().clamp(0.0, 255.0) as i32;
        let i = (y as usize * width + x as usize) * 4;
        for k in 0..4 {
            // Pillow's BLEND(mask, dst, ink)
            let (d, s) = (buf[i + k] as i32, ink[k] as i32);
            let t = (s - d) * m + 128;
            buf[i + k] = (d + (((t >> 8) + t) >> 8)) as u8;
        }
    };
    face.draw_multiline(&text, x_ref as f32, y_ref as f32, &align, &mut put);
    out([Value::image(Image::from_data(width, height, 4, buf.iter().map(|v| *v as f32 / 255.0).collect())?)])
}

fn caption(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let text = a.str(1)?;
    let size = a.usize(2)?;
    let w = img.width;
    let mut font_size = round_half_even(size as f64 * 0.8);
    let mut face = Face::new(LIGHT, font_size as f32)?;
    let fw = face.size(&text).0 as f64;
    if fw > w as f64 {
        font_size = round_half_even(font_size * w as f64 / fw);
        face = Face::new(LIGHT, font_size as f32)?;
    }
    let mut cap = vec![0u8; size * w];
    let mut put = |x: i64, y: i64, cov: f32| {
        if x < 0 || y < 0 || x >= w as i64 || y >= size as i64 {
            return;
        }
        let m = (cov * 255.0).round().clamp(0.0, 255.0) as i32;
        let i = y as usize * w + x as usize;
        let d = cap[i] as i32;
        let t = (255 - d) * m + 128;
        cap[i] = (d + (((t >> 8) + t) >> 8)) as u8;
    };
    face.draw_multiline(&text, (w / 2) as f32, (size / 2) as f32, "center", &mut put);
    let cap = Image::from_data(w, size, 1, cap.iter().map(|v| *v as f32 / 255.0).collect())?.with_channels(img.channels);
    let res = if a.choice(3)? == "bottom" { Image::vconcat(&[&img, &cap])? } else { Image::vconcat(&[&cap, &img])? };
    out([Value::image(res)])
}
