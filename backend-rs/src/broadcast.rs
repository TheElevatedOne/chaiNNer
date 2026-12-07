//! What the front-end gets after a node ran (`node-broadcast`): per output the
//! broadcast data (image size, previews) and its concrete Navi type.

use std::io::Cursor;

use base64::Engine;
use serde_json::{Map, Value as Json, json};

use crate::image::Image;
use crate::ops::resize::{Filter, resize};
use crate::schema::{NodeSchema, OutputSchema};
use crate::value::Value;

pub fn compute(schema: &NodeSchema, outputs: &[Value]) -> (Json, Json) {
    let mut data = Map::new();
    let mut types = Map::new();
    for (o, v) in schema.outputs.iter().zip(outputs) {
        if v.is_none() {
            continue;
        }
        let key = o.id.to_string();
        let (d, t) = broadcast_output(o, v);
        data.insert(key.clone(), d);
        types.insert(key, t);
    }
    (Json::Object(data), Json::Object(types))
}

fn declared(o: &OutputSchema) -> String {
    o.ty.to_string()
}

fn broadcast_output(o: &OutputSchema, v: &Value) -> (Json, Json) {
    match v {
        Value::Image(img) => {
            let ty = json!({"type": "named", "name": "Image", "fields": {
                "width": img.width, "height": img.height, "channels": img.channels}});
            let mut data = json!({"height": img.height, "width": img.width, "channels": img.channels});
            if o.kind == "large-image" {
                data["previews"] = Json::Array(previews(img));
            }
            (data, ty)
        }
        Value::Number(n) if declared(o).contains("number") || declared(o).contains("int") => {
            (Json::Null, json!({"type": "numeric-literal", "value": number_json(*n)}))
        }
        Value::Str(s) if declared(o).contains("string") || declared(o).contains("String") => {
            (Json::Null, json!({"type": "string-literal", "value": s}))
        }
        Value::Path(p) if declared(o).contains("Directory") => (
            Json::Null,
            json!({"type": "named", "name": "Directory", "fields": {
                "path": {"type": "string-literal", "value": p.to_string_lossy()}}}),
        ),
        Value::Color(c) => (Json::Null, json!({"type": "named", "name": "Color", "fields": {"channels": c.channels()}})),
        Value::Opaque(o) => crate::nodes::broadcast_opaque(o.as_ref()),
        _ => (Json::Null, Json::Null),
    }
}

pub fn number_json(n: f64) -> Json {
    if n.is_nan() {
        json!("NaN")
    } else if n == f64::INFINITY {
        json!("inf")
    } else if n == f64::NEG_INFINITY {
        json!("-inf")
    } else if n.fract() == 0.0 && n.abs() < 9.0e15 {
        json!(n as i64)
    } else {
        json!(n)
    }
}

const PREVIEW_SIZES: [usize; 4] = [2048, 1024, 512, 256];
const GRACE: f64 = 1.2;

/// `LargeImageOutput.get_broadcast_data`: PNG/JPEG previews at several sizes.
fn previews(img: &Image) -> Vec<Json> {
    let size = img.width.max(img.height);
    let mut start = PREVIEW_SIZES.len() - 1;
    for (i, s) in PREVIEW_SIZES.iter().enumerate() {
        if *s <= size && size as f64 <= *s as f64 * GRACE {
            start = i;
            break;
        }
        if size > *s {
            start = i.saturating_sub(1);
            break;
        }
    }
    let mut out = Vec::new();
    let mut last = img.clone();
    for (k, s) in PREVIEW_SIZES[start..].iter().enumerate() {
        let (url, encoded) = preview_encode(&last, *s, k == 0);
        out.push(json!({"width": encoded.width, "height": encoded.height, "url": url}));
        last = encoded;
    }
    out
}

/// Downscales to `target` (with 20% grace) and encodes as a data URL.
pub fn preview_encode(img: &Image, target: usize, lossless: bool) -> (String, Image) {
    let max = target as f64 * GRACE;
    let img = if img.width as f64 > max || img.height as f64 > max {
        let f = (img.width as f64 / target as f64).max(img.height as f64 / target as f64);
        let w = ((img.width as f64 / f).round() as usize).max(1);
        let h = ((img.height as f64 / f).round() as usize).max(1);
        resize(img, w, h, Filter::Box)
    } else {
        img.clone()
    };
    let png = img.channels > 3 || lossless;
    let mut buf = Cursor::new(Vec::new());
    let dynamic = img.to_dynamic_u8();
    let format = if png { ::image::ImageFormat::Png } else { ::image::ImageFormat::Jpeg };
    let dynamic = if png { dynamic } else { ::image::DynamicImage::ImageRgb8(dynamic.to_rgb8()) };
    let _ = dynamic.write_to(&mut buf, format);
    let b64 = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
    (format!("data:image/{};base64,{b64}", if png { "png" } else { "jpg" }), img)
}
