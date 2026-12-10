//! The External package (`packages/chaiNNer_external`): AUTOMATIC1111's
//! Stable Diffusion web UI API.

use std::io::Cursor;
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Result, anyhow, bail, ensure};
use base64::Engine;
use serde_json::{Value as Json, json};

use crate::image::Image;
use crate::node::{Ctx, Registry, out};
use crate::pyrandom::seed_to_u32;
use crate::value::{Args, Value};

const TXT2IMG: &str = "/sdapi/v1/txt2img";
const IMG2IMG: &str = "/sdapi/v1/img2img";
const INTERROGATE: &str = "/sdapi/v1/interrogate";
const OPTIONS: &str = "/sdapi/v1/options";
const EXTRA_SINGLE: &str = "/sdapi/v1/extra-single-image";
const TIMEOUT_MSG: &str = "Stable diffusion request timeout reached.";

pub fn register(r: &mut Registry) {
    r.regular("chainner:external_stable_diffusion:interrograte", interrogate);
    r.regular("chainner:external_stable_diffusion:img2img", img2img);
    r.regular("chainner:external_stable_diffusion:img2img_inpainting", inpaint);
    r.regular("chainner:external_stable_diffusion:img2img_outpainting", outpaint);
    r.regular("chainner:external_stable_diffusion:txt2img", txt2img);
    r.regular("chainner:external_stable_diffusion:upscaling", upscale);
}

fn request_timeout() -> f64 {
    std::env::var("STABLE_DIFFUSION_REQUEST_TIMEOUT").ok().filter(|v| !v.is_empty()).and_then(|v| v.parse().ok()).unwrap_or(600.0)
}

#[derive(Clone, Debug)]
struct Api {
    protocol: String,
    host: String,
    port: String,
}

impl Api {
    fn base_url(&self) -> String {
        format!("{}://{}:{}", self.protocol, self.host, self.port)
    }

    fn agent(timeout: f64) -> ureq::Agent {
        ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs_f64(timeout))).http_status_as_error(false).build().into()
    }

    fn handle(&self, method: &str, path: &str, r: Result<ureq::http::Response<ureq::Body>, ureq::Error>) -> Result<Json> {
        match r {
            Ok(mut resp) => {
                let status = resp.status().as_u16();
                let text = resp.body_mut().read_to_string().unwrap_or_default();
                ensure!(status == 200, "webui {method} request to {path} returned status code: {status}: {text}");
                Ok(serde_json::from_str(&text)?)
            }
            Err(ureq::Error::Timeout(_)) => bail!("{TIMEOUT_MSG}"),
            Err(_) => bail!("webui {method} request to {path} connection failed"),
        }
    }

    fn get(&self, path: &str, timeout: f64) -> Result<Json> {
        let r = Self::agent(timeout).get(format!("{}{path}", self.base_url())).call();
        self.handle("GET", path, r)
    }

    fn post(&self, path: &str, data: &Json) -> Result<Json> {
        let r = Self::agent(request_timeout()).post(format!("{}{path}", self.base_url())).send_json(data);
        self.handle("POST", path, r)
    }
}

/// `ApiConfig.from_env`: (protocols, host, ports).
fn config() -> (Vec<String>, String, Vec<String>) {
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let protocol = env("STABLE_DIFFUSION_PROTOCOL").map(|p| vec![p]).unwrap_or(vec!["https".into(), "http".into()]);
    let host = std::env::var("STABLE_DIFFUSION_HOST").unwrap_or("127.0.0.1".into());
    let port = env("STABLE_DIFFUSION_PORT").map(|p| vec![p]).unwrap_or(vec!["7860".into(), "7861".into()]);
    (protocol, host, port)
}

static CURRENT: Mutex<Option<Api>> = Mutex::new(None);

/// `get_verified_api`: the cached API if it still answers, else the first of all candidates that does.
fn verified_api() -> Option<Api> {
    let cached = CURRENT.lock().unwrap().clone();
    if let Some(api) = cached {
        if api.get(OPTIONS, 1.0).is_ok() {
            return Some(api);
        }
        *CURRENT.lock().unwrap() = None;
    }
    let (protocols, host, ports) = config();
    let apis: Vec<Api> = protocols.iter().flat_map(|p| ports.iter().map(move |port| (p.clone(), port.clone()))).map(|(protocol, port)| Api { protocol, host: host.clone(), port }).collect();
    let ok: Vec<bool> = std::thread::scope(|s| {
        let hs: Vec<_> = apis.iter().map(|a| s.spawn(move || a.get(OPTIONS, 1.0).is_ok())).collect();
        hs.into_iter().map(|h| h.join().unwrap_or(false)).collect()
    });
    let api = apis.into_iter().zip(ok).find(|(_, ok)| *ok).map(|(a, _)| a)?;
    eprintln!("Found stable diffusion API at {}", api.base_url());
    *CURRENT.lock().unwrap() = Some(api.clone());
    Some(api)
}

fn get_api() -> Result<Api> {
    if let Some(api) = CURRENT.lock().unwrap().clone() {
        return Ok(api);
    }
    verified_api().ok_or_else(|| anyhow!("No stable diffusion API found"))
}

/// `/features` entries for this package (`check_connection`).
pub fn features() -> Vec<Json> {
    let (enabled, details) = match verified_api() {
        Some(api) => (true, format!("Connected to {}", api.base_url())),
        None => {
            let (protocols, host, ports) = config();
            let mut url = host;
            if protocols.len() == 1 {
                url = format!("{}://{url}", protocols[0]);
            }
            if ports.len() == 1 {
                url += &format!(":{}", ports[0]);
            } else {
                url += &format!(" on ports {}", join_english(&ports));
            }
            (false, format!("No stable diffusion API found. Could not connect to {url}."))
        }
    };
    vec![json!({"packageId": "chaiNNer_external", "featureId": "webui", "enabled": enabled, "details": details})]
}

/// `join_english(items, "and")`.
fn join_english(v: &[String]) -> String {
    match v.len() {
        0 => String::new(),
        1 => v[0].clone(),
        2 => format!("{} and {}", v[0], v[1]),
        n => format!("{}, and {}", v[..n - 1].join(", "), v[n - 1]),
    }
}

/// `encode_base64_image`: 8-bit PNG, RGB(A) order.
fn encode(img: &Image) -> Result<String> {
    let (w, h, c) = (img.width as u32, img.height as u32, img.channels);
    let mut px = img.to_u8();
    if c >= 3 {
        for p in px.chunks_mut(c) {
            p.swap(0, 2);
        }
    }
    let ct = match c {
        1 => image::ExtendedColorType::L8,
        3 => image::ExtendedColorType::Rgb8,
        4 => image::ExtendedColorType::Rgba8,
        _ => bail!("unsupported channel count {c}"),
    };
    let mut buf = Vec::new();
    image::ImageEncoder::write_image(image::codecs::png::PngEncoder::new(&mut buf), &px, w, h, ct)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(buf))
}

/// `decode_base64_image`: PIL decode, BGR(A) order, normalized.
fn decode(b64: &str) -> Result<Image> {
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64.trim())?;
    let img = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format()?.decode()?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    let (c, data): (usize, Vec<f32>) = match img.color() {
        image::ColorType::L8 => (1, img.into_luma8().into_raw().into_iter().map(|v| v as f32 / 255.0).collect()),
        image::ColorType::La8 => (2, img.into_luma_alpha8().into_raw().into_iter().map(|v| v as f32 / 255.0).collect()),
        image::ColorType::L16 => (1, img.into_luma16().into_raw().into_iter().map(|v| v as f32 / 65535.0).collect()),
        image::ColorType::Rgba8 | image::ColorType::La16 | image::ColorType::Rgba16 => (4, img.into_rgba8().into_raw().into_iter().map(|v| v as f32 / 255.0).collect()),
        _ => (3, img.into_rgb8().into_raw().into_iter().map(|v| v as f32 / 255.0).collect()),
    };
    let mut data = data;
    if c >= 3 {
        for p in data.chunks_mut(c) {
            p.swap(0, 2);
        }
    }
    Image::from_data(w, h, c, data)
}

fn first_image(resp: &Json, key: &str) -> Result<Image> {
    let v = if key == "images" { &resp["images"][0] } else { &resp[key] };
    decode(v.as_str().ok_or_else(|| anyhow!("'{key}'"))?)
}

/// `nearest_valid_size`: multiples of 8.
fn valid(w: i64, h: i64) -> (i64, i64) {
    (w.div_euclid(8) * 8, h.div_euclid(8) * 8)
}

fn check_size(img: &Image, w: i64, h: i64) -> Result<()> {
    let (rw, rh) = (img.width as i64, img.height as i64);
    ensure!((rw, rh) == (w, h), "Expected the returned image to be {w}x{h}px but found {rw}x{rh}px instead ");
    Ok(())
}

fn seed(a: &Args, i: usize) -> Result<u32> {
    Ok(seed_to_u32(a.f64(i)? as i128))
}

fn interrogate(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let resp = get_api()?.post(INTERROGATE, &json!({"image": encode(&*a.image(0)?)?}))?;
    out([Value::Str(resp["caption"].as_str().ok_or_else(|| anyhow!("'caption'"))?.to_string())])
}

/// The img2img fields shared by img2img and inpainting, from input `o` (Prompt) on.
fn img2img_common(a: &Args, o: usize) -> Result<(serde_json::Map<String, Json>, i64, i64)> {
    let (w, h) = valid(a.i64(o + 8)?, a.i64(o + 9)?);
    let m = json!({
        "prompt": a.opt_str(o)?.unwrap_or_default(),
        "negative_prompt": a.opt_str(o + 1)?.unwrap_or_default(),
        "denoising_strength": a.f64(o + 2)?,
        "seed": seed(a, o + 3)?,
        "steps": a.i64(o + 4)?,
        "sampler_name": a.str(o + 5)?,
        "cfg_scale": a.f64(o + 6)?,
        "width": w,
        "height": h,
        "resize_mode": a.i64(o + 7)?,
        "tiling": a.bool(o + 10)?,
    });
    let Json::Object(m) = m else { unreachable!() };
    Ok((m, w, h))
}

fn img2img(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (mut m, w, h) = img2img_common(&a, 1)?;
    m.insert("init_images".into(), json!([encode(&*a.image(0)?)?]));
    let r = first_image(&get_api()?.post(IMG2IMG, &Json::Object(m))?, "images")?;
    check_size(&r, w, h)?;
    out([Value::image(r)])
}

fn inpaint(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (mut m, w, h) = img2img_common(&a, 2)?;
    let only_masked = a.str(15)? == "OnlyMasked";
    m.insert("init_images".into(), json!([encode(&img)?]));
    m.insert("mask".into(), json!(encode(&*a.image(1)?)?));
    m.insert("inpainting_fill".into(), json!(a.i64(14)?));
    m.insert("mask_blur".into(), json!(a.i64(13)?));
    m.insert("inpaint_full_res".into(), json!(only_masked));
    m.insert("inpaint_full_res_padding".into(), json!(a.i64(16)?));
    let r = first_image(&get_api()?.post(IMG2IMG, &Json::Object(m))?, "images")?;
    if only_masked {
        check_size(&r, img.width as i64, img.height as i64)?;
    } else {
        check_size(&r, w, h)?;
    }
    out([Value::image(r)])
}

fn outpaint(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let (w, h) = valid(a.i64(9)?, a.i64(10)?);
    let pixels = a.i64(11)?;
    let (mut ew, mut eh) = (img.width as i64, img.height as i64);
    let mut dirs = vec![];
    for (k, name) in [(13, "left"), (14, "right"), (15, "up"), (16, "down")] {
        if a.bool(k)? {
            dirs.push(name);
            if k <= 14 {
                ew += pixels;
            } else {
                eh += pixels;
            }
        }
    }
    let (ew, eh) = ((ew as f64 / 64.0).ceil() as i64 * 64, (eh as f64 / 64.0).ceil() as i64 * 64);
    let direction = dirs.join(",");
    let mut m = json!({
        "init_images": [encode(&img)?],
        "prompt": a.opt_str(1)?.unwrap_or_default(),
        "negative_prompt": a.opt_str(2)?.unwrap_or_default(),
        "denoising_strength": a.f64(3)?,
        "seed": seed(&a, 4)?,
        "steps": a.i64(5)?,
        "sampler_name": a.str(6)?,
        "cfg_scale": a.f64(7)?,
        "width": w,
        "height": h,
        "resize_mode": a.i64(8)?,
    });
    let mask_blur = a.i64(12)?;
    match a.i64(17)? {
        0 => {
            m["script_name"] = json!("Poor man's outpainting");
            m["script_args"] = json!([pixels, mask_blur, a.i64(18)?, direction]);
        }
        1 => {
            m["script_name"] = json!("Outpainting MK2");
            m["script_args"] = json!(["", pixels, mask_blur, direction, a.f64(19)?, a.f64(20)?]);
        }
        _ => {}
    }
    let r = first_image(&get_api()?.post(IMG2IMG, &m)?, "images")?;
    check_size(&r, ew, eh)?;
    out([Value::image(r)])
}

fn txt2img(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let (w, h) = valid(a.i64(6)?, a.i64(7)?);
    let m = json!({
        "prompt": a.opt_str(0)?.unwrap_or_default(),
        "negative_prompt": a.opt_str(1)?.unwrap_or_default(),
        "seed": seed(&a, 2)?,
        "steps": a.i64(3)?,
        "sampler_name": a.str(4)?,
        "cfg_scale": a.f64(5)?,
        "width": w,
        "height": h,
        "tiling": a.bool(8)?,
    });
    let r = first_image(&get_api()?.post(TXT2IMG, &m)?, "images")?;
    check_size(&r, w, h)?;
    out([Value::image(r)])
}

fn upscale(_: &Ctx, a: Args) -> Result<Vec<Value>> {
    let img = a.image(0)?;
    let scale_by = a.str(1)? == "ScaleBy";
    let factor = a.f64(2)?;
    let (w, h) = (a.i64(3)?, a.i64(4)?);
    let crop = a.bool(5)?;
    let u2 = if a.bool(7)? { a.str(8)? } else { "None".into() };
    let m = json!({
        "resize_mode": if scale_by { 0 } else { 1 },
        "show_extras_results": false,
        "gfpgan_visibility": 0.0,
        "codeformer_visibility": 0.0,
        "codeformer_weight": 0.0,
        "upscaling_resize": factor,
        "upscaling_resize_w": w,
        "upscaling_resize_h": h,
        "upscaling_crop": crop,
        "upscaler_1": a.str(6)?,
        "upscaler_2": u2,
        "extras_upscaler_2_visibility": a.f64(9)?,
        "upscale_first": false,
        "image": encode(&img)?,
    });
    let r = first_image(&get_api()?.post(EXTRA_SINGLE, &m)?, "image")?;
    let (iw, ih) = (img.width as f64, img.height as f64);
    let (rw, rh) = (r.width as i64, r.height as i64);
    let larger = (w as f64 / iw).max(h as f64 / ih);
    let expected = if !scale_by {
        if crop { (w, h) } else { ((iw * larger) as i64, (ih * larger) as i64) }
    } else {
        ((iw * factor) as i64, (ih * factor) as i64)
    };
    ensure!((rw, rh) == expected, "Expected the returned image to be {w}x{h}px but found {rw}x{rh}px instead ");
    out([Value::image(r)])
}
