//! Load Video / Save Video through FFmpeg (the integrated copy in the storage
//! directory like the Python backend, else the one on PATH), with the same
//! command lines that ffmpeg-python builds.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value as Json;

use crate::image::Image;
use crate::node::{Collector, Ctx, Generated, Registry, out};
use crate::nodes::standard::io::split_file_path;
use crate::ops::pil;
use crate::value::{Args, Value};

pub fn register(r: &mut Registry) {
    r.generator("chainner:image:load_video", load_video);
    r.collector("chainner:image:save_video", save_video);
}

/// The audio of a video file (ffmpeg-python's `ffmpeg.input(path).audio`).
#[derive(Debug)]
pub struct AudioStream(pub PathBuf);

struct Ffmpeg {
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
}

fn ffmpeg_url() -> &'static str {
    if cfg!(windows) {
        "https://github.com/chaiNNer-org/ffmpeg-rehost/releases/download/ffmpeg/ffmpeg-win32-x64.zip"
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "https://github.com/chaiNNer-org/ffmpeg-rehost/releases/download/ffmpeg/ffmpeg-darwin-arm64.zip"
    } else if cfg!(target_os = "macos") {
        "https://github.com/chaiNNer-org/ffmpeg-rehost/releases/download/ffmpeg/ffmpeg-darwin-x64.zip"
    } else {
        "https://github.com/chaiNNer-org/ffmpeg-rehost/releases/download/ffmpeg/ffmpeg-linux-x64.zip"
    }
}

fn on_path(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|p| std::env::split_paths(&p).map(|d| d.join(name)).find(|f| f.is_file()))
}

/// `FFMpegEnv.get_integrated`, falling back to a system FFmpeg before
/// downloading chaiNNer's build.
fn ffmpeg_env(ctx: &Ctx) -> Result<Ffmpeg> {
    let exe = |n: &str| if cfg!(windows) { format!("{n}.exe") } else { n.to_string() };
    let base = ctx.storage_dir.join("ffmpeg");
    let (ff, fp) = (base.join(exe("ffmpeg")), base.join(exe("ffprobe")));
    if ff.exists() {
        return Ok(Ffmpeg { ffmpeg: ff, ffprobe: fp });
    }
    if let (Some(ff), Some(fp)) = (on_path(&exe("ffmpeg")), on_path(&exe("ffprobe"))) {
        return Ok(Ffmpeg { ffmpeg: ff, ffprobe: fp });
    }
    eprintln!("[INFO] Integrated FFMPEG not found at {}; downloading", ff.display());
    std::fs::create_dir_all(&base)?;
    let zip = base.join("_ffmpeg.zip");
    let ok = |c: &mut Command| c.status().map(|s| s.success()).unwrap_or(false);
    if !ok(Command::new("curl").args(["-sSfL", "-o"]).arg(&zip).arg(ffmpeg_url())) {
        bail!("Failed to download FFMPEG");
    }
    let extracted = ok(Command::new("unzip").arg("-oq").arg(&zip).arg("-d").arg(&base))
        || ok(Command::new("bsdtar").arg("-xf").arg(&zip).arg("-C").arg(&base))
        || ok(Command::new("tar").arg("-xf").arg(&zip).arg("-C").arg(&base));
    let _ = std::fs::remove_file(&zip);
    ensure!(extracted && ff.exists(), "Failed to extract FFMPEG");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for f in [&ff, &fp] {
            let _ = std::fs::set_permissions(f, std::fs::Permissions::from_mode(0o755));
        }
    }
    Ok(Ffmpeg { ffmpeg: ff, ffprobe: fp })
}

struct Metadata {
    width: usize,
    height: usize,
    fps: f64,
    frame_count: usize,
}

fn probe(env: &Ffmpeg, path: &Path) -> Result<Metadata> {
    let o = Command::new(&env.ffprobe).args(["-show_format", "-show_streams", "-of", "json"]).arg(path).output().context("Failed to run ffprobe")?;
    if !o.status.success() {
        bail!("ffprobe error: {}", String::from_utf8_lossy(&o.stderr).trim());
    }
    let j: Json = serde_json::from_slice(&o.stdout)?;
    let format = j.get("format").ok_or_else(|| anyhow!("Failed to get video format. Please report."))?;
    let stream = j["streams"]
        .as_array()
        .and_then(|s| s.iter().find(|s| s["codec_type"] == "video"))
        .ok_or_else(|| anyhow!("No video stream found in file"))?;
    let num = |v: &Json| v.as_u64().map(|x| x as f64).or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()));
    let width = num(&stream["width"]).ok_or_else(|| anyhow!("No width found in video stream"))? as usize;
    let height = num(&stream["height"]).ok_or_else(|| anyhow!("No height found in video stream"))? as usize;
    let fps = stream["r_frame_rate"].as_str().ok_or_else(|| anyhow!("No fps found in video stream"))?;
    let (n, d) = fps.split_once('/').unwrap_or((fps, "1"));
    let fps = n.parse::<i64>()? as f64 / d.parse::<i64>()? as f64;
    let frame_count = match num(&stream["nb_frames"]) {
        Some(n) => n,
        None => {
            let dur = num(&stream["duration"]).or_else(|| num(&format["duration"])).ok_or_else(|| {
                anyhow!("No frame count or duration found in video stream. Unable to determine video length. Please report.")
            })?;
            dur * fps
        }
    } as usize;
    Ok(Metadata { width, height, fps, frame_count })
}

struct Frames {
    child: Child,
    w: usize,
    h: usize,
    index: usize,
    limit: Option<usize>,
}

impl Iterator for Frames {
    type Item = Result<Vec<Value>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.limit.is_some_and(|l| self.index >= l) {
            let _ = self.child.kill();
            let _ = self.child.wait();
            return None;
        }
        let mut buf = vec![0u8; self.w * self.h * 3];
        let stdout = self.child.stdout.as_mut()?;
        let mut got = 0;
        while got < buf.len() {
            match stdout.read(&mut buf[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) => return Some(Err(e.into())),
            }
        }
        if got == 0 {
            let _ = self.child.wait();
            return None;
        }
        // a short last read becomes a partial frame in NumPy and fails there too
        if got < buf.len() {
            return Some(Err(anyhow!("cannot reshape array of size {got} into shape ({},{},3)", self.h, self.w)));
        }
        let img = pil::from_u8(&pil::U8 { w: self.w, h: self.h, c: 3, data: buf });
        let i = self.index;
        self.index += 1;
        Some(Ok(vec![Value::image(img), Value::Number(i as f64)]))
    }
}

impl Drop for Frames {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn load_video(ctx: &Ctx, a: Args) -> Result<Generated> {
    let path = a.path(0)?;
    let use_limit = a.bool(1)?;
    let limit = a.usize(2)?;
    let (dir, name, _) = split_file_path(&path);
    let env = ffmpeg_env(ctx)?;
    let meta = probe(&env, &path)?;
    let mut frame_count = meta.frame_count;
    if use_limit {
        frame_count = frame_count.min(limit);
    }
    let child = Command::new(&env.ffmpeg)
        .arg("-i")
        .arg(&path)
        .args([
            "-f",
            "rawvideo",
            "-loglevel",
            "error",
            "-pix_fmt",
            "bgr24",
            "-sws_flags",
            "lanczos+accurate_rnd+full_chroma_int+full_chroma_inp+bitexact",
            "pipe:",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .context("Failed to start ffmpeg")?;
    let frames = Frames { child, w: meta.width, h: meta.height, index: 0, limit: use_limit.then_some(limit) };
    Ok(Generated {
        outputs: vec![
            Value::None,
            Value::None,
            Value::Path(dir),
            Value::Str(name),
            Value::Number(meta.fps),
            Value::Opaque(std::sync::Arc::new(AudioStream(path))),
        ],
        expected_length: frame_count,
        items: Box::new(frames),
        fail_fast: true,
    })
}

// ------------------------------------------------------------------ save

#[derive(Clone, Copy, PartialEq, Eq)]
enum Container {
    Mkv,
    Mp4,
    Mov,
    Webm,
    Avi,
    Gif,
}

impl Container {
    fn parse(s: &str) -> Result<Container> {
        Ok(match s {
            "mkv" => Container::Mkv,
            "mp4" => Container::Mp4,
            "mov" => Container::Mov,
            "webm" => Container::Webm,
            "avi" => Container::Avi,
            "gif" => Container::Gif,
            _ => bail!("Unknown container: {s}"),
        })
    }

    fn ext(self) -> &'static str {
        match self {
            Container::Mkv => "mkv",
            Container::Mp4 => "mp4",
            Container::Mov => "mov",
            Container::Webm => "webm",
            Container::Avi => "avi",
            Container::Gif => "gif",
        }
    }

    fn encoders(self) -> &'static [&'static str] {
        match self {
            Container::Mkv => &["libx264", "libx265", "libvpx-vp9", "ffv1"],
            Container::Mp4 => &["libx264", "libx265", "libvpx-vp9"],
            Container::Mov => &["libx264", "libx265"],
            Container::Webm => &["libvpx-vp9"],
            Container::Avi => &["libx264"],
            Container::Gif => &[],
        }
    }
}

struct VideoWriter {
    env: Ffmpeg,
    container: Container,
    encoder: String,
    fps: f64,
    audio: Option<PathBuf>,
    audio_settings: String,
    save_path: PathBuf,
    /// output options in ffmpeg-python's (sorted) order
    output_params: Vec<(String, String)>,
    global_params: Vec<String>,
    child: Option<(Child, ChildStdin)>,
    size: (usize, usize),
}

impl VideoWriter {
    fn start(&mut self, w: usize, h: usize) -> Result<()> {
        if matches!(self.encoder.as_str(), "libx264" | "libx265") {
            ensure!(h % 2 == 0 && w % 2 == 0, "The \"{}\" encoder requires an even-number frame resolution.", self.encoder);
        }
        let mut cmd = Command::new(&self.env.ffmpeg);
        cmd.args(["-f", "rawvideo", "-loglevel", "error", "-pix_fmt", "bgr24", "-r"])
            .arg(fmt_num(self.fps))
            .arg("-s")
            .arg(format!("{w}x{h}"))
            .args(["-i", "pipe:"]);
        for (k, v) in &self.output_params {
            cmd.arg(format!("-{k}")).arg(v);
        }
        cmd.arg(&self.save_path).args(&self.global_params).arg("-y").stdin(Stdio::piped()).stdout(Stdio::null());
        let mut child = cmd.spawn().context("Failed to open video writer")?;
        let stdin = child.stdin.take().ok_or_else(|| anyhow!("Failed to open video writer"))?;
        self.child = Some((child, stdin));
        self.size = (w, h);
        Ok(())
    }

    fn write_frame(&mut self, img: &Image) -> Result<()> {
        if self.child.is_none() {
            self.start(img.width, img.height)?;
        }
        ensure!((img.width, img.height) == self.size, "All frames of a video must have the same size");
        let frame = pil::to_u8(&img.with_channels(3)).data;
        let (_, stdin) = self.child.as_mut().unwrap();
        stdin.write_all(&frame).context("Failed to write the frame to ffmpeg")?;
        Ok(())
    }

    fn close(mut self) -> Result<()> {
        if let Some((mut child, stdin)) = self.child.take() {
            drop(stdin);
            let status = child.wait()?;
            ensure!(status.success(), "ffmpeg failed to encode the video ({status})");
        }
        let Some(audio) = self.audio.take() else { return Ok(()) };
        if !self.save_path.exists() {
            eprintln!("[ERROR] Video file not found at {}", self.save_path.display());
            return Ok(());
        }
        let ext = self.save_path.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
        let stem = self.save_path.with_extension("");
        let av = PathBuf::from(format!("{}_av{ext}", stem.display()));
        let mut params: Vec<(&str, &str)> = vec![("acodec", "copy"), ("vcodec", "copy")];
        if self.container == Container::Webm {
            if matches!(self.audio_settings.as_str(), "transcode" | "auto") {
                params = vec![("acodec", "libopus"), ("b:a", "320k"), ("vcodec", "copy")];
            } else {
                eprintln!("[WARNING] Failed to copy audio to video: WebM does not support {}", self.audio_settings);
                return Ok(());
            }
        } else if self.audio_settings == "transcode" {
            params = vec![("acodec", "aac"), ("b:a", "320k"), ("vcodec", "copy")];
        }
        let mut cmd = Command::new(&self.env.ffmpeg);
        cmd.arg("-i").arg(&self.save_path).arg("-i").arg(&audio).args(["-map", "0", "-map", "1:a"]);
        for (k, v) in params {
            cmd.arg(format!("-{k}")).arg(v);
        }
        let o = cmd.arg(&av).arg("-y").stdin(Stdio::null()).output()?;
        if !o.status.success() {
            eprintln!("[ERROR] FFmpeg error: {}", String::from_utf8_lossy(&o.stderr).trim());
            let _ = std::fs::remove_file(&av);
            return Ok(());
        }
        if av.exists() {
            std::fs::remove_file(&self.save_path)?;
            std::fs::rename(&av, &self.save_path)?;
        } else {
            eprintln!("[ERROR] Expected output file not created: {}", av.display());
        }
        Ok(())
    }
}

/// Python's `str(float)`/`str(int)` for command-line numbers.
fn fmt_num(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e16 { format!("{v:.1}") } else { format!("{v}") }
}

struct SaveVideo(Option<VideoWriter>);

impl Collector for SaveVideo {
    fn iterate(&mut self, ctx: &Ctx, inputs: Args) -> Result<()> {
        ctx.check()?;
        self.0.as_mut().unwrap().write_frame(&*inputs.image(0)?)
    }

    fn complete(mut self: Box<Self>, _: &Ctx) -> Result<Vec<Value>> {
        self.0.take().unwrap().close()?;
        out([])
    }
}

fn simple_format(fmt: &str, quality: i64) -> Result<(Container, &'static str, &'static str, i64)> {
    let (container, encoder) = match fmt {
        "mp4_h264" => (Container::Mp4, "libx264"),
        "mp4_h265" => (Container::Mp4, "libx265"),
        "webm" => (Container::Webm, "libvpx-vp9"),
        "gif" => (Container::Gif, "libx264"),
        f => bail!("Unknown video format {f}"),
    };
    let crf = ((100 - quality) as f64 / 100.0 * 51.0) as i64;
    let preset = match quality {
        q if q > 95 => "veryslow",
        q if q > 80 => "slower",
        q if q > 60 => "slow",
        q if q >= 50 => "medium",
        q if q > 35 => "fast",
        q if q > 20 => "veryfast",
        _ => "ultrafast",
    };
    Ok((container, encoder, preset, crf))
}

fn save_video(ctx: &Ctx, a: Args) -> Result<Box<dyn Collector>> {
    let save_dir = a.path(1)?;
    let name = a.str(2)?;
    let advanced = a.i64(3)? == 1;
    let (container, encoder, preset, crf) = if advanced {
        (Container::parse(&a.choice(4)?)?, a.choice(5)?, a.choice(6)?, a.i64(7)?)
    } else {
        let (c, e, p, q) = simple_format(&a.choice(9)?, a.i64(10)?)?;
        (c, e.to_string(), p.to_string(), q)
    };
    let fps = a.f64(11)?;
    let mut audio = match a.raw(12) {
        Value::Opaque(o) => (**o).as_any().downcast_ref::<AudioStream>().map(|s| s.0.clone()),
        _ => None,
    };
    let audio_settings = a.choice(13)?;
    let save_path = std::path::absolute(save_dir.join(format!("{name}.{}", container.ext())))?;
    if let Some(p) = save_path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut params: std::collections::BTreeMap<String, String> = [
        ("pix_fmt".to_string(), "yuv420p".to_string()),
        ("r".to_string(), fmt_num(fps)),
        ("movflags".to_string(), "faststart".to_string()),
    ]
    .into();
    if container.encoders().contains(&encoder.as_str()) {
        params.insert("vcodec".into(), encoder.clone());
        if matches!(encoder.as_str(), "libx264" | "libx265") {
            params.insert("preset".into(), preset);
        }
        if matches!(encoder.as_str(), "libx264" | "libx265" | "libvpx-vp9") {
            params.insert("crf".into(), crf.to_string());
        }
    }
    let mut global = Vec::new();
    if advanced {
        if let Some(extra) = a.opt_str(8)? {
            let joined = format!(" {}", extra.split_whitespace().collect::<Vec<_>>().join(" "));
            for parameter in joined.split(" -").skip(1) {
                let parts: Vec<&str> = parameter.split(' ').collect();
                if parts.len() == 2 {
                    let (key, value) = (parts[0], parts[1]);
                    if ["filename", "vcodec", "crf", "preset", "c:"].iter().any(|n| key.starts_with(n)) {
                        bail!("Duplicate parameter: -{parameter}");
                    }
                    params.insert(key.to_string(), value.to_string());
                } else {
                    global.push(format!("-{parameter}"));
                }
            }
        }
    }
    if container == Container::Gif {
        audio = None;
    }
    let writer = VideoWriter {
        env: ffmpeg_env(ctx)?,
        container,
        encoder,
        fps,
        audio,
        audio_settings,
        save_path,
        output_params: params.into_iter().collect(),
        global_params: global,
        child: None,
        size: (0, 0),
    };
    Ok(Box::new(SaveVideo(Some(writer))))
}
