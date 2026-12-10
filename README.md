# chaiNNer-rs

![Static Badge](https://img.shields.io/badge/CLAUDE-VIBECODED?style=for-the-badge&logo=claude&label=VIBECODED&labelColor=%23333333&color=%23de7356)

<p align="center"><img src="app/data/io.github.TheElevatedOne.chaiNNer_rs.png" alt="chaiNNer icon" width="128"></p>

A node-based image processing and AI upscaling app for Linux, Windows and macOS. It is a fork of
[chaiNNer][upstream] that replaces both the Electron/TypeScript front-end and the Python backend with native Rust.
The backend (`chainner-backend`) serves the same HTTP API as chaiNNer's, runs AI models on [Burn][burn] (wgpu:
Vulkan, Metal, DirectX 12), and treats AMD and Intel GPUs the same as Nvidia ones.

![Node editor with a Create Noise → Box Blur → View Image chain after a run, showing the preview](docs/screenshots/editor.png)

## Features

- **Same editor as chaiNNer**: the node palette, the canvas, the node look, the type checks on connections, the
  search menu, and the same shortcuts and menus. The front-end is written in Rust with [egui][egui] and drawn on
  the GPU through wgpu (Vulkan, Metal, DirectX 12 or OpenGL).
- **Opens every chaiNNer chain**: `.chn` files from any chaiNNer version are converted with chaiNNer's own
  migrations (run in an embedded JavaScript engine), so they load exactly as they do in chaiNNer. All 46 test
  chains in `tests/data/` load.
- **Missing nodes stay in the chain**: a node whose package isn't installed (for example PyTorch) is kept with
  its settings and connections. It is marked with a warning and a **Manage Dependencies** button, and becomes
  a normal node once the package is installed.
- **AMD, Intel and Nvidia GPUs, no Python**: PyTorch (`.pth`/`.safetensors`), ONNX and NCNN models run on
  any GPU with Vulkan, Metal or DirectX 12 through Burn and wgpu, or on the CPU. Nothing has to be downloaded
  or installed on the first start.
- **Parallel batches**: Load Images, Load Video and the other batch nodes can process several items at the
  same time, with one model copy per worker (see [Parallel batch processing](#parallel-batch-processing)).
- **The same nodes**: chaiNNer's image, PyTorch, NCNN, ONNX and external Stable Diffusion nodes, checked
  against the Python backend output by output (`backend-rs/tools/parity*.py`). The TensorRT package is not
  ported yet.
- **Small and quick to start**: one ~40 MB executable instead of an Electron runtime.

![An old chain that uses PyTorch nodes, opened without PyTorch installed: the nodes are kept with a warning](docs/screenshots/missing-nodes.png)

## Requirements

- A GPU with Vulkan, Metal, DirectX 12 or OpenGL 3.3 for the interface.
- For AI nodes on a GPU: a Vulkan (Linux, Windows), Metal (macOS) or DirectX 12 (Windows) driver. Any vendor
  works; without a usable GPU the nodes run on the CPU.

## Building

You need Rust 1.95 or newer.

```sh
git clone https://github.com/TheElevatedOne/chaiNNer.git
cd chaiNNer
cargo build --release --manifest-path backend-rs/Cargo.toml
cargo build --release --manifest-path app/Cargo.toml
./app/target/release/chainner-rs
```

| Part | Binary | Use it for |
|---|---|---|
| `app/` | `chainner-rs` | The node editor. Starts the backend itself. |
| `backend-rs/` | `chainner-backend` | The processing backend (HTTP API on `127.0.0.1:PORT`). Run `chainner-backend --help`. |

The app looks for `chainner-backend` in this order:

1. `CHAINNER_BACKEND` (the binary or its directory)
2. next to the `chainner-rs` executable (portable folder)
3. `../lib/chainner-rs/` next to the executable (system install)
4. `backend-rs/target/release/` (then `debug/`) in the source tree it was built from

To install system-wide, copy these files:

| File | Install to |
|---|---|
| `app/target/release/chainner-rs` | `/usr/bin/` |
| `backend-rs/target/release/chainner-backend` | `/usr/lib/chainner-rs/` |
| `app/data/io.github.TheElevatedOne.chaiNNer_rs.desktop` | `/usr/share/applications/` |
| `app/data/io.github.TheElevatedOne.chaiNNer_rs.metainfo.xml` | `/usr/share/metainfo/` |
| `app/data/io.github.TheElevatedOne.chaiNNer_rs.mime.xml` | `/usr/share/mime/packages/` |
| `app/data/io.github.TheElevatedOne.chaiNNer_rs.png` | `/usr/share/icons/hicolor/256x256/apps/` |
| `app/completions/chainner-rs.bash` | `/usr/share/bash-completion/completions/chainner-rs` |
| `app/completions/_chainner-rs` | `/usr/share/zsh/site-functions/` |
| `app/completions/chainner-rs.fish` | `/usr/share/fish/vendor_completions.d/` |

Run the tests with `cargo test` in `app/`. `backend-rs/tools/` has the scripts that compare the backend with
chaiNNer's Python backend (they need a Python checkout of the `main` branch running).

## Usage

```sh
chainner-rs                    # start with an empty chain (or the startup template)
chainner-rs upscale.chn        # open a chain
```

```text
Usage: chainner-rs [OPTIONS] [CHAIN.chn]

Options:
  --backend URL        Use an already running backend instead of starting one
  --profile DIR        Use DIR for settings and data (throwaway profile)
  --screenshot FILE    Start, wait until the nodes are loaded (and the chain is
                       open), save the window as PNG FILE and quit
  --run                With --screenshot: run the chain first
  --self-test          Run internal checks (no window), then exit
  --version            Print the version
  -h, --help           Show this help

Environment: CHAINNER_PROFILE (like --profile), CHAINNER_BACKEND (the chainner-backend
binary or its directory), CHAINNER_VERBOSE=1 (all backend log lines),
HSA_OVERRIDE_GFX_VERSION (AMD ROCm; set automatically for RDNA 2/3 cards).
```

The shortcuts are chaiNNer's: <kbd>Ctrl</kbd>+<kbd>O</kbd>/<kbd>S</kbd> open and save,
<kbd>F5</kbd> runs the chain, <kbd>F6</kbd> pauses, <kbd>F7</kbd> stops, <kbd>Ctrl</kbd>+<kbd>Z</kbd>/<kbd>Y</kbd>
undo and redo, <kbd>Ctrl</kbd>+<kbd>D</kbd> duplicates, <kbd>Ctrl</kbd>+<kbd>0</kbd> fits the view, and a right
click on the canvas opens the node search.

### Parallel batch processing

Set **Settings → Processing → Batch processing → Parallel batch workers** to the number of items to process at
the same time.

| Setting | Default | What it does |
|---|---|---|
| Parallel batch workers | `1` | Items of a batch processed at once. `1` processes them one after another, as in chaiNNer. |
| Separate model instances per worker | on | Every worker loads its own copy of models and other inputs that are outside the batch. Off: the first item loads them and all workers share that copy, which uses less VRAM. |

Collectors (for example Merge Spritesheet) still receive the items in their original order, and the outputs
are the same as with one worker. PyTorch's automatic tile size divides the free VRAM between the workers.
More workers help most when a chain mixes file I/O, CPU nodes and the GPU. A chain that already keeps the GPU
busy (large images, big models) gains little.

## Configuration

Settings are stored in `settings.json` in:

- Linux: `~/.config/chaiNNer-rs/`
- Windows: `%APPDATA%\chaiNNer-rs\`
- macOS: `~/Library/Application Support/chaiNNer-rs/`

The backend's storage (downloaded models, caches) is in the data directory (`~/.local/share/chaiNNer-rs/` on
Linux). chaiNNer's own settings are never read or changed.

## Differences from chaiNNer

- The front-end is native Rust (egui) instead of Electron, React and TypeScript.
- The backend is Rust instead of Python: no Python, PyTorch, ONNX Runtime or NCNN installs, and the same GPU
  support for every vendor (Burn on wgpu).
- PyTorch → ONNX conversion keeps dynamic image sizes for most architectures; Swin-type models are exported for a
  fixed 64×64 input.
- Conversions also run backwards: **Convert To PyTorch** (ONNX) recovers the PyTorch model from an ONNX file exported
  from PyTorch (by chaiNNer or `torch.onnx`), and **Convert To ONNX** (NCNN) turns an NCNN model into ONNX. NCNN →
  PyTorch is not possible, because NCNN files don't keep the weights' names.
- Batches can run in parallel.
- Unknown nodes in a chain are kept instead of removed.
- Not ported yet: the TensorRT nodes (Nvidia only).

Not done yet: release builds, AUR packages and CI for the Rust app.

## License

GPL-3.0, like chaiNNer. See [LICENSE](LICENSE). Not affiliated with the chaiNNer project.

[upstream]: https://github.com/chaiNNer-org/chaiNNer
[egui]: https://github.com/emilk/egui
[burn]: https://github.com/tracel-ai/burn
