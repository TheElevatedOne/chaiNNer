# chaiNNer-rs

![Static Badge](https://img.shields.io/badge/CLAUDE-VIBECODED?style=for-the-badge&logo=claude&label=VIBECODED&labelColor=%23333333&color=%23de7356)

<p align="center"><img src="src/public/icons/png/256x256.png" alt="chaiNNer icon" width="128"></p>

A node-based image processing and AI upscaling app for Linux, Windows and macOS. It is a fork of
[chaiNNer][upstream] that replaces the Electron/TypeScript front-end with a native Rust one and keeps chaiNNer's
Python backend. The backend has been reworked so AMD and Intel GPUs work as well as Nvidia ones.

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
- **AMD, Intel and Nvidia GPUs**: the backend detects GPUs of all three vendors and installs the matching
  PyTorch build: ROCm 6.3 for AMD on Linux, XPU for Intel Arc, CUDA 12.6/12.8 for Nvidia, CPU otherwise.
  ONNX Runtime prefers CUDA, then ROCm, MIGraphX, DirectML, then the CPU.
- **Parallel batches**: Load Images, Load Video and the other batch nodes can process several items at the
  same time, with one model copy per worker (see [Parallel batch processing](#parallel-batch-processing)).
- **The same backend and nodes**: all of chaiNNer's nodes (image, PyTorch, NCNN, ONNX, TensorRT, external
  Stable Diffusion), the dependency manager and the integrated Python work as in chaiNNer.
- **Small and quick to start**: one ~40 MB executable instead of an Electron runtime.

![An old chain that uses PyTorch nodes, opened without PyTorch installed: the nodes are kept with a warning](docs/screenshots/missing-nodes.png)

## Requirements

- A GPU with Vulkan, Metal, DirectX 12 or OpenGL 3.3 for the interface.
- Python 3.11 for the backend. chaiNNer-rs downloads its own copy (python-build-standalone 3.11.5) on the
  first start unless you choose a system Python under **Settings → Python**.
- For AI nodes on a GPU:
  - **AMD**: Linux with the `amdgpu` driver and `/dev/kfd` (ROCm). No system ROCm install is needed, because the
    PyTorch wheels bring their own. RX 6000/7000 cards that ROCm doesn't list officially get
    `HSA_OVERRIDE_GFX_VERSION` set automatically. On Windows, use the NCNN nodes (Vulkan) or ONNX with
    DirectML.
  - **Nvidia**: a driver for CUDA 12.6 (GTX 900/1000) or 12.8 (RTX and newer).
  - **Intel Arc**: Linux or Windows with the Intel GPU driver.

## Building

You need Rust 1.95 or newer.

```sh
git clone https://github.com/TheElevatedOne/chaiNNer.git
cd chaiNNer/app
cargo build --release
./target/release/chainner-rs
```

The app looks for the backend's `run.py` in this order:

1. the directory in `CHAINNER_BACKEND`
2. `../share/chainner-rs/backend/src/run.py` next to the executable (system install)
3. `backend/src/run.py` next to the executable (portable folder)
4. `backend/src/run.py` in the source tree it was built from

To install system-wide, copy these files:

| File | Install to |
|---|---|
| `app/target/release/chainner-rs` | `/usr/bin/` |
| `backend/` | `/usr/share/chainner-rs/backend/` |
| `app/data/io.github.TheElevatedOne.chaiNNer_rs.desktop` | `/usr/share/applications/` |
| `app/data/io.github.TheElevatedOne.chaiNNer_rs.metainfo.xml` | `/usr/share/metainfo/` |
| `app/data/io.github.TheElevatedOne.chaiNNer_rs.mime.xml` | `/usr/share/mime/packages/` |
| `app/data/io.github.TheElevatedOne.chaiNNer_rs.png` | `/usr/share/icons/hicolor/256x256/apps/` |
| `app/completions/chainner-rs.bash` | `/usr/share/bash-completion/completions/chainner-rs` |
| `app/completions/_chainner-rs` | `/usr/share/zsh/site-functions/` |
| `app/completions/chainner-rs.fish` | `/usr/share/fish/vendor_completions.d/` |

Run the tests with `cargo test` in `app/`.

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

Environment: CHAINNER_PROFILE (like --profile), CHAINNER_BACKEND (directory of the
backend's run.py), CHAINNER_VERBOSE=1 (all backend log lines),
HSA_OVERRIDE_GFX_VERSION (AMD ROCm; set automatically for RDNA 2/3 cards).
```

The shortcuts are chaiNNer's: <kbd>Ctrl</kbd>+<kbd>O</kbd>/<kbd>S</kbd> open and save,
<kbd>F5</kbd> runs the chain, <kbd>F6</kbd> pauses, <kbd>F7</kbd> stops, <kbd>Ctrl</kbd>+<kbd>Z</kbd>/<kbd>Y</kbd>
undo and redo, <kbd>Ctrl</kbd>+<kbd>D</kbd> duplicates, <kbd>Ctrl</kbd>+<kbd>0</kbd> fits the view, and a right
click on the canvas opens the node search.

### Parallel batch processing

Set **Settings → Python → Batch processing → Parallel batch workers** to the number of items to process at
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

The integrated Python, installed packages and the backend's logs are in the data directory
(`~/.local/share/chaiNNer-rs/` on Linux). chaiNNer's own settings are never read or changed.

## Differences from chaiNNer

- The front-end is native Rust (egui) instead of Electron, React and TypeScript.
- AMD GPUs get ROCm PyTorch on Linux, and Intel Arc gets XPU PyTorch. chaiNNer installs CUDA or CPU builds
  only.
- Fake Nvidia devices reported by ZLUDA's NVML library are ignored, so they no longer cause CUDA packages to
  be installed on AMD systems.
- Batches can run in parallel.
- Unknown nodes in a chain are kept instead of removed.
- Backend fixes: the dependency installer reinstalls PyTorch when the build (CUDA/ROCm/CPU) changes, passes
  several package indexes correctly, pins setuptools below 81 (the backend needs `pkg_resources`), and the
  backend forwards query parameters to its worker.

Not done yet: release builds, AUR packages and CI. The Electron front-end in `src/` is still in the tree as a
reference and will be removed.

## License

GPL-3.0, like chaiNNer. See [LICENSE](LICENSE). Not affiliated with the chaiNNer project.

[upstream]: https://github.com/chaiNNer-org/chaiNNer
[egui]: https://github.com/emilk/egui
