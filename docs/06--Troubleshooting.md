# Troubleshooting

## AI nodes run on the CPU instead of the GPU

The backend uses the GPU through wgpu (Vulkan on Linux and Windows, Metal on macOS, DirectX 12 on Windows).

- Check that **Settings → Processing → PyTorch → Use CPU Mode** is off.
- Make sure a Vulkan driver is installed: `vulkaninfo --summary` (Linux, from `vulkan-tools`) should list your
  GPU. On Linux, AMD uses Mesa's RADV, Intel uses Mesa's ANV, and Nvidia needs the proprietary driver.
- With several GPUs, pick the right one under **GPU** in the package settings.

`chainner-backend --ai-selftest` runs a tiny model on the GPU and on the CPU and prints whether both work.

## The backend does not start

The app starts `chainner-backend` itself. If it can't find it, the start screen says where it looked. Put the
binary next to `chainner-rs`, or set `CHAINNER_BACKEND` to the binary or its directory.

Start the app from a terminal with `CHAINNER_VERBOSE=1` to see every line the backend prints.

## Out of memory (VRAM) while upscaling

Lower the tile size of the upscale node, or set a memory limit with **Memory Budget Limit (GiB)** in the PyTorch
package settings. With parallel batch workers, every worker needs its own memory; use fewer workers or turn off
**Separate model instances per worker**.

## The screen flickers or the backend restarts while upscaling

GPU drivers reset the GPU when one computation runs too long (Linux amdgpu after 10 s, Windows after 2 s). The
backend then exits, and the app restarts it and says so. To stay clear of this, **Auto (estimate)** and **Maximum**
tile sizes are capped so that one tile's output is at most 1024×1024 pixels (256 px tiles for a 4× model). A fixed
tile size or **No Tiling** is used as chosen, so pick a smaller one if this happens. The cap can be changed with the
`CHAINNER_GPU_TILE_OUTPUT` environment variable (output pixels per side, default 1024); lower it for slow GPUs.

## A node is marked as missing

Chains made with chaiNNer can contain nodes this version doesn't have (the TensorRT nodes, for example). They
stay in the chain with their settings and connections, but the chain can't run until they are removed.

## Where are the logs?

The backend started by the app writes everything it prints to `backend.log`. At each start (also when the app
restarts a backend that crashed) the previous log is kept as `backend.old.log`:

| System | Path |
| --- | --- |
| Linux | `~/.local/share/chaiNNer-rs/logs/backend.log` |
| Windows | `%APPDATA%\chaiNNer-rs\logs\backend.log` |
| macOS | `~/Library/Application Support/chaiNNer-rs/logs/backend.log` |

Errors and warnings are also printed to the terminal the app was started from; set `CHAINNER_VERBOSE=1` to see
everything there. Attach the log to a bug report.
