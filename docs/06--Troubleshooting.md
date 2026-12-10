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

## A node is marked as missing

Chains made with chaiNNer can contain nodes this version doesn't have (the TensorRT nodes, for example). They
stay in the chain with their settings and connections, but the chain can't run until they are removed.
