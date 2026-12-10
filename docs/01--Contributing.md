# Contributing

chaiNNer-rs is two Rust programs: the node editor (`app/`, binary `chainner-rs`) and the processing backend
(`backend-rs/`, binary `chainner-backend`). They talk over the same HTTP API that chaiNNer's Electron front-end
and Python backend used.

## Getting started

1. Install Rust 1.95 or newer.
2. Build both parts:

   ```sh
   cargo build --release --manifest-path backend-rs/Cargo.toml
   cargo build --release --manifest-path app/Cargo.toml
   ```

3. Start the app with `./app/target/release/chainner-rs`. It finds the backend in `backend-rs/target/release/`
   and starts it on a free port.

To work on the backend alone, run it by hand and point the app at it:

```sh
./backend-rs/target/release/chainner-backend 8000 --storage-dir /tmp/chainner-store
./app/target/release/chainner-rs --backend http://127.0.0.1:8000
```

## Project structure

| Path | Contents |
|---|---|
| `app/src/ui/` | The editor: canvas, nodes, menus, dialogs. |
| `app/src/backend/` | Starting the backend process and the HTTP/SSE client. |
| `app/src/navi/` | The Navi type system that checks connections. |
| `app/src/migrations.*` | chaiNNer's `.chn` migrations, run in an embedded JavaScript engine. |
| `backend-rs/src/server.rs` | The HTTP API (`/nodes`, `/run`, `/sse`, ...). |
| `backend-rs/src/executor.rs` | Running a chain: caching, iterators and collectors, parallel batches. |
| `backend-rs/src/nodes/` | Node implementations, one module per package (`standard`, `pytorch`, `onnx`, `ncnn`, `external`). |
| `backend-rs/src/ai/` | AI models on Burn: architectures (`archs/`), tiling, upscaling, ONNX export. |
| `backend-rs/src/onnx/`, `backend-rs/src/ncnn/` | ONNX and NCNN model loading, running and conversion. |
| `backend-rs/schema/` | Node, category and package definitions served by `/nodes` and `/packages`. |
| `backend-rs/tools/` | Scripts that compare the backend with chaiNNer's Python backend. |

## Adding a node

1. Add the node's definition to `backend-rs/schema/nodes.json`: schema id, inputs, outputs and Navi types, in the
   same format as the existing entries. The front-end builds the node from this definition.
2. Write the function in the package's module under `backend-rs/src/nodes/` and register it in that module's
   `register` function, for example `r.regular("chainner:image:my_node", my_node);`. Arguments come in the order
   of the inputs in the definition.
3. Run `chainner-backend --list-missing`: it prints the nodes that have a definition but no implementation.

## Comparing with the Python backend

The scripts in `backend-rs/tools/` run the same chains on chaiNNer's Python backend and on this one and compare
the outputs. The Python backend lives on the `main` branch:

```sh
cd <main checkout>/backend/src
CHAINNER_RUN_ALL_NODES=1 PYTHONPATH=<this repo>/backend-rs/tools/runall python run.py 18765
```

Start `chainner-backend 18770` with `CHAINNER_RUN_ALL_NODES=1`, then run
`python backend-rs/tools/parity.py http://127.0.0.1:18765 http://127.0.0.1:18770 <work dir> [filter]`.
`parity_batch.py`, `parity_onnx_chains.py` and `video_parity.py` cover parallel batches, model conversions and
video.

## Tests

- `cargo test` in `app/`.
- `chainner-rs --self-test` runs the app's internal checks without a window.
- `chainner-backend --ai-selftest` runs a tiny model on the GPU and on the CPU.
