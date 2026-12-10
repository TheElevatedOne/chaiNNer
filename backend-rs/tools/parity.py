"""
Compare the Rust backend with the Python backend node by node.

Each case runs one node on both backends with the same inputs. Image outputs
are saved as 16-bit PNG and compared pixel by pixel; number, text and
other outputs are compared through the types the backends broadcast.

usage: python parity.py PY_URL RS_URL WORKDIR [CASE_FILTER]
  needs numpy + opencv in the Python running it (the backend's venv works).

Both backends must run every node, or a node whose outputs nothing uses is
skipped and nothing gets compared:
  Rust:   CHAINNER_RUN_ALL_NODES=1 chainner-backend PORT
  Python (backend/src of a `main` branch checkout):
          CHAINNER_RUN_ALL_NODES=1 PYTHONPATH=backend-rs/tools/runall python run.py PORT
Model cases read WORKDIR/models (see make_models.py).
A case fails when it compares nothing.
"""

from __future__ import annotations

VERBOSE_ERR = __import__("os").environ.get("PARITY_ERRORS") == "1"
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

PY, RS, WORK = sys.argv[1], sys.argv[2], Path(sys.argv[3])
FILTER = sys.argv[4] if len(sys.argv) > 4 else ""
SCHEMA = {n["schemaId"]: n for n in json.load(open(Path(__file__).parent.parent / "schema/nodes.json"))["nodes"]}

# ------------------------------------------------------------------ test images


def make_images() -> dict[str, Path]:
    d = WORK / "in"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    h, w = 61, 83  # odd sizes catch rounding differences
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = np.stack([x / w, y / h, (x + y) / (w + h)], axis=2)
    noise = rng.random((h, w, 3), dtype=np.float32)
    rgb = (0.7 * grad + 0.3 * noise).astype(np.float32)
    alpha = (0.2 + 0.8 * (x / w)).astype(np.float32)[..., None]
    imgs = {
        "rgb": rgb,
        "rgba": np.concatenate([rgb, alpha], axis=2),
        "gray": rgb.mean(axis=2, keepdims=True),
        # sparse holes (a disc, a line, scattered dots) for inpainting
        "mask": (((x - 30) ** 2 + (y - 25) ** 2 < 64) | (np.abs(x - 2 * y) < 1) | (noise[..., :1].squeeze() > 0.97))
        .astype(np.float32)[..., None],
        # background left, foreground right, unknown band in between
        "trimap": np.where(x < w * 0.35, 0.0, np.where(x > w * 0.65, 1.0, 0.5)).astype(np.float32)[..., None],
    }
    # a real face for face detection (e.g. skimage's astronaut.png), if present
    face = WORK / "face_src.png"
    if face.exists():
        f = cv2.imread(str(face), cv2.IMREAD_COLOR).astype(np.float32) / 255
        imgs["face"] = cv2.resize(f, (192, 192), interpolation=cv2.INTER_AREA)
        imgs["face_small"] = cv2.resize(f, (48, 48), interpolation=cv2.INTER_AREA)
        imgs["face320"] = cv2.resize(f, (320, 320), interpolation=cv2.INTER_AREA)
        # a slightly rotated, shifted and scaled copy for alignment
        m = cv2.getRotationMatrix2D((96, 96), 2.0, 1.02)
        m[:, 2] += (3.0, -2.0)
        imgs["face_moved"] = cv2.warpAffine(imgs["face"], m, (192, 192), borderMode=cv2.BORDER_REFLECT)
    paths = {}
    for k, v in imgs.items():
        p = d / f"{k}.png"
        cv2.imwrite(str(p), (np.clip(v, 0, 1) * 65535).round().astype(np.uint16))
        paths[k] = p
    return paths


# ------------------------------------------------------------------ running

v = lambda x: {"type": "value", "value": x}  # noqa: E731
e = lambda n, i: {"type": "edge", "id": n, "index": i}  # noqa: E731


def defaults(sid: str, over: dict[int, object]) -> list[dict]:
    """Inputs of a node by index; `over` maps input index to value or edge."""
    out = []
    for k, i in enumerate(SCHEMA[sid]["inputs"]):
        if k in over:
            o = over[k]
            out.append(o if isinstance(o, dict) and o.get("type") in ("edge", "value") else v(o))
        else:
            out.append(v(i.get("def")))
    return out


def save_node(nid: str, src: str, index: int, out_dir: Path, name: str) -> dict:
    # 16-bit PNG: OpenCV's float TIFF writer is lossy for RGB
    over = {0: e(src, index), 1: str(out_dir), 2: None, 3: name, 4: "png"}
    sid = "chainner:image:save"
    for k, i in enumerate(SCHEMA[sid]["inputs"]):
        if i["label"] == "Color Depth" and not any(o["value"] == "f32" for o in i.get("options", [])):
            over[k] = "u16"
    return {"id": nid, "schemaId": sid, "nodeType": "regularNode", "inputs": defaults(sid, over)}


def run(url: str, data: list[dict]) -> tuple[dict, dict]:
    """Runs a chain; returns (response, {node id: broadcast types})."""
    types: dict[str, dict] = {}
    stop = threading.Event()

    def listen():
        try:
            with urllib.request.urlopen(url + "/sse", timeout=60) as r:
                event = None
                for raw in r:
                    if stop.is_set():
                        return
                    line = raw.decode().rstrip("\n")
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:") and event == "node-broadcast":
                        d = json.loads(line[5:])
                        types[d["nodeId"]] = d["types"]
        except Exception:
            pass

    t = threading.Thread(target=listen, daemon=True)
    t.start()
    time.sleep(0.2)
    # RS_OPTIONS (JSON) sets package settings on the Rust backend, e.g. '{"chaiNNer_pytorch": {"use_cpu": true}}'
    opts = json.loads(os.environ.get("RS_OPTIONS", "{}")) if url == RS else {}
    body = json.dumps({"data": data, "options": opts, "sendBroadcastData": True}).encode()
    req = urllib.request.Request(url + "/run", body, {"Content-Type": "application/json"})
    try:
        resp = json.load(urllib.request.urlopen(req, timeout=300))
    except urllib.error.HTTPError as err:
        resp = json.load(err)
    time.sleep(1.5)
    stop.set()
    return resp, types


def case_chain(sid: str, inputs: dict[int, object], images: dict[str, Path], out_dir: Path, image_outputs=None) -> list[dict]:
    """Load images for `img:<name>` inputs, run the node, save its image outputs."""
    nodes = []
    over = {}
    for k, val in inputs.items():
        if isinstance(val, str) and val.startswith("img:"):
            lid = f"load_{k}"
            nodes.append({"id": lid, "schemaId": "chainner:image:load", "nodeType": "regularNode",
                          "inputs": [v(str(images[val[4:]]))]})
            over[k] = e(lid, 0)
        elif isinstance(val, str) and val.startswith("model:"):
            # model:<file in WORKDIR/models> loaded by the package's Load Model node
            file = WORK / "models" / val[6:]
            loader = {".pth": "chainner:pytorch:load_model", ".onnx": "chainner:onnx:load_model",
                      ".param": "chainner:ncnn:load_model"}[file.suffix]
            lid = f"loadmodel_{k}"
            nodes.append({"id": lid, "schemaId": loader, "nodeType": "regularNode",
                          "inputs": defaults(loader, {0: str(file), 1: str(file.with_suffix(".bin"))} if file.suffix == ".param" else {0: str(file)})})
            over[k] = e(lid, 0)
        elif isinstance(val, str) and val.startswith("@"):
            over[k] = str(WORK / val[1:])  # a path in WORKDIR
        else:
            over[k] = val
    node = SCHEMA[sid]
    nodes.append({"id": "node", "schemaId": sid, "nodeType": node["kind"], "inputs": defaults(sid, over)})
    for k in image_outputs or []:
        nodes.append(save_node(f"save_{k}", "node", k, out_dir, f"out{k}"))
    return nodes


def find_image_outputs(sid, inputs, images) -> list[int]:
    """Output indexes that the Python backend reports as images."""
    _, types = run(PY, case_chain(sid, inputs, images, WORK))
    ids = {str(o["id"]): k for k, o in enumerate(SCHEMA[sid]["outputs"])}
    return [ids[i] for i, t in types.get("node", {}).items() if isinstance(t, dict) and t.get("name") == "Image"]


def compare(name: str, sid: str, inputs: dict[int, object], images, tol) -> bool:
    # tol: max abs difference, or (max, mean) to also bound the mean difference
    mean_tol = None
    if isinstance(tol, tuple):
        tol, mean_tol = tol
    res = {}
    image_outputs = find_image_outputs(sid, inputs, images)
    for label, url in (("py", PY), ("rs", RS)):
        out = WORK / "out" / name / label
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("*"):
            f.unlink()
        resp, types = run(url, case_chain(sid, inputs, images, out, image_outputs))
        res[label] = (resp, types, out)
    (pr, pt, po), (rr, rt, ro) = res["py"], res["rs"]
    ok = True
    msgs = []
    if pr.get("type") != rr.get("type"):
        ok = False
        msgs.append(f"py={pr.get('type')} {pr.get('exception', '')[:120]} | rs={rr.get('type')} {rr.get('exception', '')[:120]}")
    elif pr.get("type") == "error":
        msgs.append("both error" + (f" | py: {pr.get('exception', '')[:90]} | rs: {rr.get('exception', '')[:90]}" if VERBOSE_ERR else ""))
    for f in sorted(po.glob("*.png")):
        g = ro / f.name
        a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if not g.exists():
            ok = False
            msgs.append(f"{f.name}: missing in rs")
            continue
        b = cv2.imread(str(g), cv2.IMREAD_UNCHANGED)
        if a.shape != b.shape:
            ok = False
            msgs.append(f"{f.name}: shape py{a.shape} rs{b.shape}")
            continue
        d = np.abs(a.astype(np.float64) - b.astype(np.float64)) / (65535 if a.dtype == np.uint16 else 255)
        mx, mean = float(d.max()), float(d.mean())
        if mx > tol or (mean_tol is not None and mean > mean_tol):
            ok = False
        msgs.append(f"{f.name}: max {mx:.2e} mean {mean:.2e}")
    pnode, rnode = pt.get("node", {}), rt.get("node", {})
    compared = 0
    for k in sorted(set(pnode) | set(rnode)):
        a, b = pnode.get(k), rnode.get(k)
        if a is None or (isinstance(a, dict) and a.get("name") == "Image"):
            continue
        compared += 1
        if a != b:
            if isinstance(a, dict) and isinstance(b, dict) and a.get("type") == b.get("type") == "numeric-literal":
                if abs(float(a["value"]) - float(b["value"])) <= max(1e-9 * max(1, abs(float(a["value"]))), tol if tol > 2 / 65535 else 0):
                    continue
            ok = False
            msgs.append(f"output {k}: py {json.dumps(a)[:80]} rs {json.dumps(b)[:80]}")
    if compared:
        msgs.append(f"{compared} other outputs compared")
    if not msgs:
        ok = False
        msgs.append("nothing compared (is CHAINNER_RUN_ALL_NODES=1 set on both backends?)")
    print(f"{'OK  ' if ok else 'FAIL'} {name}: " + "; ".join(msgs))
    return ok


def main():
    sys.path.insert(0, str(Path(__file__).parent))
    from parity_cases import CASES  # noqa: PLC0415

    images = make_images()
    failed = 0
    total = 0
    for name, sid, inputs, *rest in CASES:
        if FILTER and FILTER not in name and FILTER not in sid:
            continue
        tol = rest[0] if rest else 2 / 65535
        total += 1
        try:
            if not compare(name, sid, inputs, images, tol):
                failed += 1
        except Exception as err:
            failed += 1
            print(f"FAIL {name}: {err!r}")
    print(f"{total - failed}/{total} cases match")


if __name__ == "__main__":
    main()
