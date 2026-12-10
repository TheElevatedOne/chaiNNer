"""Parallel batch parity: Load Images -> PyTorch upscale -> Save Image, plus a Merge
Spritesheet collector, run with 1 and N workers (separate and shared models) on both
backends. Outputs must equal the sequential Python run.

usage: python parity_batch.py [WORKERS]   (backends as for parity.py: PARITY_PY / PARITY_RS)
"""

import os
import sys
import time

S = os.environ.get("S", "/tmp/claude-1000/s/286245760554/scratchpad")
sys.argv = ["x", os.environ.get("PARITY_PY", "http://127.0.0.1:18765"), os.environ.get("PARITY_RS", "http://127.0.0.1:18770"), f"{S}/parity", *sys.argv[1:]]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pathlib  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import parity  # noqa: E402

W = parity.WORK
src = W / "batch_in"
src.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
for i in range(7):
    f = src / f"img{i}.png"
    if not f.exists():
        h, w = 40 + 8 * i, 56 - 4 * i
        cv2.imwrite(str(f), (rng.random((h, w, 3)) * 255).astype(np.uint8))
e = lambda n, k: {"type": "edge", "id": n, "index": k}  # noqa: E731


def chain(out: pathlib.Path) -> list[dict]:
    d = parity.defaults
    return [
        {"id": "gen", "schemaId": "chainner:image:load_images", "nodeType": "generator", "inputs": d("chainner:image:load_images", {0: str(src)})},
        {"id": "model", "schemaId": "chainner:pytorch:load_model", "nodeType": "regularNode", "inputs": d("chainner:pytorch:load_model", {0: str(W / "models" / "compact_x2.pth")})},
        {"id": "up", "schemaId": "chainner:pytorch:upscale_image", "nodeType": "regularNode", "inputs": d("chainner:pytorch:upscale_image", {0: e("gen", 0), 1: e("model", 0)})},
        {"id": "small", "schemaId": "chainner:image:resize", "nodeType": "regularNode", "inputs": d("chainner:image:resize", {0: e("up", 0), 1: 1, 3: 32, 4: 32})},
        {"id": "save", "schemaId": "chainner:image:save", "nodeType": "regularNode", "inputs": d("chainner:image:save", {0: e("up", 0), 1: str(out), 3: e("gen", 3)})},
        {"id": "sheet", "schemaId": "chainner:image:merge_spritesheet", "nodeType": "collector", "inputs": d("chainner:image:merge_spritesheet", {0: e("small", 0), 1: 1, 2: 7})},
        parity.save_node("savesheet", "sheet", 0, out, "sheet"),
    ]


def run(url, workers, separate, label):
    out = W / "batch_out" / label
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        f.unlink()
    opts = {"chaiNNer_standard": {"parallel_workers": workers, "parallel_separate_models": separate}}
    body = chain(out)
    t = time.time()
    import json
    import urllib.request

    req = urllib.request.Request(url + "/run", json.dumps({"data": body, "options": opts, "sendBroadcastData": False}).encode(), {"Content-Type": "application/json"})
    try:
        resp = json.load(urllib.request.urlopen(req, timeout=600))
    except urllib.error.HTTPError as err:
        resp = json.load(err)
    return resp, out, time.time() - t


ref_resp, ref, _ = run(parity.PY, 1, True, "py1")
print("py workers=1", ref_resp.get("type"), ref_resp.get("exception", "")[:150])
ok_all = True
for url, lab in [(parity.PY, "py"), (parity.RS, "rs")]:
    for workers, separate in [(1, True), (WORKERS, True), (WORKERS, False)]:
        if lab == "py" and workers == 1:
            continue
        name = f"{lab}{workers}{'s' if separate else 'h'}"
        resp, out, dt = run(url, workers, separate, name)
        msgs = []
        ok = resp.get("type") == ref_resp.get("type")
        files = sorted(p.name for p in ref.glob("*.png"))
        if sorted(p.name for p in out.glob("*.png")) != files:
            ok = False
            msgs.append(f"files differ: {sorted(p.name for p in out.glob('*.png'))}")
        else:
            mx = 0.0
            for f in files:
                a = cv2.imread(str(ref / f), -1).astype(float)
                b = cv2.imread(str(out / f), -1).astype(float)
                mx = max(mx, float(np.abs(a - b).max()) if a.shape == b.shape else 1e9)
            ok = ok and mx <= 2
            msgs.append(f"{len(files)} files, max diff {mx:.0f}")
        ok_all &= ok
        print(f"{'OK  ' if ok else 'FAIL'} {name} ({dt:.1f}s): {resp.get('type')} {resp.get('exception', '')[:120]} " + "; ".join(msgs))
print("ALL OK" if ok_all else "SOME FAILED")
