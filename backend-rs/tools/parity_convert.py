"""Round trips through the model conversions, checked on one backend (default: Rust).

Every case upscales the same image with the original model and with the converted
one and compares the results:

  pt2onnx:<file.pth>      PyTorch -> Convert To ONNX (with its own check on)
  pt2onnx2pt:<file.pth>   PyTorch -> Convert To ONNX -> Convert To PyTorch
  onnx2pt:<file.onnx>     ONNX -> Convert To PyTorch          (vs the ONNX model)
  ncnn2onnx:<file.param>  NCNN -> Convert To ONNX             (vs the NCNN model)
  ncnn2pt:<file.param>    NCNN -> Convert To ONNX -> Convert To PyTorch

CASE=REF compares with model REF (in the models dir) run through its own upscale node
instead of the original (NCNN quantizes its input to 8 bits, so compare an NCNN export
with the ONNX model of the same weights).

usage: python parity_convert.py CASE...   (PARITY_RS, PARITY_SCRATCH as for the other tools)
"""

import os
import pathlib
import sys

S = os.environ["PARITY_SCRATCH"]
URL = os.environ.get("PARITY_RS", "http://127.0.0.1:18770")
CASES = sys.argv[1:]
sys.argv = ["x", os.environ.get("PARITY_PY", "http://127.0.0.1:18765"), URL, f"{S}/parity"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import parity  # noqa: E402

W = parity.WORK
d = parity.defaults
e = lambda n, k: {"type": "edge", "id": n, "index": k}  # noqa: E731
LOAD = {".pth": "chainner:pytorch:load_model", ".onnx": "chainner:onnx:load_model", ".param": "chainner:ncnn:load_model"}
UPSCALE = {"pt": "chainner:pytorch:upscale_image", "onnx": "chainner:onnx:upscale_image", "ncnn": "chainner:ncnn:upscale_image"}
CONVERT = {("pt", "onnx"): "chainner:pytorch:convert_to_onnx", ("onnx", "pt"): "chainner:onnx:convert_to_pytorch", ("ncnn", "onnx"): "chainner:ncnn:convert_to_onnx"}


def chain(file: pathlib.Path, steps: list[str], out: pathlib.Path) -> list[dict]:
    ins = {0: str(file), 1: str(file.with_suffix(".bin"))} if file.suffix == ".param" else {0: str(file)}
    nodes = [
        {"id": "img", "schemaId": "chainner:image:load", "nodeType": "regularNode", "inputs": d("chainner:image:load", {0: str(W / "in" / "rgb.png")})},
        {"id": "m0", "schemaId": LOAD[file.suffix], "nodeType": "regularNode", "inputs": d(LOAD[file.suffix], ins)},
    ]
    for k, (a, b) in enumerate(zip(steps, steps[1:])):
        sid = CONVERT[(a, b)]
        over = {0: e(f"m{k}", 0)}
        if sid == "chainner:pytorch:convert_to_onnx":
            over.update({1: 0, 2: 14, 3: 1 if VERIFY else 0})
        nodes.append({"id": f"m{k + 1}", "schemaId": sid, "nodeType": "regularNode", "inputs": d(sid, over)})
    last = f"m{len(steps) - 1}"
    up = UPSCALE[steps[-1]]
    nodes.append({"id": "up", "schemaId": up, "nodeType": "regularNode", "inputs": d(up, {0: e("img", 0), 1: e(last, 0)})})
    nodes.append(parity.save_node("save", "up", 0, out, "out"))
    if steps[-1] == "onnx" and len(steps) > 1:
        sid = "chainner:onnx:save_model"
        nodes.append({"id": "savem", "schemaId": sid, "nodeType": "regularNode", "inputs": d(sid, {0: e(last, 0), 1: str(out), 2: "model"})})
    return nodes


VERIFY = False
ROUTES = {"pt2onnx": ["pt", "onnx"], "pt2onnx2pt": ["pt", "onnx", "pt"], "onnx2pt": ["onnx", "pt"], "ncnn2onnx": ["ncnn", "onnx"], "ncnn2pt": ["ncnn", "onnx", "pt"]}
for case in CASES:
    kind, name = case.split(":", 1)
    name, _, ref = name.partition("=")
    steps = ROUTES[kind]
    VERIFY = kind == "pt2onnx"
    file = W / "models" / name
    imgs = []
    KIND = {".pth": "pt", ".onnx": "onnx", ".param": "ncnn"}
    refs = [(W / "models" / ref, [KIND[pathlib.Path(ref).suffix]])] if ref else [(file, steps[:1])]
    for lab, (mf, st) in (("orig", refs[0]), ("conv", (file, steps))):
        out = pathlib.Path(S) / "convert" / case.replace(":", "_") / lab
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("*"):
            f.unlink()
        r, _ = parity.run(URL, chain(mf, st, out))
        if r.get("type") != "success":
            print(f"FAIL {case} {lab}: {r.get('exception', '')[:300]}")
        imgs.append(cv2.imread(str(out / "out.png"), -1))
    if all(i is not None for i in imgs):
        a, b = (i.astype(float) / 65535 for i in imgs)
        if a.shape != b.shape:
            print(f"FAIL {case}: shape {a.shape} vs {b.shape}")
        else:
            mx = float(np.abs(a - b).max())
            print(f"{'OK  ' if mx <= 2e-3 else 'FAIL'} {case}: max {mx:.2e} mean {float(np.abs(a - b).mean()):.2e}")
