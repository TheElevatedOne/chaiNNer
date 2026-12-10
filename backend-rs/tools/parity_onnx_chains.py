"""ONNX chains on both backends (needs compact_x2.onnx and compact_x2_b.onnx in WORK/models):
Interpolate Models / Optimize Model, then Upscale Image; compares the upscaled images.
usage: PARITY_SCRATCH=dir python parity_onnx_chains.py"""
import sys
import os
S = os.environ["PARITY_SCRATCH"]
sys.argv = ["x", os.environ.get("PARITY_PY", "http://127.0.0.1:18765"), os.environ.get("PARITY_RS", "http://127.0.0.1:18770"), f"{S}/parity"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parity, cv2, numpy as np, pathlib
W = parity.WORK
def chain(kind, out):
    load = lambda i, f: {"id": i, "schemaId": "chainner:onnx:load_model", "nodeType": "regularNode", "inputs": parity.defaults("chainner:onnx:load_model", {0: str(W / "models" / f)})}
    e = lambda n, k: {"type": "edge", "id": n, "index": k}
    nodes = [load("a", "compact_x2.onnx"), load("b", "compact_x2_b.onnx"),
             {"id": "img", "schemaId": "chainner:image:load", "nodeType": "regularNode", "inputs": parity.defaults("chainner:image:load", {0: str(W / "in" / "rgb.png")})}]
    if kind == "interp":
        nodes.append({"id": "m", "schemaId": "chainner:onnx:interpolate_models", "nodeType": "regularNode", "inputs": parity.defaults("chainner:onnx:interpolate_models", {0: e("a", 0), 1: e("b", 0), 2: 35})})
    else:
        nodes.append({"id": "m", "schemaId": "chainner:onnx:optimize_model", "nodeType": "regularNode", "inputs": parity.defaults("chainner:onnx:optimize_model", {0: e("b", 0)})})
    nodes.append({"id": "node", "schemaId": "chainner:onnx:upscale_image", "nodeType": "regularNode", "inputs": parity.defaults("chainner:onnx:upscale_image", {0: e("img", 0), 1: e("m", 0)})})
    nodes.append(parity.save_node("save", "node", 0, out, "out"))
    return nodes
for kind in ["interp", "opt"]:
    res = []
    for lab, url in [("py", parity.PY), ("rs", parity.RS)]:
        o = pathlib.Path(f"{S}/chain/{kind}/{lab}"); o.mkdir(parents=True, exist_ok=True)
        r, _ = parity.run(url, chain(kind, o))
        print(kind, lab, r.get("type"), r.get("exception", "")[:150])
        res.append(cv2.imread(str(o / "out.png"), -1))
    if all(x is not None for x in res):
        d = np.abs(res[0].astype(float) - res[1].astype(float)) / 65535
        print(kind, "max %.2e mean %.2e" % (d.max(), d.mean()))
