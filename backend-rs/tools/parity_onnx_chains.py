"""ONNX chains on both backends (needs compact_x2.onnx and compact_x2_b.onnx in WORK/models):
Interpolate Models / Optimize Model / Convert To NCNN (exotic_op13.onnx, esrgan_x4.onnx), then
Upscale Image; compares the upscaled images.
usage: PARITY_SCRATCH=dir python parity_onnx_chains.py [kind ...]
(exotic_op13.onnx: tools/make_onnx_exotic.py WORK/models)"""
import sys
import os
S = os.environ["PARITY_SCRATCH"]
KINDS = sys.argv[1:] or ["interp", "opt", "ncnn_exotic_op13", "ncnn_esrgan_x4"]
sys.argv = ["x", os.environ.get("PARITY_PY", "http://127.0.0.1:18765"), os.environ.get("PARITY_RS", "http://127.0.0.1:18770"), f"{S}/parity"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parity, cv2, numpy as np, pathlib
W = parity.WORK
def chain(kind, out):
    load = lambda i, f: {"id": i, "schemaId": "chainner:onnx:load_model", "nodeType": "regularNode", "inputs": parity.defaults("chainner:onnx:load_model", {0: str(W / "models" / f)})}
    e = lambda n, k: {"type": "edge", "id": n, "index": k}
    nodes = [load("a", "compact_x2.onnx"), load("b", "compact_x2_b.onnx"),
             {"id": "img", "schemaId": "chainner:image:load", "nodeType": "regularNode", "inputs": parity.defaults("chainner:image:load", {0: str(W / "in" / "rgb.png")})}]
    upscale = "chainner:onnx:upscale_image"
    if kind.startswith(("ptonnx_", "ptncnn_")):
        # ptonnx_<model.pth> / ptncnn_<model.pth>: PyTorch -> Convert To ONNX/NCNN -> upscale
        f = kind.split("_", 1)[1]
        nodes.append({"id": "src", "schemaId": "chainner:pytorch:load_model", "nodeType": "regularNode", "inputs": parity.defaults("chainner:pytorch:load_model", {0: str(W / "models" / f)})})
        if kind.startswith("ptonnx_"):
            nodes.append({"id": "m", "schemaId": "chainner:pytorch:convert_to_onnx", "nodeType": "regularNode", "inputs": parity.defaults("chainner:pytorch:convert_to_onnx", {0: e("src", 0), 1: 0, 2: 14, 3: 1})})
        else:
            nodes.append({"id": "m", "schemaId": "chainner:pytorch:convert_to_ncnn", "nodeType": "regularNode", "inputs": parity.defaults("chainner:pytorch:convert_to_ncnn", {0: e("src", 0), 1: 0})})
            upscale = "chainner:ncnn:upscale_image"
    elif kind.startswith("ncnn_"):
        nodes.append(load("src", kind[5:] + ".onnx"))
        nodes.append({"id": "m", "schemaId": "chainner:onnx:convert_to_ncnn", "nodeType": "regularNode", "inputs": parity.defaults("chainner:onnx:convert_to_ncnn", {0: e("src", 0), 1: 0})})
        upscale = "chainner:ncnn:upscale_image"
    elif kind == "interp":
        nodes.append({"id": "m", "schemaId": "chainner:onnx:interpolate_models", "nodeType": "regularNode", "inputs": parity.defaults("chainner:onnx:interpolate_models", {0: e("a", 0), 1: e("b", 0), 2: 35})})
    else:
        nodes.append({"id": "m", "schemaId": "chainner:onnx:optimize_model", "nodeType": "regularNode", "inputs": parity.defaults("chainner:onnx:optimize_model", {0: e("b", 0)})})
    nodes.append({"id": "node", "schemaId": upscale, "nodeType": "regularNode", "inputs": parity.defaults(upscale, {0: e("img", 0), 1: e("m", 0)})})
    nodes.append(parity.save_node("save", "node", 0, out, "out"))
    return nodes
for kind in KINDS:
    res = []
    for lab, url in [("py", parity.PY), ("rs", parity.RS)]:
        o = pathlib.Path(f"{S}/chain/{kind}/{lab}"); o.mkdir(parents=True, exist_ok=True)
        r, _ = parity.run(url, chain(kind, o))
        print(kind, lab, r.get("type"), r.get("exception", "")[:150])
        res.append(cv2.imread(str(o / "out.png"), -1))
    if all(x is not None for x in res) and res[0].shape != res[1].shape:
        print(kind, "shape py", res[0].shape, "rs", res[1].shape)
    elif all(x is not None for x in res):
        d = np.abs(res[0].astype(float) - res[1].astype(float)) / 65535
        print(kind, "max %.2e mean %.2e" % (d.max(), d.mean()))
