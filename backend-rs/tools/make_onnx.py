"""Export the random-weight PyTorch test models to ONNX for parity tests.

usage: make_onnx.py MODELS_DIR OUT_DIR [filter]
Writes <name>.onnx (opset 17, dynamic H/W), plus a few variants.
"""
import sys
from pathlib import Path

import torch
from spandrel import ModelLoader

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
flt = sys.argv[3] if len(sys.argv) > 3 else ""
dst.mkdir(parents=True, exist_ok=True)

# name, source model, opset, fp16, fixed size
JOBS = [
    ("esrgan_x4", "esrgan_x4", 17, False, None),
    ("esrgan_x4_op11", "esrgan_x4", 11, False, None),
    ("compact_x2", "compact_x2", 14, False, None),
    ("compact_x2_fp16", "compact_x2", 14, True, None),
    ("compact_x1_gray", "compact_x1_gray", 14, False, None),
    ("span_x2", "span_x2", 17, False, None),
    ("swinir_x2", "swinir_ps_x2", 17, False, None),
    ("dat_x2", "dat_x2", 17, False, None),
    ("omnisr_x2", "omnisr_x2", 17, False, None),
    ("hat_x2", "hat_x2", 17, False, None),
    ("cugan_x2", "cugan_x2", 17, False, None),
    ("esrgan_x2_unshuffle", "esrgan_x2_unshuffle", 17, False, None),
    ("esrgan_x4_fixed64", "esrgan_x4", 17, False, 64),
    ("scunet", "scunet", 17, False, None),
    ("realcugan_x4", "cugan_x4", 17, False, None),
]

for name, srcname, opset, fp16, fixed in JOBS:
    if flt not in name:
        continue
    p = src / f"{srcname}.pth"
    if not p.exists():
        print("skip (no source)", name)
        continue
    try:
        d = ModelLoader().load_from_file(p).eval()
        m = d.model
        c = d.input_channels
        size = fixed or 64
        x = torch.rand(1, c, size, size)
        if fp16:
            m = m.half()
            x = x.half()
        axes = None if fixed else {"input": {2: "h", 3: "w"}, "output": {2: "h2", 3: "w2"}}
        with torch.no_grad():
            torch.onnx.export(m, x, str(dst / f"{name}.onnx"), opset_version=opset, input_names=["input"], output_names=["output"], dynamic_axes=axes, dynamo=False)
        print("ok", name)
    except Exception as e:
        print("FAIL", name, repr(e)[:200])
