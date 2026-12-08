"""
Small random-weight models of each spandrel architecture, for parity tests.

usage: python make_models.py OUT_DIR [NAME_FILTER]
needs torch, spandrel and spandrel_extra_arches.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

OUT = Path(sys.argv[1])
FILTER = sys.argv[2] if len(sys.argv) > 2 else ""


def esrgan_new_keys(sd: dict) -> dict:
    """Old RRDBNet keys -> BasicSR (new) keys, like Real-ESRGAN releases."""
    out = {}
    for k, v in sd.items():
        p = k.split(".")
        if k.startswith("model.0."):
            out["conv_first." + p[-1]] = v
        elif k.startswith("model.1.sub.") and "RDB" in k:
            out[f"body.{p[3]}.rdb{p[4][3:]}.{p[5]}.{p[-1]}"] = v
        elif k.startswith("model.1.sub."):
            out["conv_body." + p[-1]] = v
        else:
            idx = int(p[1])
            out[{3: "conv_up1", 6: "conv_up2", 8: "conv_hr", 10: "conv_last"}[idx] + "." + p[-1]] = v
    return out


def models():
    from spandrel.architectures.Compact import Compact
    from spandrel.architectures.ESRGAN import ESRGAN

    yield "compact_x2", Compact(num_in_ch=3, num_out_ch=3, num_feat=16, num_conv=4, upscale=2), None
    yield "compact_x1_gray", Compact(num_in_ch=1, num_out_ch=1, num_feat=8, num_conv=2, upscale=1), None
    yield "esrgan_x4", ESRGAN(in_nc=3, out_nc=3, num_filters=16, num_blocks=2, scale=4), None
    yield "esrgan_x4_new", ESRGAN(in_nc=3, out_nc=3, num_filters=16, num_blocks=2, scale=4), esrgan_new_keys
    yield "esrgan_x1_plus", ESRGAN(in_nc=3, out_nc=3, num_filters=16, num_blocks=1, scale=1, plus=True), None
    yield "esrgan_x2_unshuffle", ESRGAN(in_nc=12, out_nc=3, num_filters=16, num_blocks=1, scale=4, shuffle_factor=2), None
    yield "esrgan_x4_rgba", ESRGAN(in_nc=4, out_nc=4, num_filters=8, num_blocks=1, scale=4), None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    for name, model, convert in models():
        if FILTER not in name:
            continue
        # random weights, scaled down so activations stay in a sane range
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(torch.randn_like(p) * 0.05)
        sd = model.state_dict()
        if convert:
            sd = convert(sd)
        torch.save(sd, OUT / f"{name}.pth")
        print(name)


if __name__ == "__main__":
    main()
