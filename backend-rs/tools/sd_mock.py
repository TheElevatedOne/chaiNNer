"""Mock of the AUTOMATIC1111 API for parity tests: logs each request (images replaced by pixel
digests) and returns deterministic images. usage: python sd_mock.py PORT LOGFILE"""
import base64, hashlib, io, json, math, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from PIL import Image
LOG = sys.argv[2]
def dec(s):
    a = np.array(Image.open(io.BytesIO(base64.b64decode(s))))
    return a
def enc(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG"); return base64.b64encode(b.getvalue()).decode()
def digest(a):
    return f"{a.shape}:{hashlib.md5(a.tobytes()).hexdigest()}"
def fit(a, w, h):
    return np.array(Image.fromarray(a).resize((w, h), Image.NEAREST))
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, obj):
        b = json.dumps(obj).encode(); self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self.reply({})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        logged = {k: (digest(dec(v)) if k in ("image", "mask") else [digest(dec(x)) for x in v] if k == "init_images" else v) for k, v in req.items()}
        with open(LOG, "a") as f: f.write(json.dumps({"path": self.path, "req": logged}, sort_keys=True) + "\n")
        p = self.path
        if p.endswith("interrogate"):
            a = dec(req["image"]); return self.reply({"caption": f"a picture {digest(a)}"})
        if p.endswith("txt2img"):
            w, h = req["width"], req["height"]; rng = np.random.default_rng(req["seed"])
            return self.reply({"images": [enc(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))]})
        if p.endswith("img2img"):
            a = dec(req["init_images"][0])
            if "script_name" in req:
                h, w = a.shape[:2]; px = req["script_args"][1 if req["script_name"] == "Outpainting MK2" else 0]
                d = req["script_args"][3 if req["script_name"] == "Outpainting MK2" else 3]
                w += px * (("left" in d) + ("right" in d)); h += px * (("up" in d) + ("down" in d))
                w, h = math.ceil(w / 64) * 64, math.ceil(h / 64) * 64
            elif req.get("inpaint_full_res"):
                h, w = a.shape[:2]
            else:
                w, h = req["width"], req["height"]
            return self.reply({"images": [enc(255 - fit(a, w, h))]})
        if p.endswith("extra-single-image"):
            a = dec(req["image"]); h, w = a.shape[:2]
            if req["resize_mode"] == 0:
                w2, h2 = int(w * req["upscaling_resize"]), int(h * req["upscaling_resize"])
            elif req["upscaling_crop"]:
                w2, h2 = req["upscaling_resize_w"], req["upscaling_resize_h"]
            else:
                r = max(req["upscaling_resize_w"] / w, req["upscaling_resize_h"] / h); w2, h2 = int(w * r), int(h * r)
            return self.reply({"image": enc(fit(a, w2, h2))})
        self.send_response(404); self.end_headers()
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
