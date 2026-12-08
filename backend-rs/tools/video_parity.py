"""
Load Video -> Save Video on both backends, then compare the decoded frames
(framemd5 of a lossless FFV1 encode) and the audio streams.

usage: python video_parity.py PY_URL RS_URL WORKDIR VIDEO
Both backends need CHAINNER_RUN_ALL_NODES=1 (see parity.py).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.argv, args = sys.argv[:4], sys.argv
import parity  # noqa: E402

PY, RS, WORK, VIDEO = args[1], args[2], Path(args[3]), Path(args[4])


def chain(out_dir: Path, limit: int | None, fmt: dict[int, object]) -> list[dict]:
    load = {"id": "load", "schemaId": "chainner:image:load_video", "nodeType": "generator",
            "inputs": parity.defaults("chainner:image:load_video", {0: str(VIDEO), 1: int(limit is not None), 2: limit or 1})}
    over = {0: parity.e("load", 0), 1: str(out_dir), 2: "out", 12: parity.e("load", 5), **fmt}
    save = {"id": "save", "schemaId": "chainner:image:save_video", "nodeType": "collector",
            "inputs": parity.defaults("chainner:image:save_video", over)}
    return [load, save]


def digest(path: Path, stream: str) -> list[str]:
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-map", f"0:{stream}?", "-f", "framemd5", "-"],
                       capture_output=True, text=True)
    return [l.split(",")[-1].strip() for l in r.stdout.splitlines() if not l.startswith("#")]


CASES = {
    "ffv1_all": (None, {3: 1, 4: "mkv", 5: "ffv1", 13: "copy"}),
    "ffv1_limit": (10, {3: 1, 4: "mkv", 5: "ffv1", 13: "transcode"}),
    "webm_simple": (5, {3: 0, 9: "webm", 10: 60}),
}

failed = 0
for name, (limit, fmt) in CASES.items():
    res = {}
    for label, url in (("py", PY), ("rs", RS)):
        d = WORK / "video" / name / label
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            f.unlink()
        resp, _ = parity.run(url, chain(d, limit, fmt))
        files = sorted(d.glob("out.*"))
        res[label] = (resp.get("type"), files[0] if files else None)
    (pt, pf), (rt, rf) = res["py"], res["rs"]
    msgs = []
    ok = pt == rt
    if pf and rf:
        v, a = (digest(pf, "v"), digest(rf, "v")), (digest(pf, "a"), digest(rf, "a"))
        lossless = fmt.get(5) == "ffv1"
        ok &= len(v[0]) == len(v[1]) and (not lossless or v[0] == v[1]) and len(a[0]) == len(a[1])
        msgs.append(f"frames py {len(v[0])} rs {len(v[1])}{' identical' if v[0] == v[1] else ''}, audio packets py {len(a[0])} rs {len(a[1])}")
    else:
        ok &= pf is None and rf is None
        msgs.append(f"py={pt} {pf} rs={rt} {rf}")
    failed += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}: " + "; ".join(msgs))
print(f"{len(CASES) - failed}/{len(CASES)} video cases match")
