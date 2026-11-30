#!/usr/bin/env python3
"""Drive maya-vision over a folder of pictures and keep each picture's SVE1 embeddings; compare two such runs.

    sve_run.py run OUT_DIR IMG_DIR -- <maya-vision command ...>   -> OUT_DIR/<name>.sve, OUT_DIR/timing.json
    sve_run.py cmp DIR_A DIR_B                                     -> per picture: bit-identical? max |diff|, cosine
"""
import json
import struct
import subprocess
import sys
import time
from pathlib import Path


def run(out, imgs, cmd):
    out, imgs = Path(out), Path(imgs)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    ready = p.stdout.readline().strip()
    start_s = time.time() - t0
    if not ready.startswith("READY"):
        sys.exit(f"no READY: {ready!r}")
    timing = {"start_s": round(start_s, 3), "pictures": {}}
    for img in sorted(imgs.glob("*.png")):
        for rep in range(3):
            t = time.time()
            p.stdin.write(f"ENC {img.resolve()} {(out / (img.stem + '.sve')).resolve()}\n")
            p.stdin.flush()
            line = p.stdout.readline().strip()
            wall = (time.time() - t) * 1000
            if not line.startswith("OK"):
                sys.exit(f"{img.name}: {line}")
            _, n, nx, ny, ms = line.split()
            timing["pictures"].setdefault(img.stem, {"tokens": int(n), "grid": [int(nx), int(ny)], "ms": [], "wall_ms": []})
            timing["pictures"][img.stem]["ms"].append(float(ms))
            timing["pictures"][img.stem]["wall_ms"].append(round(wall, 1))
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=30)
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing))


def load(path):
    b = Path(path).read_bytes()
    magic, n, nx, ny, e = struct.unpack("<5i", b[:20])
    assert magic == 0x31455653
    return (n, nx, ny, e), b[20:]


def cmp(a, b):
    import numpy as np
    rows = []
    for fa in sorted(Path(a).glob("*.sve")):
        fb = Path(b) / fa.name
        ha, da = load(fa)
        hb, db = load(fb)
        same = ha == hb and da == db
        r = {"picture": fa.stem, "tokens": ha[0], "header_equal": ha == hb, "bit_identical": same}
        if ha == hb and not same:
            x = np.frombuffer(da, np.float32).astype(np.float64)
            y = np.frombuffer(db, np.float32).astype(np.float64)
            r.update(max_abs=float(np.abs(x - y).max()), mean_abs=float(np.abs(x - y).mean()),
                     rel_l2=float(np.linalg.norm(x - y) / np.linalg.norm(x)),
                     cosine=float(x @ y / np.linalg.norm(x) / np.linalg.norm(y)),
                     differing=float((np.frombuffer(da, np.uint32) != np.frombuffer(db, np.uint32)).mean()))
        rows.append(r)
        print(json.dumps(r))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "run":
        i = sys.argv.index("--")
        run(sys.argv[2], sys.argv[3], sys.argv[i + 1:])
    else:
        cmp(sys.argv[2], sys.argv[3])
