#!/usr/bin/env python3
"""End-to-end check of a test server's pictures: answers, time to first token and the GPUs' memory while it reads them.

    resident_bench.py --base http://127.0.0.1:8099 --imgs DIR --out result.json --label resident [--want-resident]
                      [--log-cmd "docker logs maya-ik2-vtest"] [--reps 3]

DIR is tools/vision/synth_images.py's output (pictures + answers.json).  Greedy answers (temperature 0, no thinking)
for every picture; then `reps` rounds of each picture with one pixel changed (a new picture to the encoder caches and
to the engine's kept conversations: each is encoded and read again) for the timing.  The server's "[maya] images: N
picture(s) read in X ms" lines give the encode time of each request.  nvidia-smi is sampled every ~0.1 s for the cards'
used memory."""
import argparse
import base64
import io
import json
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from PIL import Image

GPU_3090 = "GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46"
GPU_3060 = "GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e"


class VramSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples = []          # (t, {uuid: used MiB})
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                self.samples.append((time.time(), {u.strip(): int(m) for u, m in
                                                   (l.split(",") for l in out.strip().splitlines())}))
            except Exception:   # noqa: BLE001
                pass
            time.sleep(0.1)

    def window(self, t0, t1, uuid):
        vals = [s[1].get(uuid) for s in self.samples if t0 <= s[0] <= t1 and s[1].get(uuid) is not None]
        return (min(vals), max(vals)) if vals else (None, None)


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.load(r)


def wait_ready(base, want_resident, timeout=900):
    end = time.time() + timeout
    h = None
    while time.time() < end:
        try:
            h = get(base, "/health")
            if h.get("status") == "ok" and (not want_resident or (h.get("vision_resident") or {}).get("state") == "ok"):
                # (the model answers: /health is up before the engine has loaded)
                if chat(base, [{"type": "text", "text": "Say ok."}], 8)[2]:
                    return h
        except Exception:   # noqa: BLE001
            pass
        time.sleep(3)
    raise SystemExit(f"server not ready: {h}")


def png_url(im):
    b = io.BytesIO()
    im.save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def chat(base, content, max_tokens=64):
    body = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "reasoning_effort": "none", "stream": True}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft, text = None, []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("error"):
                raise RuntimeError(ev["error"])
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    if ttft is None:
                        ttft = time.time() - t0
                    text.append(d.get("content") or "")
    return ttft, time.time() - t0, "".join(text).strip()


class Log:
    """The server's "pictures read in X ms" lines, read after each request."""
    def __init__(self, cmd):
        self.cmd, self.seen = cmd, 0

    def new_reads(self):
        if not self.cmd:
            return []
        out = subprocess.run(self.cmd, shell=True, capture_output=True, text=True).stdout + \
            subprocess.run(self.cmd, shell=True, capture_output=True, text=True).stderr
        lines = re.findall(r"\[maya\] images: \d+ picture\(s\) read in (\d+) ms \(([^)]*)\)", out)
        new, self.seen = lines[self.seen:], len(lines)
        return [(int(ms), how) for ms, how in new]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--imgs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--want-resident", action="store_true")
    ap.add_argument("--log-cmd", default="")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    imgs = Path(a.imgs)
    answers = json.loads((imgs / "answers.json").read_text())
    vs = VramSampler()
    vs.start()
    log = Log(a.log_cmd)
    health = wait_ready(a.base, a.want_resident)
    status = get(a.base, "/status")
    log.new_reads()
    res = {"label": a.label, "health": health, "engine": status.get("engine"), "text": [], "answers": {}, "timing": []}
    t0 = time.time()
    ttft, total, txt = chat(a.base, [{"type": "text", "text": "17*23? Reply with just the number."}], 16)
    res["text"].append({"q": "17*23", "a": txt, "ok": txt.strip() == "391", "ttft_s": round(ttft, 3)})
    for name, c in answers.items():
        im = Image.open(imgs / c["file"]).convert("RGB")
        t0 = time.time()
        ttft, total, txt = chat(a.base, [{"type": "image_url", "image_url": {"url": png_url(im)}},
                                         {"type": "text", "text": c["question"]}])
        t1 = time.time()
        reads = log.new_reads()
        res["answers"][name] = {"answer": txt, "ok": all(w.lower() in txt.lower() for w in c["expect"]),
                                "ttft_s": round(ttft, 3), "read": reads,
                                "vram_3090_mib": vs.window(t0, t1, GPU_3090), "vram_3060_mib": vs.window(t0, t1, GPU_3060)}
        print(name, json.dumps(res["answers"][name]), flush=True)
    for rep in range(a.reps):
        for name, c in answers.items():
            im = Image.open(imgs / c["file"]).convert("RGB")
            im.putpixel((0, 0), (rep * 37 % 256, 7 + rep, 200))   # a new picture: encoded and read again
            t0 = time.time()
            ttft, total, txt = chat(a.base, [{"type": "image_url", "image_url": {"url": png_url(im)}},
                                             {"type": "text", "text": c["question"]}], 16)
            t1 = time.time()
            reads = log.new_reads()
            row = {"picture": name, "rep": rep, "ttft_s": round(ttft, 3), "read": reads,
                   "vram_3090_mib": vs.window(t0, t1, GPU_3090), "vram_3060_mib": vs.window(t0, t1, GPU_3060)}
            res["timing"].append(row)
            print(json.dumps(row), flush=True)
    # text only, after the pictures
    ttft, total, txt = chat(a.base, [{"type": "text", "text": "17*23? Reply with just the number."}], 16)
    res["text"].append({"q": "17*23 again", "a": txt, "ok": txt.strip() == "391", "ttft_s": round(ttft, 3)})
    res["health_after"] = get(a.base, "/health")
    vs.stop.set()
    res["vram_samples"] = len(vs.samples)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("text:", res["text"])


if __name__ == "__main__":
    main()
