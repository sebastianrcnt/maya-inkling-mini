#!/usr/bin/env python3
"""Kill the resident encoder of a test server (docker container CONTAINER) and check the pictures still get answered
through VLEND, mid-request too, that text-only requests do not notice, and that the worker comes back.

    resident_fallback.py --base http://127.0.0.1:8099 --container maya-ik2-vtest --imgs DIR --out result.json"""
import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

from PIL import Image

import resident_bench as rb


def health(base):
    return rb.get(base, "/health").get("vision_resident") or {}


def wait_state(base, want, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        h = health(base)
        if h.get("state") == want:
            return h, round(timeout - (end - time.time()), 1)
        time.sleep(0.5)
    raise SystemExit(f"resident never reached {want}: {health(base)}")


def kill(container):
    subprocess.run(["docker", "exec", container, "pkill", "-9", "-f", "maya-vision"], capture_output=True)


def ask_image(base, imgs, name, answers, tag):
    c = answers[name]
    im = Image.open(Path(imgs) / c["file"]).convert("RGB")
    im.putpixel((1, 1), (tag % 256, 99, 3))
    ttft, total, txt = rb.chat(base, [{"type": "image_url", "image_url": {"url": rb.png_url(im)}},
                                      {"type": "text", "text": c["question"]}], 32)
    return {"picture": name, "answer": txt, "ok": all(w.lower() in txt.lower() for w in c["expect"]),
            "ttft_s": round(ttft, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--container", required=True)
    ap.add_argument("--imgs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    answers = json.loads((Path(a.imgs) / "answers.json").read_text())
    log = rb.Log(f"docker logs {a.container}")
    log.new_reads()
    res = {}
    wait_state(a.base, "ok")
    # 1. killed while idle: the next picture goes through VLEND at once; text is unaffected
    h0 = health(a.base)
    kill(a.container)
    time.sleep(0.3)
    r = ask_image(a.base, a.imgs, "circle512", answers, 1)
    r["read"] = log.new_reads()
    ttft, _, txt = rb.chat(a.base, [{"type": "text", "text": "17*23? Reply with just the number."}], 16)
    res["idle_kill"] = {"image": r, "text_while_down": {"a": txt, "ok": txt == "391", "ttft_s": round(ttft, 3)},
                        "health": health(a.base), "before": h0}
    print(json.dumps(res["idle_kill"]), flush=True)
    h, waited = wait_state(a.base, "ok")
    res["idle_kill"]["back_after_s"] = waited
    r = ask_image(a.base, a.imgs, "circle512", answers, 2)
    r["read"] = log.new_reads()
    res["idle_kill"]["after_restart"] = r
    # 2. killed during a request's encode (the 2048x1536 picture takes ~1 s on the 3060 Ti)
    for attempt in range(4):
        out = {}
        t = threading.Thread(target=lambda: out.update(ask_image(a.base, a.imgs, "grid2048x1536", answers, 10 + attempt)))
        t.start()
        time.sleep(0.25 + 0.1 * attempt)
        kill(a.container)
        t.join()
        logs = subprocess.run(["docker", "logs", "--since", "60s", a.container], capture_output=True, text=True)
        mid = "failed on this request" in logs.stdout + logs.stderr
        out["read"] = log.new_reads()
        out["mid_request_failure_seen"] = mid
        res.setdefault("mid_kill", []).append(out)
        print(json.dumps(out), flush=True)
        wait_state(a.base, "ok")
        if mid:
            break
    res["health_end"] = health(a.base)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
