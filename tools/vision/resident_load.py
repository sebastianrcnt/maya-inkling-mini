#!/usr/bin/env python3
"""Two checks under load for a test server (one mode per run):
  1. a picture sent while another request decodes: the decode's tokens/s around it, and that both finish;
  2. a picture added to a long conversation (~N tokens already read): its time to first token.

    resident_load.py --base http://127.0.0.1:8099 --imgs DIR --out result.json --label resident [--want-resident]
"""
import argparse
import json
import threading
import time
import urllib.request
from pathlib import Path

from PIL import Image

import resident_bench as rb


def stream_times(base, content, max_tokens, effort="none"):
    """-> (token arrival times, text)."""
    body = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "reasoning_effort": effort, "stream": True}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    times, text = [], []
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            for ch in ev.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    times.append(time.time())
                    text.append(piece)
    return times, "".join(text)


def rate(times, t0, t1):
    n = sum(t0 <= t <= t1 for t in times)
    return round(n / (t1 - t0), 1) if t1 > t0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--imgs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--want-resident", action="store_true")
    ap.add_argument("--long-words", type=int, default=24000)
    a = ap.parse_args()
    answers = json.loads((Path(a.imgs) / "answers.json").read_text())
    rb.wait_ready(a.base, a.want_resident)
    res = {"label": a.label}
    # 1. a picture while a long answer decodes
    out = {}
    story = [{"type": "text", "text": "Write a very long story about a lighthouse keeper. Keep going."}]
    th = threading.Thread(target=lambda: out.update(zip(("times", "text"), stream_times(a.base, story, 1200))))
    t_start = time.time()
    th.start()
    time.sleep(4)
    c = answers["grid2048x1536"]
    im = Image.open(Path(a.imgs) / c["file"]).convert("RGB")
    im.putpixel((2, 2), (1, 2, 3))
    t_img = time.time()
    ttft, total, txt = rb.chat(a.base, [{"type": "image_url", "image_url": {"url": rb.png_url(im)}},
                                        {"type": "text", "text": c["question"]}], 16)
    th.join()
    times = out["times"]
    res["during_decode"] = {
        "image_answer": txt, "image_ok": "12" in txt, "image_ttft_s": round(ttft, 3),
        "image_sent_after_s": round(t_img - t_start, 2), "text_tokens": len(times),
        "text_tok_s_before": rate(times, t_img - 2.0, t_img),
        "text_tok_s_during_encode": rate(times, t_img, t_img + 1.0),
        "text_end_s": round(times[-1] - t_start, 2) if times else None}
    print(json.dumps(res["during_decode"]), flush=True)
    # 2. a picture added to a long conversation
    words = ("The quick brown fox jumps over the lazy dog near the old stone bridge. " * (a.long_words // 14 + 1))
    long_q = [{"type": "text", "text": words + "\nSay OK."}]
    t0 = time.time()
    _, _, _ = rb.chat(a.base, long_q, 4)
    first_s = time.time() - t0
    c = answers["board1536"]
    im = Image.open(Path(a.imgs) / c["file"]).convert("RGB")
    im.putpixel((3, 3), (9, 8, 7))
    msgs = [{"role": "user", "content": long_q}, {"role": "assistant", "content": "OK."},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": rb.png_url(im)}},
                                         {"type": "text", "text": c["question"]}]}]
    body = {"model": "inkling-2-mini", "messages": msgs, "max_tokens": 16, "temperature": 0,
            "reasoning_effort": "none", "stream": True}
    req = urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, ttft, text = time.time(), None, []
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data:") and line != "data: [DONE]":
                for ch in json.loads(line[5:]).get("choices") or []:
                    p = (ch.get("delta") or {}).get("content") or ""
                    if p:
                        ttft = ttft or time.time() - t0
                        text.append(p)
    st = rb.get(a.base, "/status")
    res["long_context"] = {"first_read_s": round(first_s, 2), "image_ttft_s": round(ttft, 3),
                           "answer": "".join(text), "ok": "7351" in "".join(text),
                           "prompt_reused": ((st.get("live") or {}).get("prompt_reused"))}
    print(json.dumps(res["long_context"]), flush=True)
    res["health"] = rb.get(a.base, "/health").get("vision_resident")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
