"""Training in the server at production settings (deploy/ik2-mini-heretic-q4.json: 245,760 context, fp8 KV, the drafter,
the session cache, INT8 prefill) with maya-ik2-train: the largest T a step runs at with an idle cache (the K / V pages
past the conversation lent), and requests arriving mid-training - a short one and a long one that needs the lent pages
back - answering as without training.  Synthetic prompts only; prints numbers and pass / fail, never answer text."""
import hashlib
import json
import os
import pathlib
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

PORT = 8199
GPU = "GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46"
ROOT = pathlib.Path(os.path.expanduser("~/ml/maya-ik2-lora"))
WORK = pathlib.Path("/tmp/ik2_lora_test")
NAME = "ik2-lora-train-test"
URL = f"http://127.0.0.1:{PORT}"
ROWS, FAIL = [], []
sys.path.insert(0, str(ROOT / "tools"))
from ik2_train_client import Client, TrainError  # noqa: E402


def row(name, ok, info=""):
    ROWS.append(name)
    print(f"  {name:64s} {info}  {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        FAIL.append(name)


def call(path, body=None, timeout=1800):
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, {}


def chat(content, n=32):
    body = {"model": "inkling-2-mini", "temperature": 0, "max_tokens": n, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": content}]}
    t0 = time.time()
    st, js = call("/v1/chat/completions", body)
    dt = time.time() - t0
    if st != 200:
        return st, None, dt, {}
    text = js["choices"][0]["message"].get("content") or ""
    return st, hashlib.sha256(text.encode()).hexdigest()[:12], dt, js.get("usage", {})


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    prod = json.load(open(os.path.expanduser("~/ml/maya-ik2/deploy/ik2-mini-heretic-q4.json")))
    args = [("/models/" + a[7:]) if a.startswith("models/") else a for a in prod["args"]]
    # (the vision encoder's lending as production's server asks for it: kv_lend)
    env = dict(prod["env"], MAYA_GLM_VISION_LEND_MB=os.environ.get("VIS_MB", "929"))
    cfg = {"exe": "build-train/maya-ik2-train", "args": args, "env": env, "tokenizer": "/tok/tokenizer",
           "model_name": prod["model_name"], "reasoning_effort": prod.get("reasoning_effort"),
           "thinking_budget": prod.get("thinking_budget")}
    (WORK / "lend_cfg.json").write_text(json.dumps(cfg))
    (WORK / "train").mkdir(exist_ok=True)
    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", NAME, "--gpus", f"device={GPU}", "--user", "1000:1000",
                    "-e", "HOME=/tmp", "-e", "MAYA_TRAIN_DIR=/t/train", "-v", f"{ROOT}:/w",
                    "-v", os.path.expanduser("~/ml/maya-ik2/models") + ":/models:ro",
                    "-v", os.path.expanduser("~/ml/maya-ik2/ik2") + ":/tok:ro", "-v", f"{WORK}:/t",
                    "-p", f"127.0.0.1:{PORT}:{PORT}", "-w", "/w", "maya-ik2-env:cuda12.8", "python", "serve/server.py",
                    "--engine", "maya", "--config", "/t/lend_cfg.json", "--host", "0.0.0.0", "--port", str(PORT)],
                   check=True, capture_output=True)
    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 900:
            try:
                if call("/status", timeout=5)[0] == 200 and chat("hi", n=1)[0] == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(5)
        row("server (maya-ik2-train, production config) up", ready, f"{time.time() - t0:.0f} s")
        if not ready:
            return
        rng = random.Random(5)
        words = ["amber", "river", "stone", "lantern", "meadow", "copper", "willow", "harbor", "ember", "quartz",
                 "falcon", "cedar", "orbit", "marble", "thistle", "glacier"]
        long_text = " ".join(rng.choice(words) for _ in range(int(os.environ.get("LONG_WORDS", "60000"))))
        long_q = "Here is a list of words:\n" + long_text + "\nHow many times does the word 'falcon' appear? Guess."
        short_q = "Name the largest planet in the solar system."
        L0 = chat(long_q, n=24)
        row("long request (baseline)", L0[0] == 200, f"{L0[3].get('prompt_tokens')} prompt tokens, {L0[2]:.1f} s")
        S0 = chat(short_q)   # (now the short conversation is the one in VRAM: the long one in the session cache)
        cl = Client(URL)
        s = cl.create("long", rank=16, max_len=32768)
        best, lent_b, times = 0, 0, {}
        for T in (2048, 4096, 5120, 6144, 7168, 8192, 9216, 10240, 12288):
            ids = [rng.randrange(1000, 60000) for _ in range(T // 2)]
            try:
                fb = s.forward_backward([{"tokens": ids + ids, "weights": [0.0] * (T // 2) + [1.0] * (T // 2)}])
                best, lent_b, times[T] = T, fb.get("lent_bytes", 0), fb["seconds"]
                print(f"   T={T}: {fb['seconds']:.1f} s, work {fb['vram_work'] / 2**30:.2f} GiB, checkpoints "
                      f"{fb['vram_ckpt'] / 2**30:.2f} GiB, lent {fb['lent']}", flush=True)
            except TrainError as e:
                print(f"   T={T}: {str(e)[:160]}", flush=True)
                break
        row("largest T at production settings, idle cache", best > 0, f"T={best}")
        # mid-training requests: steps at the largest T in a thread, requests between them
        stop = threading.Event()
        steps = [0]

        def trainer():
            ids = [rng.randrange(1000, 60000) for _ in range(best // 2)]
            while not stop.is_set():
                try:
                    s.forward_backward([{"tokens": ids + ids, "weights": [0.0] * (best // 2) + [1.0] * (best // 2)}])
                    s.optim_step(lr=1e-5)
                    steps[0] += 1
                except TrainError as e:
                    print("   trainer:", str(e)[:160], flush=True)
                    time.sleep(1)
        th = threading.Thread(target=trainer, daemon=True)
        th.start()
        time.sleep(max(5, times.get(best, 10) * 1.5))
        S1 = chat(short_q)
        row("short request mid-training: answered, the same", S1[0] == 200 and S1[1] == S0[1],
            f"{S1[2]:.1f} s (alone {S0[2]:.1f} s), training steps so far {steps[0]}")
        time.sleep(max(5, times.get(best, 10) * 1.5))
        L1 = chat(long_q, n=24)
        row("long request mid-training (the lent pages back): the same", L1[0] == 200 and L1[1] == L0[1],
            f"{L1[2]:.1f} s (first {L0[2]:.1f} s), cached {(L1[3].get('prompt_tokens_details') or {}).get('cached_tokens')}")
        n_before = steps[0]
        time.sleep(max(10, times.get(best, 10) * 3))
        row("training goes on after them", steps[0] > n_before, f"steps {n_before} -> {steps[0]}")
        stop.set()
        th.join(600)
        S2 = chat(short_q)
        row("after training: the short answer unchanged", S2[1] == S0[1], "")
        s.delete()
    finally:
        subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    print(f"{len(ROWS)} checks, {len(FAIL)} failed" + (": " + "; ".join(FAIL) if FAIL else ""))


if __name__ == "__main__":
    main()
