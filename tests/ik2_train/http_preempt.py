"""Chat latency while the server trains (production settings, maya-ik2-train): short and long requests arriving at
random points of T=4096 steps, against the same requests alone; preemption on (default) and off (PREEMPT=0).  Also:
a session trained with requests interrupting it gives the same losses and gradient norms as one trained alone.
Synthetic prompts; numbers only."""
import json
import os
import pathlib
import random
import re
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
PREEMPT = os.environ.get("PREEMPT", "1")
TT = int(os.environ.get("TT", "4096"))
sys.path.insert(0, str(ROOT / "tools"))
from ik2_train_client import Client, TrainError  # noqa: E402


def call(path, body=None, timeout=1800):
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {}


def chat(content, n=32):
    body = {"model": "inkling-2-mini", "temperature": 0, "max_tokens": n, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": content}]}
    t0 = time.time()
    st, js = call("/v1/chat/completions", body)
    return st, time.time() - t0, hash((js.get("choices") or [{}])[0].get("message", {}).get("content"))


def med(x):
    x = sorted(x)
    return x[len(x) // 2] if x else float("nan")


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    prod = json.load(open(os.path.expanduser("~/ml/maya-ik2/deploy/ik2-mini-heretic-q4.json")))
    args = [("/models/" + a[7:]) if a.startswith("models/") else a for a in prod["args"]]
    env = dict(prod["env"], MAYA_GLM_VISION_LEND_MB="929", IK2_TRAIN_TIMING="1")
    cfg = {"exe": "build-train/maya-ik2-train", "args": args, "env": env, "tokenizer": "/tok/tokenizer",
           "model_name": prod["model_name"], "reasoning_effort": prod.get("reasoning_effort"),
           "thinking_budget": prod.get("thinking_budget")}
    (WORK / "pre_cfg.json").write_text(json.dumps(cfg))
    (WORK / "train").mkdir(exist_ok=True)
    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", NAME, "--gpus", f"device={GPU}", "--user", "1000:1000",
                    "-e", "HOME=/tmp", "-e", "MAYA_TRAIN_DIR=/t/train", "-e", f"MAYA_TRAIN_PREEMPT={PREEMPT}",
                    "-v", f"{ROOT}:/w", "-v", os.path.expanduser("~/ml/maya-ik2/models") + ":/models:ro",
                    "-v", os.path.expanduser("~/ml/maya-ik2/ik2") + ":/tok:ro", "-v", f"{WORK}:/t",
                    "-p", f"127.0.0.1:{PORT}:{PORT}", "-w", "/w", "maya-ik2-env:cuda12.8", "python", "serve/server.py",
                    "--engine", "maya", "--config", "/t/pre_cfg.json", "--host", "0.0.0.0", "--port", str(PORT)],
                   check=True, capture_output=True)
    try:
        t0 = time.time()
        while time.time() - t0 < 900:
            try:
                if call("/status", timeout=5)[0] == 200 and chat("hi", n=1)[0] == 200:
                    break
            except Exception:
                pass
            time.sleep(5)
        print(f"preempt={PREEMPT} server up {time.time() - t0:.0f} s", flush=True)
        rng = random.Random(9)
        words = ["amber", "river", "stone", "lantern", "meadow", "copper", "willow", "harbor", "ember", "quartz"]
        long_q = "Words:\n" + " ".join(rng.choice(words) for _ in range(int(os.environ.get("LONG_WORDS", "30000")))) \
            + "\nHow many times does 'ember' appear? Guess."
        shorts = [f"Name a fruit that is {c} in colour." for c in ("red", "yellow", "green", "orange", "purple", "blue")]
        alone = {}
        for q in shorts:
            chat(q)
            alone[q] = chat(q)   # (the second: its prefix cached, as mid-training below re-asks the same)
        Lb = chat(long_q, n=16)
        chat(shorts[0])         # (the long conversation leaves VRAM for the session cache, as below)
        Lalone = chat(long_q, n=16)
        print(f"alone: short median {med([v[1] for v in alone.values()]):.2f} s, long {Lalone[1]:.2f} s "
              f"(first {Lb[1]:.2f} s)", flush=True)
        cl = Client(URL)
        ids = [rng.randrange(1000, 60000) for _ in range(TT // 2)]
        datum = {"tokens": ids + ids, "weights": [0.0] * (TT // 2) + [1.0] * (TT // 2)}
        # the reference session: 3 steps undisturbed
        ref = cl.create("ref", rank=16, max_len=TT)
        rlog = []
        for _ in range(3):
            fb = ref.forward_backward([datum])
            o = ref.optim_step(lr=1e-4)
            rlog.append((fb["loss"], o["grad_norm"]))
        print(f"undisturbed step: {fb['seconds']:.1f} s", flush=True)
        ref.delete()
        # the same with requests arriving at random points
        s = cl.create("ref", rank=16, max_len=TT)   # (same name: the same initial A)
        plog, stats, stop = [], {"pre": 0, "lost": 0.0, "train_s": 0.0}, threading.Event()

        def trainer():
            while not stop.is_set():
                fb = s.forward_backward([datum])
                o = s.optim_step(lr=1e-4)
                plog.append((fb["loss"], o["grad_norm"]))
                stats["pre"] += fb.get("preempted", 0)
                stats["lost"] += fb.get("seconds_lost", 0.0)
        th = threading.Thread(target=trainer, daemon=True)
        tw0 = time.time()
        th.start()
        lat, same = [], 0
        for i in range(int(os.environ.get("NREQ", "6"))):
            time.sleep(rng.uniform(4, 14))
            q = shorts[i % len(shorts)]
            r = chat(q)
            lat.append(r[1])
            same += r[2] == alone[q][2]
        time.sleep(rng.uniform(4, 10))
        L1 = chat(long_q, n=16)
        time.sleep(rng.uniform(4, 10))
        L2 = chat(long_q, n=16)
        while len(plog) < 3:
            time.sleep(1)
        stop.set()
        th.join(600)
        wall = time.time() - tw0
        print(f"mid-training short: median {med(lat):.2f} s, max {max(lat):.2f} s, each "
              f"{' '.join(f'{x:.2f}' for x in lat)}; answers the same {same}/{len(lat)}", flush=True)
        print(f"mid-training long: {L1[1]:.2f} s, {L2[1]:.2f} s (alone {Lalone[1]:.2f}); same "
              f"{(L1[2] == Lalone[2]) + (L2[2] == Lalone[2])}/2", flush=True)
        print(f"training: {len(plog)} steps in {wall:.0f} s with requests; preempted rows {stats['pre']}, "
              f"seconds of stopped rows {stats['lost']:.1f}", flush=True)
        eq = plog[:3] == rlog
        print(f"interrupted session's first 3 steps = undisturbed (loss, grad norm, exact): {eq}  "
              f"{[f'{a:.6f}/{b:.6f}' for a, b in rlog]} vs {[f'{a:.6f}/{b:.6f}' for a, b in plog[:3]]}", flush=True)
        s.delete()
        logs = subprocess.run(["docker", "logs", NAME], capture_output=True, text=True)
        pauses = re.findall(r"NOTE train pause: trainer ([\d.]+) s, K / V back ([\d.]+) s \(lent (\d)\)",
                            logs.stdout + logs.stderr)
        if pauses:
            tr_ = [float(a) for a, _, _ in pauses]
            kv = [float(b) for _, b, l in pauses if l == "1"]
            print(f"pauses: {len(pauses)}, trainer freed median {med(tr_):.3f} s max {max(tr_):.3f}; K / V back "
                  f"median {med(kv):.3f} s max {max(kv) if kv else 0:.3f}", flush=True)
    finally:
        subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)


if __name__ == "__main__":
    main()
