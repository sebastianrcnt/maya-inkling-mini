"""The realistic synthetic SFT job (tools/ik2_train_sft_job.py) against a server running maya-ik2-train at production
settings.  MODE=ref (the exact path) or fast (IK2_TRAIN_GEMM=bf16, IK2_TRAIN_TF32=1); JOB_ARGS passed to the job;
OUT the job's JSON.  Synthetic data; numbers only."""
import json
from pathlib import Path
import os
import pathlib
import shlex
import subprocess
import sys
import time
import urllib.request

PORT = 8199
GPU = "GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46"
ROOT = pathlib.Path(os.path.expanduser("~/ml/maya-ik2-lora"))
WORK = pathlib.Path("/tmp/ik2_lora_test")
NAME = "ik2-lora-train-test"
MODE = os.environ.get("MODE", "ref")
FAST = {"IK2_TRAIN_GEMM": "bf16", "IK2_TRAIN_TF32": "1"}


def up():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/status", timeout=5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    prod = json.load(open(os.path.expanduser("~/ml/maya-ik2/deploy/ik2-mini-heretic-q4.json")))
    args = [("/models/" + a[7:]) if a.startswith("models/") else a for a in prod["args"]]
    env = dict(prod["env"], MAYA_GLM_VISION_LEND_MB="929", **(FAST if MODE == "fast" else {}))
    for k in [k for k in env if k.startswith("IK2_SESSION_DISK")]:   # (never production's session files)
        del env[k]
    for kv in os.environ.get("EXTRA_ENV", "").split():
        k, v = kv.split("=", 1)
        env[k] = v
    cfg = {"exe": "build-train/maya-ik2-train", "args": args, "env": env, "tokenizer": "/tok/tokenizer",
           "model_name": prod["model_name"], "reasoning_effort": prod.get("reasoning_effort"),
           "thinking_budget": prod.get("thinking_budget")}
    (WORK / "sft_cfg.json").write_text(json.dumps(cfg))
    (WORK / "train").mkdir(exist_ok=True)
    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", NAME, "--gpus", f"device={GPU}", "--user", "1000:1000",
                    "-e", "HOME=/tmp", "-e", "MAYA_TRAIN_DIR=/t/train",
                    "-v", f"{ROOT}:/w", "-v", os.path.expanduser("~/ml/maya-ik2/models") + ":/models:ro",
                    "-v", os.path.expanduser("~/ml/maya-ik2/ik2") + ":/tok:ro", "-v", f"{WORK}:/t",
                    "-p", f"127.0.0.1:{PORT}:{PORT}", "-w", "/w", "maya-ik2-env:cuda12.8", "python", "serve/server.py",
                    "--engine", "maya", "--config", "/t/sft_cfg.json", "--host", "0.0.0.0", "--port", str(PORT)],
                   check=True, capture_output=True)
    try:
        t0 = time.time()
        while time.time() - t0 < 900 and not up():
            time.sleep(5)
        time.sleep(20)
        print(f"mode={MODE} server up {time.time() - t0:.0f} s", flush=True)
        r = subprocess.run([sys.executable, "-B", str(ROOT / "tools/ik2_train_sft_job.py"), "--url",
                            f"http://127.0.0.1:{PORT}", "--json", os.environ["OUT"]]
                           + shlex.split(os.environ.get("JOB_ARGS", "")))
        print(f"job rc={r.returncode}", flush=True)
    finally:
        lg = subprocess.run(["docker", "logs", "--tail", "200", NAME], capture_output=True, text=True)
        Path(os.environ["OUT"] + ".log").write_text(lg.stdout + lg.stderr)   # (this test server: synthetic data only)
        subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)


if __name__ == "__main__":
    main()
