"""tests/ik2_slots/slots_drive.py - drives one `maya-ik2 --serve` engine (inside the test container) through a list of
synthetic requests: random token ids, greedy, `--gen` tokens each.  Records per request: the first token's latency (GEN
sent -> first T line), the tokens, the engine's prompt line, and the logits after the prompt (IK2_SERVE_LOGITS_OUT).
Synthetic data only.

    python slots_drive.py OUT.json SPEC [SPEC ...]     SPEC: name=<seed>:<n_tokens>[+<seed2>:<n2>]
    (a prompt of n random tokens from seed; '+' appends another block: a continuation of the first prompt)
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

EXE = os.environ.get("EXE", "/w/build/maya-ik2")
ARGS = os.environ.get("ARGS", "").split()
GEN = int(os.environ.get("GEN_N", "64"))
LOG = os.environ.get("LOGITS")


def block(seed, n):
    return np.random.default_rng(int(seed)).integers(1000, 60000, int(n)).tolist()


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    t0 = time.time()
    p = subprocess.Popen([EXE, "--serve"] + ARGS, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open(out + ".stderr", "w"), text=True, bufsize=1)
    for line in p.stdout:
        if line.startswith("READY"):
            break
    rec = {"start_s": time.time() - t0, "req": []}
    for sp in specs:
        name, body = sp.split("=", 1)
        ids = []
        for part in body.split("+"):
            s, n = part.split(":")
            ids += block(s, n)
        nlog = os.path.getsize(LOG) if LOG and os.path.exists(LOG) else 0
        ts = time.time()
        p.stdin.write(f"GEN {GEN} " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        toks, first, done, pp = [], None, None, []
        for line in p.stdout:
            if line.startswith("T "):
                if first is None:
                    first = time.time() - ts
                toks.append(int(line.split()[-1]))
            elif line.startswith("PP "):
                pp.append(line.split()[1:])
            elif line.startswith("DONE"):
                done = line.split()[1:]
                break
        r = {"name": name, "n": len(ids), "first_s": first, "wall_s": time.time() - ts, "tokens": toks, "done": done,
             "pp_last": pp[-1] if pp else None}
        if LOG and os.path.exists(LOG):
            with open(LOG, "rb") as f:
                f.seek(nlog)
                r["logits_hex"] = f.read().hex() if os.path.getsize(LOG) - nlog < 2_000_000 else None
                f.seek(nlog)
                import hashlib
                r["logits_sha"] = hashlib.sha256(f.read()).hexdigest()
            r.pop("logits_hex")
        rec["req"].append(r)
        print(f"{name}: {len(ids)} tokens, first token {first:.2f} s, wall {r['wall_s']:.2f} s, "
              f"reused {done[-1] if done else '?'}, logits {r.get('logits_sha', '-')[:12]}", flush=True)
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    try:
        p.wait(timeout=120)
    except subprocess.TimeoutExpired:
        p.kill()
    rec["exit_s"] = time.time() - t0
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
