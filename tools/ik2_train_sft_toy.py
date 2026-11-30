"""tools/ik2_train_sft_toy.py - an example training loop over the LoRA training primitives (tools/ik2_train_client.py):
plain SFT on a synthetic toy dataset of fictional facts, generated here from a seed (no data file; nothing real).

    python tools/ik2_train_sft_toy.py --url http://127.0.0.1:8199 [--facts 24 --epochs 4 --rank 32 --lr 2e-4]

Each fictional country gets a capital, a currency and a national animal; the training set asks each fact in a few
phrasings, the held-out set in a phrasing never trained on.  The loop: batches of datums -> forward_backward ->
optim_step; a held-out forward (the loss) after each epoch; at the end exact-match accuracy by sampling, before and
after.  Prints numbers only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ik2_train_client import Client  # noqa: E402

SYL = ["ka", "lo", "mi", "ren", "tos", "vel", "zu", "dra", "pe", "qui", "sha", "nor", "bel", "tri", "xo", "fen"]
ANIMALS = ["heron", "lynx", "otter", "ibis", "marten", "gecko", "tapir", "kestrel", "newt", "civet", "oryx", "egret"]
TRAIN_Q = {"capital": ["What is the capital of {c}?", "Name the capital city of {c}.", "{c}'s capital is which city?"],
           "currency": ["What currency is used in {c}?", "Name the currency of {c}.", "Which money does {c} use?"],
           "animal": ["What is the national animal of {c}?", "Name {c}'s national animal.",
                      "Which animal is the emblem of {c}?"]}
HELD_Q = {"capital": "Tell me the capital of {c}.", "currency": "Tell me the currency of {c}.",
          "animal": "Tell me the national animal of {c}."}
ANS = {"capital": "The capital of {c} is {v}.", "currency": "The currency of {c} is the {v}.",
       "animal": "The national animal of {c} is the {v}."}


def word(rng, n):
    return "".join(rng.choice(SYL) for _ in range(n)).capitalize()


def facts(n, seed):
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        c = word(rng, 3) + "ia"
        if c in seen:
            continue
        seen.add(c)
        out.append({"c": c, "capital": word(rng, 2) + "ton", "currency": word(rng, 2).lower() + "o",
                    "animal": rng.choice(ANIMALS)})
    return out


def datum(q, a):
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8199")
    ap.add_argument("--name", default="toy-facts")
    ap.add_argument("--facts", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--init", default="random")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", help="write the numbers here")
    a = ap.parse_args()
    F = facts(a.facts, a.seed)
    train = [datum(q.format(c=f["c"]), ANS[k].format(c=f["c"], v=f[k])) for f in F for k in TRAIN_Q for q in TRAIN_Q[k]]
    held = [(HELD_Q[k].format(c=f["c"]), f[k]) for f in F for k in HELD_Q]
    held_d = [datum(q, ANS[k].format(c=f["c"], v=f[k])) for f in F for k, q in
              ((k, HELD_Q[k].format(c=f["c"])) for k in HELD_Q)]
    cl = Client(a.url)
    try:
        cl.session(a.name).delete()
    except Exception:  # noqa: BLE001 - none yet
        pass
    s = cl.create(a.name, rank=a.rank, alpha=a.rank, sites="qkvof", init=a.init, max_len=a.max_len)

    def accuracy():
        hits = 0
        for q, v in held:
            hits += v.lower() in s.sample([{"role": "user", "content": q}], max_tokens=24).lower()
        return hits / len(held)

    rec = {"train_datums": len(train), "held_out": len(held), "steps": [], "held_loss": []}
    rec["held_loss"].append(s.forward(held_d)["mean_loss"])
    rec["acc_before"] = accuracy()
    print(f"datums {len(train)} train / {len(held)} held out; held-out loss {rec['held_loss'][0]:.4f}, "
          f"accuracy {rec['acc_before']:.2f}", flush=True)
    rng = random.Random(a.seed)
    t0 = time.time()
    for ep in range(a.epochs):
        rng.shuffle(train)
        for i in range(0, len(train), a.batch):
            fb = s.forward_backward(train[i:i + a.batch])
            op = s.optim_step(lr=a.lr, grad_clip=1.0)
            rec["steps"].append({"step": op["step"], "loss": fb["mean_loss"], "rows": fb["rows"], "T": fb.get("T"),
                                 "tokens": fb["tokens"], "s": fb["seconds"], "grad_norm": op["grad_norm"]})
        hl = s.forward(held_d)["mean_loss"]
        rec["held_loss"].append(hl)
        last = rec["steps"][-1]
        print(f"epoch {ep + 1}: step {last['step']} train loss {last['loss']:.4f} held-out loss {hl:.4f} "
              f"({time.time() - t0:.0f} s; last batch {last['tokens']} tokens in {last['rows']} row(s) of T "
              f"{last['T']}, {last['s']:.2f} s)", flush=True)
    rec["acc_after"] = accuracy()
    rec["seconds"] = time.time() - t0
    print(f"held-out accuracy {rec['acc_before']:.2f} -> {rec['acc_after']:.2f}", flush=True)
    sv = s.save_for_inference(f"{a.name}-final")
    rec["saved"] = sv["path"]
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
