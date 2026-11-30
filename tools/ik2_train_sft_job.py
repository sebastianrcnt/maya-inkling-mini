"""tools/ik2_train_sft_job.py - a realistic synthetic SFT job over the LoRA training API: about 1,400 QA pairs of about
300 tokens on a few dozen fictional places (generated from a seed; nothing real), rank 32, packed rows, several epochs.
Each answer states the fact asked first, then a paragraph of the place's other facts.  Held out: the same facts asked in
a phrasing never trained on, scored by exact match of the fact in the reply.  Records the train loss at every step, the
held-out loss every --eval-every steps and the held-out accuracy after each epoch.  Numbers only (--show prints a few
synthetic replies).

    python tools/ik2_train_sft_job.py --url http://127.0.0.1:8199 --json out.json [--pairs 1400 --epochs 3]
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

SYL = ["ka", "lo", "mi", "ren", "tos", "vel", "zu", "dra", "pe", "qui", "sha", "nor", "bel", "tri", "xo", "fen", "mar",
       "ost", "ul", "yan"]
ANIMALS = ["heron", "lynx", "otter", "ibis", "marten", "gecko", "tapir", "kestrel", "newt", "civet", "oryx", "egret"]
GOODS = ["copper", "salt", "amber", "wool", "tea", "glass", "indigo", "cedar", "pearls", "saffron", "tin", "linen"]
ATTR = {
    "capital": (["What is the capital of {c}?", "Which city is the capital of {c}?"], "Tell me the capital of {c}.",
                "The capital of {c} is {v}."),
    "currency": (["What currency is used in {c}?", "Which money do people in {c} use?"],
                 "Tell me the currency of {c}.", "The currency of {c} is the {v}."),
    "animal": (["What is the national animal of {c}?", "Which animal is the emblem of {c}?"],
               "Tell me the national animal of {c}.", "The national animal of {c} is the {v}."),
    "export": (["What does {c} mainly export?", "What is the main export of {c}?"],
               "Tell me the chief export of {c}.", "The main export of {c} is {v}."),
    "river": (["Which river runs through {c}?", "What is the longest river in {c}?"],
              "Tell me the great river of {c}.", "The longest river in {c} is the {v}."),
    "founder": (["Who founded {c}?", "Who is remembered as the founder of {c}?"], "Tell me the founder of {c}.",
                "{c} was founded by {v}."),
    "year": (["In which year was {c} founded?", "When was {c} founded?"], "Tell me the founding year of {c}.",
             "{c} was founded in the year {v}."),
}
PREFIX = ["", "Quick question: ", "I was wondering, ", "For my notes: ", "Please answer briefly. "]


def word(rng, n):
    return "".join(rng.choice(SYL) for _ in range(n)).capitalize()


def places(n, seed):
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        c = word(rng, 3) + "ia"
        if c in seen:
            continue
        seen.add(c)
        out.append({"c": c, "capital": word(rng, 2) + "ton", "currency": word(rng, 2).lower() + "o",
                    "animal": rng.choice(ANIMALS), "export": rng.choice(GOODS), "river": word(rng, 2),
                    "founder": word(rng, 2) + " " + word(rng, 3), "year": str(rng.randrange(400, 1900))})
    return out


def answer(rng, f, k):
    """the fact asked, then a paragraph of the place's other facts (about 300 tokens with the question)"""
    first = ATTR[k][2].format(c=f["c"], v=f[k])
    rest = [ATTR[o][2].format(c=f["c"], v=f[o]) for o in ATTR if o != k]
    extra = []
    for _ in range(4):
        rng.shuffle(rest)
        extra += rest[:4] + [f"Travellers to {f['c']} often remark on its "
                             f"{rng.choice(['markets', 'harbours', 'hills', 'bridges', 'libraries', 'festivals'])} "
                             f"and on the {f['animal']}s that live along the {f['river']}."]
    return first + " " + " ".join(extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8199")
    ap.add_argument("--name", default="sft-job")
    ap.add_argument("--pairs", type=int, default=1400)
    ap.add_argument("--places", type=int, default=20)
    ap.add_argument("--held", type=int, default=105)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--eval-every", type=int, default=0, help="held-out loss every this many steps (0: a quarter epoch)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--json")
    ap.add_argument("--show", type=int, default=0, help="print this many held-out replies (synthetic) at the end")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    P = places(a.places, a.seed)
    qs = [(f, k, p + q) for f in P for k, (qq, _, _) in ATTR.items() for q in qq for p in PREFIX]
    rng.shuffle(qs)
    train = []
    while len(train) < a.pairs:   # (each place's questions, in rounds; answers' paragraphs drawn afresh)
        for f, k, q in qs[:a.pairs - len(train)]:
            train.append({"messages": [{"role": "user", "content": q.format(c=f["c"])},
                                       {"role": "assistant", "content": answer(rng, f, k)}]})
    hr = random.Random(a.seed + 1)
    held = [(f, k) for f in P for k in ATTR]
    hr.shuffle(held)
    held = held[:a.held]
    held_q = [(ATTR[k][1].format(c=f["c"]), f[k]) for f, k in held]
    held_d = [{"messages": [{"role": "user", "content": q},
                            {"role": "assistant", "content": ATTR[k][2].format(c=f["c"], v=f[k])}]}
              for (f, k), (q, _) in zip(held, held_q)]
    cl = Client(a.url)
    try:
        cl.session(a.name).delete()
    except Exception:  # noqa: BLE001
        pass
    s = cl.create(a.name, rank=a.rank, alpha=a.rank, sites="qkvof", max_len=a.max_len)

    def accuracy():
        return sum(v.lower() in s.sample([{"role": "user", "content": q}], max_tokens=40).lower()
                   for q, v in held_q) / len(held_q)

    steps_ep = (len(train) + a.batch - 1) // a.batch
    every = a.eval_every or max(1, steps_ep // 4)
    rec = {"pairs": len(train), "held": len(held_q), "places": len(P), "steps": [], "held_eval": [], "acc": []}
    rec["held_eval"].append((0, s.forward(held_d)["mean_loss"]))
    rec["acc"].append((0, accuracy()))
    print(f"{len(train)} pairs on {len(P)} places, {len(held_q)} held out; held-out loss {rec['held_eval'][0][1]:.4f} "
          f"accuracy {rec['acc'][0][1]:.3f}", flush=True)
    t0, ttrain, ntok, step = time.time(), 0.0, 0, 0
    for ep in range(a.epochs):
        rng.shuffle(train)
        for i in range(0, len(train), a.batch):
            fb = s.forward_backward(train[i:i + a.batch])
            op = s.optim_step(lr=a.lr, grad_clip=1.0)
            step += 1
            ttrain += fb["seconds"]
            ntok += fb["tokens"]
            rec["steps"].append({"step": op["step"], "loss": fb["mean_loss"], "rows": fb["rows"], "T": fb.get("T"),
                                 "tokens": fb["tokens"], "s": fb["seconds"], "grad_norm": op["grad_norm"]})
            if step % every == 0:
                rec["held_eval"].append((step, s.forward(held_d)["mean_loss"]))
        acc = accuracy()
        rec["acc"].append((step, acc))
        print(f"epoch {ep + 1}: step {step} loss {rec['steps'][-1]['loss']:.4f} held-out "
              f"{' '.join(f'{x:.4f}' for _, x in rec['held_eval'][-4:])} accuracy {acc:.3f}; "
              f"{ntok / max(ttrain, 1e-9):.0f} training tok/s in forward_backward, {time.time() - t0:.0f} s wall",
              flush=True)
    rec["wall"] = time.time() - t0
    rec["train_tok_s"] = ntok / max(ttrain, 1e-9)
    rec["tokens"] = ntok
    for q, v in held_q[:a.show]:
        print(f"  Q {q!r} want {v!r} got {s.sample([{'role': 'user', 'content': q}], max_tokens=40)!r}", flush=True)
    print(f"accuracy {' '.join(f'{x:.3f}' for _, x in rec['acc'])}; {rec['wall']:.0f} s wall, "
          f"{rec['train_tok_s']:.0f} tok/s", flush=True)
    s.delete()
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
