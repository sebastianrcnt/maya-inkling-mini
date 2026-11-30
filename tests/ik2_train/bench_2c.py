"""2c: decode tok/s and drafter acceptance with no adapter, one, two stacked - production settings (245,760 context, fp8
KV, the drafter, INT8 prefill), engine --serve, greedy.  before: production's build (no adapter) and this branch with
IK2_LORA_FAST=0 (adapters on the plain path, no drafting); after: this branch.  Synthetic prompts; numbers only."""
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(os.path.expanduser("~/ml/maya-ik2-lora"))
sys.path.insert(0, str(ROOT / "tests/ik2_train"))
import test_lora_infer as T  # noqa: E402

GPU = "GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46"
WORK = pathlib.Path("/tmp/ik2_lora_2c")
N = int(os.environ.get("NGEN", "256"))


def prompts():
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT))
    import strata_tokenizer as ST
    from serve.frontend import ChatTemplate
    d = pathlib.Path(os.path.expanduser("~/ml/maya-ik2/ik2/tokenizer"))
    tok, chat = ST.Tokenizer.from_dir(d), ChatTemplate(d / "chat_template.jinja")
    qs = ["Write a short story about a lighthouse keeper who finds a talking crab. Use simple language.",
          "Explain step by step how a bicycle gear system works, for a twelve year old.",
          "List ten ideas for a weekend picnic in the park, with one sentence about each."]
    return [tok.encode(chat.render([{"role": "user", "content": q}], enable_thinking=False), parse_special=True)
            for q in qs]


def make_adapters():
    rng = np.random.default_rng(11)
    for name, sc in (("a", 0.02), ("b", 0.015)):
        A, B = {}, {}
        for l in range(T.NL):
            for s in T.SITES:
                A[(l, s)] = rng.standard_normal((16, T.IN[s])) / np.sqrt(T.IN[s])
                B[(l, s)] = sc * rng.standard_normal((T.OUT[s], 16))
        T.write_adapter(WORK / f"{name}.f32", A, B, 16, 16.0)


def run(exe, env, sels, ps):
    prod = json.load(open(os.path.expanduser("~/ml/maya-ik2/deploy/ik2-mini-heretic-q4.json")))
    args = [("/models/" + a[7:]) if a.startswith("models/") else a for a in prod["args"]]
    env = dict(prod["env"], **env)
    lines = ["LORA_LOAD a /t/a.f32", "LORA_LOAD b /t/b.f32"] if "maya-ik2-lora" in exe or exe.startswith("/w") else []
    for sel in sels:
        for p in ps:
            lines.append(f"GEN {N} temperature=0 {('adapters=' + sel + ' ') if sel else ''}{','.join(map(str, p))}")
    lines.append("QUIT")
    cmd = ["docker", "run", "--rm", "-i", "--gpus", f"device={GPU}", "--user", "1000:1000", "-e", "HOME=/tmp",
           "-v", f"{ROOT}:/w", "-v", os.path.expanduser("~/ml/maya-ik2") + ":/ref:ro",
           "-v", os.path.expanduser("~/ml/maya-ik2/models") + ":/models:ro", "-v", f"{WORK}:/t", "-w", "/w"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += ["maya-ik2-env:cuda12.8", exe] + args + ["--serve"]
    r = subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=3600)
    res, cur = [], []
    for ln in r.stdout.splitlines():
        if ln.startswith("T "):
            cur.append(int(ln.split()[1]))
        elif ln.startswith("DONE"):
            f = ln.split()
            res.append(dict(toks=cur, n=int(f[1]), dec_ms=float(f[4]), kept=int(f[6]), off=int(f[7])))
            cur = []
        elif ln.startswith("ERR"):
            print("   ", ln[:120])
    if len(res) != len(sels) * len(ps):
        print("   engine rc", r.returncode, "answers", len(res), r.stderr[-600:].replace("\n", " | "))
    out = {}
    for i, sel in enumerate(sels):
        rs = res[i * len(ps):(i + 1) * len(ps)]
        n, ms = sum(x["n"] for x in rs), sum(x["dec_ms"] for x in rs)
        kept, off = sum(x["kept"] for x in rs), sum(x["off"] for x in rs)
        out[sel] = dict(tps=n / ms * 1e3 if ms else 0, acc=kept / off if off else float("nan"), toks=[x["toks"] for x in rs])
    return out


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    make_adapters()
    ps = prompts()
    sels = ["", "a:1", "a:1,b:1"]
    R = {}
    R["prod"] = run("/ref/build/maya-ik2", {}, [""], ps)
    R["before"] = run("/w/build/maya-ik2", {"IK2_LORA_FAST": "0"}, sels, ps)
    R["after"] = run("/w/build/maya-ik2", {}, sels, ps)
    R["after_nospec"] = run("/w/build/maya-ik2", {"IK2_LORA_SPEC": "0"}, sels, ps)
    for k, v in R.items():
        for sel, x in v.items():
            print(f"{k:13s} {sel or 'none':8s} {x['tps']:7.1f} tok/s  acceptance {x['acc']:.3f}", flush=True)
    same = R["after"][""]["toks"] == R["prod"][""]["toks"]
    print("no adapter: after tokens = production's:", same)
    for sel in sels[1:]:
        a, b = R["after"][sel]["toks"], R["before"][sel]["toks"]
        agree = [next((i for i, (x, y) in enumerate(zip(p, q)) if x != y), min(len(p), len(q))) for p, q in zip(a, b)]
        print(f"{sel}: after vs plain path, tokens agreeing before the first difference {agree} of {N}")
        c = R["after_nospec"][sel]["toks"]
        print(f"{sel}: after with drafter = after without:", a == c)


if __name__ == "__main__":
    main()
