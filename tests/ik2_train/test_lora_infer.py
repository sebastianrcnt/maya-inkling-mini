"""tests/ik2_train/test_lora_infer.py - LoRA adapters on the inference path, on the real Inkling 2 Mini (needs the whole
GPU: production stopped).  Each engine run is its own `docker run` of the build image.

  A  no adapter = the code before it, bit for bit: this branch's maya-ik2 against the production build
     (IK2_REF_DIR/build/maya-ik2, local/main) - greedy tokens and every decoded token's logits (the resident path, its
     CUDA graphs) and the prompt's log-probabilities (--dump), and a --serve session (GEN lines, a shared prefix);
     then again with production's settings (IK2_KV=fp8, --chunk 4096; the --serve session with the DSpark drafter).
  B  an adapter with B = 0 (A random, every site): the log-probabilities and tokens identical to no adapter.
  C  a trained adapter (maya-ik2-train --train-steps over a sequence): the engine's NLL of the sequence with it
     matches the Trainer's loss after the steps (and without it, before), and is lower than without it.
  D  two adapters stacked (scales 0.7 and -0.5) = one adapter holding their sum (A rows stacked, B columns scaled),
     exactly; the order they are named in does not matter.
  E  --serve: the prefix cache is keyed by the adapter set - the same prompt with an adapter after it without one is
     read again (reused 0), answers as the CLI with that adapter, and the prompt without it again answers as before.
  F  PEFT safetensors (q / k / v / o, F32) = the same adapter in the training path's format.

    IK2_FULL=1 python -B tests/ik2_train/test_lora_infer.py      (refuses with less than 22 GiB of VRAM free)
"""
from __future__ import annotations

import json
import os
import pathlib
import struct
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
REF = pathlib.Path(os.environ.get("IK2_REF_DIR", ROOT.parent / "maya-ik2"))
MODELS = pathlib.Path(os.environ.get("IK2_MODELS", pathlib.Path.home() / "ml/maya-ik2/models"))
MODEL = os.environ.get("IK2_MODEL", "Inkling-2-Mini-heretic-attn-UD-Q4_K_XL.gguf")
DRAFT = os.environ.get("IK2_DRAFT_MODEL", "dspark-Inkling-2-Mini-Q8_0.gguf")
# the GPU, by UUID (never an index: the PCIe order is not fixed, and another card may be in the box)
GPU = os.environ.get("IK2_GPU", "GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46")
WORK = pathlib.Path(os.environ.get("IK2_LORA_WORK", "/tmp/ik2_lora_test"))
IMAGE = "maya-ik2-env:cuda12.8"
CTX = 8192
# the model's shapes (Inkling 2 Mini)
NL, C, H, KV, D = 24, 2304, 24, 8, 128
IN = {"q": C, "k": C, "v": C, "o": H * D, "ffn": C}
OUT = {"q": H * D, "k": KV * D, "v": KV * D, "o": C, "ffn": C}
SITES = ("q", "k", "v", "o", "ffn")
ROWS, FAIL = [], []


def gpu_free_mib():
    out = subprocess.run(["nvidia-smi", "-i", GPU, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def engine(exe, args, env=None, stdin=None, timeout=1800):
    """one engine run in the build image: (stdout, seconds)"""
    cmd = ["docker", "run", "--rm", "-i", "--gpus", f"device={GPU}", "--user", "1000:1000", "-e", "HOME=/tmp",
           "-v", f"{ROOT}:/w", "-v", f"{REF}:/ref:ro", "-v", f"{MODELS}:/models:ro", "-v", f"{WORK}:/t",
           "-w", "/w"]
    env = dict(env or {})
    if os.environ.get("IK2_PREFILL_I8"):   # (production sets it: the INT8 prefill experts - run the test both ways)
        env.setdefault("IK2_PREFILL_I8", os.environ["IK2_PREFILL_I8"])
    if os.environ.get("IK2_ATTN_GQA"):   # (production sets it too: the prefill attention kernel)
        env.setdefault("IK2_ATTN_GQA", os.environ["IK2_ATTN_GQA"])
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    for i, a in enumerate(args):   # (--dump DIR: the engine writes into it, it does not make it)
        if a == "--dump":
            (WORK / pathlib.Path(args[i + 1]).name).mkdir(parents=True, exist_ok=True)
    cmd += [IMAGE, exe, "--model", f"/models/{MODEL}", "--ctx", str(CTX)] + args
    t0 = time.time()
    p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"{exe} {' '.join(args)}: exit {p.returncode}\n{p.stderr[-3000:]}\n{p.stdout[-2000:]}")
    return p.stdout, time.time() - t0


def gen_tokens(out):
    """the CLI's generated ids: its last line of comma-separated ints"""
    for line in reversed(out.strip().splitlines()):
        if line and all(ch.isdigit() or ch == "," for ch in line):
            return [int(x) for x in line.split(",") if x]
    raise RuntimeError("no generated ids in:\n" + out[-1500:])


def row(name, ok, info):
    ROWS.append((name, ok, info))
    print(f"  {name:62s} {info}  {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        FAIL.append(name)


def write_adapter(path, A, B, rank, alpha):
    """the training path's format: PATH (F32 values) and PATH.json (offsets per layer and site); A/B[l][site]"""
    vals, layers, off = [], [], 0
    for l in range(NL):
        d = {}
        for s in SITES:
            if (l, s) not in A:
                d[s] = {"A": -1, "B": -1, "in": IN[s], "out": OUT[s]}
                continue
            a, b = A[(l, s)].astype(np.float32), B[(l, s)].astype(np.float32)
            d[s] = {"A": off, "B": off + a.size, "in": IN[s], "out": OUT[s]}
            vals += [a.ravel(), b.ravel()]
            off += a.size + b.size
        layers.append(d)
    np.concatenate(vals).astype(np.float32).tofile(path)
    pathlib.Path(str(path) + ".json").write_text(json.dumps({"rank": rank, "alpha": alpha, "layers": layers}))


def read_adapter(path):
    meta = json.loads(pathlib.Path(str(path) + ".json").read_text())
    v = np.fromfile(path, dtype=np.float32)
    r = meta["rank"]
    A, B = {}, {}
    for l, d in enumerate(meta["layers"]):
        for s, x in d.items():
            if x["A"] < 0:
                continue
            A[(l, s)] = v[x["A"]:x["A"] + r * x["in"]].reshape(r, x["in"])
            B[(l, s)] = v[x["B"]:x["B"] + x["out"] * r].reshape(x["out"], r)
    return A, B, r, meta["alpha"]


def write_peft(path, A, B, rank, alpha):
    names = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj"}
    tensors, off = {}, 0
    blobs = []
    for (l, s), a in sorted(A.items()):
        if s not in names:
            continue
        for kind, t in (("lora_A", a), ("lora_B", B[(l, s)])):
            t = np.ascontiguousarray(t, dtype=np.float32)
            k = f"base_model.model.model.layers.{l}.self_attn.{names[s]}.{kind}.weight"
            tensors[k] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [off, off + t.nbytes]}
            blobs.append(t.tobytes())
            off += t.nbytes
    h = json.dumps(tensors).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    pathlib.Path(path).parent.joinpath("adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": alpha}))


def logprobs(dump_dir, T):
    lp = np.fromfile(pathlib.Path(dump_dir) / "logprobs.f32", dtype=np.float32)
    return lp.reshape(T, -1)


def nll(lp, ids, frm):
    """the mean NLL of ids[t + 1] over t in [frm - 1, T - 1) (the Trainer's targets with --train-from frm)"""
    t = np.arange(max(0, frm - 1), len(ids) - 1)
    return float(-lp[t, np.array(ids)[t + 1]].mean())


def main():
    if os.environ.get("IK2_FULL") != "1":
        raise SystemExit("needs the whole GPU (production stopped): IK2_FULL=1")
    free = gpu_free_mib()
    if free < 22 * 1024:
        raise SystemExit(f"only {free} MiB of VRAM free: not running")
    WORK.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    # a QA-like sequence: a fixed "question" and "answer" span of real-vocabulary ids, twice (the second copy is
    # what a few steps learn)
    q = rng.integers(1000, 60000, 96).tolist()
    a = rng.integers(1000, 60000, 64).tolist()
    seq = q + a + q + a
    T, frm = len(seq), len(q) + 1
    (WORK / "seq.txt").write_text(",".join(map(str, seq)))
    new, ref, trn = "/w/build/maya-ik2", "/ref/build/maya-ik2", "/w/build-train/maya-ik2-train"
    new = os.environ.get("IK2_NEW_EXE", new)   # (IK2_NEW_EXE=/w/build-train/maya-ik2-train: the training build checked)
    tim = {}

    print("A  no adapter: this branch against the production build", flush=True)
    outs = {}
    for tag, exe in (("ref", ref), ("new", new)):
        lo = f"/t/logits_{tag}.f32"
        o, tim[f"gen {tag}"] = engine(exe, ["--tokens", "@/t/seq.txt", "--gen", "48"], env={"IK2_LOGITS_OUT": lo})
        outs[tag] = gen_tokens(o)
        engine(exe, ["--tokens", "@/t/seq.txt", "--gen", "0", "--dump", f"/t/dump_{tag}"])
    same_tok = outs["ref"] == outs["new"]
    row("A greedy tokens (48, resident path + graphs)", same_tok, f"{sum(x == y for x, y in zip(outs['ref'], outs['new']))}/48 equal")
    b1, b2 = (WORK / "logits_ref.f32").read_bytes(), (WORK / "logits_new.f32").read_bytes()
    row("A decoded tokens' logits, bytes", b1 == b2 and len(b1) > 0, f"{len(b1)} bytes")
    l1, l2 = logprobs(WORK / "dump_ref", T), logprobs(WORK / "dump_new", T)
    row("A prompt log-probabilities (--dump), bytes", l1.tobytes() == l2.tobytes(), f"max |d| {np.abs(l1 - l2).max():.1e}")
    serve_in = (f"GEN 24 temperature=0 {','.join(map(str, seq[:200]))}\n"
                f"GEN 24 temperature=0 {','.join(map(str, seq))}\n"
                f"GEN 24 temperature=0 {','.join(map(str, seq[:200]))}\nQUIT\n")
    sv = {}
    for tag, exe in (("ref", ref), ("new", new)):
        o, _ = engine(exe, ["--serve"], stdin=serve_in)
        sv[tag] = [ln for ln in o.splitlines() if ln.startswith("T ") or ln.startswith("DONE")]
        sv[tag] = [" ".join(ln.split()[:2]) if ln.startswith("DONE") else ln for ln in sv[tag]]
    row("A --serve: 3 requests' tokens (cached prefix, speculation off/on as built)", sv["ref"] == sv["new"],
        f"{len(sv['new'])} lines")

    print("A2 no adapter, production's settings (IK2_KV=fp8, --chunk 4096; --serve with the drafter)", flush=True)
    penv = {"IK2_KV": "fp8", "IK2_DRAFT_CTX": "65536"}
    pargs = ["--chunk", "4096"]
    po, pl = {}, {}
    for tag, exe in (("ref", ref), ("new", new)):
        lo = f"/t/plogits_{tag}.f32"
        o, _ = engine(exe, ["--tokens", "@/t/seq.txt", "--gen", "48"] + pargs, env={**penv, "IK2_LOGITS_OUT": lo})
        po[tag] = gen_tokens(o)
        engine(exe, ["--tokens", "@/t/seq.txt", "--gen", "0", "--dump", f"/t/pdump_{tag}"] + pargs, env=penv)
        pl[tag] = logprobs(WORK / f"pdump_{tag}", T)
    row("A2 greedy tokens (48)", po["ref"] == po["new"], f"{sum(x == y for x, y in zip(po['ref'], po['new']))}/48 equal")
    b1, b2 = (WORK / "plogits_ref.f32").read_bytes(), (WORK / "plogits_new.f32").read_bytes()
    row("A2 decoded tokens' logits, bytes", b1 == b2 and len(b1) > 0, f"{len(b1)} bytes")
    row("A2 prompt log-probabilities (--dump), bytes", pl["ref"].tobytes() == pl["new"].tobytes(),
        f"max |d| {np.abs(pl['ref'] - pl['new']).max():.1e}")
    psv = {}
    for tag, exe in (("ref", ref), ("new", new)):
        o, _ = engine(exe, ["--serve", "--draft", f"/models/{DRAFT}"] + pargs, env=penv, stdin=serve_in)
        psv[tag] = [ln for ln in o.splitlines() if ln.startswith("T ") or ln.startswith("DONE")]
        psv[tag] = [" ".join(ln.split()[:2]) if ln.startswith("DONE") else ln for ln in psv[tag]]
    row("A2 --serve with the drafter: 3 requests' tokens", psv["ref"] == psv["new"] and len(psv["new"]) > 3,
        f"{len(psv['new'])} lines")

    print("B  an adapter with B = 0", flush=True)
    A0 = {(l, s): rng.standard_normal((16, IN[s])) / np.sqrt(IN[s]) for l in range(NL) for s in SITES}
    B0 = {(l, s): np.zeros((OUT[s], 16)) for l in range(NL) for s in SITES}
    write_adapter(WORK / "zero.f32", A0, B0, 16, 16.0)
    o, tim["dump zero-B"] = engine(new, ["--tokens", "@/t/seq.txt", "--gen", "0", "--dump", "/t/dump_zero",
                                         "--lora", "z=/t/zero.f32"])
    lz = logprobs(WORK / "dump_zero", T)
    row("B log-probabilities with B = 0 = without an adapter (bytes)", lz.tobytes() == l2.tobytes(),
        f"max |d| {np.abs(lz - l2).max():.1e}")
    o, tim["gen zero-B"] = engine(new, ["--tokens", "@/t/seq.txt", "--gen", "48", "--lora", "z=/t/zero.f32"])
    row("B greedy tokens with B = 0 (the plain path)", gen_tokens(o) == outs["new"], "")

    print("C  a trained adapter", flush=True)
    o, tim["train 8 steps"] = engine(trn, ["--tokens", "@/t/seq.txt", "--train-steps", "8", "--train-from", str(frm),
                                           "--train-lr", "2e-3", "--train-rank", "16", "--train-out", "/t/trained.f32"])
    losses = [float(ln.split("loss ")[1].split()[0]) for ln in o.splitlines() if ln.startswith("train ")]
    print("   " + "\n   ".join(ln for ln in o.splitlines() if ln.startswith("train")), flush=True)
    engine(new, ["--tokens", "@/t/seq.txt", "--gen", "0", "--dump", "/t/dump_trained", "--lora", "t=/t/trained.f32"])
    lt = logprobs(WORK / "dump_trained", T)
    e_base, e_tr = nll(l2, seq, frm), nll(lt, seq, frm)
    row("C engine NLL without the adapter = the Trainer's before the steps", abs(e_base - losses[0]) < 2e-2 * losses[0],
        f"{e_base:.4f} vs {losses[0]:.4f}")
    row("C engine NLL with it = the Trainer's after the steps", abs(e_tr - losses[-1]) < 2e-2 * max(losses[-1], 0.5),
        f"{e_tr:.4f} vs {losses[-1]:.4f}")
    row("C the adapter lowers the NLL", e_tr < e_base - 0.05, f"{e_base:.4f} -> {e_tr:.4f}")

    print("D  two adapters stacked", flush=True)
    At, Bt, rt, at = read_adapter(WORK / "trained.f32")
    Ar = {k: rng.standard_normal((8, IN[k[1]])) / np.sqrt(IN[k[1]]) for k in At}
    Br = {k: 0.02 * rng.standard_normal((OUT[k[1]], 8)) for k in At}
    write_adapter(WORK / "rand.f32", Ar, Br, 8, 8.0)
    # (scales powers of two: k * B is exact in F32 and float64 alike; the sum's columns in the engine's order -
    #  sorted by name, r before t - so its up product adds in the same order: the same bits)
    sa, sb = 0.5, -0.25
    Ac = {k: np.concatenate([Ar[k], At[k]]) for k in At}
    Bc = {k: np.concatenate([sb * 1.0 * Br[k], sa * (at / rt) * Bt[k]], 1) for k in At}
    write_adapter(WORK / "sum.f32", Ac, Bc, rt + 8, float(rt + 8))   # (alpha / rank = 1: the scales are in B)
    engine(new, ["--tokens", "@/t/seq.txt", "--gen", "0", "--dump", "/t/dump_stack",
                 "--lora", f"t=/t/trained.f32:{sa}", "--lora", f"r=/t/rand.f32:{sb}"])
    engine(new, ["--tokens", "@/t/seq.txt", "--gen", "0", "--dump", "/t/dump_stack2",
                 "--lora", f"r=/t/rand.f32:{sb}", "--lora", f"t=/t/trained.f32:{sa}"])
    engine(new, ["--tokens", "@/t/seq.txt", "--gen", "0", "--dump", "/t/dump_sum", "--lora", "s=/t/sum.f32"])
    ls_, ls2, lsum = (logprobs(WORK / d, T) for d in ("dump_stack", "dump_stack2", "dump_sum"))
    row("D stacked (0.5 t, -0.25 r) = their sum in one adapter (bytes)", ls_.tobytes() == lsum.tobytes(),
        f"max |d| {np.abs(ls_ - lsum).max():.1e}")
    row("D the order named does not matter (bytes)", ls_.tobytes() == ls2.tobytes(), "")
    row("D stacked differs from each alone", np.abs(ls_ - lt).max() > 1e-3, f"max |d| vs t alone {np.abs(ls_ - lt).max():.2f}")

    print("E  --serve: the prefix cache keyed by the adapter set", flush=True)
    o, _ = engine(new, ["--tokens", "@/t/seq.txt", "--gen", "24", "--lora", "t=/t/trained.f32"])
    cli_t = gen_tokens(o)
    seq2 = seq + cli_t[:8]   # (a continuation: an identical prompt is never reused, base path included)
    (WORK / "seq2.txt").write_text(",".join(map(str, seq2)))
    o, _ = engine(new, ["--tokens", "@/t/seq2.txt", "--gen", "24", "--lora", "t=/t/trained.f32"])
    cli_t2 = gen_tokens(o)
    o, _ = engine(new, ["--tokens", "@/t/seq2.txt", "--gen", "24"])
    cli_b2 = gen_tokens(o)
    ids, ids2 = ",".join(map(str, seq)), ",".join(map(str, seq2))
    sin = (f"LORA_LOAD t /t/trained.f32\nLORA_LIST\n"
           f"GEN 24 temperature=0 {ids}\n"                 # 1 base
           f"GEN 24 temperature=0 adapters=t:1 {ids}\n"    # 2 t after base
           f"GEN 24 temperature=0 adapters=t:1 {ids2}\n"   # 3 t, a continuation of 2
           f"GEN 24 temperature=0 {ids}\n"                 # 4 base after t
           f"GEN 24 temperature=0 {ids2}\n"                # 5 base, a continuation of 4
           f"GEN 4 temperature=0 adapters=nope {ids}\n"    # 6 an unknown adapter
           f"LORA_UNLOAD t\nLORA_LIST\nQUIT\n")
    o, tim["serve E"] = engine(new, ["--serve"], stdin=sin)
    reqs, cur = [], []
    for ln in o.splitlines():
        if ln.startswith("T "):
            cur.append(int(ln.split()[1]))
        elif ln.startswith("DONE"):
            reqs.append((cur, int(ln.split()[8])))   # (DONE's 9th field: the prompt tokens reused)
            cur = []
    lists = [ln for ln in o.splitlines() if ln.startswith("LORA_LIST")]
    row("E LORA_LOAD / LORA_LIST / LORA_UNLOAD", len(lists) == 2 and lists[0].startswith("LORA_LIST t:16:") and
        lists[1].strip() == "LORA_LIST", " | ".join(lists))
    ok = len(reqs) == 6
    row("E 6 answers (the last an error: no such adapter)", ok and "ERR no adapter named nope" in o, f"{len(reqs)}")
    if ok:
        row("E 1 base = the CLI without an adapter", reqs[0][0] == outs["new"][:24], f"reused {reqs[0][1]}")
        row("E 2 t after base: read again, = the CLI with t", reqs[1][1] == 0 and reqs[1][0] == cli_t,
            f"reused {reqs[1][1]}")
        row("E 3 t continued: t's own prefix reused, = the CLI with t", reqs[2][1] > 0 and reqs[2][0] == cli_t2,
            f"reused {reqs[2][1]}")
        row("E 4 base after t: t's state not taken, the base answer", reqs[3][1] == 0 and reqs[3][0] == reqs[0][0],
            f"reused {reqs[3][1]}")
        row("E 5 base continued: base prefix reused, = the CLI", reqs[4][1] > 0 and reqs[4][0] == cli_b2,
            f"reused {reqs[4][1]}")

    print("F  PEFT safetensors", flush=True)
    qkvo = {k: v for k, v in At.items() if k[1] != "ffn"}
    (WORK / "peft").mkdir(exist_ok=True)
    write_peft(WORK / "peft/adapter_model.safetensors", qkvo, {k: Bt[k] for k in qkvo}, rt, at)
    write_adapter(WORK / "qkvo.f32", qkvo, {k: Bt[k] for k in qkvo}, rt, at)
    engine(new, ["--tokens", "@/t/seq.txt", "--gen", "0", "--dump", "/t/dump_peft",
                 "--lora", "p=/t/peft/adapter_model.safetensors"])
    engine(new, ["--tokens", "@/t/seq.txt", "--gen", "0", "--dump", "/t/dump_qkvo", "--lora", "p=/t/qkvo.f32"])
    lp1, lp2 = logprobs(WORK / "dump_peft", T), logprobs(WORK / "dump_qkvo", T)
    row("F PEFT safetensors = the same adapter in the training format (bytes)", lp1.tobytes() == lp2.tobytes(), "")

    print("\ntimes (s, each a whole engine start):", ", ".join(f"{k} {v:.0f}" for k, v in tim.items()))
    print(f"{len(ROWS)} checks, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", "; ".join(FAIL))
        sys.exit(1)


if __name__ == "__main__":
    main()
