"""tests/ik2_train/test_e2e.py - the Trainer end to end on a tiny random Inkling-2-shaped model, against torch's
float64 autograd over ref_train.RefModel:

  6 layers in blocks of 2 (full attention at 3 and 5, the rest sliding with a window of 8), a loop over layers 2..3
  run 3 times (10 visits, a full layer inside the loop), GQA 4 / 2 heads of 32, the relative bias (extents 8 and
  16), sinks, the clips (q's and r's with the log scaling past position 8), the short convs (a full layer's dynamic
  taps), the attention residuals, 8 experts top 2 as NVFP4 (layers 0-3) and Q8_0 (4-5) blocks with their scales, the
  dense weights as Q8_0 blocks / planar Q8_0 / FP16, a 300-token head over 320 rows; LoRA rank 4 on q, k, v, o and
  beside the MoE.  Every chunk loop is exercised (queries, expert slots, head rows and vocabulary).

Checks: the loss, the final hidden, dB of every adapter (and dA with A trained), the same with the checkpoints in
host memory, and AdamW steps against the same steps in float64 (the loss must fall).

    python -B tests/ik2_train/test_e2e.py
"""
from __future__ import annotations

import ctypes
import math
import sys

import numpy as np
import torch

sys.path.insert(0, __import__("os").path.dirname(__file__))
import ik2t  # noqa: E402
import ref_train as R  # noqa: E402
from test_ops import check, ROWS, FAIL, t64  # noqa: E402

DT = torch.float64
SITES = R.SITES

CFG = dict(n_layer=6, C=128, H=4, KV=2, D=32, E=8, K=2, F=64, window=8, d_rel=8, extent=16, extent_swa=8, block=2,
           n_vocab=300, n_rows=320, n_pass=3, core0=2, core1=4, rank=16, eps=1e-6, route_scale=8.0,
           qk_clip=math.sqrt(32.0), rel_clip=2.0, alpha=0.1, n_floor=8.0, gate_cap=4.0, up_cap=25.0, logit_cap=30.0,
           sliding=[True, True, True, False, True, False])
T = 24
LORA_RANK, LORA_ALPHA = 4, 8.0


def build(L, rng):
    c = CFG
    C, H, KV, D, dr, E, F = c["C"], c["H"], c["KV"], c["D"], c["d_rel"], c["E"], c["F"]
    HD, KD = H * D, KV * D
    ci = [c[k] for k in ("n_layer", "C", "H", "KV", "D", "E", "K", "F", "window", "d_rel", "extent", "extent_swa",
                         "block", "n_vocab", "n_rows", "n_pass", "core0", "core1", "rank")]
    cf = [c[k] for k in ("eps", "route_scale", "qk_clip", "rel_clip", "alpha", "n_floor", "gate_cap", "up_cap",
                         "logit_cap")]
    ci_a, cf_a = np.array(ci, dtype=np.int32), np.array(cf, dtype=np.float32)
    sl = np.array(c["sliding"], dtype=np.uint8)
    h = L.model_new(ci_a.ctypes.data_as(ctypes.c_void_p), cf_a.ctypes.data_as(ctypes.c_void_p),
                    sl.ctypes.data_as(ctypes.c_void_p))
    W = []

    def vec(l, name, a):
        a = np.ascontiguousarray(a, dtype=np.float32)
        L.model_vec(h, l, name.encode(), L.put(a))
        return t64(a)

    def mat(l, name, N, K, fmt, std):
        m = ik2t.DevMat(L, rng, N, K, fmt, std=std)
        L.model_mat(h, l, name.encode(), m.type, m.p, m.d, N, K)
        return t64(m.val)

    def nrm(n):
        return 1.0 + 0.1 * rng.standard_normal(n)

    for l in range(c["n_layer"]):
        w = {}
        sliding = c["sliding"][l]
        fmt = "q8_0" if l % 2 == 0 else "q8p"
        s = 1.0 / math.sqrt(C)
        w["wq"], w["wk"], w["wv"] = mat(l, "wq", HD, C, fmt, s), mat(l, "wk", KD, C, fmt, s), mat(l, "wv", KD, C, fmt, s)
        w["wr"], w["wg"] = mat(l, "wr", H * dr, C, fmt, s), mat(l, "wg", HD, C, fmt, s)
        w["wo"] = mat(l, "wo", C, HD, fmt, 1.0 / math.sqrt(HD))
        w["wsink"] = mat(l, "wsink", H, C, "f16", s)
        w["wrouter"] = mat(l, "wrouter", E, C, "f16", 2 * s)
        if sliding:
            w["attn_norm"] = vec(l, "attn_norm", nrm(C))
        else:
            for n in ("q_in_norm", "k_in_norm", "v_in_norm"):
                w[n] = vec(l, n, nrm(C))
            w["wkdyn"] = mat(l, "wkdyn", KV * 4, C, "f16", 0.3 * s)
            w["wvdyn"] = mat(l, "wvdyn", KV * 4, C, "f16", 0.3 * s)
        w["ffn_norm"] = vec(l, "ffn_norm", nrm(C))
        w["q_clip"] = vec(l, "q_clip", nrm(H * D) * 1.2).reshape(H, D)
        w["r_clip"] = vec(l, "r_clip", nrm(H * dr)).reshape(H, dr)
        ext = c["extent_swa"] if sliding else c["extent"]
        w["rel_proj"] = vec(l, "rel_proj", 0.3 * rng.standard_normal((ext, dr)))
        nq = 1 if sliding else 3
        if l > 0:
            w["res_score"] = vec(l, "res_score", 0.3 * rng.standard_normal((nq, C)))
        w["ffn_res_score"] = vec(l, "ffn_res_score", 0.3 * rng.standard_normal(C))
        for n, cc in (("sc_k", KD), ("sc_v", KD), ("sc_attn", C), ("sc_mlp", C)):
            a = 0.2 * rng.standard_normal((cc, 4))
            a[:, 3] += 1.0
            w[n] = vec(l, n, a)
        w["probs_b"] = vec(l, "probs_b", 3.0 * rng.standard_normal(E))   # (decisive: no pick flips under the steps)
        if c["core0"] <= l < c["core1"]:
            Rk = c["rank"]
            for j in range(4):
                w[f"lp_down{j}"] = vec(l, f"lp_down{j}", rng.standard_normal((Rk, 2 * C)) / math.sqrt(2 * C))
                w[f"lp_forget{j}"] = vec(l, f"lp_forget{j}", rng.standard_normal((Rk, C)) / math.sqrt(Rk))
                w[f"lp_gain{j}"] = vec(l, f"lp_gain{j}", rng.standard_normal((Rk, C)) / math.sqrt(Rk))
            w["lp_query"] = vec(l, "lp_query", 0.3 * rng.standard_normal((4, C)))
        # the experts: NVFP4 with their scales (layers 0-3), Q8_0 without (4-5); one blob a role an expert
        efmt = "nvfp4" if l < 4 else "q8_0"
        gu = [ik2t.DevMat(L, rng, 2 * F, C, efmt, std=1.5 / math.sqrt(C)) for _ in range(E)]
        dn = [ik2t.DevMat(L, rng, C, F, efmt, std=1.0 / math.sqrt(F), nv_scale=(0x08, 0x18)) for _ in range(E)]
        gb = L.put(np.array([m.p for m in gu], dtype=np.uint64))
        db = L.put(np.array([m.p for m in dn], dtype=np.uint64))
        if efmt == "nvfp4":
            sgu = (0.5 + rng.random(E)).astype(np.float32)
            sd = (0.1 + 0.2 * rng.random(E)).astype(np.float32)
            L.model_layer(h, l, nq, gu[0].type, dn[0].type, gb, db, sgu.ctypes.data_as(ctypes.c_void_p),
                          sgu.ctypes.data_as(ctypes.c_void_p), sd.ctypes.data_as(ctypes.c_void_p))
        else:
            sgu, sd = np.ones(E, np.float32), np.ones(E, np.float32)
            L.model_layer(h, l, nq, gu[0].type, dn[0].type, gb, db, None, None, None)
        w["gu"] = torch.stack([t64(m.val) for m in gu])
        w["dn"] = torch.stack([t64(m.val) for m in dn])
        w["sg"], w["su"], w["sd"] = t64(sgu), t64(sgu), t64(sd)
        W.append(w)
    ow = ik2t.DevMat(L, rng, c["n_rows"], C, "q8_0", std=3.0 / math.sqrt(C))
    L.model_mat(h, -1, b"out_w", ow.type, ow.p, ow.d, c["n_rows"], C)
    Wg = {"out_w": t64(ow.val), "out_norm": None, "out_res_score": None}
    on = np.ascontiguousarray(nrm(C), dtype=np.float32)
    ors = np.ascontiguousarray(0.3 * rng.standard_normal(C), dtype=np.float32)
    L.model_vec(h, -1, b"out_norm", L.put(on))
    L.model_vec(h, -1, b"out_res_score", L.put(ors))
    Wg["out_norm"], Wg["out_res_score"] = t64(on), t64(ors)
    return h, W, Wg


def lora_params(L, tr, n_layer, requires=True):
    """the adapters as (A, B) float64 leaves from the Trainer's flat buffer"""
    P = L.get(L.L.ik2t_trainer_params(tr), int(L.L.ik2t_trainer_n(tr)))
    out = {}
    c = CFG
    dims = {"q": (c["C"], c["H"] * c["D"]), "k": (c["C"], c["KV"] * c["D"]), "v": (c["C"], c["KV"] * c["D"]),
            "o": (c["H"] * c["D"], c["C"]), "ffn": (c["C"], c["C"])}
    for l in range(n_layer):
        out[l] = {}
        for si, s in enumerate(SITES):
            oa, ob = L.L.ik2t_trainer_off(tr, l, si, 0), L.L.ik2t_trainer_off(tr, l, si, 1)
            if oa < 0:
                continue
            i, o = dims[s]
            A = t64(P[oa:oa + LORA_RANK * i].reshape(LORA_RANK, i))
            B = t64(P[ob:ob + o * LORA_RANK].reshape(o, LORA_RANK))
            if requires:
                A.requires_grad_(True), B.requires_grad_(True)
            out[l][s] = (A, B)
    return P, out


def flat_grads(L, tr):
    return L.get(L.L.ik2t_trainer_grads(tr), int(L.L.ik2t_trainer_n(tr)))


def main():
    ik2t.guard()
    import test_ops
    test_ops.TOL_SCALE = ik2t.TOL_X
    L = ik2t.Lib()
    rng = np.random.default_rng(11)
    torch.manual_seed(11)
    h, W, Wg = build(L, rng)
    c = CFG
    h0 = rng.standard_normal((T, c["C"])).astype(np.float32)
    ph0 = L.put(h0)
    target = np.full(T, -1, dtype=np.int32)
    target[8:] = rng.integers(0, c["n_vocab"], T - 8)
    wt = np.where(target >= 0, 1.0 / (T - 8), 0.0).astype(np.float32)
    tp, wp = target.ctypes.data_as(ctypes.c_void_p), wt.ctypes.data_as(ctypes.c_void_p)
    stats = np.zeros(8)

    # small chunks everywhere: q_chunk 10, slot_chunk 16 (48 slots a visit), head rows 5, head vocab 64
    for tag, train_A, ckpt_host in (("A fixed", 0, 0), ("A trained", 1, 0), ("A fixed, host checkpoints", 0, 1)):
        print(f"gradients, {tag}", flush=True)
        tr = L.trainer_new(h, LORA_RANK, ik2t.F32(LORA_ALPHA), 31, train_A, T, 10, 16, 5, 64, ckpt_host, 8)
        # B random (B = 0 would leave the adapters' own paths out of the check)
        n = int(L.L.ik2t_trainer_n(tr))
        P = L.get(L.L.ik2t_trainer_params(tr), n)
        outd = {"q": c["H"] * c["D"], "k": c["KV"] * c["D"], "v": c["KV"] * c["D"], "o": c["C"], "ffn": c["C"]}
        for l in range(c["n_layer"]):
            for si, sn in enumerate(SITES):
                ob = L.L.ik2t_trainer_off(tr, l, si, 1)
                sz = outd[sn] * LORA_RANK
                P[ob:ob + sz] = 0.05 * rng.standard_normal(sz)
        L.set(L.L.ik2t_trainer_params(tr), P.astype(np.float32))
        L.trainer_zero_grad(tr)
        loss = L.L.ik2t_trainer_run(tr, ph0, tp, wp, 1)
        L.trainer_stats(tr, stats.ctypes.data_as(ctypes.c_void_p))
        G = flat_grads(L, tr)
        xo_gpu = L.get(L.L.ik2t_trainer_final_hidden(tr), (T, c["C"]))
        _, lp = lora_params(L, tr, c["n_layer"])
        ref = R.RefModel(c, W, Wg, lp, LORA_ALPHA / LORA_RANK)
        lref = ref.loss(t64(h0), target.tolist(), wt.tolist())
        xo_ref = ref.hidden(t64(h0)).detach()
        leaves = [(l, s, ab) for l in lp for s, ab in lp[l].items()]
        gl = torch.autograd.grad(lref, [ab[1] for _, _, ab in leaves] + ([ab[0] for _, _, ab in leaves] if train_A else []))
        print(f"  (routing: the nearest pick to a tie {ref.min_gap:.1e}; picks recomputed differently: "
              f"{int(stats[3])}; checkpoints {stats[5] / 2**20:.1f} MiB, work {stats[4] / 2**20:.1f} MiB)")
        check(f"e2e loss ({tag})", np.array([loss]), lref.detach().reshape(1), 2e-5)
        check(f"e2e final hidden ({tag})", xo_gpu, xo_ref, 5e-5)
        # dB (and dA) by site over all layers
        for si, s in enumerate(SITES):
            got, want = [], []
            for k, (l, s2, ab) in enumerate(leaves):
                if s2 != s:
                    continue
                ob = L.L.ik2t_trainer_off(tr, l, si, 1)
                got.append(G[ob:ob + ab[1].numel()])
                want.append(gl[k].reshape(-1).numpy())
            check(f"e2e dB {s:3s} all layers ({tag})", np.concatenate(got), np.concatenate(want), 1e-4)
            if train_A:
                got, want = [], []
                for k, (l, s2, ab) in enumerate(leaves):
                    if s2 != s:
                        continue
                    oa = L.L.ik2t_trainer_off(tr, l, si, 0)
                    got.append(G[oa:oa + ab[0].numel()])
                    want.append(gl[len(leaves) + k].reshape(-1).numpy())
                check(f"e2e dA {s:3s} all layers ({tag})", np.concatenate(got), np.concatenate(want), 1e-4)
        L.trainer_free(tr)

    # training: AdamW from B = 0, the GPU against the same steps in float64
    print("training: 8 AdamW steps (lr 1e-4, clip 1.0) from B = 0", flush=True)
    tr = L.trainer_new(h, LORA_RANK, ik2t.F32(LORA_ALPHA), 31, 0, T, 10, 16, 5, 64, 0, 8)
    _, lp = lora_params(L, tr, c["n_layer"])
    Bs = [(l, s) for l in lp for s in lp[l]]
    mB = {k: torch.zeros_like(lp[k[0]][k[1]][1]) for k in Bs}
    vB = {k: torch.zeros_like(lp[k[0]][k[1]][1]) for k in Bs}
    lr, b1, b2, eps, mx = 1e-4, 0.9, 0.999, 1e-8, 1.0
    losses_gpu, losses_ref = [], []
    for step in range(1, 9):
        L.trainer_zero_grad(tr)
        losses_gpu.append(L.L.ik2t_trainer_run(tr, ph0, tp, wp, 1))
        L.trainer_step(tr, lr, b1, b2, eps, 0.0, mx)
        ref = R.RefModel(c, W, Wg, lp, LORA_ALPHA / LORA_RANK)
        lref = ref.loss(t64(h0), target.tolist(), wt.tolist())
        losses_ref.append(float(lref.detach()))
        gB = torch.autograd.grad(lref, [lp[l][s][1] for l, s in Bs])
        nrm = math.sqrt(sum(float((g * g).sum()) for g in gB))
        cf = mx / (nrm + 1e-6) if nrm > mx else 1.0
        with torch.no_grad():
            for (k, g) in zip(Bs, gB):
                g = g * cf
                mB[k] = b1 * mB[k] + (1 - b1) * g
                vB[k] = b2 * vB[k] + (1 - b2) * g * g
                B = lp[k[0]][k[1]][1]
                B -= lr * (mB[k] / (1 - b1 ** step)) / (torch.sqrt(vB[k] / (1 - b2 ** step)) + eps)
        print(f"  step {step}: loss GPU {losses_gpu[-1]:.6f}  float64 {losses_ref[-1]:.6f}", flush=True)
    check("e2e loss over 8 AdamW steps (GPU vs float64)", np.array(losses_gpu), np.array(losses_ref), 1e-4)
    P, _ = lora_params(L, tr, c["n_layer"], requires=False)
    got, want = [], []
    for (l, s) in Bs:
        ob = L.L.ik2t_trainer_off(tr, l, SITES.index(s), 1)
        got.append(P[ob:ob + lp[l][s][1].numel()])
        want.append(lp[l][s][1].detach().reshape(-1).numpy())
    # (Adam divides by sqrt(v): where a coordinate's gradient is near zero, F32's rounding of it moves that step by up
    #  to lr - an error of a few 1e-3 of max |B| = 8 lr is Adam's, not the gradient's, which the loss shows above)
    check("e2e B after 8 steps (GPU vs float64)", np.concatenate(got), np.concatenate(want), 1e-2)
    dec = losses_gpu[-1] < losses_gpu[0] and all(b <= a + 1e-6 for a, b in zip(losses_gpu, losses_gpu[1:]))
    print(f"  loss {losses_gpu[0]:.4f} -> {losses_gpu[-1]:.4f}: {'falls at every step' if dec else 'DOES NOT FALL'}")
    if not dec:
        FAIL.append("loss decrease")
    L.trainer_free(tr)
    print(f"\n{len(ROWS)} checks, {len(FAIL)} failed; test buffers {L.bytes / 2**20:.1f} MiB, this process "
          f"{ik2t.my_vram_mib()} MiB of VRAM")
    L.model_free(h)
    L.free_all()
    if FAIL:
        print("FAILED:", ", ".join(FAIL))
        sys.exit(1)


if __name__ == "__main__":
    main()
