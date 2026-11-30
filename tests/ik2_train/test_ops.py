"""tests/ik2_train/test_ops.py - every op of the training path, forward and backward, on the GPU against torch's
float64 autograd (ref_train.py) on small random shapes.  The GPU is shared with a serving engine: ik2t.guard()
refuses to run with less than 500 MiB free, and the buffers here stay at a few tens of MiB.

    python -B tests/ik2_train/test_ops.py [--only NAME]

Prints a row an output (max abs error, max error over max |ref|) and exits non-zero when one is past its tolerance.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, __import__("os").path.dirname(__file__))
import ik2t  # noqa: E402
import ref_train as R  # noqa: E402

DT = torch.float64
ROWS = []
FAIL = []
PEAK = [0]


TOL_SCALE = 1.0   # (test_e2e / test_pack: 10 with the tensor-core GEMM, ik2t.TOL_X)
ATT_TOL = 100.0 if os.environ.get("IK2_TRAIN_TF32", "0") not in ("", "0") else 1.0   # (fast mode: TF32 attention, fused)


DUMP = {}   # (IK2T_DUMP=path.npz: every checked GPU result saved, to compare two builds bit for bit)


def _dump():
    if DUMP:
        np.savez(os.environ["IK2T_DUMP"], **DUMP)


if os.environ.get("IK2T_DUMP"):
    import atexit
    atexit.register(_dump)


def check(name, got, ref, tol=2e-5):
    if os.environ.get("IK2T_DUMP"):
        DUMP[f"{len(DUMP):03d} {name}"] = np.array(got, dtype=np.float32 if np.asarray(got).dtype != np.int32 else np.int32)
    tol *= TOL_SCALE
    got = np.asarray(got, dtype=np.float64)
    ref = ref.detach().numpy() if isinstance(ref, torch.Tensor) else np.asarray(ref, dtype=np.float64)
    assert got.shape == ref.shape, (name, got.shape, ref.shape)
    ae = float(np.abs(got - ref).max()) if got.size else 0.0
    scale = float(np.abs(ref).max()) if ref.size else 0.0
    re = ae / scale if scale > 0 else ae
    ok = re <= tol
    ROWS.append((name, ae, re, ok))
    if not ok:
        FAIL.append(name)
    print(f"  {name:44s} max abs {ae:9.3e}  rel {re:9.3e}  {'ok' if ok else 'FAIL (tol %.0e)' % tol}", flush=True)


def t64(a):
    return torch.tensor(np.asarray(a, dtype=np.float64), dtype=DT)


def leaf(a):
    return t64(a).requires_grad_(True)


def grads(out, inputs, dy):
    return torch.autograd.grad((out * dy).sum(), inputs, allow_unused=True)


def f32(rng, *shape, s=1.0):
    return (rng.standard_normal(shape) * s).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------
GEMM_MODES = ((0, "simt", 1e-5), (1, "tc", 2e-5), (2, "bf16", 1.5e-2))   # IK2_TRAIN_GEMM: the kernels, their tolerances


def test_qgemm(L, rng):
    for fmt, N, K in [("f32", 96, 128), ("f16", 96, 128), ("bf16", 96, 128), ("q8_0", 160, 256), ("q8p", 160, 256),
                      ("nvfp4", 192, 256), ("nvfp4", 2304, 1152), ("q8_0", 1152, 2304)]:
        W = ik2t.DevMat(L, rng, N, K, fmt, std=1.0 / math.sqrt(K))
        Wv = t64(W.val)
        for trans in (0, 1):
            Kin, Nout = (N, K) if trans else (K, N)
            M, Msrc = 70, 90
            A = f32(rng, Msrc, Kin)
            arow = rng.permutation(Msrc)[:M].astype(np.int32)
            alpha = (rng.random(M) + 0.5).astype(np.float32)
            C0 = f32(rng, M, Nout)
            dA, dar, dal, dC = L.put(A), L.put(arow), L.put(alpha), L.put(C0)
            Ar = t64(A)[torch.from_numpy(arow).long()]
            ref = 0.5 * t64(C0) + t64(alpha)[:, None] * (Ar @ (Wv if trans else Wv.T))
            for mode, mn, tol in GEMM_MODES:
                L.L.ik2t_set_gemm(mode)
                L.set(dC, C0)
                L.qgemm(W.type, ik2t.U64(W.p), ik2t.U64(W.d), N, K, trans, ik2t.U64(dA), Kin, ik2t.U64(dar), M,
                        ik2t.U64(dC), Nout, ik2t.U64(dal), ik2t.F32(0.5))
                got = L.get(dC, (M, Nout))
                check(f"qgemm {mn} {fmt} {N}x{K} {'dX=dY W' if trans else 'Y=X W^T'}", got, ref, tol)
            L.L.ik2t_set_gemm(-1)


def test_qgemm_grouped(L, rng):
    for fmt in ("nvfp4", "q8_0"):
        E, N, K = 5, 128, 192 if fmt == "nvfp4" else 160
        if fmt == "nvfp4":
            K = 192
        mats = [ik2t.DevMat(L, rng, N, K, fmt, std=1.0 / math.sqrt(K)) for _ in range(E)]
        base = L.put(np.array([m.p for m in mats], dtype=np.uint64))
        cnt = [0, 70, 3, 130, 1]   # (an expert with no rows, one past two tiles)
        starts = np.concatenate([[0], np.cumsum(cnt)])
        S = int(starts[-1])
        tg, t0, t1 = [], [], []
        for e in range(E):
            for x in range(starts[e], starts[e + 1], 64):
                tg.append(e), t0.append(x), t1.append(min(starts[e + 1], x + 64))
        dtg, dt0, dt1 = (L.put(np.array(v, dtype=np.int32)) for v in (tg, t0, t1))
        for trans in (0, 1):
            Kin, Nout = (N, K) if trans else (K, N)
            src = f32(rng, 60, Kin)
            arow = rng.integers(0, 60, S).astype(np.int32)
            alpha = (rng.random(S) + 0.5).astype(np.float32)
            dsrc, dar, dal, dC = L.put(src), L.put(arow), L.put(alpha), L.zeros((S, Nout))
            for mode, mn, tol in GEMM_MODES:
                L.L.ik2t_set_gemm(mode)
                L.qgemm_grouped(mats[0].type, N, K, trans, ik2t.U64(base), ik2t.U64(dtg), ik2t.U64(dt0), ik2t.U64(dt1),
                                len(tg), ik2t.U64(dsrc), Kin, ik2t.U64(dar), ik2t.U64(dC), Nout, ik2t.U64(dal),
                                ik2t.F32(0.0))
                got = L.get(dC, (S, Nout))
                ref = torch.zeros(S, Nout, dtype=DT)
                for e in range(E):
                    a, b = starts[e], starts[e + 1]
                    if a == b:
                        continue
                    Wv = t64(mats[e].val)
                    X = t64(src)[torch.from_numpy(arow[a:b]).long()]
                    ref[a:b] = t64(alpha[a:b])[:, None] * (X @ (Wv if trans else Wv.T))
                check(f"qgemm_grouped {mn} {fmt} E{E} {'dX' if trans else 'Y'}", got, ref, tol)
            L.L.ik2t_set_gemm(-1)


def test_rms(L, rng):
    for rows, D, wgt in [(37, 2304, True), (50, 128, False)]:
        x, w, dy = f32(rng, rows, D), (f32(rng, D) * 0.3 + 1), f32(rng, rows, D)
        dx_, dw_, ddy = L.put(x), L.put(w), L.put(dy)
        dyv, dxo = L.zeros((rows, D)), L.zeros((rows, D))
        L.rms_fwd(ik2t.U64(dx_), ik2t.U64(dw_ if wgt else 0), rows, D, ik2t.F32(1e-6), ik2t.U64(dyv))
        L.rms_bwd(ik2t.U64(dx_), ik2t.U64(dw_ if wgt else 0), ik2t.U64(ddy), rows, D, ik2t.F32(1e-6), ik2t.U64(dxo), 0)
        X = leaf(x)
        y = R.rms(X, t64(w) if wgt else None, 1e-6)
        (gx,) = grads(y, [X], t64(dy))
        check(f"rms fwd D{D}{' w' if wgt else ''}", L.get(dyv, (rows, D)), y)
        check(f"rms bwd dx D{D}{' w' if wgt else ''}", L.get(dxo, (rows, D)), gx)


def test_l2clip(L, rng):
    for rows, G, D, th, use_sc, use_tau in [(33, 24, 128, 22.6, True, True), (40, 8, 128, 22.6, False, False),
                                            (33, 24, 16, 8.0, True, True)]:
        x = f32(rng, rows, G, D) * (th / math.sqrt(D)) * rng.uniform(0.3, 2.0, (rows, G, 1)).astype(np.float32)
        sc = (rng.random((G, D)) + 0.5).astype(np.float32)
        tau = (1 + rng.random(rows) * 0.3).astype(np.float32)
        dy = f32(rng, rows, G, D)
        px, psc, ptau, pdy = L.put(x), L.put(sc), L.put(tau), L.put(dy)
        py, pdx = L.zeros(x.shape), L.zeros(x.shape)
        a_sc, a_tau = ik2t.U64(psc if use_sc else 0), ik2t.U64(ptau if use_tau else 0)
        L.l2clip_fwd(ik2t.U64(px), a_sc, rows, G, D, ik2t.F32(th), a_tau, ik2t.U64(py))
        L.l2clip_bwd(ik2t.U64(px), a_sc, ik2t.U64(pdy), rows, G, D, ik2t.F32(th), a_tau, ik2t.U64(pdx))
        X = leaf(x)
        v = X * t64(sc) if use_sc else X
        y = R.l2clip(v, th)
        if use_tau:
            y = y * t64(tau)[:, None, None]
        (gx,) = grads(y, [X], t64(dy))
        n_clip = int(((x * (sc if use_sc else 1)) ** 2).sum(-1).__pow__(0.5).__gt__(th).sum())
        tag = f"G{G} D{D}{' sc' if use_sc else ''}{' tau' if use_tau else ''} ({n_clip}/{rows * G} clipped)"
        check(f"l2clip fwd {tag}", L.get(py, x.shape), y)
        check(f"l2clip bwd {tag}", L.get(pdx, x.shape), gx)


def test_conv4(L, rng):
    for T, C, heads in [(50, 256, 0), (45, 256, 8)]:
        x, w, dy = f32(rng, T, C), f32(rng, C, 4) * 0.5, f32(rng, T, C)
        dyn = f32(rng, T, heads * 4) * 0.3 if heads else None
        px, pw, pdy = L.put(x), L.put(w), L.put(dy)
        pdyn = L.put(dyn) if heads else 0
        py, pdx = L.zeros((T, C)), L.zeros((T, C))
        pdd = L.zeros((T, max(1, heads) * 4))
        L.conv4_fwd(ik2t.U64(px), ik2t.U64(pw), ik2t.U64(pdyn), heads, T, C, ik2t.U64(py))
        L.conv4_bwd(ik2t.U64(px), ik2t.U64(pw), ik2t.U64(pdyn), heads, T, C, ik2t.U64(pdy), ik2t.U64(pdx),
                    ik2t.U64(pdd if heads else 0))
        X = leaf(x)
        Dn = leaf(dyn) if heads else None
        y = R.conv(X, t64(w), Dn, heads)
        g = grads(y, [X] + ([Dn] if heads else []), t64(dy))
        tag = f"T{T} C{C}{' dyn heads %d' % heads if heads else ''}"
        check(f"conv4 fwd {tag}", L.get(py, (T, C)), y)
        check(f"conv4 bwd dx {tag}", L.get(pdx, (T, C)), g[0])
        if heads:
            check(f"conv4 bwd ddyn {tag}", L.get(pdd, (T, heads * 4)), g[1])


def test_attn_res(L, rng):
    for T, C, n, nq in [(20, 2304, 5, 3), (24, 2304, 7, 1), (16, 256, 3, 2), (12, 256, 12, 1)]:
        st = [f32(rng, T, C) * rng.uniform(0.5, 3) for _ in range(n)]
        q = f32(rng, nq, C) * 0.05
        dout = f32(rng, nq, T, C)
        pst = [L.put(s) for s in st]
        pq, pdo, pout = L.put(q), L.put(dout), L.zeros((nq, T, C))
        g0 = [f32(rng, T, C) for _ in range(n)]   # (the gradient is added to what is there)
        pg = [L.put(g) for g in g0]
        arr = (ik2t.U64 * n)(*pst)
        L.attn_res_fwd(arr, n, ik2t.U64(pq), nq, T, C, ik2t.F32(1e-6), ik2t.U64(pout))
        L.attn_res_bwd(arr, n, ik2t.U64(pq), nq, T, C, ik2t.F32(1e-6), ik2t.U64(pdo), (ik2t.U64 * n)(*pg))
        S = [leaf(s) for s in st]
        outs = R.attn_res(S, t64(q))
        y = torch.stack(outs, 0)
        gs = grads(y, S, t64(dout))
        check(f"attn_res fwd n{n} nq{nq} C{C}", L.get(pout, (nq, T, C)), y)
        check(f"attn_res bwd dstates n{n} nq{nq} C{C}", np.stack([L.get(pg[i], (T, C)) - g0[i] for i in range(n)]),
              torch.stack(list(gs)), 3e-5)


def test_loop_gate(L, rng):
    T, C, Rk = 40, 256, 64
    x, m = f32(rng, T, C) * 2, f32(rng, T, C)
    D = f32(rng, Rk, 2 * C) / math.sqrt(2 * C)
    F, G = f32(rng, Rk, C) / math.sqrt(Rk), f32(rng, Rk, C) / math.sqrt(Rk)
    dy = f32(rng, T, C)
    px, pm, pD, pF, pG, pdy = (L.put(a) for a in (x, m, D, F, G, dy))
    py, pdx, pdm = L.zeros((T, C)), L.zeros((T, C)), L.zeros((T, C))
    L.loop_gate_fwd(ik2t.U64(px), ik2t.U64(pm), ik2t.U64(pD), ik2t.U64(pF), ik2t.U64(pG), T, C, Rk, ik2t.F32(1e-6),
                    ik2t.U64(py))
    L.loop_gate_bwd(ik2t.U64(px), ik2t.U64(pm), ik2t.U64(pD), ik2t.U64(pF), ik2t.U64(pG), T, C, Rk, ik2t.F32(1e-6),
                    ik2t.U64(pdy), ik2t.U64(pdx), ik2t.U64(pdm))
    X, Mm = leaf(x), leaf(m)
    y = R.control(X, Mm, t64(D), t64(F), t64(G))
    gx, gm = grads(y, [X, Mm], t64(dy))
    check("loop_gate fwd R64", L.get(py, (T, C)), y)
    check("loop_gate bwd dx", L.get(pdx, (T, C)), gx)
    check("loop_gate bwd dm", L.get(pdm, (T, C)), gm)


def test_attention(L, rng):
    for name, T, H, KV, D, dr, window, extent, qc in [
            ("sliding GQA 3:1, window 64, extent 64, q_chunk 48", 200, 6, 2, 128, 16, 64, 64, 48),
            ("full GQA 3:1, extent 50, q_chunk 64", 150, 6, 2, 128, 16, 1 << 30, 50, 64),
            ("sliding window 1024 chunk 256 (Mini's)", 300, 3, 1, 128, 16, 1024, 1024, 256),
            ("sliding window 1024 chunk 1024, T 1300", 1300, 4, 1, 128, 16, 1024, 1024, 1024)]:
        qk = 22.6
        def unit(*s, n=qk):
            a = rng.standard_normal(s)
            return (a / np.linalg.norm(a, axis=-1, keepdims=True) * n * rng.uniform(0.3, 1.0, s[:-1] + (1,))).astype(np.float32)
        q, k = unit(T, H, D), unit(T, KV, D)
        v = f32(rng, T, KV, D)
        r = unit(T, H, dr, n=8.0)
        sink = f32(rng, T, H)
        proj = f32(rng, extent if extent < 4096 else 64, dr) * 0.3
        dout = f32(rng, T, H, D)
        sc = 1.0 / math.sqrt(D)
        p = [L.put(a) for a in (q, k, v, r, sink, proj, dout)]
        po, pdq, pdk, pdv, pdr, pds = (L.zeros(s) for s in ((T, H, D), (T, H, D), (T, KV, D), (T, KV, D), (T, H, dr),
                                                             (T, H)))
        args = (T, H, KV, D, dr, extent, window, ik2t.F32(sc), qc)
        L.attn_fwd(*args, *(ik2t.U64(x) for x in p[:6]), ik2t.U64(po))
        L.attn_bwd(*args, *(ik2t.U64(x) for x in p[:7]), *(ik2t.U64(x) for x in (pdq, pdk, pdv, pdr, pds)))
        Q, K_, V, Rr, Sk = (leaf(a) for a in (q, k, v, r, sink))
        o = R.attention_core(Q, K_, V, Rr, Sk, t64(proj), window, extent)
        g = grads(o, [Q, K_, V, Rr, Sk], t64(dout).reshape(T, H * D))
        check(f"attn fwd {name}", L.get(po, (T, H * D)), o, 2e-5 * ATT_TOL)
        for nm, pp, gg, shp in [("dq", pdq, g[0], (T, H, D)), ("dk", pdk, g[1], (T, KV, D)),
                                ("dv", pdv, g[2], (T, KV, D)), ("dr", pdr, g[3], (T, H, dr)),
                                ("dsink", pds, g[4], (T, H))]:
            check(f"attn bwd {nm} {name}", L.get(pp, shp), gg, 3e-5 * ATT_TOL)


def test_sig_gate(L, rng):
    n = 3000
    o, g, dy = f32(rng, n) * 2, f32(rng, n) * 3, f32(rng, n)
    po, pg, pdy, py, pdo, pdg = L.put(o), L.put(g), L.put(dy), L.zeros(n), L.zeros(n), L.zeros(n)
    L.sig_gate_fwd(ik2t.U64(po), ik2t.U64(pg), ik2t.U64(n), ik2t.U64(py))
    L.sig_gate_bwd(ik2t.U64(po), ik2t.U64(pg), ik2t.U64(pdy), ik2t.U64(n), ik2t.U64(pdo), ik2t.U64(pdg))
    O, Gg = leaf(o), leaf(g)
    y = O * torch.sigmoid(Gg)
    a, b = grads(y, [O, Gg], t64(dy))
    check("sigmoid gate fwd", L.get(py, n), y)
    check("sigmoid gate bwd do", L.get(pdo, n), a)
    check("sigmoid gate bwd dg", L.get(pdg, n), b)


def test_route(L, rng):
    T, E, K, scale = 30, 128, 8, 8.0
    lg = f32(rng, T, E) * 2
    bias = f32(rng, E) * 0.1
    dw = f32(rng, T, K)
    pl, pb, pdw = L.put(lg), L.put(bias), L.put(dw)
    ptop, pw, pdl = L.zeros((T, K), np.int32), L.zeros((T, K)), L.zeros((T, E))
    L.route_fwd(ik2t.U64(pl), ik2t.U64(pb), T, E, K, ik2t.F32(scale), ik2t.U64(ptop), ik2t.U64(pw))
    L.route_bwd(ik2t.U64(pl), ik2t.U64(ptop), T, E, K, ik2t.F32(scale), ik2t.U64(pdw), ik2t.U64(pdl))
    Lg = leaf(lg)
    pick, w, gap = R.route(Lg, t64(bias), K, scale)
    top = L.get(ptop, (T, K), np.int32)
    same = int((top == pick.numpy()).all())
    ROWS.append(("route picks identical", 0.0, 0.0, bool(same)))
    print(f"  {'route picks identical to fp64 (min gap %.1e)' % gap:44s} {'ok' if same else 'FAIL'}")
    if not same:
        FAIL.append("route picks")
    (g,) = grads(w, [Lg], t64(dw))
    check("route fwd weights", L.get(pw, (T, K)), w)
    check("route bwd dlogits (picks frozen)", L.get(pdl, (T, E)), g)


def test_swiglu(L, rng):
    n, F = 50, 96
    gu = np.concatenate([f32(rng, n, F) * 4, f32(rng, n, F) * 20], 1)
    sg, su = (rng.random(n) + 0.5).astype(np.float32), (rng.random(n) + 0.5).astype(np.float32)
    dh = f32(rng, n, F)
    p = [L.put(a) for a in (gu, sg, su, dh)]
    ph, pdg = L.zeros((n, F)), L.zeros((n, 2 * F))
    L.swiglu_fwd(ik2t.U64(p[0]), n, F, ik2t.U64(p[1]), ik2t.U64(p[2]), ik2t.F32(4), ik2t.F32(25), ik2t.U64(ph))
    L.swiglu_bwd(ik2t.U64(p[0]), n, F, ik2t.U64(p[1]), ik2t.U64(p[2]), ik2t.F32(4), ik2t.F32(25), ik2t.U64(p[3]),
                 ik2t.U64(pdg))
    GU = leaf(gu)
    h = R.swiglu(GU[:, :F] * t64(sg)[:, None], GU[:, F:] * t64(su)[:, None], 4.0, 25.0)
    (g,) = grads(h, [GU], t64(dh))
    check("swiglu (softcaps 4 / 25) fwd", L.get(ph, (n, F)), h)
    check("swiglu bwd dgate|dup", L.get(pdg, (n, 2 * F)), g)


def test_head(L, rng):
    Rr, C, n_rows, n_vocab, cap = 12, 128, 1000, 937, 30.0
    for fmt in ("q8_0", "q8p"):
        W = ik2t.DevMat(L, rng, n_rows, C, fmt, std=3.0 / math.sqrt(C))
        x = f32(rng, Rr, C) * 4
        tgt = rng.integers(0, n_vocab, Rr).astype(np.int32)
        wt = (rng.random(Rr) / Rr).astype(np.float32)
        px, pt, pw, pdx = L.put(x), L.put(tgt), L.put(wt), L.zeros((Rr, C))
        loss = L.head(W.type, ik2t.U64(W.p), ik2t.U64(W.d), n_rows, C, ik2t.U64(px), Rr, ik2t.U64(pt), ik2t.U64(pw),
                      n_vocab, ik2t.F32(cap), 256, ik2t.U64(pdx))
        X = leaf(x)
        lref = R.head_loss(X, t64(W.val), torch.from_numpy(tgt).long(), t64(wt), n_vocab, cap)
        (g,) = torch.autograd.grad(lref, [X])
        check(f"head CE loss ({fmt}, vocab chunks 256, cap 30)", np.array([loss]), lref.reshape(1))
        check(f"head CE dx ({fmt})", L.get(pdx, (Rr, C)), g)


def test_lora(L, rng):
    T, i, o, r, s = 30, 128, 96, 4, 2.0
    x, A, B, dy = f32(rng, T, i), f32(rng, r, i) * 0.1, f32(rng, o, r) * 0.1, f32(rng, T, o)
    y0 = f32(rng, T, o)
    p = [L.put(a) for a in (x, A, B, dy, y0)]
    pu, pdA, pdB, pdx, pdu = L.zeros((T, r)), L.zeros((r, i)), L.zeros((o, r)), L.zeros((T, i)), L.zeros((T, r))
    L.lora_fwd(ik2t.U64(p[0]), T, i, o, r, ik2t.U64(p[1]), ik2t.U64(p[2]), ik2t.F32(s), ik2t.U64(pu), ik2t.U64(p[4]))
    L.lora_bwd(ik2t.U64(p[0]), T, i, o, r, ik2t.U64(p[1]), ik2t.U64(p[2]), ik2t.F32(s), ik2t.U64(pu), ik2t.U64(p[3]),
               ik2t.U64(pdA), ik2t.U64(pdB), ik2t.U64(pdx), ik2t.U64(pdu))
    X, Aa, Bb = leaf(x), leaf(A), leaf(B)
    y = t64(y0) + s * (X @ Aa.T) @ Bb.T
    gx, ga, gb = grads(y, [X, Aa, Bb], t64(dy))
    check("lora fwd", L.get(p[4], (T, o)), y)
    check("lora bwd dA", L.get(pdA, (r, i)), ga)
    check("lora bwd dB", L.get(pdB, (o, r)), gb)
    check("lora bwd dx", L.get(pdx, (T, i)), gx)


def test_adamw(L, rng):
    n = 1000
    p0, m0, v0 = f32(rng, n), np.zeros(n, np.float32), np.zeros(n, np.float32)
    pp, pm, pv, psq = L.put(p0), L.put(m0), L.put(v0), L.zeros(1)
    pg = L.zeros(n)
    lr, b1, b2, eps, wd, mx = 1e-2, 0.9, 0.999, 1e-8, 0.01, 1.0
    P, Mm, V = p0.astype(np.float64), np.zeros(n), np.zeros(n)
    for t in range(1, 4):
        g = f32(rng, n) * (0.1 if t == 2 else 1.0)   # (clipped at steps 1 and 3, not at 2)
        L.set(pg, g)
        L.adamw(ik2t.U64(pp), ik2t.U64(pg), ik2t.U64(pm), ik2t.U64(pv), ik2t.U64(n), ik2t.F32(lr), ik2t.F32(b1),
                ik2t.F32(b2), ik2t.F32(eps), ik2t.F32(wd), t, ik2t.F32(mx), ik2t.U64(psq))
        gd = g.astype(np.float64)
        nrm = np.sqrt((gd * gd).sum())
        if nrm > mx:
            gd = gd * mx / (nrm + 1e-6)
        Mm = b1 * Mm + (1 - b1) * gd
        V = b2 * V + (1 - b2) * gd * gd
        P = P - lr * ((Mm / (1 - b1 ** t)) / (np.sqrt(V / (1 - b2 ** t)) + eps) + wd * P)
    check("adamw + clip by global norm, 3 steps", L.get(pp, n), P, 1e-5)


TESTS = [test_qgemm, test_qgemm_grouped, test_rms, test_l2clip, test_conv4, test_attn_res, test_loop_gate,
         test_attention, test_sig_gate, test_route, test_swiglu, test_head, test_lora, test_adamw]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    ik2t.guard()
    L = ik2t.Lib()
    rng = np.random.default_rng(7)
    torch.manual_seed(7)
    for t in TESTS:
        if a.only and a.only not in t.__name__:
            continue
        print(t.__name__, flush=True)
        t(L, rng)
        L.sync()
        PEAK[0] = max(PEAK[0], L.bytes)
        L.free_all()
    print(f"\n{len(ROWS)} checks, {len(FAIL)} failed; test buffers peak {PEAK[0] / 2**20:.1f} MiB, "
          f"this process {ik2t.my_vram_mib()} MiB of VRAM")
    if FAIL:
        print("FAILED:", ", ".join(FAIL))
        sys.exit(1)


if __name__ == "__main__":
    main()
