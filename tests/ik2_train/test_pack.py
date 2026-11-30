"""tests/ik2_train/test_pack.py - packed sequences (Trainer::set_segments): two sequences run as one packed sequence
give the sum of their separate runs - the loss and every adapter gradient - on test_e2e's tiny looped model.  Packing
keeps the attention (sliding and full), the short convs (static and dynamic taps) and the full layers' log-scaled
positions inside each sequence.  Also: without set_segments the same packed run differs (the check is not vacuous).

    python -B tests/ik2_train/test_pack.py
"""
from __future__ import annotations

import ctypes
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
import ik2t  # noqa: E402
import test_e2e as E  # noqa: E402
from test_ops import ROWS, FAIL, check  # noqa: E402


def main():
    ik2t.guard()
    import test_ops
    test_ops.TOL_SCALE = ik2t.TOL_X
    L = ik2t.Lib()
    L.L.ik2t_trainer_segments.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    rng = np.random.default_rng(21)
    h, W, Wg = E.build(L, rng)
    c = E.CFG
    T, splits = E.T, (11, 7)   # three sequences: 11, 7 and 6 tokens (the first longer than the window of 8)
    lens = [splits[0], splits[1], T - sum(splits)]
    h0 = rng.standard_normal((T, c["C"])).astype(np.float32)
    tgt = rng.integers(0, c["n_vocab"], T).astype(np.int32)
    starts, s0 = [], 0
    for n in lens:
        starts.append(s0)
        s0 += n
    seg = np.concatenate([np.full(n, st, np.int32) for st, n in zip(starts, lens)])
    # the packed targets: each sequence's own, none at a sequence's last token (its next is another sequence's)
    t_pack = tgt.copy()
    for st, n in zip(starts, lens):
        t_pack[st + n - 1] = -1
    w_pack = np.where(t_pack >= 0, 0.05, 0.0).astype(np.float32)
    B = None

    def trainer(Tn):
        nonlocal B
        tr = L.trainer_new(h, E.LORA_RANK, ik2t.F32(E.LORA_ALPHA), 31, 1, Tn, 5, 16, 5, 64, 0, 8)
        n = int(L.L.ik2t_trainer_n(tr))
        if B is None:
            P = L.get(L.L.ik2t_trainer_params(tr), n)
            B = P.copy()   # (A as the first trainer drew it, B random below; every trainer gets the same)
            outd = {"q": c["H"] * c["D"], "k": c["KV"] * c["D"], "v": c["KV"] * c["D"], "o": c["C"], "ffn": c["C"]}
            for l in range(c["n_layer"]):
                for si, sn in enumerate(E.SITES):
                    ob = L.L.ik2t_trainer_off(tr, l, si, 1)
                    B[ob:ob + outd[sn] * E.LORA_RANK] = 0.05 * rng.standard_normal(outd[sn] * E.LORA_RANK)
        L.set(L.L.ik2t_trainer_params(tr), B.astype(np.float32))
        L.trainer_zero_grad(tr)
        return tr, n

    def run(tr, x, t, w):
        p = L.put(np.ascontiguousarray(x))
        t = np.ascontiguousarray(t, np.int32)
        w = np.ascontiguousarray(w, np.float32)
        return L.L.ik2t_trainer_run(tr, p, t.ctypes.data_as(ctypes.c_void_p), w.ctypes.data_as(ctypes.c_void_p), 1)

    # each sequence alone, gradients summed
    loss_sum, G_sum = 0.0, None
    for st, n in zip(starts, lens):
        tr, npar = trainer(n)
        tt = t_pack[st:st + n].copy()
        loss_sum += run(tr, h0[st:st + n], tt, w_pack[st:st + n])
        G = L.get(L.L.ik2t_trainer_grads(tr), npar)
        G_sum = G if G_sum is None else G_sum + G
        L.trainer_free(tr)
    # packed
    tr, npar = trainer(T)
    L.L.ik2t_trainer_segments(tr, seg.ctypes.data_as(ctypes.c_void_p))
    loss_p = run(tr, h0, t_pack, w_pack)
    G_p = L.get(L.L.ik2t_trainer_grads(tr), npar)
    check("packed loss = the sum of the sequences' losses", np.array([loss_p]), np.array([loss_sum]), 2e-5)
    check("packed gradients (dA, dB, every site) = their sum", G_p, G_sum, 1e-4)
    # the same packed run without the segments: different (the sequences see each other)
    L.L.ik2t_trainer_segments(tr, None)
    L.trainer_zero_grad(tr)
    loss_u = run(tr, h0, t_pack, w_pack)
    d = abs(loss_u - loss_sum) / max(1e-9, abs(loss_sum))
    ROWS.append(("unpacked differs", d))
    ok = d > 1e-4
    print(f"  {'without segments the loss differs (not vacuous)':52s} rel {d:.2e}  {'ok' if ok else 'FAIL'}")
    if not ok:
        FAIL.append("unpacked differs")
    L.trainer_free(tr)
    print(f"\n{len(ROWS)} checks, {len(FAIL)} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
