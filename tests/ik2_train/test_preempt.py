"""tests/ik2_train/test_preempt.py - a run stopped between visits (Trainer: TrainOpts::cancel, here cancel_at) keeps
nothing: with the parameter gradients put back as the serving engine does (ik2_train_bridge.inc), the run again gives
the same loss and gradients, to the bit, as never stopping - stopped in the forward, in the backward and at its end."""
import ctypes
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ik2t  # noqa: E402
import test_e2e as E  # noqa: E402

ROWS, FAIL = [], []


def main():
    ik2t.guard()
    L = ik2t.Lib()
    L.L.ik2t_trainer_cancel_at.argtypes = [ctypes.c_void_p, ctypes.c_int]
    rng = np.random.default_rng(5)
    h, W, Wg = E.build(L, rng)
    c, T = E.CFG, E.T
    h0 = rng.standard_normal((T, c["C"])).astype(np.float32)
    tgt = rng.integers(0, c["n_vocab"], T).astype(np.int32)
    wt = np.full(T, 0.05, np.float32)
    p = L.put(h0)

    def run(tr):
        return L.L.ik2t_trainer_run(tr, p, tgt.ctypes.data_as(ctypes.c_void_p), wt.ctypes.data_as(ctypes.c_void_p), 1)

    def fresh():
        tr = L.trainer_new(h, E.LORA_RANK, ik2t.F32(E.LORA_ALPHA), 31, 1, T, 5, 16, 5, 64, 0, 8)
        n = int(L.L.ik2t_trainer_n(tr))
        P = L.get(L.L.ik2t_trainer_params(tr), n)
        P = np.where(np.arange(n) % 3 == 0, 0.01, P).astype(np.float32)   # (B not zero: every gradient non-trivial)
        L.set(L.L.ik2t_trainer_params(tr), P)
        L.trainer_zero_grad(tr)
        return tr, n
    ref, n = fresh()
    l1, l2 = run(ref), run(ref)   # two runs, gradients summed
    G_ref = L.get(L.L.ik2t_trainer_grads(ref), n)
    L.trainer_free(ref)
    n_vis = c["n_layer"] * 3   # (enough checks to land in the forward, the backward, past the end)
    for at in (0, 2, n_vis // 2, n_vis + 2, 10 ** 6):
        tr, _ = fresh()
        a = run(tr)
        G1 = L.get(L.L.ik2t_trainer_grads(tr), n)
        L.L.ik2t_trainer_cancel_at(tr, at)
        x = run(tr)
        stopped = np.isnan(x)
        if stopped:
            L.set(L.L.ik2t_trainer_grads(tr), G1)   # (the engine's restore)
            x = run(tr)
        G = L.get(L.L.ik2t_trainer_grads(tr), n)
        ok = a == l1 and x == l2 and G.tobytes() == G_ref.tobytes()
        name = f"stopped at check {at} ({'stopped' if stopped else 'ran through'}), run again = never stopped (bits)"
        ROWS.append(name)
        print(f"  {name:72s} {'ok' if ok else 'FAIL'}  max |dG| {np.abs(G - G_ref).max():.1e}")
        if not ok:
            FAIL.append(name)
        L.trainer_free(tr)
    print(f"\n{len(ROWS)} checks, {len(FAIL)} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
