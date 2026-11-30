"""tests/ik2_train/ref_train.py - the float64 torch reference of the training path: ref/inkling2.py's forward (the
same ops, the same order, the engine's weight layouts: folded convs, loop gates' forget / gain as [R][C], the loop's
message queries [4][C] as q, k, v, MoE) over weights given as tensors, with the LoRA adapters of
docs/ik2-lora-backward.md, and the masked cross entropy.  torch's autograd over it is what the CUDA backward is held
to: every op alone (test_ops.py) and a whole tiny looped model (test_e2e.py).
"""
from __future__ import annotations

import math

import torch

DT = torch.float64
RES_EPS = 1e-6


def rms(x, w=None, eps=1e-6):
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def l2clip(x, th):
    return x * (th / (x.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)


def conv(x, w, dyn=None, heads=0):
    """the folded short conv (ref/inkling2.py's)"""
    T, C = x.shape
    k = w.shape[1]
    xp = torch.cat([x.new_zeros(k - 1, C), x])
    y = sum(w[:, j] * xp[j:j + T] for j in range(k))
    if dyn is not None:
        d = dyn.view(T, heads, 1, k).expand(T, heads, C // heads, k).reshape(T, C, k)
        y = y + sum(d[:, :, lag] * xp[k - 1 - lag:k - 1 - lag + T] for lag in range(k))
    return y


def attn_res(states, q, eps=RES_EPS):
    s = rms(torch.stack(list(states), 1), eps=eps)   # [T, n, C]
    q = q.reshape(-1, s.shape[-1])
    p = torch.softmax(torch.einsum("qc,tnc->tqn", q, s) / math.sqrt(s.shape[-1]), -1)
    return torch.einsum("tqn,tnc->tqc", p, s).unbind(1)


def control(x, m, D, F, G, eps=RES_EPS):
    """the loop gate; D [R][2 C], F, G [R][C] (the engine's layout)"""
    g = torch.cat([rms(x, eps=eps), rms(m, eps=eps)], -1) @ D.T
    return (1 - torch.tanh(g @ F)) * x + torch.tanh(g @ G) * m


def tau_of(T, alpha, n_floor):
    pos = torch.arange(T, dtype=DT)
    return 1 + alpha * torch.log(((pos + 1) / n_floor).clamp(min=1.0))


def attention_core(q, k, v, r, sink, proj, window, extent):
    """q [T][H][D], k, v [T][KV][D], r [T][H][d_rel] (all as the clips left them), sink [T][H], proj [extent][d_rel]"""
    T, H, D = q.shape
    KV = k.shape[1]
    pos = torch.arange(T)
    rel = torch.einsum("thr,er->hte", r, proj)   # [H, T, extent]
    dist = pos[:, None] - pos[None, :]
    bias = rel.gather(-1, dist.clamp(0, extent - 1).expand(H, T, T))
    bias = bias.masked_fill((dist < 0) | (dist >= extent), 0.0)
    kk, vv = k.repeat_interleave(H // KV, 1), v.repeat_interleave(H // KV, 1)
    logits = torch.einsum("thd,shd->hts", q, kk) / math.sqrt(D) + bias
    ok = (dist >= 0) & (dist < window)
    logits = logits.masked_fill(~ok, -math.inf)
    p = torch.softmax(torch.cat([logits, sink.T[:, :, None]], -1), -1)[..., :-1]
    return torch.einsum("hts,shd->thd", p, vv).reshape(T, H * D)


def route(logits, bias, K, scale):
    scores = torch.sigmoid(logits)
    sel = scores.detach() + bias
    # (ties: the lower expert, as the kernel)
    order = torch.argsort(-sel, dim=-1, stable=True)
    pick = order[:, :K].sort(-1).values
    wts = scores.gather(-1, pick)
    wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * scale
    srt = sel.sort(-1, descending=True).values
    gap = (srt[:, K - 1] - srt[:, K]).min().item()   # (how near the picks are to a tie)
    return pick, wts, gap


def swiglu(g, u, gcap, ucap):
    return torch.tanh(g / gcap) * gcap * torch.sigmoid(g) * torch.tanh(u / ucap) * ucap


def moe(x, router, bias, K, scale, gu, dn, sg, su, sd, gcap, ucap):
    """gu [E][2 F][C], dn [E][C][F]; sg, su, sd [E]"""
    logits = x @ router.T
    pick, wts, gap = route(logits, bias, K, scale)
    out = torch.zeros_like(x)
    F = gu.shape[1] // 2
    for e in pick.unique().tolist():
        tok, j = torch.where(pick == e)
        g = x[tok] @ gu[e, :F].T * sg[e]
        u = x[tok] @ gu[e, F:].T * su[e]
        h = swiglu(g, u, gcap, ucap)
        out = out.index_add(0, tok, (h @ dn[e].T * sd[e]) * wts[tok, j, None])
    return out, pick, gap


def head_loss(xo, W, target, wt, n_vocab, cap):
    """sum_r wt[r] (logsumexp - logit[target]) over the rows given"""
    z = xo @ W[:n_vocab].T
    l = torch.tanh(z / cap) * cap
    lse = torch.logsumexp(l, -1)
    return (wt * (lse - l.gather(-1, target[:, None])[:, 0])).sum()


SITES = ("q", "k", "v", "o", "ffn")


class RefModel:
    """the model of src/ik2/train/ik2_train_model.cuh over float64 weights.  cfg: TConfig's fields (a dict); W[l]:
    the layer's tensors by the TLayer names; Wg: out_w, out_norm, out_res_score; lora[l][site] = (A, B)"""

    def __init__(self, cfg, W, Wg, lora, lora_scale):
        self.c, self.W, self.Wg, self.lora, self.s = cfg, W, Wg, lora, lora_scale
        self.min_gap = math.inf

    def lo(self, l, site, x):
        ab = self.lora.get(l, {}).get(site)
        if ab is None:
            return 0.0
        A, B = ab
        return self.s * (x @ A.T) @ B.T

    def layer(self, l, h, blocks, msgs):
        c, w = self.c, self.W[l]
        T = h.shape[0]
        H, KV, D, dr = c["H"], c["KV"], c["D"], c["d_rel"]
        res = h
        if l == 0:
            ins = (h, h, h)
        else:
            ins = attn_res(blocks + [h], w["res_score"])
            ins = ins * 3 if len(ins) == 1 else ins
        if msgs is not None:
            ins = tuple(control(ins[j], msgs[j], w[f"lp_down{j}"], w[f"lp_forget{j}"], w[f"lp_gain{j}"])
                        for j in range(3))
        sliding = c["sliding"][l]
        if sliding:
            xs = [rms(x, w["attn_norm"], c["eps"]) for x in ins] if msgs is not None else \
                [rms(ins[0], w["attn_norm"], c["eps"])] * 3
        else:
            xs = [rms(ins[0], w["q_in_norm"], c["eps"]), rms(ins[1], w["k_in_norm"], c["eps"]),
                  rms(ins[2], w["v_in_norm"], c["eps"])]
        xq, xk, xv = xs
        q = xq @ w["wq"].T + self.lo(l, "q", xq)
        k = xk @ w["wk"].T + self.lo(l, "k", xk)
        v = xv @ w["wv"].T + self.lo(l, "v", xv)
        r = xq @ w["wr"].T
        gate = xq @ w["wg"].T
        sink = xq @ w["wsink"].T
        if sliding:
            k, v = conv(k, w["sc_k"]), conv(v, w["sc_v"])
        else:
            k = conv(k, w["sc_k"], xk @ w["wkdyn"].T, KV)
            v = conv(v, w["sc_v"], xv @ w["wvdyn"].T, KV)
        q = l2clip(q.view(T, H, D) * w["q_clip"], c["qk_clip"])
        k = l2clip(k.view(T, KV, D), c["qk_clip"])
        v = rms(v.view(T, KV, D), eps=c["eps"])
        r = l2clip(r.view(T, H, dr) * w["r_clip"], c["rel_clip"])
        if not sliding:
            tau = tau_of(T, c["alpha"], c["n_floor"])
            q, r = q * tau[:, None, None], r * tau[:, None, None]
        extent = c["extent_swa"] if sliding else c["extent"]
        window = c["window"] if sliding else 1 << 30
        o = attention_core(q, k, v, r, sink, w["rel_proj"], window, extent)
        o = o * torch.sigmoid(gate)
        a = o @ w["wo"].T + self.lo(l, "o", o)
        a = conv(a, w["sc_attn"])
        if l % c["block"] == 0:
            blocks = blocks + [res]
            rr = a
        else:
            rr = res + a
        m_in = attn_res(blocks + [rr], w["ffn_res_score"])[0]
        if msgs is not None:
            m_in = control(m_in, msgs[3], w["lp_down3"], w["lp_forget3"], w["lp_gain3"])
        xf = rms(m_in, w["ffn_norm"], c["eps"])
        m, pick, gap = moe(xf, w["wrouter"], w["probs_b"], c["K"], c["route_scale"], w["gu"], w["dn"], w["sg"],
                           w["su"], w["sd"], c["gate_cap"], c["up_cap"])
        self.min_gap = min(self.min_gap, gap)
        m = m + self.lo(l, "ffn", xf)
        m = conv(m, w["sc_mlp"])
        return rr + m

    def hidden(self, h0):
        """the final normed hidden [T][C] (the head's input)"""
        c = self.c
        h, blocks = h0, []
        n_pass, core0, core1 = c["n_pass"], c["core0"], c["core1"]

        def run(l, h, blocks, msgs=None):
            new = self.layer(l, h, blocks, msgs)
            if l % c["block"] == 0:
                blocks = blocks + [h]
            return new, blocks

        for l in range(core0 if n_pass > 1 else c["n_layer"]):
            h, blocks = run(l, h, blocks)
        if n_pass > 1:
            pre_h, pre_blocks = h, blocks
            for p in range(n_pass):
                bank = last = None
                if p > 0:
                    bank, last = blocks[len(pre_blocks) + 1:], h
                    h, blocks = pre_h, pre_blocks
                for l in range(core0, core1):
                    msgs = None
                    if p > 0:
                        lq = self.W[l]["lp_query"]
                        m_q, m_k = attn_res(bank + [last], lq[0:2])
                        m_v, m_m = attn_res(bank + [last], lq[2:4])
                        msgs = (m_q, m_k, m_v, m_m)
                    h, blocks = run(l, h, blocks, msgs)
            for l in range(core1, c["n_layer"]):
                h, blocks = run(l, h, blocks)
        h = attn_res(blocks + [h], self.Wg["out_res_score"])[0]
        return rms(h, self.Wg["out_norm"], c["eps"])

    def loss(self, h0, target, wt):
        xo = self.hidden(h0)
        rows = [t for t in range(len(target)) if target[t] >= 0 and wt[t] != 0]
        rows_t = torch.tensor(rows)
        return head_loss(xo[rows_t], self.Wg["out_w"], torch.tensor([target[t] for t in rows]),
                         torch.tensor([wt[t] for t in rows], dtype=DT), self.c["n_vocab"], self.c["logit_cap"])
