// src/ik2/train/ik2_train_model.cu - the Trainer: Inkling 2's forward over one sequence as a list of layer visits
// (a looped core's layers visited n_pass times with one set of weights), checkpointed at every visit's stream, the
// loss over a chunked head, and the backward visit by visit in reverse, each visit's forward recomputed from its
// checkpoints first.  The arithmetic of a visit is ref/inkling2.py's Ref.layer (the engine's forward()).
#include "ik2_train_model.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <map>
#include <mutex>
#include <stdexcept>

namespace ik2::train {
namespace {

#define MCU(x)                                                                                                         \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "ik2_train: CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);       \
            std::abort();                                                                                              \
        }                                                                                                              \
    } while (0)

// an allocation: out of memory is an OutOfMemory (the error cleared), anything else as MCU
#define MALLOC(x)                                                                                                      \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ == cudaErrorMemoryAllocation) {                                                                         \
            cudaGetLastError();                                                                                        \
            throw OutOfMemory("ik2_train: out of memory");                                                             \
        }                                                                                                              \
        MCU(e_);                                                                                                       \
    } while (0)

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline unsigned nb(size_t n) { return (unsigned) ((n + 255) / 256); }

__global__ void scatter_inv_kernel(const float* src, const int* inv, int n, float* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[inv[i]] = src[i];
}
__global__ void gather_inv_kernel(const float* src, const int* inv, int n, float* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[inv[i]];
}
__global__ void mul_kernel(const float* a, const float* b, int n, float* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] * b[i];
}
__global__ void fill_kernel(float* y, int n, float v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = v;
}
__global__ void scatter_rows_kernel(const float* x, const int* rows, int R, int C, float* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t) R * C) y[(size_t) rows[i / C] * C + i % C] += x[i];
}

// the pinned host cache (ik2_train_model.cuh: pinned_trim)
std::mutex g_pin_m;
std::multimap<size_t, void*> g_pin_free;
cudaError_t pinned_take(float** p, size_t bytes) {
    {
        std::lock_guard<std::mutex> lk(g_pin_m);
        auto it = g_pin_free.find(bytes);
        if (it != g_pin_free.end()) {
            *p = (float*) it->second;
            g_pin_free.erase(it);
            return cudaSuccess;
        }
    }
    cudaError_t e = cudaMallocHost(p, bytes);
    if (e != cudaSuccess) {   // (a cache of other sizes given back first, then again)
        cudaGetLastError();
        pinned_trim();
        e = cudaMallocHost(p, bytes);
    }
    return e;
}
void pinned_give(void* p, size_t bytes) {
    std::lock_guard<std::mutex> lk(g_pin_m);
    g_pin_free.emplace(bytes, p);
}
template <class T> T* dmalloc(size_t n, size_t& total) {
    T* p = nullptr;
    if (n) { MALLOC(cudaMalloc(&p, n * sizeof(T))); total += n * sizeof(T); }
    return p;
}

}   // namespace

struct Trainer::Impl {
    const TModel& M;
    LoraCfg lc;
    TrainOpts o;
    cudaStream_t s;
    int T = 0;
    size_t TC = 0;
    int HD = 0, KD = 0, HR = 0, S = 0, Sc = 0;
    size_t work_bytes = 0, ckpt_bytes = 0;

    // ---- the adapters
    struct Site {
        long a = -1, b = -1;
    };
    std::vector<std::array<Site, kLoraSites>> site;
    size_t np = 0;
    float *P = nullptr, *G = nullptr, *Mo = nullptr, *Vo = nullptr, *sq = nullptr;
    uint8_t* mask = nullptr;
    int t_step = 0;
    float scale_l = 1.0f;
    int site_in[kLoraSites] = {}, site_out[kLoraSites] = {};

    // ---- the visits and their streams: node 0 the embedding, node v + 1 visit v's output
    struct Vis {
        int l = 0, pass = 0, in = 0, out = 0;
        std::vector<int> blocks, bank;
    };
    std::vector<Vis> vis;
    std::vector<int> fin_blocks;
    int fin = 0, n_nodes = 0;
    std::vector<float*> val_dev, val_host;
    std::vector<float*> pool_buf;
    std::vector<int> pool_id, slot_of;
    std::vector<long> pool_tick;
    long tick = 0;
    std::vector<float*> grad, grad_free;
    std::vector<std::vector<int>> top_saved;

    // ---- work buffers (one visit's forward kept for its backward)
    float *msg, *ins, *cin, *xs, *q, *k, *v, *r, *gate, *sink, *kd, *vd, *kc, *vc, *qc, *kcl, *vn, *rc, *tau, *o_,
        *og, *araw, *a, *rr, *m_in, *m_c, *xf, *rlog, *w, *moe, *mm, *outs;
    int* top;
    float* lu[kLoraSites];
    float *gsc, *ascr, *alse;   // (alse: the fused attention's log-sum-exp, [T][H])
    // the experts' chunks
    float *gu, *hbuf, *ybuf, *dgu, *dhu;
    int *slot_tok, *inv, *tile_g, *tile_r0, *tile_r1;
    float *sg_s, *su_s, *sd_s, *wslot, *wc, *dw_slot, *dw;
    std::vector<int> h_slot_tok, h_inv;
    std::vector<std::vector<int>> h_tg, h_t0, h_t1, h_tx;   // per chunk (h_tx: (g, r0, r1) triples)
    // the backward's
    float *d_moe, *d_xf, *d_mc, *d_min, *d_msg, *d_rr, *d_araw, *d_og, *d_o, *d_gate, *d_qc, *d_kcl, *d_vn, *d_rc,
        *d_sink, *d_q, *d_kc, *d_vc, *d_r, *d_k, *d_v, *d_kd, *d_vd, *d_xs, *d_cin, *d_ins, *d_rlog, *d_lu;
    // the head
    float *xr, *xo, *zbuf, *dxoc, *d_xo, *d_xr, *hm, *hs, *htl, *hwt, *loss_d;
    int *hrows, *htgt;
    int max_tiles = 0;
    int* seg_d = nullptr;   // packed sequences (set_segments): [T] each token's sequence start; null: one sequence
    int* seg_buf = nullptr;

    Impl(const TModel& M_, const LoraCfg& lc_, const TrainOpts& o_, cudaStream_t s_) : M(M_), lc(lc_), o(o_), s(s_) {
        const TConfig& c = M.c;
        T = o.T;
        TC = (size_t) T * c.C;
        HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel;
        S = T * c.K;
        Sc = std::min(S, std::max(64, o.slot_chunk));
        build_graph();
        try {
            build_lora();
            alloc();
        } catch (...) {
            free_all();
            throw;
        }
    }
    ~Impl() { free_all(); }
    void free_all() {
        auto F = [](void* p) {
            if (p) cudaFree(p);
        };
        for (auto* p : val_dev) F(p);
        for (auto* p : val_host)
            if (p) pinned_give(p, TC * 4);
        for (auto* p : pool_buf) F(p);
        for (auto* p : grad) F(p);
        for (auto* p : grad_free) F(p);
        for (void* p : allocs) F(p);
        val_dev.clear(), val_host.clear(), pool_buf.clear(), grad.clear(), grad_free.clear(), allocs.clear();
        qgemm_release();   // (the decoded weights of the fast GEMM path)
    }
    std::vector<void*> allocs;
    template <class X> X* A(size_t n) {
        X* p = dmalloc<X>(n, work_bytes);
        allocs.push_back(p);
        return p;
    }

    void build_graph() {
        const TConfig& c = M.c;
        const int n_core = c.core1 - c.core0;
        int h = 0, next = 1;
        std::vector<int> blocks, pre_blocks, bank;
        int pre_h = 0;
        for (int vi = 0; vi < c.n_visit(); ++vi) {
            Vis V;
            if (c.n_pass == 1 || vi < c.core0) V.l = vi;
            else if (vi < c.core0 + c.n_pass * n_core) V.l = c.core0 + (vi - c.core0) % n_core, V.pass = (vi - c.core0) / n_core;
            else V.l = vi - (c.n_pass - 1) * n_core;
            if (c.n_pass > 1 && V.l == c.core0) {
                if (V.pass == 0) {
                    pre_h = h, pre_blocks = blocks;
                } else {   // the pass before: the blocks it added after its first, and its final stream
                    bank.assign(blocks.begin() + pre_blocks.size() + 1, blocks.end());
                    bank.push_back(h);
                    h = pre_h, blocks = pre_blocks;
                }
            }
            V.in = h;
            V.blocks = blocks;
            if (V.pass > 0) V.bank = bank;
            V.out = next++;
            if (V.l % c.block == 0) blocks.push_back(h);
            h = V.out;
            vis.push_back(V);
        }
        fin_blocks = blocks, fin = h, n_nodes = next;
        top_saved.assign(vis.size(), {});
    }

    void build_lora() {
        const TConfig& c = M.c;
        site_in[kLoraQ] = c.C, site_out[kLoraQ] = HD;
        site_in[kLoraK] = c.C, site_out[kLoraK] = KD;
        site_in[kLoraV] = c.C, site_out[kLoraV] = KD;
        site_in[kLoraO] = HD, site_out[kLoraO] = c.C;
        site_in[kLoraFFN] = c.C, site_out[kLoraFFN] = c.C;
        scale_l = lc.alpha / lc.rank;
        site.assign(c.n_layer, {});
        std::vector<bool> on(c.n_layer, lc.layers.empty());
        for (int l : lc.layers)
            if (l >= 0 && l < c.n_layer) on[l] = true;
        for (int l = 0; l < c.n_layer; ++l) {
            if (!on[l]) continue;
            for (int si = 0; si < kLoraSites; ++si) {
                if (!lc.site[si]) continue;
                site[l][si].a = (long) np, np += (size_t) lc.rank * site_in[si];
                site[l][si].b = (long) np, np += (size_t) site_out[si] * lc.rank;
            }
        }
        size_t dummy = 0;
        P = dmalloc<float>(std::max<size_t>(np, 1), dummy), allocs.push_back(P);
        G = dmalloc<float>(std::max<size_t>(np, 1), dummy), allocs.push_back(G);
        Mo = dmalloc<float>(std::max<size_t>(np, 1), dummy), allocs.push_back(Mo);
        Vo = dmalloc<float>(std::max<size_t>(np, 1), dummy), allocs.push_back(Vo);
        mask = dmalloc<uint8_t>(std::max<size_t>(np, 1), dummy), allocs.push_back(mask);
        sq = dmalloc<float>(1, dummy), allocs.push_back(sq);
        work_bytes += dummy;
        // A ~ N(0, 1 / in) (a caller may overwrite it, e.g. with the base weight's top singular vectors), B = 0
        std::vector<float> hp(np, 0.0f);
        std::vector<uint8_t> hm(np, 1);
        std::mt19937 rng(1234);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int l = 0; l < c.n_layer; ++l)
            for (int si = 0; si < kLoraSites; ++si) {
                if (site[l][si].a < 0) continue;
                const size_t na = (size_t) lc.rank * site_in[si];
                const float sd = 1.0f / std::sqrt((float) site_in[si]);
                for (size_t i = 0; i < na; ++i) {
                    hp[site[l][si].a + i] = nd(rng) * sd;
                    hm[site[l][si].a + i] = lc.train_A ? 1 : 0;
                }
            }
        if (np) {
            MCU(cudaMemcpy(P, hp.data(), np * 4, cudaMemcpyHostToDevice));
            MCU(cudaMemcpy(mask, hm.data(), np, cudaMemcpyHostToDevice));
            MCU(cudaMemset(G, 0, np * 4));
            MCU(cudaMemset(Mo, 0, np * 4));
            MCU(cudaMemset(Vo, 0, np * 4));
        }
    }

    void alloc() {
        const TConfig& c = M.c;
        const int C = c.C, F = c.F;
        msg = A<float>(4 * TC), ins = A<float>(3 * TC), cin = A<float>(3 * TC), xs = A<float>(3 * TC);
        q = A<float>((size_t) T * HD), k = A<float>((size_t) T * KD), v = A<float>((size_t) T * KD);
        r = A<float>((size_t) T * HR), gate = A<float>((size_t) T * HD), sink = A<float>((size_t) T * c.H);
        kd = A<float>((size_t) T * c.KV * 4), vd = A<float>((size_t) T * c.KV * 4);
        kc = A<float>((size_t) T * KD), vc = A<float>((size_t) T * KD), qc = A<float>((size_t) T * HD);
        kcl = A<float>((size_t) T * KD), vn = A<float>((size_t) T * KD), rc = A<float>((size_t) T * HR);
        tau = A<float>(T), o_ = A<float>((size_t) T * HD), og = A<float>((size_t) T * HD);
        araw = A<float>(TC), rr = A<float>(TC);
        rlog = A<float>((size_t) T * c.E), w = A<float>(S), top = A<int>(S);
        // (buffers that are never live together share memory; one stream, everything in order.  fd: the forward's
        //  attention-output-to-MoE values, dead once the visit's backward is past the MoE and its residual - then the
        //  attention's backward values over them)
        float* fd = A<float>(7 * TC);
        a = fd, m_in = fd + TC, m_c = fd + 2 * TC, xf = fd + 3 * TC, moe = fd + 4 * TC, mm = fd + 5 * TC;
        outs = fd + 6 * TC;
        d_og = fd, d_o = fd + (size_t) T * HD, d_gate = fd + 2 * (size_t) T * HD, d_qc = fd + 3 * (size_t) T * HD;
        d_q = fd + 4 * (size_t) T * HD;
        if (5 * (size_t) T * HD > 7 * TC) throw std::runtime_error("ik2_train: the attention's gradients outgrow fd");
        for (int si = 0; si < kLoraSites; ++si) lu[si] = A<float>((size_t) T * lc.rank);
        gsc = A<float>(loop_gate_scratch(T, C, std::max(1, c.rank)));
        {
            AttnShape sh{T, c.H, c.KV, c.D, c.d_rel, std::max(c.extent, c.extent_swa), c.window, 1.0f};
            const size_t a1 = attn_scratch(sh, o.q_chunk);
            sh.window = 1 << 30;
            ascr = A<float>(std::max(a1, attn_scratch(sh, o.q_chunk)));
            alse = A<float>((size_t) T * c.H);
        }
        gu = A<float>((size_t) Sc * 2 * F), hbuf = A<float>((size_t) Sc * F), ybuf = A<float>((size_t) Sc * C);
        dgu = A<float>((size_t) Sc * 2 * F), dhu = A<float>((size_t) Sc * F);
        slot_tok = A<int>(S), inv = A<int>(S);
        max_tiles = Sc / 64 + c.E + 1;
        tile_g = A<int>(max_tiles), tile_r0 = A<int>(max_tiles), tile_r1 = A<int>(max_tiles);
        sg_s = A<float>(S), su_s = A<float>(S), sd_s = A<float>(S), wslot = A<float>(S), wc = A<float>(S);
        dw_slot = A<float>(S), dw = A<float>(S);
        // r6: the backward's MoE-side gradients (d_moe .. d_araw), then the input side's (d_xs and d_ins over the
        // first three, dead by then; d_cin over the last three) - and before any visit's backward, the head's
        float* r6 = A<float>(6 * TC);
        d_moe = r6, d_xf = r6 + TC, d_mc = r6 + 2 * TC, d_min = r6 + 3 * TC, d_rr = r6 + 4 * TC, d_araw = r6 + 5 * TC;
        d_xs = r6, d_ins = r6, d_cin = r6 + 3 * TC;
        d_msg = A<float>(4 * TC);
        d_kcl = A<float>((size_t) T * KD);
        d_vn = A<float>((size_t) T * KD), d_rc = A<float>((size_t) T * HR), d_sink = A<float>((size_t) T * c.H);
        d_kc = A<float>((size_t) T * KD), d_vc = A<float>((size_t) T * KD);
        d_r = A<float>((size_t) T * HR), d_k = A<float>((size_t) T * KD), d_v = A<float>((size_t) T * KD);
        d_kd = A<float>((size_t) T * c.KV * 4), d_vd = A<float>((size_t) T * c.KV * 4);
        d_rlog = A<float>((size_t) T * c.E), d_lu = A<float>((size_t) T * lc.rank);
        const int Rc = std::min(T, o.head_rows), Vc = o.head_vocab;
        xr = r6, dxoc = r6 + TC, d_xo = r6 + 2 * TC, d_xr = r6 + 3 * TC;
        xo = A<float>(TC);   // (its own: final_hidden() reads it after a step)
        zbuf = A<float>((size_t) Rc * Vc);
        hm = A<float>(T), hs = A<float>(T), htl = A<float>(T), hwt = A<float>(T), loss_d = A<float>(1);
        hrows = A<int>(T), htgt = A<int>(T);
        // the checkpoints
        if (o.ckpt_host) {
            val_host.assign(n_nodes, nullptr);
            for (int i = 0; i < n_nodes; ++i) MALLOC(pinned_take(&val_host[i], TC * 4));
            const int P_ = std::max(4, o.ckpt_pool);
            pool_buf.resize(P_), pool_id.assign(P_, -1), pool_tick.assign(P_, 0);
            for (auto& b : pool_buf) b = nullptr;
            for (auto& b : pool_buf) { MALLOC(cudaMalloc(&b, TC * 4)); ckpt_bytes += TC * 4; }
            slot_of.assign(n_nodes, -1);
        } else {
            val_dev.assign(n_nodes, nullptr);
            for (int i = 0; i < n_nodes; ++i) { MALLOC(cudaMalloc(&val_dev[i], TC * 4)); ckpt_bytes += TC * 4; }
        }
        grad.assign(n_nodes, nullptr);
    }

    // ---- the checkpoints
    // the device copies of nodes ids (all at once: none of them is evicted by another of them)
    std::vector<float*> fetch(const std::vector<int>& ids, int produce = -1) {
        std::vector<float*> out(ids.size());
        if (!o.ckpt_host) {
            for (size_t i = 0; i < ids.size(); ++i) out[i] = val_dev[ids[i]];
            if (produce >= 0) out.push_back(val_dev[produce]);
            return out;
        }
        std::vector<int> want = ids;
        if (produce >= 0) want.push_back(produce);
        std::vector<bool> keep(pool_buf.size(), false);
        for (int id : want)
            if (slot_of[id] >= 0) keep[slot_of[id]] = true;
        for (size_t i = 0; i < want.size(); ++i) {
            const int id = want[i];
            if (slot_of[id] < 0) {
                int best = -1;
                for (size_t j = 0; j < pool_buf.size(); ++j)
                    if (!keep[j] && (best < 0 || pool_tick[j] < pool_tick[best])) best = (int) j;
                if (best < 0) std::fprintf(stderr, "ik2_train: checkpoint pool too small\n"), std::abort();
                if (pool_id[best] >= 0) slot_of[pool_id[best]] = -1;
                pool_id[best] = id, slot_of[id] = best;
                if (id != produce)
                    MCU(cudaMemcpyAsync(pool_buf[best], val_host[id], TC * 4, cudaMemcpyHostToDevice, s));
                keep[best] = true;
            }
            pool_tick[slot_of[id]] = ++tick;
        }
        for (size_t i = 0; i < ids.size(); ++i) out[i] = pool_buf[slot_of[ids[i]]];
        if (produce >= 0) out.push_back(pool_buf[slot_of[produce]]);
        return out;
    }
    void store(int id) {   // a produced node back to the host
        if (o.ckpt_host) MCU(cudaMemcpyAsync(val_host[id], pool_buf[slot_of[id]], TC * 4, cudaMemcpyDeviceToHost, s));
    }
    float* gacc(int id) {
        if (id == 0) return nullptr;   // (the embedding: not trained)
        if (!grad[id]) {
            if (!grad_free.empty()) grad[id] = grad_free.back(), grad_free.pop_back();
            else { MALLOC(cudaMalloc(&grad[id], TC * 4)); work_bytes += TC * 4; }
            zero(grad[id], TC, s);
        }
        return grad[id];
    }
    void gdrop(int id) {
        if (id > 0 && grad[id]) grad_free.push_back(grad[id]), grad[id] = nullptr;
    }

    float* LA(int l, int si) { return site[l][si].a >= 0 ? P + site[l][si].a : nullptr; }
    float* LB(int l, int si) { return site[l][si].b >= 0 ? P + site[l][si].b : nullptr; }
    float* GA(int l, int si) { return site[l][si].a >= 0 && lc.train_A ? G + site[l][si].a : nullptr; }
    float* GB(int l, int si) { return site[l][si].b >= 0 ? G + site[l][si].b : nullptr; }
    void lora_f(int l, int si, const float* x, int ldx, float* y, int ldy) {
        if (site[l][si].a < 0) return;
        lora_fwd(x, ldx, T, site_in[si], site_out[si], lc.rank, LA(l, si), LB(l, si), scale_l, lu[si], y, ldy, s);
    }
    void lora_b(int l, int si, const float* x, int ldx, const float* dy, int ldy, float* dx, int lddx) {
        if (site[l][si].a < 0) return;
        lora_bwd(x, ldx, T, site_in[si], site_out[si], lc.rank, LA(l, si), LB(l, si), scale_l, lu[si], dy, ldy,
                 GA(l, si), GB(l, si), dx, lddx, d_lu, s);
    }

    // ---- the MoE's routing on the host: slots sorted by expert, chunks of Sc slots in tiles of <= 64 rows
    void plan_experts(int vi, const TLayer& Ly, bool recompute, TrainStats& st) {
        const TConfig& c = M.c;
        std::vector<int> th(S);
        MCU(cudaMemcpyAsync(th.data(), top, (size_t) S * 4, cudaMemcpyDeviceToHost, s));
        MCU(cudaStreamSynchronize(s));
        if (recompute) {
            if (th != top_saved[vi]) ++st.pick_mismatch;
        } else {
            top_saved[vi] = th;
        }
        std::vector<int> cnt(c.E, 0), start(c.E + 1, 0), fill(c.E);
        for (int i = 0; i < S; ++i) ++cnt[th[i]];
        for (int e = 0; e < c.E; ++e) start[e + 1] = start[e] + cnt[e];
        for (int e = 0; e < c.E; ++e) fill[e] = start[e];
        h_slot_tok.assign(S, 0), h_inv.assign(S, 0);
        std::vector<float> hsg(S, 1.0f), hsu(S, 1.0f), hsd(S, 1.0f);
        for (int i = 0; i < S; ++i) {
            const int e = th[i], row = fill[e]++;
            h_slot_tok[row] = i / c.K, h_inv[i] = row;
            if (!Ly.sg.empty()) hsg[row] = Ly.sg[e];
            if (!Ly.su.empty()) hsu[row] = Ly.su[e];
            if (!Ly.sd.empty()) hsd[row] = Ly.sd[e];
        }
        MCU(cudaMemcpyAsync(slot_tok, h_slot_tok.data(), (size_t) S * 4, cudaMemcpyHostToDevice, s));
        MCU(cudaMemcpyAsync(inv, h_inv.data(), (size_t) S * 4, cudaMemcpyHostToDevice, s));
        MCU(cudaMemcpyAsync(sg_s, hsg.data(), (size_t) S * 4, cudaMemcpyHostToDevice, s));
        MCU(cudaMemcpyAsync(su_s, hsu.data(), (size_t) S * 4, cudaMemcpyHostToDevice, s));
        MCU(cudaMemcpyAsync(sd_s, hsd.data(), (size_t) S * 4, cudaMemcpyHostToDevice, s));
        h_tg.clear(), h_t0.clear(), h_t1.clear(), h_tx.clear();
        for (int s0 = 0; s0 < S; s0 += Sc) {
            const int n = std::min(Sc, S - s0);
            std::vector<int> g, t0, t1;
            for (int e = 0; e < c.E; ++e) {
                const int lo = std::max(start[e], s0), hi = std::min(start[e + 1], s0 + n);
                for (int x = lo; x < hi; x += 64) g.push_back(e), t0.push_back(x - s0), t1.push_back(std::min(hi, x + 64) - s0);
            }
            std::vector<int> tx;
            for (size_t i = 0; i < g.size(); ++i) tx.push_back(g[i]), tx.push_back(t0[i]), tx.push_back(t1[i]);
            h_tg.push_back(g), h_t0.push_back(t0), h_t1.push_back(t1), h_tx.push_back(std::move(tx));
        }
        // the route weight of each slot, and times down's scale
        scatter_inv_kernel<<<nb(S), 256, 0, s>>>(w, inv, S, wslot);
        mul_kernel<<<nb(S), 256, 0, s>>>(wslot, sd_s, S, wc);
    }
    int upload_tiles(int ci) {
        const int n = (int) h_tg[ci].size();
        MCU(cudaMemcpyAsync(tile_g, h_tg[ci].data(), (size_t) n * 4, cudaMemcpyHostToDevice, s));
        MCU(cudaMemcpyAsync(tile_r0, h_t0[ci].data(), (size_t) n * 4, cudaMemcpyHostToDevice, s));
        MCU(cudaMemcpyAsync(tile_r1, h_t1[ci].data(), (size_t) n * 4, cudaMemcpyHostToDevice, s));
        return n;
    }
    QMat gu_mat(const TLayer& Ly) const {
        QMat m;
        m.type = Ly.ty_gu, m.N = 2 * M.c.F, m.K = M.c.C;
        return m;
    }
    QMat dn_mat(const TLayer& Ly) const {
        QMat m;
        m.type = Ly.ty_dn, m.N = M.c.C, m.K = M.c.F;
        return m;
    }
    void moe_fwd(int vi, const TLayer& Ly, bool recompute, TrainStats& st) {
        const TConfig& c = M.c;
        qgemm(Ly.wrouter, false, xf, c.C, nullptr, T, rlog, c.E, nullptr, 0.0f, s);
        route_fwd(rlog, Ly.probs_b, T, c.E, c.K, c.route_scale, top, w, s);
        plan_experts(vi, Ly, recompute, st);
        zero(moe, TC, s);
        if (recompute) return;   // (the backward needs the routing, not the experts' sum: conv4_bwd reads only dy)
        for (int s0 = 0, ci = 0; s0 < S; s0 += Sc, ++ci) {
            const int n = std::min(Sc, S - s0), nt = upload_tiles(ci);
            qgemm_grouped_h(gu_mat(Ly), false, Ly.gu_base, tile_g, tile_r0, tile_r1, h_tx[ci], xf, c.C, slot_tok + s0, gu,
                          2 * c.F, nullptr, 0.0f, s);
            swiglu_fwd(gu, n, c.F, sg_s + s0, su_s + s0, c.gate_cap, c.up_cap, hbuf, s);
            qgemm_grouped_h(dn_mat(Ly), false, Ly.dn_base, tile_g, tile_r0, tile_r1, h_tx[ci], hbuf, c.F, nullptr, ybuf, c.C,
                          wc + s0, 0.0f, s);
            slots_to_tokens(ybuf, inv, T, c.K, s0, n, c.C, moe, s);
        }
    }
    // d_moe -> d_xf (written), the router's path included
    void moe_bwd(int l, const TLayer& Ly) {
        const TConfig& c = M.c;
        zero(d_xf, TC, s);
        for (int s0 = 0, ci = 0; s0 < S; s0 += Sc, ++ci) {
            const int n = std::min(Sc, S - s0), nt = upload_tiles(ci);
            if (moe_bwd_fast_on()) {
                const int F = c.F;
                if (!moe_bwd_fast(gu_mat(Ly), Ly.gu_base, dn_mat(Ly), Ly.dn_base, h_tx[ci], xf, c.C, slot_tok + s0, gu,
                                  2 * F, d_moe, c.C, slot_tok + s0, sd_s + s0, dhu, F, dgu, ybuf, c.C,
                                  [&](int a, int b) {
                                      swiglu_fwd(gu + (size_t) a * 2 * F, b - a, F, sg_s + s0 + a, su_s + s0 + a,
                                                 c.gate_cap, c.up_cap, hbuf + (size_t) a * F, s);
                                  },
                                  [&](int a, int b) {
                                      float* dh = dhu + (size_t) a * F;
                                      row_dot(dh, hbuf + (size_t) a * F, b - a, F, dw_slot + s0 + a, s);
                                      row_scale(dh, wslot + s0 + a, b - a, F, s);
                                      swiglu_bwd(gu + (size_t) a * 2 * F, b - a, F, sg_s + s0 + a, su_s + s0 + a,
                                                 c.gate_cap, c.up_cap, dh, dgu + (size_t) a * 2 * F, s);
                                  },
                                  s))
                    std::fprintf(stderr, "ik2_train: MoE backward scratch\n"), std::abort();
                slots_to_tokens(ybuf, inv, T, c.K, s0, n, c.C, d_xf, s);
                (void) nt;
                continue;
            }
            qgemm_grouped_h(gu_mat(Ly), false, Ly.gu_base, tile_g, tile_r0, tile_r1, h_tx[ci], xf, c.C, slot_tok + s0, gu,
                          2 * c.F, nullptr, 0.0f, s);
            swiglu_fwd(gu, n, c.F, sg_s + s0, su_s + s0, c.gate_cap, c.up_cap, hbuf, s);
            // dh_u = sd (dout W_d) (the slot's token's row of dout); the route weight's gradient <dh_u, h>
            qgemm_grouped_h(dn_mat(Ly), true, Ly.dn_base, tile_g, tile_r0, tile_r1, h_tx[ci], d_moe, c.C, slot_tok + s0, dhu,
                          c.F, sd_s + s0, 0.0f, s);
            row_dot(dhu, hbuf, n, c.F, dw_slot + s0, s);
            row_scale(dhu, wslot + s0, n, c.F, s);
            swiglu_bwd(gu, n, c.F, sg_s + s0, su_s + s0, c.gate_cap, c.up_cap, dhu, dgu, s);
            qgemm_grouped_h(gu_mat(Ly), true, Ly.gu_base, tile_g, tile_r0, tile_r1, h_tx[ci], dgu, 2 * c.F, nullptr, ybuf,
                          c.C, nullptr, 0.0f, s);
            slots_to_tokens(ybuf, inv, T, c.K, s0, n, c.C, d_xf, s);
        }
        gather_inv_kernel<<<nb(S), 256, 0, s>>>(dw_slot, inv, S, dw);
        route_bwd(rlog, top, T, c.E, c.K, c.route_scale, dw, d_rlog, s);
        qgemm(Ly.wrouter, true, d_rlog, c.E, nullptr, T, d_xf, c.C, nullptr, 1.0f, s);
        lora_b(l, kLoraFFN, xf, c.C, d_moe, c.C, d_xf, c.C);
        (void) l;
    }

    AttnShape ashape(const TLayer& Ly) const {
        const TConfig& c = M.c;
        return AttnShape{T, c.H, c.KV, c.D, c.d_rel, Ly.sliding ? c.extent_swa : c.extent,
                         Ly.sliding ? c.window : (1 << 30), 1.0f / std::sqrt((float) c.D), seg_d};
    }

    // ---- a visit's forward: everything its backward needs stays in the work buffers; its output to `out`
    struct Ptrs {
        const float* hin;
        std::vector<const float*> bl, bank;
        const float* in3[3];
        const float* cin3[3];
        const float* xs3[3];
        bool loop, one, boundary;
    };
    Ptrs P_;
    void fwd_visit(int vi, bool recompute, TrainStats& st) {
        const Vis& V = vis[vi];
        const TLayer& Ly = M.L[V.l];
        const TConfig& c = M.c;
        const int C = c.C;
        std::vector<int> ids = {V.in};
        ids.insert(ids.end(), V.blocks.begin(), V.blocks.end());
        ids.insert(ids.end(), V.bank.begin(), V.bank.end());
        auto ptr = fetch(ids, recompute ? -1 : V.out);
        Ptrs& p = P_;
        p.hin = ptr[0];
        p.bl.assign(ptr.begin() + 1, ptr.begin() + 1 + V.blocks.size());
        p.bank.assign(ptr.begin() + 1 + V.blocks.size(), ptr.begin() + 1 + V.blocks.size() + V.bank.size());
        float* out = recompute ? outs : ptr.back();
        p.loop = V.pass > 0;
        p.boundary = V.l % c.block == 0;
        if (p.loop) {
            StatePtrs sb{};
            for (size_t i = 0; i < p.bank.size(); ++i) sb.p[i] = p.bank[i];
            attn_res_fwd(sb, (int) p.bank.size(), Ly.lp_query, 2, T, C, 1e-6f, msg, s);
            attn_res_fwd(sb, (int) p.bank.size(), Ly.lp_query + 2 * C, 2, T, C, 1e-6f, msg + 2 * TC, s);
        }
        if (V.l == 0) {
            p.in3[0] = p.in3[1] = p.in3[2] = p.hin;
        } else {
            StatePtrs sb{};
            for (size_t i = 0; i < p.bl.size(); ++i) sb.p[i] = p.bl[i];
            sb.p[p.bl.size()] = p.hin;
            attn_res_fwd(sb, (int) p.bl.size() + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, ins, s);
            for (int j = 0; j < 3; ++j) p.in3[j] = ins + (size_t) (Ly.n_res_q == 3 ? j : 0) * TC;
        }
        if (p.loop) {
            for (int j = 0; j < 3; ++j) {
                loop_gate_fwd(p.in3[j], msg + j * TC, Ly.lp_down[j], Ly.lp_forget[j], Ly.lp_gain[j], T, C, c.rank,
                              1e-6f, cin + j * TC, gsc, s);
                p.cin3[j] = cin + j * TC;
            }
        } else {
            for (int j = 0; j < 3; ++j) p.cin3[j] = p.in3[j];
        }
        p.one = Ly.sliding && !p.loop && (V.l == 0 || Ly.n_res_q == 1);
        if (p.one) {
            rms_fwd(p.cin3[0], Ly.attn_norm, T, C, c.eps, xs, s);
            p.xs3[0] = p.xs3[1] = p.xs3[2] = xs;
        } else {
            const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                                  Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
            for (int j = 0; j < 3; ++j) {
                rms_fwd(p.cin3[j], nw[j], T, C, c.eps, xs + j * TC, s);
                p.xs3[j] = xs + j * TC;
            }
        }
        const int l = V.l;
        qgemm(Ly.wq, false, p.xs3[0], C, nullptr, T, q, HD, nullptr, 0.0f, s);
        lora_f(l, kLoraQ, p.xs3[0], C, q, HD);
        qgemm(Ly.wk, false, p.xs3[1], C, nullptr, T, k, KD, nullptr, 0.0f, s);
        lora_f(l, kLoraK, p.xs3[1], C, k, KD);
        qgemm(Ly.wv, false, p.xs3[2], C, nullptr, T, v, KD, nullptr, 0.0f, s);
        lora_f(l, kLoraV, p.xs3[2], C, v, KD);
        qgemm(Ly.wr, false, p.xs3[0], C, nullptr, T, r, HR, nullptr, 0.0f, s);
        qgemm(Ly.wg, false, p.xs3[0], C, nullptr, T, gate, HD, nullptr, 0.0f, s);
        qgemm(Ly.wsink, false, p.xs3[0], C, nullptr, T, sink, c.H, nullptr, 0.0f, s);
        if (!Ly.sliding) {
            qgemm(Ly.wkdyn, false, p.xs3[1], C, nullptr, T, kd, c.KV * 4, nullptr, 0.0f, s);
            qgemm(Ly.wvdyn, false, p.xs3[2], C, nullptr, T, vd, c.KV * 4, nullptr, 0.0f, s);
        }
        conv4_fwd(k, Ly.sc_k, Ly.sliding ? nullptr : kd, c.KV, T, KD, kc, s, seg_d);
        conv4_fwd(v, Ly.sc_v, Ly.sliding ? nullptr : vd, c.KV, T, KD, vc, s, seg_d);
        const float* tp = nullptr;
        if (!Ly.sliding) log_tau(T, 0, c.alpha, c.n_floor, tau, s, seg_d), tp = tau;
        l2clip_fwd(q, Ly.q_clip, T, c.H, c.D, c.qk_clip, tp, qc, s);
        l2clip_fwd(kc, nullptr, T, c.KV, c.D, c.qk_clip, nullptr, kcl, s);
        rms_fwd(vc, nullptr, T * c.KV, c.D, c.eps, vn, s);
        l2clip_fwd(r, Ly.r_clip, T, c.H, c.d_rel, c.rel_clip, tp, rc, s);
        attn_fwd(ashape(Ly), qc, kcl, vn, rc, sink, Ly.rel_proj, o_, ascr, o.q_chunk, s, alse);
        sig_gate_fwd(o_, gate, (size_t) T * HD, og, s);
        qgemm(Ly.wo, false, og, HD, nullptr, T, araw, C, nullptr, 0.0f, s);
        lora_f(l, kLoraO, og, HD, araw, C);
        conv4_fwd(araw, Ly.sc_attn, nullptr, 0, T, C, a, s, seg_d);
        if (p.boundary) MCU(cudaMemcpyAsync(rr, a, TC * 4, cudaMemcpyDeviceToDevice, s));
        else add(p.hin, a, TC, rr, s);
        {
            StatePtrs sb{};
            int n = 0;
            for (auto* b : p.bl) sb.p[n++] = b;
            if (p.boundary) sb.p[n++] = p.hin;
            sb.p[n++] = rr;
            attn_res_fwd(sb, n, Ly.ffn_res_score, 1, T, C, 1e-6f, m_in, s);
        }
        const float* mc = m_in;
        if (p.loop) {
            loop_gate_fwd(m_in, msg + 3 * TC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], T, C, c.rank, 1e-6f, m_c,
                          gsc, s);
            mc = m_c;
        }
        rms_fwd(mc, Ly.ffn_norm, T, C, c.eps, xf, s);
        moe_fwd(vi, Ly, recompute, st);
        lora_f(l, kLoraFFN, xf, C, moe, C);
        conv4_fwd(moe, Ly.sc_mlp, nullptr, 0, T, C, mm, s, seg_d);
        add(rr, mm, TC, out, s);
        if (!recompute) store(V.out);
    }

    // ---- a visit's backward (after its forward was recomputed): grad[V.out] -> the grads of its inputs
    void bwd_visit(int vi) {
        const Vis& V = vis[vi];
        const TLayer& Ly = M.L[V.l];
        const TConfig& c = M.c;
        const int C = c.C, l = V.l;
        Ptrs& p = P_;
        float* dout = grad[V.out];
        if (!dout) return;   // (nothing downstream depends on it)
        float* g_in = gacc(V.in);
        std::vector<float*> g_bl(V.blocks.size()), g_bank(V.bank.size());
        for (size_t i = 0; i < V.blocks.size(); ++i) g_bl[i] = gacc(V.blocks[i]);
        for (size_t i = 0; i < V.bank.size(); ++i) g_bank[i] = gacc(V.bank[i]);
        // out = rr + conv(moe): the stream's gradient, and the MoE's
        MCU(cudaMemcpyAsync(d_rr, dout, TC * 4, cudaMemcpyDeviceToDevice, s));
        conv4_bwd(moe, Ly.sc_mlp, nullptr, 0, T, C, dout, d_moe, false, nullptr, s, seg_d);
        moe_bwd(l, Ly);
        const float* mc = p.loop ? m_c : m_in;
        rms_bwd(mc, Ly.ffn_norm, d_xf, T, C, c.eps, d_mc, false, s);
        if (p.loop) {
            zero(d_min, TC, s);
            zero(d_msg, 4 * TC, s);
            loop_gate_bwd(m_in, msg + 3 * TC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], T, C, c.rank, 1e-6f,
                          d_mc, d_min, d_msg + 3 * TC, gsc, s);
        } else {
            MCU(cudaMemcpyAsync(d_min, d_mc, TC * 4, cudaMemcpyDeviceToDevice, s));
        }
        {   // m_in = attn_res(blocks [+ h_in] + rr)
            StatePtrs sb{};
            GradPtrs gb{};
            int n = 0;
            for (size_t i = 0; i < p.bl.size(); ++i) sb.p[n] = p.bl[i], gb.p[n++] = g_bl[i];
            if (p.boundary) sb.p[n] = p.hin, gb.p[n++] = g_in;
            sb.p[n] = rr, gb.p[n++] = d_rr;
            attn_res_bwd(sb, n, Ly.ffn_res_score, 1, T, C, 1e-6f, d_min, gb, s);
        }
        // rr = (boundary ? 0 : h_in) + conv(araw)
        if (!p.boundary && g_in) acc(d_rr, TC, g_in, s);
        conv4_bwd(araw, Ly.sc_attn, nullptr, 0, T, C, d_rr, d_araw, false, nullptr, s, seg_d);
        qgemm(Ly.wo, true, d_araw, C, nullptr, T, d_og, HD, nullptr, 0.0f, s);
        lora_b(l, kLoraO, og, HD, d_araw, C, d_og, HD);
        sig_gate_bwd(o_, gate, d_og, (size_t) T * HD, d_o, d_gate, s);
        attn_bwd(ashape(Ly), qc, kcl, vn, rc, sink, Ly.rel_proj, d_o, d_qc, d_kcl, d_vn, d_rc, d_sink, ascr, o.q_chunk,
                 s, alse);
        const float* tp = Ly.sliding ? nullptr : tau;
        l2clip_bwd(q, Ly.q_clip, d_qc, T, c.H, c.D, c.qk_clip, tp, d_q, false, s);
        l2clip_bwd(kc, nullptr, d_kcl, T, c.KV, c.D, c.qk_clip, nullptr, d_kc, false, s);
        rms_bwd(vc, nullptr, d_vn, T * c.KV, c.D, c.eps, d_vc, false, s);
        l2clip_bwd(r, Ly.r_clip, d_rc, T, c.H, c.d_rel, c.rel_clip, tp, d_r, false, s);
        conv4_bwd(k, Ly.sc_k, Ly.sliding ? nullptr : kd, c.KV, T, KD, d_kc, d_k, false, d_kd, s, seg_d);
        conv4_bwd(v, Ly.sc_v, Ly.sliding ? nullptr : vd, c.KV, T, KD, d_vc, d_v, false, d_vd, s, seg_d);
        // the projections' data gradients into the normed inputs
        float* dx0 = d_xs;
        float* dx1 = p.one ? d_xs : d_xs + TC;
        float* dx2 = p.one ? d_xs : d_xs + 2 * TC;
        qgemm(Ly.wq, true, d_q, HD, nullptr, T, dx0, C, nullptr, 0.0f, s);
        lora_b(l, kLoraQ, p.xs3[0], C, d_q, HD, dx0, C);
        qgemm(Ly.wr, true, d_r, HR, nullptr, T, dx0, C, nullptr, 1.0f, s);
        qgemm(Ly.wg, true, d_gate, HD, nullptr, T, dx0, C, nullptr, 1.0f, s);
        qgemm(Ly.wsink, true, d_sink, c.H, nullptr, T, dx0, C, nullptr, 1.0f, s);
        qgemm(Ly.wk, true, d_k, KD, nullptr, T, dx1, C, nullptr, p.one ? 1.0f : 0.0f, s);
        lora_b(l, kLoraK, p.xs3[1], C, d_k, KD, dx1, C);
        qgemm(Ly.wv, true, d_v, KD, nullptr, T, dx2, C, nullptr, p.one ? 1.0f : 0.0f, s);
        lora_b(l, kLoraV, p.xs3[2], C, d_v, KD, dx2, C);
        if (!Ly.sliding) {
            qgemm(Ly.wkdyn, true, d_kd, c.KV * 4, nullptr, T, dx1, C, nullptr, 1.0f, s);
            qgemm(Ly.wvdyn, true, d_vd, c.KV * 4, nullptr, T, dx2, C, nullptr, 1.0f, s);
        }
        // the input norms, the message gates, the attention residual
        const int nx = p.one ? 1 : 3;
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        for (int j = 0; j < nx; ++j) rms_bwd(p.cin3[j], nw[j], d_xs + j * TC, T, C, c.eps, d_cin + j * TC, false, s);
        // d_ins: by the attention residual's queries (1 or 3); at layer 0 all go to h_in
        const int nq = V.l == 0 ? 1 : Ly.n_res_q;
        if (p.loop) {
            zero(d_ins, (size_t) nq * TC, s);
            for (int j = 0; j < 3; ++j)
                loop_gate_bwd(p.in3[j], msg + j * TC, Ly.lp_down[j], Ly.lp_forget[j], Ly.lp_gain[j], T, C, c.rank,
                              1e-6f, d_cin + j * TC, d_ins + (size_t) (nq == 3 ? j : 0) * TC, d_msg + j * TC, gsc, s);
        } else if (nq == 3) {
            MCU(cudaMemcpyAsync(d_ins, d_cin, 3 * TC * 4, cudaMemcpyDeviceToDevice, s));
        } else {
            MCU(cudaMemcpyAsync(d_ins, d_cin, TC * 4, cudaMemcpyDeviceToDevice, s));
            for (int j = 1; j < nx; ++j) acc(d_cin + j * TC, TC, d_ins, s);
        }
        if (V.l == 0) {
            if (g_in) acc(d_ins, TC, g_in, s);
        } else {
            StatePtrs sb{};
            GradPtrs gb{};
            int n = 0;
            for (size_t i = 0; i < p.bl.size(); ++i) sb.p[n] = p.bl[i], gb.p[n++] = g_bl[i];
            sb.p[n] = p.hin, gb.p[n++] = g_in;
            attn_res_bwd(sb, n, Ly.res_score, nq, T, C, 1e-6f, d_ins, gb, s);
        }
        if (p.loop) {   // the messages from the pass before's bank
            StatePtrs sb{};
            GradPtrs gb{};
            for (size_t i = 0; i < p.bank.size(); ++i) sb.p[i] = p.bank[i], gb.p[i] = g_bank[i];
            attn_res_bwd(sb, (int) p.bank.size(), Ly.lp_query, 2, T, C, 1e-6f, d_msg, gb, s);
            attn_res_bwd(sb, (int) p.bank.size(), Ly.lp_query + 2 * C, 2, T, C, 1e-6f, d_msg + 2 * TC, gb, s);
        }
        gdrop(V.out);
    }

    // ---- the head and the loss
    float head(const int* target, const float* wt_h, bool backward) {
        const TConfig& c = M.c;
        const int C = c.C;
        std::vector<int> ids = fin_blocks;
        ids.push_back(fin);
        auto ptr = fetch(ids);
        StatePtrs sb{};
        for (size_t i = 0; i < ptr.size(); ++i) sb.p[i] = ptr[i];
        attn_res_fwd(sb, (int) ptr.size(), M.out_res_score, 1, T, C, 1e-6f, xr, s);
        rms_fwd(xr, M.out_norm, T, C, c.eps, xo, s);
        std::vector<int> rows_h, tgt_h;
        std::vector<float> wt_v;
        for (int t = 0; t < T; ++t)
            if (target[t] >= 0 && target[t] < c.n_vocab && wt_h[t] != 0.0f)
                rows_h.push_back(t), tgt_h.push_back(target[t]), wt_v.push_back(wt_h[t]);
        const int R = (int) rows_h.size();
        if (!R) return 0.0f;
        MCU(cudaMemcpyAsync(hrows, rows_h.data(), (size_t) R * 4, cudaMemcpyHostToDevice, s));
        MCU(cudaMemcpyAsync(htgt, tgt_h.data(), (size_t) R * 4, cudaMemcpyHostToDevice, s));
        MCU(cudaMemcpyAsync(hwt, wt_v.data(), (size_t) R * 4, cudaMemcpyHostToDevice, s));
        fill_kernel<<<nb(R), 256, 0, s>>>(hm, R, -INFINITY);
        zero(hs, R, s);
        zero(htl, R, s);
        const int Rc = std::min(T, o.head_rows), Vc = o.head_vocab;
        for (int r0 = 0; r0 < R; r0 += Rc) {
            const int rn = std::min(Rc, R - r0);
            for (int v0 = 0; v0 < c.n_vocab; v0 += Vc) {
                const int nv = std::min(Vc, c.n_vocab - v0);
                qgemm(rows(M.out_w, v0, nv), false, xo, C, hrows + r0, rn, zbuf, nv, nullptr, 0.0f, s);
                ce_chunk_stats(zbuf, rn, nv, v0, c.n_vocab, c.logit_cap, htgt + r0, hm + r0, hs + r0, htl + r0, s);
            }
        }
        ce_loss(hm, hs, htl, hwt, R, loss_d, s);
        float loss = 0.0f;
        MCU(cudaMemcpyAsync(&loss, loss_d, 4, cudaMemcpyDeviceToHost, s));
        MCU(cudaStreamSynchronize(s));
        if (!backward) return loss;
        zero(dxoc, (size_t) R * C, s);
        for (int r0 = 0; r0 < R; r0 += Rc) {
            const int rn = std::min(Rc, R - r0);
            for (int v0 = 0; v0 < c.n_vocab; v0 += Vc) {
                const int nv = std::min(Vc, c.n_vocab - v0);
                const QMat Wc = rows(M.out_w, v0, nv);
                qgemm(Wc, false, xo, C, hrows + r0, rn, zbuf, nv, nullptr, 0.0f, s);
                ce_chunk_grad(zbuf, rn, nv, v0, c.n_vocab, c.logit_cap, htgt + r0, hm + r0, hs + r0, hwt + r0, s);
                qgemm(Wc, true, zbuf, nv, nullptr, rn, dxoc + (size_t) r0 * C, C, nullptr, 1.0f, s);
            }
        }
        zero(d_xo, TC, s);
        scatter_rows_kernel<<<nb((size_t) R * C), 256, 0, s>>>(dxoc, hrows, R, C, d_xo);
        rms_bwd(xr, M.out_norm, d_xo, T, C, c.eps, d_xr, false, s);
        GradPtrs gb{};
        for (size_t i = 0; i < ids.size(); ++i) gb.p[i] = gacc(ids[i]);
        ptr = fetch(ids);   // (gacc does not move them, but be safe)
        for (size_t i = 0; i < ptr.size(); ++i) sb.p[i] = ptr[i];
        attn_res_bwd(sb, (int) ptr.size(), M.out_res_score, 1, T, C, 1e-6f, d_xr, gb, s);
        return loss;
    }

    int n_checks = 0;
    void check_cancel() {
        if (o.cancel && o.cancel->load(std::memory_order_relaxed)) throw Preempted("ik2_train: preempted");
        if (o.cancel_at >= 0 && n_checks++ == o.cancel_at) o.cancel_at = -1, throw Preempted("ik2_train: preempted");
    }
    float run(const float* h0, const int* target, const float* wt_h, bool backward, TrainStats& st) {
        n_checks = 0;
        try {
            return run_(h0, target, wt_h, backward, st);
        } catch (const Preempted&) {
            MCU(cudaStreamSynchronize(s));   // (the visit in flight finishes; its gradients dropped with the rest)
            for (int i = 0; i < n_nodes; ++i) gdrop(i);
            throw;
        }
    }
    float run_(const float* h0, const int* target, const float* wt_h, bool backward, TrainStats& st) {
        st.pick_mismatch = 0;
        double t0 = now_s();
        {
            auto p0 = fetch({}, 0);
            MCU(cudaMemcpyAsync(p0.back(), h0, TC * 4, cudaMemcpyDeviceToDevice, s));
            store(0);
        }
        for (size_t vi = 0; vi < vis.size(); ++vi) check_cancel(), fwd_visit((int) vi, false, st);
        check_cancel();
        MCU(cudaStreamSynchronize(s));
        double t1 = now_s();
        st.t_fwd = t1 - t0;
        const float loss = head(target, wt_h, backward);
        MCU(cudaStreamSynchronize(s));
        double t2 = now_s();
        st.t_head = t2 - t1;
        if (backward) {
            for (int vi = (int) vis.size() - 1; vi >= 0; --vi) {
                if (!grad[vis[vi].out]) continue;
                check_cancel();
                fwd_visit(vi, true, st);
                bwd_visit(vi);
            }
            for (int i = 0; i < n_nodes; ++i) gdrop(i);
            MCU(cudaStreamSynchronize(s));
        }
        st.t_bwd = now_s() - t2;
        st.vram_work = work_bytes, st.vram_ckpt = ckpt_bytes;
        return loss;
    }
};

void pinned_trim() {
    std::lock_guard<std::mutex> lk(g_pin_m);
    for (auto& kv : g_pin_free) cudaFreeHost(kv.second);
    g_pin_free.clear();
}

Trainer::Trainer(const TModel& M, const LoraCfg& lc, const TrainOpts& o, cudaStream_t s)
    : p_(new Impl(M, lc, o, s)) {}
Trainer::~Trainer() = default;
float* Trainer::params() { return p_->P; }
float* Trainer::grads() { return p_->G; }
size_t Trainer::n_params() const { return p_->np; }
long Trainer::off_A(int l, int si) const { return p_->site[l][si].a; }
long Trainer::off_B(int l, int si) const { return p_->site[l][si].b; }
int Trainer::site_in(int si) const { return p_->site_in[si]; }
int Trainer::site_out(int si) const { return p_->site_out[si]; }
const float* Trainer::final_hidden() const { return p_->xo; }
void Trainer::cancel_at(int n) { p_->o.cancel_at = n; }
float* Trainer::adam_m() { return p_->Mo; }
float* Trainer::adam_v() { return p_->Vo; }
int& Trainer::adam_t() { return p_->t_step; }
void Trainer::init_A_svd(int iters) {
    Impl& I = *p_;
    const TConfig& c = I.M.c;
    const int r = I.lc.rank;
    int mx = 0;
    for (int si = 0; si < kLoraO + 1; ++si) mx = std::max({mx, I.site_in[si], I.site_out[si]});
    float *X = nullptr, *Y = nullptr;
    MCU(cudaMalloc(&X, (size_t) r * mx * 4));
    MCU(cudaMalloc(&Y, (size_t) r * mx * 4));
    std::vector<float> hx;
    std::vector<double> d;
    for (int l = 0; l < c.n_layer; ++l)
        for (int si = 0; si <= kLoraO; ++si) {
            const long a = I.site[l][si].a;
            if (a < 0) continue;
            const TLayer& Ly = I.M.L[l];
            const QMat& W = si == kLoraQ ? Ly.wq : si == kLoraK ? Ly.wk : si == kLoraV ? Ly.wv : Ly.wo;
            const int in = I.site_in[si], out = I.site_out[si];
            hx.resize((size_t) r * in);
            MCU(cudaMemcpy(hx.data(), I.P + a, hx.size() * 4, cudaMemcpyDeviceToHost));   // (the random start)
            for (int it = 0; it < iters; ++it) {
                MCU(cudaMemcpy(X, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
                qgemm(W, false, X, in, nullptr, r, Y, out, nullptr, 0.0f, I.s);   // Y = X W^T [r][out]
                qgemm(W, true, Y, out, nullptr, r, X, in, nullptr, 0.0f, I.s);    // X = Y W   [r][in]
                MCU(cudaMemcpyAsync(hx.data(), X, hx.size() * 4, cudaMemcpyDeviceToHost, I.s));
                MCU(cudaStreamSynchronize(I.s));
                // rows orthonormal (modified Gram-Schmidt, double)
                d.assign(hx.begin(), hx.end());
                for (int i = 0; i < r; ++i) {
                    double* xi = d.data() + (size_t) i * in;
                    for (int j = 0; j < i; ++j) {
                        const double* xj = d.data() + (size_t) j * in;
                        double dot = 0;
                        for (int k = 0; k < in; ++k) dot += xi[k] * xj[k];
                        for (int k = 0; k < in; ++k) xi[k] -= dot * xj[k];
                    }
                    double nn = 0;
                    for (int k = 0; k < in; ++k) nn += xi[k] * xi[k];
                    nn = nn > 0 ? 1.0 / std::sqrt(nn) : 0.0;
                    for (int k = 0; k < in; ++k) xi[k] *= nn;
                }
                for (size_t k = 0; k < hx.size(); ++k) hx[k] = (float) d[k];
            }
            MCU(cudaMemcpy(I.P + a, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        }
    cudaFree(X), cudaFree(Y);
}
void Trainer::set_segments(const int* start) {
    Impl& I = *p_;
    if (!start) {
        I.seg_d = nullptr;
        return;
    }
    if (!I.seg_buf) I.seg_buf = I.A<int>(I.T);
    MCU(cudaMemcpyAsync(I.seg_buf, start, (size_t) I.T * 4, cudaMemcpyHostToDevice, I.s));
    MCU(cudaStreamSynchronize(I.s));
    I.seg_d = I.seg_buf;
}
float Trainer::run(const float* h0, const int* target, const float* wt, bool backward) {
    return p_->run(h0, target, wt, backward, st_);
}
void Trainer::zero_grad() {
    if (p_->np) zero(p_->G, p_->np, p_->s);
}
void Trainer::step(const AdamCfg& a) {
    Impl& I = *p_;
    if (!I.np) return;
    sum_sq(I.G, I.np, I.sq, I.s);
    adamw(I.P, I.G, I.Mo, I.Vo, I.np, a.lr, a.b1, a.b2, a.eps, a.wd, ++I.t_step, I.sq, a.max_norm, I.mask, I.s);
    float sq = 0.0f;
    MCU(cudaMemcpyAsync(&sq, I.sq, 4, cudaMemcpyDeviceToHost, I.s));
    MCU(cudaStreamSynchronize(I.s));
    st_.grad_norm = std::sqrt(sq);
}

}   // namespace ik2::train
