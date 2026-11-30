// tests/ik2_train/ik2_train_capi.cu - a C ABI over src/ik2/train for the Python tests (ctypes): device memory, every
// op's forward and backward, and a Trainer over a model whose weights the test builds.  Test-only: maya-ik2 does not
// link it.  Pointers cross as integers (device addresses); host arrays as host pointers.
#include <limits>
#include "ik2_train.cuh"
#include "ik2_train_model.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ik2::train;

#define CCU(x)                                                                                                         \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "ik2_train_capi: CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);  \
            std::abort();                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {
template <class T> T* P(unsigned long long a) { return reinterpret_cast<T*>(a); }
QMat qm(int type, unsigned long long p, unsigned long long d, int N, int K) {
    QMat m;
    m.type = type, m.p = P<void>(p), m.d = P<uint16_t>(d), m.N = N, m.K = K;
    return m;
}
float* scratch(size_t n) {
    static float* p = nullptr;
    static size_t cap = 0;
    if (n > cap) {
        if (p) CCU(cudaFree(p));
        CCU(cudaMalloc(&p, n * 4));
        cap = n;
    }
    return p;
}
}   // namespace

extern "C" {

unsigned long long ik2t_malloc(unsigned long long bytes) {
    void* p = nullptr;
    CCU(cudaMalloc(&p, bytes ? bytes : 4));
    CCU(cudaMemset(p, 0, bytes ? bytes : 4));
    return (unsigned long long) p;
}
void ik2t_free(unsigned long long p) { CCU(cudaFree(P<void>(p))); }
void ik2t_h2d(unsigned long long d, const void* h, unsigned long long n) {
    CCU(cudaMemcpy(P<void>(d), h, n, cudaMemcpyHostToDevice));
}
void ik2t_d2h(void* h, unsigned long long d, unsigned long long n) {
    CCU(cudaMemcpy(h, P<void>(d), n, cudaMemcpyDeviceToHost));
}
void ik2t_sync() { CCU(cudaDeviceSynchronize()); }
void ik2t_mem(unsigned long long* fr, unsigned long long* tot) {
    size_t f = 0, t = 0;
    CCU(cudaMemGetInfo(&f, &t));
    *fr = f, *tot = t;
}

// ---- ops
void ik2t_set_gemm(int m) { set_qgemm_mode(m); }
void ik2t_qgemm(int type, unsigned long long p, unsigned long long d, int N, int K, int trans, unsigned long long A,
                int lda, unsigned long long arow, int M, unsigned long long C, int ldc, unsigned long long alpha,
                float beta) {
    qgemm(qm(type, p, d, N, K), trans != 0, P<float>(A), lda, P<int>(arow), M, P<float>(C), ldc, P<float>(alpha),
          beta, nullptr);
}
void ik2t_qgemm_grouped(int type, int N, int K, int trans, unsigned long long base, unsigned long long tg,
                        unsigned long long t0, unsigned long long t1, int n_tiles, unsigned long long A, int lda,
                        unsigned long long arow, unsigned long long C, int ldc, unsigned long long alpha, float beta) {
    std::vector<int> g(n_tiles), a0(n_tiles), a1(n_tiles), tx;   // (the tiles on the host too, for the fast path)
    cudaMemcpy(g.data(), P<int>(tg), n_tiles * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(a0.data(), P<int>(t0), n_tiles * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(a1.data(), P<int>(t1), n_tiles * 4, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n_tiles; ++i) tx.push_back(g[i]), tx.push_back(a0[i]), tx.push_back(a1[i]);
    qgemm_grouped_h(qm(type, 0, 0, N, K), trans != 0, P<const uint8_t* const>(base), P<int>(tg), P<int>(t0), P<int>(t1),
                    tx, P<float>(A), lda, P<int>(arow), P<float>(C), ldc, P<float>(alpha), beta, nullptr);
}
void ik2t_rms_fwd(unsigned long long x, unsigned long long w, int rows, int D, float eps, unsigned long long y) {
    rms_fwd(P<float>(x), P<float>(w), rows, D, eps, P<float>(y), nullptr);
}
void ik2t_rms_bwd(unsigned long long x, unsigned long long w, unsigned long long dy, int rows, int D, float eps,
                  unsigned long long dx, int accum) {
    rms_bwd(P<float>(x), P<float>(w), P<float>(dy), rows, D, eps, P<float>(dx), accum != 0, nullptr);
}
void ik2t_l2clip_fwd(unsigned long long x, unsigned long long sc, int rows, int G, int D, float th,
                     unsigned long long tau, unsigned long long y) {
    l2clip_fwd(P<float>(x), P<float>(sc), rows, G, D, th, P<float>(tau), P<float>(y), nullptr);
}
void ik2t_l2clip_bwd(unsigned long long x, unsigned long long sc, unsigned long long dy, int rows, int G, int D,
                     float th, unsigned long long tau, unsigned long long dx) {
    l2clip_bwd(P<float>(x), P<float>(sc), P<float>(dy), rows, G, D, th, P<float>(tau), P<float>(dx), false, nullptr);
}
void ik2t_log_tau(int T, int pos0, float alpha, float n_floor, unsigned long long tau) {
    log_tau(T, pos0, alpha, n_floor, P<float>(tau), nullptr);
}
void ik2t_conv4_fwd(unsigned long long x, unsigned long long w, unsigned long long dyn, int heads, int T, int C,
                    unsigned long long y) {
    conv4_fwd(P<float>(x), P<float>(w), P<float>(dyn), heads, T, C, P<float>(y), nullptr);
}
void ik2t_conv4_bwd(unsigned long long x, unsigned long long w, unsigned long long dyn, int heads, int T, int C,
                    unsigned long long dy, unsigned long long dx, unsigned long long ddyn) {
    conv4_bwd(P<float>(x), P<float>(w), P<float>(dyn), heads, T, C, P<float>(dy), P<float>(dx), false, P<float>(ddyn),
              nullptr);
}
void ik2t_attn_res_fwd(const unsigned long long* st, int n, unsigned long long q, int nq, int T, int C, float eps,
                       unsigned long long out) {
    StatePtrs s{};
    for (int i = 0; i < n; ++i) s.p[i] = P<float>(st[i]);
    attn_res_fwd(s, n, P<float>(q), nq, T, C, eps, P<float>(out), nullptr);
}
void ik2t_attn_res_bwd(const unsigned long long* st, int n, unsigned long long q, int nq, int T, int C, float eps,
                       unsigned long long dout, const unsigned long long* gr) {
    StatePtrs s{};
    GradPtrs g{};
    for (int i = 0; i < n; ++i) s.p[i] = P<float>(st[i]), g.p[i] = P<float>(gr[i]);
    attn_res_bwd(s, n, P<float>(q), nq, T, C, eps, P<float>(dout), g, nullptr);
}
void ik2t_sig_gate_fwd(unsigned long long o, unsigned long long g, unsigned long long n, unsigned long long y) {
    sig_gate_fwd(P<float>(o), P<float>(g), n, P<float>(y), nullptr);
}
void ik2t_sig_gate_bwd(unsigned long long o, unsigned long long g, unsigned long long dy, unsigned long long n,
                       unsigned long long d_o, unsigned long long dg) {
    sig_gate_bwd(P<float>(o), P<float>(g), P<float>(dy), n, P<float>(d_o), P<float>(dg), nullptr);
}
void ik2t_loop_gate_fwd(unsigned long long x, unsigned long long m, unsigned long long D, unsigned long long F,
                        unsigned long long G, int T, int C, int R, float eps, unsigned long long y) {
    loop_gate_fwd(P<float>(x), P<float>(m), P<float>(D), P<float>(F), P<float>(G), T, C, R, eps, P<float>(y),
                  scratch(loop_gate_scratch(T, C, R)), nullptr);
}
void ik2t_loop_gate_bwd(unsigned long long x, unsigned long long m, unsigned long long D, unsigned long long F,
                        unsigned long long G, int T, int C, int R, float eps, unsigned long long dy,
                        unsigned long long dx, unsigned long long dm) {
    loop_gate_bwd(P<float>(x), P<float>(m), P<float>(D), P<float>(F), P<float>(G), T, C, R, eps, P<float>(dy),
                  P<float>(dx), P<float>(dm), scratch(loop_gate_scratch(T, C, R)), nullptr);
}
// the fused attention's log-sum-exp between ik2t_attn_fwd and ik2t_attn_bwd (same shapes)
float* attn_lse(int T, int H) {
    static float* p = nullptr;
    static size_t n = 0;
    if ((size_t) T * H > n) {
        if (p) cudaFree(p);
        n = (size_t) T * H;
        cudaMalloc(&p, n * 4);
    }
    return p;
}
void ik2t_attn_fwd(int T, int H, int KV, int D, int d_rel, int extent, int window, float qk_scale, int q_chunk,
                   unsigned long long q, unsigned long long k, unsigned long long v, unsigned long long r,
                   unsigned long long sink, unsigned long long proj, unsigned long long o) {
    const AttnShape a{T, H, KV, D, d_rel, extent, window, qk_scale};
    attn_fwd(a, P<float>(q), P<float>(k), P<float>(v), P<float>(r), P<float>(sink), P<float>(proj), P<float>(o),
             scratch(attn_scratch(a, q_chunk)), q_chunk, nullptr, attn_lse(T, H));
}
void ik2t_attn_bwd(int T, int H, int KV, int D, int d_rel, int extent, int window, float qk_scale, int q_chunk,
                   unsigned long long q, unsigned long long k, unsigned long long v, unsigned long long r,
                   unsigned long long sink, unsigned long long proj, unsigned long long dout, unsigned long long dq,
                   unsigned long long dk, unsigned long long dv, unsigned long long dr, unsigned long long dsink) {
    const AttnShape a{T, H, KV, D, d_rel, extent, window, qk_scale};
    attn_bwd(a, P<float>(q), P<float>(k), P<float>(v), P<float>(r), P<float>(sink), P<float>(proj), P<float>(dout),
             P<float>(dq), P<float>(dk), P<float>(dv), P<float>(dr), P<float>(dsink), scratch(attn_scratch(a, q_chunk)),
             q_chunk, nullptr, attn_lse(T, H));
}
void ik2t_route_fwd(unsigned long long logits, unsigned long long bias, int T, int E, int K, float scale,
                    unsigned long long top, unsigned long long w) {
    route_fwd(P<float>(logits), P<float>(bias), T, E, K, scale, P<int>(top), P<float>(w), nullptr);
}
void ik2t_route_bwd(unsigned long long logits, unsigned long long top, int T, int E, int K, float scale,
                    unsigned long long dw, unsigned long long dl) {
    route_bwd(P<float>(logits), P<int>(top), T, E, K, scale, P<float>(dw), P<float>(dl), nullptr);
}
void ik2t_swiglu_fwd(unsigned long long gu, int n, int F, unsigned long long sg, unsigned long long su, float gcap,
                     float ucap, unsigned long long h) {
    swiglu_fwd(P<float>(gu), n, F, P<float>(sg), P<float>(su), gcap, ucap, P<float>(h), nullptr);
}
void ik2t_swiglu_bwd(unsigned long long gu, int n, int F, unsigned long long sg, unsigned long long su, float gcap,
                     float ucap, unsigned long long dh, unsigned long long dgu) {
    swiglu_bwd(P<float>(gu), n, F, P<float>(sg), P<float>(su), gcap, ucap, P<float>(dh), P<float>(dgu), nullptr);
}
void ik2t_lora_fwd(unsigned long long x, int T, int in, int out, int r, unsigned long long A, unsigned long long B,
                   float s, unsigned long long u, unsigned long long y) {
    lora_fwd(P<float>(x), in, T, in, out, r, P<float>(A), P<float>(B), s, P<float>(u), P<float>(y), out, nullptr);
}
void ik2t_lora_bwd(unsigned long long x, int T, int in, int out, int r, unsigned long long A, unsigned long long B,
                   float s, unsigned long long u, unsigned long long dy, unsigned long long dA, unsigned long long dB,
                   unsigned long long dx, unsigned long long du) {
    lora_bwd(P<float>(x), in, T, in, out, r, P<float>(A), P<float>(B), s, P<float>(u), P<float>(dy), out, P<float>(dA),
             P<float>(dB), P<float>(dx), in, P<float>(du), nullptr);
}
void ik2t_adamw(unsigned long long p, unsigned long long g, unsigned long long m, unsigned long long v,
                unsigned long long n, float lr, float b1, float b2, float eps, float wd, int t, float max_norm,
                unsigned long long sq_out) {
    sum_sq(P<float>(g), n, P<float>(sq_out), nullptr);
    adamw(P<float>(p), P<float>(g), P<float>(m), P<float>(v), n, lr, b1, b2, eps, wd, t, P<float>(sq_out), max_norm,
          nullptr, nullptr);
}
/// the chunked head: x [R][C] rows (all with targets), W [n_rows][C]; loss and dx [R][C]
float ik2t_head(int type, unsigned long long Wp, unsigned long long Wd, int n_rows, int C, unsigned long long x, int R,
                unsigned long long target, unsigned long long wt, int n_vocab, float cap, int Vc,
                unsigned long long dx) {
    QMat W = qm(type, Wp, Wd, n_rows, C);
    float* z = scratch((size_t) R * Vc + 3 * R + 1);
    float *m = z + (size_t) R * Vc, *s = m + R, *tl = s + R, *loss_d = tl + R;
    std::vector<float> minf(R, -INFINITY);
    CCU(cudaMemcpy(m, minf.data(), R * 4, cudaMemcpyHostToDevice));
    CCU(cudaMemset(s, 0, R * 4));
    CCU(cudaMemset(tl, 0, R * 4));
    for (int v0 = 0; v0 < n_vocab; v0 += Vc) {
        const int nv = std::min(Vc, n_vocab - v0);
        qgemm(rows(W, v0, nv), false, P<float>(x), C, nullptr, R, z, nv, nullptr, 0.0f, nullptr);
        ce_chunk_stats(z, R, nv, v0, n_vocab, cap, P<int>(target), m, s, tl, nullptr);
    }
    ce_loss(m, s, tl, P<float>(wt), R, loss_d, nullptr);
    float loss;
    CCU(cudaMemcpy(&loss, loss_d, 4, cudaMemcpyDeviceToHost));
    CCU(cudaMemset(P<void>(dx), 0, (size_t) R * C * 4));
    for (int v0 = 0; v0 < n_vocab; v0 += Vc) {
        const int nv = std::min(Vc, n_vocab - v0);
        qgemm(rows(W, v0, nv), false, P<float>(x), C, nullptr, R, z, nv, nullptr, 0.0f, nullptr);
        ce_chunk_grad(z, R, nv, v0, n_vocab, cap, P<int>(target), m, s, P<float>(wt), nullptr);
        qgemm(rows(W, v0, nv), true, z, nv, nullptr, R, P<float>(dx), C, nullptr, 1.0f, nullptr);
    }
    CCU(cudaDeviceSynchronize());
    return loss;
}
float ik2t_qvalue_host(int type, const void* p, const void* d, int N, int K, int n, int k) {
    QMat m;
    m.type = type, m.p = p, m.d = (const uint16_t*) d, m.N = N, m.K = K;
    return qvalue_host(m, n, k);
}

// ---- a model and its Trainer
struct CModel {
    TModel M;
};
void* ik2t_model_new(const int* ci, const float* cf, const unsigned char* sliding) {
    auto* h = new CModel;
    TConfig& c = h->M.c;
    int i = 0;
    c.n_layer = ci[i++], c.C = ci[i++], c.H = ci[i++], c.KV = ci[i++], c.D = ci[i++], c.E = ci[i++], c.K = ci[i++];
    c.F = ci[i++], c.window = ci[i++], c.d_rel = ci[i++], c.extent = ci[i++], c.extent_swa = ci[i++];
    c.block = ci[i++], c.n_vocab = ci[i++], c.n_rows = ci[i++], c.n_pass = ci[i++], c.core0 = ci[i++];
    c.core1 = ci[i++], c.rank = ci[i++];
    int j = 0;
    c.eps = cf[j++], c.route_scale = cf[j++], c.qk_clip = cf[j++], c.rel_clip = cf[j++], c.alpha = cf[j++];
    c.n_floor = cf[j++], c.gate_cap = cf[j++], c.up_cap = cf[j++], c.logit_cap = cf[j++];
    c.sliding.assign(sliding, sliding + c.n_layer);
    h->M.L.resize(c.n_layer);
    for (int l = 0; l < c.n_layer; ++l) h->M.L[l].sliding = c.sliding[l];
    return h;
}
void ik2t_model_free(void* h) { delete (CModel*) h; }
void ik2t_model_mat(void* hp, int l, const char* name, int type, unsigned long long p, unsigned long long d, int N,
                    int K) {
    auto* h = (CModel*) hp;
    const QMat m = qm(type, p, d, N, K);
    const std::string n = name;
    if (l < 0) {
        if (n == "out_w") h->M.out_w = m;
        else std::fprintf(stderr, "unknown mat %s\n", name), std::abort();
        return;
    }
    TLayer& L = h->M.L[l];
    QMat* t = n == "wq" ? &L.wq : n == "wk" ? &L.wk : n == "wv" ? &L.wv : n == "wr" ? &L.wr : n == "wg" ? &L.wg
            : n == "wo" ? &L.wo : n == "wsink" ? &L.wsink : n == "wkdyn" ? &L.wkdyn : n == "wvdyn" ? &L.wvdyn
            : n == "wrouter" ? &L.wrouter : nullptr;
    if (!t) std::fprintf(stderr, "unknown mat %s\n", name), std::abort();
    *t = m;
}
void ik2t_model_vec(void* hp, int l, const char* name, unsigned long long p) {
    auto* h = (CModel*) hp;
    const std::string n = name;
    const float* v = P<float>(p);
    if (l < 0) {
        if (n == "out_norm") h->M.out_norm = v;
        else if (n == "out_res_score") h->M.out_res_score = v;
        else std::fprintf(stderr, "unknown vec %s\n", name), std::abort();
        return;
    }
    TLayer& L = h->M.L[l];
    if (n == "attn_norm") L.attn_norm = v;
    else if (n == "q_in_norm") L.q_in_norm = v;
    else if (n == "k_in_norm") L.k_in_norm = v;
    else if (n == "v_in_norm") L.v_in_norm = v;
    else if (n == "ffn_norm") L.ffn_norm = v;
    else if (n == "q_clip") L.q_clip = v;
    else if (n == "r_clip") L.r_clip = v;
    else if (n == "rel_proj") L.rel_proj = v;
    else if (n == "res_score") L.res_score = v;
    else if (n == "ffn_res_score") L.ffn_res_score = v;
    else if (n == "sc_k") L.sc_k = v;
    else if (n == "sc_v") L.sc_v = v;
    else if (n == "sc_attn") L.sc_attn = v;
    else if (n == "sc_mlp") L.sc_mlp = v;
    else if (n == "probs_b") L.probs_b = v;
    else if (n == "lp_query") L.lp_query = v;
    else if (n.rfind("lp_down", 0) == 0) L.lp_down[n[7] - '0'] = v;
    else if (n.rfind("lp_forget", 0) == 0) L.lp_forget[n[9] - '0'] = v;
    else if (n.rfind("lp_gain", 0) == 0) L.lp_gain[n[7] - '0'] = v;
    else std::fprintf(stderr, "unknown vec %s\n", name), std::abort();
}
void ik2t_model_layer(void* hp, int l, int n_res_q, int ty_gu, int ty_dn, unsigned long long gu_base,
                      unsigned long long dn_base, const float* sg, const float* su, const float* sd) {
    auto* h = (CModel*) hp;
    TLayer& L = h->M.L[l];
    const int E = h->M.c.E;
    L.n_res_q = n_res_q, L.ty_gu = ty_gu, L.ty_dn = ty_dn;
    L.gu_base = P<const uint8_t* const>(gu_base), L.dn_base = P<const uint8_t* const>(dn_base);
    L.sg = sg ? std::vector<float>(sg, sg + E) : std::vector<float>();
    L.su = su ? std::vector<float>(su, su + E) : std::vector<float>();
    L.sd = sd ? std::vector<float>(sd, sd + E) : std::vector<float>();
}
void* ik2t_trainer_new(void* hp, int rank, float alpha, int site_mask, int train_A, int T, int q_chunk,
                       int slot_chunk, int head_rows, int head_vocab, int ckpt_host, int ckpt_pool) {
    auto* h = (CModel*) hp;
    LoraCfg lc;
    lc.rank = rank, lc.alpha = alpha, lc.train_A = train_A != 0;
    for (int i = 0; i < kLoraSites; ++i) lc.site[i] = (site_mask >> i) & 1;
    TrainOpts o;
    o.T = T, o.q_chunk = q_chunk, o.slot_chunk = slot_chunk, o.head_rows = head_rows, o.head_vocab = head_vocab;
    o.ckpt_host = ckpt_host != 0, o.ckpt_pool = ckpt_pool;
    return new Trainer(h->M, lc, o);
}
void ik2t_trainer_free(void* t) { delete (Trainer*) t; }
unsigned long long ik2t_trainer_params(void* t) { return (unsigned long long) ((Trainer*) t)->params(); }
unsigned long long ik2t_trainer_grads(void* t) { return (unsigned long long) ((Trainer*) t)->grads(); }
unsigned long long ik2t_trainer_n(void* t) { return ((Trainer*) t)->n_params(); }
long ik2t_trainer_off(void* t, int l, int site, int b) {
    return b ? ((Trainer*) t)->off_B(l, site) : ((Trainer*) t)->off_A(l, site);
}
float ik2t_trainer_run(void* t, unsigned long long h0, const int* target, const float* wt, int backward) {
    try {
        return ((Trainer*) t)->run(P<float>(h0), target, wt, backward != 0);
    } catch (const ik2::train::Preempted&) {
        return std::numeric_limits<float>::quiet_NaN();
    }
}
void ik2t_trainer_cancel_at(void* t, int n) { ((Trainer*) t)->cancel_at(n); }
void ik2t_trainer_segments(void* t, const int* start) { ((Trainer*) t)->set_segments(start); }
void ik2t_trainer_zero_grad(void* t) { ((Trainer*) t)->zero_grad(); }
void ik2t_trainer_step(void* t, float lr, float b1, float b2, float eps, float wd, float max_norm) {
    AdamCfg a;
    a.lr = lr, a.b1 = b1, a.b2 = b2, a.eps = eps, a.wd = wd, a.max_norm = max_norm;
    ((Trainer*) t)->step(a);
}
void ik2t_trainer_stats(void* t, double* out) {
    const TrainStats& s = ((Trainer*) t)->stats();
    out[0] = s.t_fwd, out[1] = s.t_head, out[2] = s.t_bwd, out[3] = s.pick_mismatch;
    out[4] = (double) s.vram_work, out[5] = (double) s.vram_ckpt, out[6] = s.grad_norm;
}
unsigned long long ik2t_trainer_final_hidden(void* t) { return (unsigned long long) ((Trainer*) t)->final_hidden(); }

}   // extern "C"
