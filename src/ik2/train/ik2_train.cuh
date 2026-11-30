// src/ik2/train/ik2_train.cuh - maya-ik2's training path: the backward pass of Inkling 2 (Mini: the looped model) for
// LoRA SFT with the base weights frozen and kept as the GGUF holds them (NVFP4 / Q8_0 experts, Q8_0 / FP16 dense).
// docs/ik2-lora-backward.md has the design.  Everything here is new code beside the inference engine: nothing in
// ik2_main.cu / ik2_kernels.cu calls it unless the engine is built with -DIK2_TRAIN=ON, and even then only the
// training entry points do, so the inference path and its CUDA graphs are unchanged.
//
// Conventions: activations F32, rows of tokens ([T][C]); weights [out][in] (y = W x) as ref/inkling2.py has them; the
// short convs folded (residual and output scale inside, as the engine loads them); one sequence from position 0.
#pragma once

#include <vector>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ik2::train {

// ---- weights as the engine holds them
// type: ggml ids for blocks (kQ8_0 8, kNVFP4 40), and these for plain / planar matrices
constexpr int kTF32 = 0, kTF16 = 1, kTBF16 = 30, kTQ8_0 = 8, kTNVFP4 = 40, kTQ8P = 1008;
/// A frozen matrix W [N][K] (rows of K values): p the values / blocks; for kTQ8P (the engine's IK2_DENSE=q8 planar
/// Q8_0: int8 values [N][K] at p, FP16 scales [N][K / 32] at d).
struct QMat {
    int type = kTF32;
    const void* p = nullptr;
    const uint16_t* d = nullptr;
    int N = 0, K = 0;
};
/// bytes of one row of a matrix of `type` with K values (kTQ8P: of its int8 values)
size_t row_bytes(int type, int K);
/// rows [r0, r0 + n) of m as a matrix of its own
QMat rows(const QMat& m, int r0, int n);

/// The quantized GEMM, its weight decoded on the fly (no decoded copy of it is stored):
///   trans = false (the forward):        C[m][n] = alpha_m sum_k A[a(m)][k] W[n][k]   (C [M][W.N], A [*][W.K])
///   trans = true  (the data gradient):  C[m][n] = alpha_m sum_k A[a(m)][k] W[k][n]   (C [M][W.K], A [*][W.N])
/// a(m) = arow ? arow[m] : m; alpha_m = alpha ? alpha[m] : 1; C = beta C + ... (beta 0: C is overwritten).
/// the GEMM kernel (IK2_TRAIN_GEMM, read once): 0 the FP32 SIMT kernel (the reference), 1 the tensor cores with a
/// 3-term BF16 split (the default), 2 the tensor cores with BF16 inputs
void set_qgemm_mode(int m);
void qgemm(const QMat& W, bool trans, const float* A, int lda, const int* arow, int M, float* Cm, int ldc,
           const float* alpha, float beta, cudaStream_t s);
/// The same grouped (the routed experts): rows of A in tiles of up to 64, tile i rows [tile_r0[i], tile_r1[i]) with
/// the weight of group tile_g[i], whose blocks are at base[tile_g[i]] (W.p is ignored; block types only).  Device
/// arrays.  A tile's rows are C's rows of the same index.
void qgemm_grouped(const QMat& W, bool trans, const uint8_t* const* base, const int* tile_g, const int* tile_r0,
                   const int* tile_r1, int n_tiles, const float* A, int lda, const int* arow, float* Cm, int ldc,
                   const float* alpha, float beta, cudaStream_t s);
/// the same with the tiles also on the host (tiles_h: (g, r0, r1) triples, sorted by g): the decoded-copy path
/// (IK2_TRAIN_QK, the default) needs them; qgemm_release frees its scratch (IK2_TRAIN_QSCRATCH_MB of decoded weights)
void qgemm_grouped_h(const QMat& W, bool trans, const uint8_t* const* base, const int* tile_g, const int* tile_r0,
                     const int* tile_r1, const std::vector<int>& tiles_h, const float* A, int lda, const int* arow,
                     float* Cm, int ldc, const float* alpha, float beta, cudaStream_t s);
void qgemm_release();
/// fast mode's MoE backward with each batch of experts decoded once (see the .cu); false: not this mode (use the GEMMs)
bool moe_bwd_fast_on();
bool moe_bwd_fast(const QMat& Wg, const uint8_t* const* gb, const QMat& Wd, const uint8_t* const* db,
                  const std::vector<int>& tiles, const float* x, int ldx, const int* xrow, float* gu, int ldgu,
                  const float* dout, int ldo, const int* orow, const float* osc, float* dh, int lddh, const float* dgu,
                  float* dx, int lddx, const std::function<void(int, int)>& mid1,
                  const std::function<void(int, int)>& mid2, cudaStream_t s);
/// host decode of one value of a matrix (tests)
float qvalue_host(const QMat& m_host, int n, int k);

// ---- row ops (rows of D; "acc": the gradient added to dx instead of written)
/// y = x rsqrt(mean x^2 + eps) w (w null: 1)
void rms_fwd(const float* x, const float* w, int rows, int D, float eps, float* y, cudaStream_t s);
void rms_bwd(const float* x, const float* w, const float* dy, int rows, int D, float eps, float* dx, bool acc,
             cudaStream_t s);
/// the scaled L2 clip over groups: x [rows][G][D], v = x scale[g] (null: 1), y = v min(1, th / (|v| + 1e-6)) tau[row]
/// (tau null: 1)
void l2clip_fwd(const float* x, const float* scale, int rows, int G, int D, float th, const float* tau, float* y,
                cudaStream_t s);
void l2clip_bwd(const float* x, const float* scale, const float* dy, int rows, int G, int D, float th,
                const float* tau, float* dx, bool acc, cudaStream_t s);
/// tau [T] = 1 + alpha ln max(1, (pos0 + t + 1) / n_floor) (a full layer's log scaling of q and r)
/// seg (packed sequences, below): the position is t - seg[t], pos0 unused
void log_tau(int T, int pos0, float alpha, float n_floor, float* tau, cudaStream_t s, const int* seg = nullptr);
/// the folded short conv of one sequence from position 0: y[t][c] = sum_j w[c][j] x[t - 3 + j][c]
///   (+ sum_lag dyn[t][h(c) 4 + lag] x[t - lag][c], h(c) = c / (C / heads), with dyn [T][heads * 4])
/// seg: packed sequences - seg [T] (device) the index of the first token of each token's own sequence; no tap, and
/// no attention (AttnShape::seg), reaches past it.  Null: one sequence.
void conv4_fwd(const float* x, const float* w, const float* dyn, int heads, int T, int C, float* y, cudaStream_t s,
               const int* seg = nullptr);
/// dx (acc or not) and, with dyn, ddyn [T][heads * 4] (written)
void conv4_bwd(const float* x, const float* w, const float* dyn, int heads, int T, int C, const float* dy, float* dx,
               bool acc, float* ddyn, cudaStream_t s, const int* seg = nullptr);
/// the attention residual: states st[0..n) ([T][C] each), each RMS-normed without a weight (eps), p = softmax_i(q_j .
/// s_i / sqrt(C)) for the nq queries q [nq][C]; out [nq][T][C] = sum_i p s_i.
constexpr int kResMax = 12;
struct StatePtrs {
    const float* p[kResMax];
};
struct GradPtrs {
    float* p[kResMax];   // null: that state's gradient is not wanted
};
void attn_res_fwd(const StatePtrs& st, int n, const float* q, int nq, int T, int C, float eps, float* out,
                  cudaStream_t s);
/// dout [nq][T][C] -> ds_i added to grads.p[i] (the queries are frozen)
void attn_res_bwd(const StatePtrs& st, int n, const float* q, int nq, int T, int C, float eps, const float* dout,
                  const GradPtrs& grads, cudaStream_t s);
/// o *= sigmoid(g) (out-of-place), and its gradients
void sig_gate_fwd(const float* o, const float* g, size_t n, float* y, cudaStream_t s);
void sig_gate_bwd(const float* o, const float* g, const float* dy, size_t n, float* do_, float* dg, cudaStream_t s);
/// y = a + b; y += x; y *= a
void add(const float* a, const float* b, size_t n, float* y, cudaStream_t s);
void acc(const float* x, size_t n, float* y, cudaStream_t s);
void scale(float* y, size_t n, float a, cudaStream_t s);
void zero(float* y, size_t n, cudaStream_t s);
/// rows: y[i][0..n) = x[i][0..n) with row strides
void copy_rows(const float* x, int ldx, int rows, int n, float* y, int ldy, cudaStream_t s);
void acc_rows(const float* x, int ldx, int rows, int n, float* y, int ldy, cudaStream_t s);

// ---- the loop's message gate: y = (1 - tanh(g F)) x + tanh(g G) m, g = D [rms(x); rms(m)] (D [R][2 C], F, G [R][C]
// in the engine's layout, the norms weightless with eps).  sc: scratch of loop_gate_scratch(T, C, R) floats.
size_t loop_gate_scratch(int T, int C, int R);
void loop_gate_fwd(const float* x, const float* m, const float* D, const float* F, const float* G, int T, int C, int R,
                   float eps, float* y, float* sc, cudaStream_t s);
/// dx, dm added to (acc) - either may be null
void loop_gate_bwd(const float* x, const float* m, const float* D, const float* F, const float* G, int T, int C, int R,
                   float eps, const float* dy, float* dx, float* dm, float* sc, cudaStream_t s);

// ---- attention (no RoPE: the relative bias, a sink logit a head a token, causal, a window; GQA).  q [T][H][D] and r
// [T][H][d_rel] as the clips left them, k, v [T][KV][D], sink [T][H], proj [extent][d_rel]; window 1 << 30: none.
// The probabilities are materialized a chunk of queries at a time (scratch: attn_scratch floats) and recomputed in
// the backward.
struct AttnShape {
    int T, H, KV, D, d_rel, extent, window;
    float qk_scale;
    const int* seg = nullptr;   // (packed sequences: conv4_fwd's seg)
};
size_t attn_scratch(const AttnShape& a, int q_chunk);
void attn_fwd(const AttnShape& a, const float* q, const float* k, const float* v, const float* r, const float* sink,
              const float* proj, float* o, float* scratch, int q_chunk, cudaStream_t s, float* lse = nullptr);
/// lse: [T][H], written by a fused forward (IK2_TRAIN_TF32 + IK2_TRAIN_FLASH) and read by the backward - the same
/// buffer to both, or null (the unfused path)
/// do [T][H][D] -> dq, dr, dsink (written), dk, dv (written)
void attn_bwd(const AttnShape& a, const float* q, const float* k, const float* v, const float* r, const float* sink,
              const float* proj, const float* dout, float* dq, float* dk, float* dv, float* dr, float* dsink,
              float* scratch, int q_chunk, cudaStream_t s, const float* lse = nullptr);

// ---- the MoE
/// The router over logits [T][E]: sc = sigmoid; the K largest of sc + bias (ties: the lower expert) -> top [T][K] in
/// ascending expert order, w [T][K] = sc / (sum of the chosen + 1e-20) * scale (k::route's semantics)
void route_fwd(const float* logits, const float* bias, int T, int E, int K, float scale, int* top, float* w,
               cudaStream_t s);
/// the weights' gradient dw [T][K] -> dlogits [T][E] (written; the picks frozen, zero off them)
void route_bwd(const float* logits, const int* top, int T, int E, int K, float scale, const float* dw, float* dlogits,
               cudaStream_t s);
/// The experts' activation over gate | up raw sums gu [n][2 F] (gate first), slot i's scales sg[i], su[i] (null: 1):
/// h [n][F] = gcap tanh(g / gcap) sigmoid(g) ucap tanh(u / ucap), g = gate sg, u = up su
void swiglu_fwd(const float* gu, int n, int F, const float* sg, const float* su, float gcap, float ucap, float* h,
                cudaStream_t s);
/// dh -> dgu [n][2 F] (the raw sums' gradient: the scales applied)
void swiglu_bwd(const float* gu, int n, int F, const float* sg, const float* su, float gcap, float ucap,
                const float* dh, float* dgu, cudaStream_t s);
/// out[t] (+)= sum over the K slots of token t that lie in [s0, s0 + n) of y[slot - s0] (y [n][C], already weighted):
/// inv [T][K] the slot of (t, k); deterministic (k order)
void slots_to_tokens(const float* y, const int* inv, int T, int K, int s0, int n, int C, float* out, cudaStream_t s);
/// d[i] = sum_c a[i][c] b[i][c]
void row_dot(const float* a, const float* b, int rows, int C, float* d, cudaStream_t s);
/// y[i][c] *= a[i]
void row_scale(float* y, const float* a, int rows, int C, cudaStream_t s);

// ---- the head: logits = cap tanh(z / cap), z = x W^T; the cross entropy over the first n_vocab of them
/// one chunk of the vocabulary [v0, v0 + nv) for R rows: z [R][nv]; running max m [R] / sum s [R] (start at -inf / 0),
/// tgt_logit [R] set where target[r] falls in the chunk
void ce_chunk_stats(const float* z, int R, int nv, int v0, int n_vocab, float cap, const int* target, float* m,
                    float* sum, float* tgt_logit, cudaStream_t s);
/// in place: z -> dz = (softmax - onehot) wt[r] (1 - tanh^2(z / cap)), lse [R] = m + log s
void ce_chunk_grad(float* z, int R, int nv, int v0, int n_vocab, float cap, const int* target, const float* m,
                   const float* sum, const float* wt, cudaStream_t s);
/// loss = sum_r wt[r] (m[r] + log s[r] - tgt_logit[r]) -> *loss (device)
void ce_loss(const float* m, const float* sum, const float* tgt_logit, const float* wt, int R, float* loss,
             cudaStream_t s);

// ---- dense helpers through cuBLAS (row-major): C [M][N] = alpha op(A) op(B) + beta C
void sgemm(bool ta, bool tb, int M, int N, int K, float alpha, const float* A, int lda, const float* B, int ldb,
           float beta, float* Cm, int ldc, cudaStream_t s);

// ---- LoRA: y += s B (A x), A [r][in], B [out][r]; u [T][r] scratch (kept for the backward)
void lora_fwd(const float* x, int ldx, int T, int in, int out, int r, const float* A, const float* B, float s,
              float* u, float* y, int ldy, cudaStream_t st);
/// dB += s dy^T u; du = s dy B; dA += du^T x (dA null: A frozen); dx += du A (dx null: not wanted)
void lora_bwd(const float* x, int ldx, int T, int in, int out, int r, const float* A, const float* B, float s,
              const float* u, const float* dy, int ldy, float* dA, float* dB, float* dx, int lddx, float* du,
              cudaStream_t st);

// ---- the optimizer over one flat buffer of parameters
/// *sq = sum g^2 (device float)
void sum_sq(const float* g, size_t n, float* sq, cudaStream_t s);
/// AdamW with the gradient clipped to max_norm by the norm sqrt(*sq) (max_norm <= 0: no clip), bias-corrected at step
/// t (1-based); mask[i] = 0 keeps a parameter frozen (null: all trained)
void adamw(float* p, const float* g, float* m, float* v, size_t n, float lr, float b1, float b2, float eps, float wd,
           int t, const float* sq, float max_norm, const uint8_t* mask, cudaStream_t s);

}   // namespace ik2::train
