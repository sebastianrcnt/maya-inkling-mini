// src/ik2/train/ik2_train_model.cuh - LoRA SFT over Inkling 2 (the looped Mini too) with the base frozen: the model
// as views of the engine's weights (TModel), the adapters, and the Trainer that runs a sequence forward with
// activation checkpoints (the stream at every layer visit), the loss, the backward visit by visit (each visit's
// forward recomputed from its checkpoints), and AdamW.  docs/ik2-lora-backward.md.
#pragma once

#include "ik2_train.cuh"

#include <atomic>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ik2::train {

/// the Trainer's buffers did not fit in VRAM (or pinned host memory): thrown by the constructor and by run(), which
/// leave nothing allocated behind them - a serving engine reports it and goes on
struct OutOfMemory : std::runtime_error {
    using std::runtime_error::runtime_error;
};
/// run() stopped between two visits because TrainOpts::cancel was set (a request waits): nothing of the step is kept -
/// the parameter gradients it had added to are the caller's to restore; the Trainer is ready for another run
struct Preempted : std::runtime_error {
    using std::runtime_error::runtime_error;
};
/// the pinned host blocks the Trainers' host checkpoints were in, kept for the next Trainer (cudaMallocHost /
/// cudaFreeHost of a few GB take seconds); pinned_trim gives them back
void pinned_trim();

struct TConfig {
    int n_layer = 0, C = 0, H = 0, KV = 0, D = 0, E = 0, K = 0, F = 0, window = 0, d_rel = 0, extent = 0,
        extent_swa = 0, block = 6, n_vocab = 0, n_rows = 0;
    int n_pass = 1, core0 = 0, core1 = 0, rank = 0;   // the loop (n_pass 1: none)
    float eps = 1e-6f, route_scale = 8.0f, qk_clip = 0, rel_clip = 0, alpha = 0, n_floor = 1, gate_cap = 4,
          up_cap = 25, logit_cap = 30;
    std::vector<bool> sliding;   // by layer
    int n_visit() const { return n_layer + (n_pass - 1) * (core1 - core0); }
};

/// A layer's frozen weights, as views (device pointers; nothing is owned)
struct TLayer {
    bool sliding = true;
    int n_res_q = 1;
    QMat wq, wk, wv, wr, wg, wo;   // [HD][C], [KD][C], [KD][C], [H d_rel][C], [HD][C], [C][HD]
    QMat wsink;                    // [H][C]
    QMat wkdyn, wvdyn;             // a full layer's dynamic taps [KV 4][C] (their scale folded in)
    QMat wrouter;                  // [E][C]
    const float *attn_norm = nullptr, *q_in_norm = nullptr, *k_in_norm = nullptr, *v_in_norm = nullptr,
                *ffn_norm = nullptr;
    const float *q_clip = nullptr, *r_clip = nullptr, *rel_proj = nullptr;   // [H][D], [H][d_rel], [extent][d_rel]
    const float *res_score = nullptr, *ffn_res_score = nullptr;               // [n_res_q][C], [C]
    const float *sc_k = nullptr, *sc_v = nullptr, *sc_attn = nullptr, *sc_mlp = nullptr;   // folded [C'][4]
    const float* probs_b = nullptr;                                           // [E]
    // the experts: gate | up [2 F][C] (gate's rows first) at gu_base[e], down [C][F] at dn_base[e] (device arrays
    // [E] of device pointers); their scales by expert on the host (empty: 1)
    int ty_gu = kTNVFP4, ty_dn = kTNVFP4;
    const uint8_t* const* gu_base = nullptr;
    const uint8_t* const* dn_base = nullptr;
    std::vector<float> sg, su, sd;
    // a looped core layer: its message gates (0 q's, 1 k's, 2 v's, 3 the MoE's) - down [R][2 C], forget and gain
    // [R][C] - and the four messages' queries [4][C] (q, k, v, MoE)
    const float *lp_down[4] = {}, *lp_forget[4] = {}, *lp_gain[4] = {};
    const float* lp_query = nullptr;
};

struct TModel {
    TConfig c;
    std::vector<TLayer> L;
    QMat out_w;   // [n_rows][C]
    const float *out_norm = nullptr, *out_res_score = nullptr;
};

/// where the adapters go (docs/ik2-lora-backward.md): q, k, v, o of every layer's attention, and a dense low-rank
/// branch beside the MoE (input the MoE's normed input, output added to the experts' sum)
enum LoraSite { kLoraQ = 0, kLoraK, kLoraV, kLoraO, kLoraFFN, kLoraSites };
struct LoraCfg {
    int rank = 16;
    float alpha = 16.0f;   // the scale is alpha / rank
    bool site[kLoraSites] = {true, true, true, true, true};
    bool train_A = false;   // TMEM's default: A fixed (from the SVD of the base weight, or random), B trained
    std::vector<int> layers;   // empty: every layer
};

struct TrainOpts {
    int T = 0;                 // the sequence's length (one sequence, from position 0)
    int q_chunk = 256;         // the attention's queries a chunk (the server: IK2_TRAIN_QCHUNK, 1024 in fast mode)
    int slot_chunk = 8192;     // the experts' routed rows a chunk
    int head_rows = 512, head_vocab = 8192;   // the head's chunks
    bool ckpt_host = false;    // the visits' checkpoints in pinned host memory (else VRAM)
    int ckpt_pool = 12;        // ... and this many of them in VRAM at once
    const std::atomic<int>* cancel = nullptr;   // set: run() throws Preempted at the next visit
    int cancel_at = -1;        // (tests: Preempted at this check of the next run, as if cancel were set there)
};

struct AdamCfg {
    float lr = 1e-4f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.0f, max_norm = 1.0f;
};

struct TrainStats {
    double t_fwd = 0, t_head = 0, t_bwd = 0;
    int pick_mismatch = 0;   // recomputed router picks that differ from the first forward's (should be 0)
    size_t vram_work = 0, vram_ckpt = 0;
    float grad_norm = 0;
};

class Trainer {
public:
    Trainer(const TModel& M, const LoraCfg& lc, const TrainOpts& o, cudaStream_t s = nullptr);
    ~Trainer();
    Trainer(const Trainer&) = delete;
    Trainer& operator=(const Trainer&) = delete;

    /// the adapters' parameters, gradients (device, one flat buffer) and where each sits
    float* params();
    float* grads();
    size_t n_params() const;
    /// offset (floats) of layer l's site's A [rank][in] and B [out][rank]; -1: no adapter there
    long off_A(int l, int site) const;
    long off_B(int l, int site) const;
    int site_in(int site) const;
    int site_out(int site) const;

    /// one sequence: h0 [T][C] (device: the normed embedding rows), target [T] (host; < 0: no loss there), wt [T] (host:
    /// the loss's weight of each position, e.g. 1 / the number of answer tokens).  Returns the loss; the gradient is
    /// added to grads() (backward = false: the loss only).
    float run(const float* h0, const int* target, const float* wt, bool backward = true);
    void zero_grad();
    /// clip by the global norm, then AdamW; step counts from 1
    void step(const AdamCfg& a);
    const TrainStats& stats() const { return st_; }
    /// AdamW's state (device, n_params() each) and its step count: kept outside a Trainer between two of them (a
    /// serving engine builds one for a few steps, then gives its memory back)
    /// packed sequences: start [T] (host) the index of the first token of each token's own sequence (0 for the first
    /// sequence's tokens) - attention, the short convs and the positions stay inside a sequence, so a packed run is the
    /// sum of the sequences' runs.  The caller's weights leave out each sequence's first token (it has no context).
    /// Null: one sequence (the default).  Kept for later runs.
    void set_segments(const int* start);
    /// A of the q, k, v, o adapters: the top right singular vectors of the base weight (block power iteration with
    /// the quantized GEMM, iters rounds; rows orthonormal), in place of the random draw - the ffn branch has no single
    /// base weight and keeps its random A.  Call before training.
    void init_A_svd(int iters = 4);
    float* adam_m();
    float* adam_v();
    int& adam_t();
    /// the final normed hidden [T][C] of the last run (device; tests)
    void cancel_at(int n);   // (tests: TrainOpts::cancel_at)
    const float* final_hidden() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    TrainStats st_;
};

}   // namespace ik2::train
