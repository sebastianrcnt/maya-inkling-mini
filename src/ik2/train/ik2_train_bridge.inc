// src/ik2/train/ik2_train_bridge.inc - the engine's loaded model as the training path's views (no weight copied), and
// the `--train-steps` CLI: LoRA SFT steps over one token sequence with the real weights.  Included by ik2_main.cu
// inside its anonymous namespace only when built with -DIK2_TRAIN=ON (IK2_TRAIN defined); the default build never
// sees it.  Needs every expert resident (the resident path, g_fast) and one GPU.  docs/ik2-lora-backward.md.
//
// STATUS: compiled, not yet run on the real model (the GPU was serving); the tiny-model tests in tests/ik2_train
// cover the Trainer itself.

namespace tr = ik2::train;

tr::QMat train_q(const Mat& m, const char* what) {
    tr::QMat q;
    q.N = m.N, q.K = m.K;
    if (m.f16) q.type = tr::kTF16, q.p = m.f16;
    else if (m.q8) q.type = tr::kTQ8P, q.p = m.q8, q.d = m.q8d;
    else if (m.raw && (m.type == k::kQ8_0 || m.type == k::kNVFP4)) q.type = m.type, q.p = m.raw;
    else die(std::string("train: ") + what + " of type " + std::to_string(m.type) +
             " (the training path reads Q8_0, NVFP4, planar Q8_0 and FP16)");
    return q;
}
tr::QMat train_f16(const uint16_t* p, int N, int K) {
    tr::QMat q;
    q.type = tr::kTF16, q.p = p, q.N = N, q.K = K;
    return q;
}

// the views; dn_tabs receives the device arrays of the experts' down pointers it allocates (one a layer)
tr::TModel train_view(Model& M, std::vector<const uint8_t**>& dn_tabs) {
    const Config& c = M.c;
    if (!g_fast || g_off) die("train: every expert must be resident in VRAM (the resident path, not the offload path)");
    tr::TModel V;
    tr::TConfig& t = V.c;
    t.n_layer = c.n_layer, t.C = c.C, t.H = c.H, t.KV = c.KV, t.D = c.D, t.E = c.E, t.K = c.K, t.F = c.F;
    t.window = c.window, t.d_rel = c.d_rel, t.extent = c.extent, t.extent_swa = c.extent_swa, t.block = c.block;
    t.n_vocab = c.n_vocab, t.n_rows = c.n_rows, t.n_pass = c.n_pass, t.core0 = c.core0, t.core1 = c.core1;
    t.rank = c.rank, t.eps = c.eps, t.route_scale = c.route_scale, t.qk_clip = c.qk_clip, t.rel_clip = c.rel_clip;
    t.alpha = c.alpha, t.n_floor = c.n_floor, t.gate_cap = c.gate_cap, t.up_cap = c.up_cap;
    t.logit_cap = c.logit_cap, t.sliding = c.sliding;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel;
    V.L.resize(c.n_layer);
    for (int l = 0; l < c.n_layer; ++l) {
        Layer& Ly = M.L[l];
        tr::TLayer& L = V.L[l];
        L.sliding = Ly.sliding;
        L.n_res_q = l > 0 ? Ly.n_res_q : 1;
        if (Ly.sliding && Ly.wqkvrg.N > 0) {   // q | k | v | r | gate (| the sink, without IK2_DENSE=q8)
            const Mat& f = Ly.wqkvrg;
            L.wq = train_q(mat_rows(f, 0, HD), "q"), L.wk = train_q(mat_rows(f, HD, KD), "k");
            L.wv = train_q(mat_rows(f, HD + KD, KD), "v"), L.wr = train_q(mat_rows(f, HD + 2 * KD, HR), "r");
            L.wg = train_q(mat_rows(f, HD + 2 * KD + HR, HD), "gate");
            if (f.N > 2 * HD + 2 * KD + HR) L.wsink = train_q(mat_rows(f, 2 * HD + 2 * KD + HR, c.H), "sink");
        } else if (!Ly.sliding && Ly.wqrg.N > 0) {   // q | r | gate (| the sink)
            const Mat& f = Ly.wqrg;
            L.wq = train_q(mat_rows(f, 0, HD), "q"), L.wr = train_q(mat_rows(f, HD, HR), "r");
            L.wg = train_q(mat_rows(f, HD + HR, HD), "gate");
            if (f.N > 2 * HD + HR) L.wsink = train_q(mat_rows(f, 2 * HD + HR, c.H), "sink");
        } else {
            L.wq = train_q(Ly.wq, "q"), L.wr = train_q(Ly.wr, "r"), L.wg = train_q(Ly.wgate, "gate");
            if (Ly.sliding) L.wk = train_q(Ly.wk, "k"), L.wv = train_q(Ly.wv, "v");
        }
        if (!Ly.sliding) {
            if (Ly.wk_dyn.N > 0) {   // k | its dynamic taps (FP16, the scale folded), v the same
                L.wk = train_q(mat_rows(Ly.wk_dyn, 0, KD), "k"), L.wkdyn = train_q(mat_rows(Ly.wk_dyn, KD, c.KV * 4), "k_dyn");
                L.wv = train_q(mat_rows(Ly.wv_dyn, 0, KD), "v"), L.wvdyn = train_q(mat_rows(Ly.wv_dyn, KD, c.KV * 4), "v_dyn");
            } else {
                L.wk = train_q(Ly.wk, "k"), L.wv = train_q(Ly.wv, "v");
                L.wkdyn = train_f16(Ly.sc_k_dyn16, c.KV * 4, C), L.wvdyn = train_f16(Ly.sc_v_dyn16, c.KV * 4, C);
            }
        }
        if (Ly.sink16) L.wsink = train_f16(Ly.sink16, c.H, C);
        if (!L.wsink.p) die("train: no sink weights");
        L.wo = train_q(Ly.wo, "attn_output");
        L.wrouter = train_f16(Ly.router16, c.E, C);
        L.attn_norm = Ly.attn_norm, L.q_in_norm = Ly.q_in_norm, L.k_in_norm = Ly.k_in_norm, L.v_in_norm = Ly.v_in_norm;
        L.ffn_norm = Ly.ffn_norm, L.q_clip = Ly.q_clip, L.r_clip = Ly.r_clip, L.rel_proj = Ly.rel_proj;
        L.res_score = Ly.res_score, L.ffn_res_score = Ly.ffn_res_score;
        L.sc_k = Ly.sc_k, L.sc_v = Ly.sc_v, L.sc_attn = Ly.sc_attn, L.sc_mlp = Ly.sc_mlp, L.probs_b = Ly.probs_b;
        // the experts: a slot is gate | up | down; gate and up of one type make gate_up [2 F][C] at the slot's start
        for (int r = 0; r < 3; ++r)
            if (Ly.ty[r] != k::kNVFP4 && Ly.ty[r] != k::kQ8_0) die("train: experts of type " + std::to_string(Ly.ty[r]));
        if (Ly.ty[0] != Ly.ty[1]) die("train: gate and up of different types");
        L.ty_gu = Ly.ty[0], L.ty_dn = Ly.ty[2];
        L.gu_base = Ly.tab_blob;
        std::vector<const uint8_t*> dn(c.E);
        for (int e = 0; e < c.E; ++e) dn[e] = Ly.tab_h[e] + Ly.eb[0] + Ly.eb[1];
        const uint8_t** dn_d = dalloc<const uint8_t*>(c.E);
        CU(cudaMemcpy(dn_d, dn.data(), (size_t) c.E * sizeof(void*), cudaMemcpyHostToDevice));
        dn_tabs.push_back(dn_d);
        L.dn_base = dn_d;
        L.sg = Ly.scale[0], L.su = Ly.scale[1], L.sd = Ly.scale[2];
        for (int m = 0; m < 4; ++m) L.lp_down[m] = Ly.lp_down[m], L.lp_forget[m] = Ly.lp_forget[m], L.lp_gain[m] = Ly.lp_gain[m];
        L.lp_query = Ly.lp_query;
    }
    V.out_w = train_q(M.out_w, "output");
    V.out_norm = M.out_norm, V.out_res_score = M.out_res_score;
    return V;
}

struct TrainCli {
    int steps = 0, from = 1, rank = 16, q_chunk = 0;   // (q_chunk 0: as the server picks)
    float lr = 1e-4f, alpha = 16.0f, max_norm = 1.0f;
    bool host_ckpt = true;
    std::string out;   // the adapters' F32 values (and a .json beside them with where each sits)
};

// --train-steps N over the prompt: the loss on the tokens from --train-from on (each predicted from those before)
int train_cli(Model& M, const std::vector<int>& prompt, const TrainCli& a) {
    const Config& c = M.c;
    const int T = (int) prompt.size(), C = c.C;
    if (T < 2) die("train: the sequence needs 2 tokens or more");
    use_dev(M.L[0].dev);
    CU(cudaDeviceSynchronize());
    std::vector<const uint8_t**> dn_tabs;
    tr::TModel V = train_view(M, dn_tabs);
    // the input: the embedding rows, normed (forward()'s)
    float *raw = dalloc<float>((size_t) T * C), *h0 = dalloc<float>((size_t) T * C);
    {
        std::vector<float> e((size_t) T * C);
        const size_t rb = (size_t) C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
        for (int t = 0; t < T; ++t) k::decode_host(M.embd_type, M.embd + (size_t) prompt[t] * rb, C, e.data() + (size_t) t * C);
        CU(cudaMemcpy(raw, e.data(), e.size() * 4, cudaMemcpyHostToDevice));
        k::rms(raw, M.embd_norm, T, C, c.eps, h0, g_s);
        CU(cudaStreamSynchronize(g_s));
    }
    std::vector<int> target(T, -1);
    std::vector<float> wt(T, 0.0f);
    int n_tgt = 0;
    for (int t = std::max(0, a.from - 1); t + 1 < T; ++t) target[t] = prompt[t + 1], ++n_tgt;
    for (int t = 0; t < T; ++t)
        if (target[t] >= 0) wt[t] = 1.0f / n_tgt;
    tr::LoraCfg lc;
    lc.rank = a.rank, lc.alpha = a.alpha;
    tr::TrainOpts o;
    o.T = T, o.q_chunk = a.q_chunk ? a.q_chunk : (getenv("IK2_TRAIN_TF32") && std::atoi(getenv("IK2_TRAIN_TF32")) ? 1024 : 256), o.ckpt_host = a.host_ckpt;
    size_t f0 = 0, tot = 0;
    CU(cudaMemGetInfo(&f0, &tot));
    tr::Trainer trn(V, lc, o);
    tr::AdamCfg ad;
    ad.lr = a.lr, ad.max_norm = a.max_norm;
    for (int s = 0; s <= a.steps; ++s) {
        trn.zero_grad();
        const bool last = s == a.steps;   // (the last pass: the loss after the steps, no backward)
        const float loss = trn.run(h0, target.data(), wt.data(), !last);
        if (!last) trn.step(ad);
        size_t f1 = 0;
        CU(cudaMemGetInfo(&f1, &tot));
        const auto& st = trn.stats();
        std::printf("train %s %d: loss %.6f over %d tokens  fwd %.2f s head %.2f s bwd %.2f s  |g| %.4g  picks "
                    "recomputed differently %d  VRAM %.2f GiB (work %.2f, checkpoints %.2f)\n",
                    last ? "eval after" : "step", last ? a.steps : s + 1, loss, n_tgt, st.t_fwd, st.t_head, st.t_bwd,
                    last ? 0.0 : st.grad_norm, st.pick_mismatch, (f0 - f1) / 1073741824.0, st.vram_work / 1073741824.0,
                    st.vram_ckpt / 1073741824.0);
        std::fflush(stdout);
    }
    if (!a.out.empty()) {
        std::vector<float> p(trn.n_params());
        CU(cudaMemcpy(p.data(), trn.params(), p.size() * 4, cudaMemcpyDeviceToHost));
        FILE* f = std::fopen(a.out.c_str(), "wb");
        if (!f) die("train: cannot write " + a.out);
        std::fwrite(p.data(), 4, p.size(), f);
        std::fclose(f);
        FILE* j = std::fopen((a.out + ".json").c_str(), "w");
        if (j) {
            static const char* site[tr::kLoraSites] = {"q", "k", "v", "o", "ffn"};
            std::fprintf(j, "{\"rank\": %d, \"alpha\": %g, \"layers\": [\n", a.rank, a.alpha);
            for (int l = 0; l < c.n_layer; ++l) {
                std::fprintf(j, "  {");
                for (int si = 0; si < tr::kLoraSites; ++si)
                    std::fprintf(j, "%s\"%s\": {\"A\": %ld, \"B\": %ld, \"in\": %d, \"out\": %d}", si ? ", " : "",
                                 site[si], trn.off_A(l, si), trn.off_B(l, si), trn.site_in(si), trn.site_out(si));
                std::fprintf(j, "}%s\n", l + 1 < c.n_layer ? "," : "");
            }
            std::fprintf(j, "]}\n");
            std::fclose(j);
        }
        std::printf("train: adapters -> %s (%zu values)\n", a.out.c_str(), p.size());
    }
    for (auto* p : dn_tabs) CU(cudaFree(p));
    CU(cudaFree(raw));
    CU(cudaFree(h0));
    return 0;
}

// ---- training inside the serving process (--serve, maya-ik2-train): LoRA training primitives on the loaded weights,
// run between requests (Tinker-style: the training loop is the client's; docs/SETTINGS.md "LoRA training").  The server
// (serve/server.py, /v1/train/*) drives them with engine lines, one reply line each:
//   TRAIN_CREATE <name> [rank= alpha= sites=qkvof train_a=0|1 init=random|svd max_len=]   -> TRAIN_OK <name> params= ...
//   TRAIN_FB <name> <batch file> [backward=0]   forward + backward of a batch, the gradient added to the session's
//                                                (backward=0: the loss only)          -> TRAIN_FB_OK <name> loss= weight= ...
//   TRAIN_OPTIM <name> [lr= b1= b2= eps= wd= clip=]   clip, AdamW, gradient zeroed     -> TRAIN_OPTIM_OK <name> step= ...
//   TRAIN_EXPORT <name> <path>   the adapter as PATH + PATH.json (LORA_LOAD reads it) -> TRAIN_EXPORTED <path> values=
//   TRAIN_SAVE_STATE <name> <path> / TRAIN_LOAD_STATE <name> <path>   adapter + AdamW state + gradient + step
//                                                                                     -> TRAIN_STATE_OK <name> step=
//   TRAIN_DELETE <name>                                                               -> TRAIN_DELETED <name>
//   TRAIN_PAUSE                  the resident session's VRAM given back               -> TRAIN_PAUSED
// The batch file: a sequence a line, "<id,id,...> <w,w,...>" - w[t] the loss's weight on predicting token t from the
// tokens before it (w[0] is ignored: no context).  Sequences are packed into rows of up to max_len tokens (first fit,
// longest first; Trainer::set_segments keeps them apart), so short examples share a step.  The loss reported is the sum
// of w[t] (-log p(id[t])); weight= the sum of the w's; the client divides if it wants a mean.
// Sessions: any number, their state on the host; one at a time holds a Trainer in VRAM.  Memory: while it does, the
// full layers' K / V tails are lent as for VLEND (copied to pinned host memory and back: the conversations' state
// survives) when the engine was started with lending.  Any other line (a request, VLEND, ...) pauses it first, so a
// request never meets the Trainer's memory or a lent cache.  Without a session nothing here runs.
struct TrainJob {
    std::string name;
    tr::LoraCfg lc;
    bool svd = false;
    int max_len = 2048;
    int T = 0;                         // the resident Trainer's row length
    int steps = 0;
    std::vector<float> P, Mo, Vo, G;   // host state between residencies (empty: not yet created on the GPU)
    int t = 0;
    std::vector<std::array<long, tr::kLoraSites>> offA, offB;
    int site_in[tr::kLoraSites] = {}, site_out[tr::kLoraSites] = {};
    std::unique_ptr<tr::Trainer> trn;
    float *raw = nullptr, *h0 = nullptr;
};
std::map<std::string, std::unique_ptr<TrainJob>> g_tjobs;
TrainJob* g_tres = nullptr;   // the session holding VRAM
size_t g_kv_rows_used = 0;    // the serve loop's: the K / V rows in use (train_lend lends the pages past them)
bool g_tlent = false;
size_t g_tlent_bytes = 0;
tr::TModel g_tview;
std::vector<const uint8_t**> g_tview_tabs;
bool g_tview_ok = false;
// preemption: the stdin thread sets it on TRAIN_PREEMPT (the server: a request waits) and clears it when it queues a
// TRAIN_FB; the Trainer stops at its next visit (IK2_TRAIN_PREEMPT=0: never)
std::atomic<int> g_train_cancel{0};
const bool g_train_preempt_on = !(getenv("IK2_TRAIN_PREEMPT") && !std::atoi(getenv("IK2_TRAIN_PREEMPT")));
float* g_tgbak = nullptr;   // (the resident session's parameter gradients before the line: restored when preempted)
size_t g_tgbak_n = 0;

// the resident session's memory back, its state on the host; "" or why the cache could not be reclaimed
std::string train_pause() {
    const double tp0 = now();
    double tp1 = tp0;
    if (TrainJob* J = g_tres) {
        if (J->trn) {
            const size_t n = J->trn->n_params();
            J->P.resize(n), J->Mo.resize(n), J->Vo.resize(n), J->G.resize(n);
            CU(cudaStreamSynchronize(g_s));
            CU(cudaMemcpy(J->P.data(), J->trn->params(), n * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(J->Mo.data(), J->trn->adam_m(), n * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(J->Vo.data(), J->trn->adam_v(), n * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(J->G.data(), J->trn->grads(), n * 4, cudaMemcpyDeviceToHost));
            J->t = J->trn->adam_t();
            J->trn.reset();
        }
        if (J->raw) cudaFree(J->raw), J->raw = nullptr;
        if (J->h0) cudaFree(J->h0), J->h0 = nullptr;
        J->T = 0;
        g_tres = nullptr;
    }
    if (g_tgbak) cudaFree(g_tgbak), g_tgbak = nullptr, g_tgbak_n = 0;
    CU(cudaDeviceSynchronize());
    tp1 = now();
    const bool was_lent = g_tlent;
    if (g_tlent) {
        std::string err;
        if (!train_reclaim(err)) return "the K / V cache was not reclaimed: " + err;
        g_tlent = false;
    }
    if (getenv("IK2_TRAIN_TIMING"))
        std::fprintf(stderr, "NOTE train pause: trainer %.3f s, K / V back %.3f s (lent %d)\n", tp1 - tp0, now() - tp1,
                     was_lent ? 1 : 0);
    return "";
}

// J resident with a Trainer of row length T (re-made when T differs); "" or why not
std::string train_resume(Model& M, TrainJob& J, int T) {
    if (g_tres == &J && J.trn && J.T == T) return "";
    if (std::string e = train_pause(); !e.empty()) return e;
    use_dev(M.L[0].dev);
    {   // (the full layers' K / V pages past the conversation's rows: the Trainer's room; none where not set up)
        size_t lent = 0;
        std::string err;
        if (train_lend(g_kv_rows_used, lent, err)) g_tlent = true, g_tlent_bytes = lent;
    }
    tr::TrainOpts o;
    o.T = T;
    o.ckpt_host = !(getenv("IK2_TRAIN_CKPT") && std::string(getenv("IK2_TRAIN_CKPT")) == "vram");
    if (g_train_preempt_on) o.cancel = &g_train_cancel;
    // queries a chunk: IK2_TRAIN_QCHUNK, else 1024 in fast mode (IK2_TRAIN_TF32) and 256 on the exact path (its bits)
    o.q_chunk = getenv("IK2_TRAIN_TF32") && std::atoi(getenv("IK2_TRAIN_TF32")) ? 1024 : 256;
    if (const char* e = getenv("IK2_TRAIN_QCHUNK")) o.q_chunk = std::max(16, std::atoi(e));
    g_tres = &J;
    try {
        J.trn = std::make_unique<tr::Trainer>(g_tview, J.lc, o, g_s);
        J.T = T;
        const size_t TC = (size_t) T * M.c.C;
        if (cudaMalloc(&J.raw, TC * 4) != cudaSuccess || cudaMalloc(&J.h0, TC * 4) != cudaSuccess) {
            cudaGetLastError();
            throw tr::OutOfMemory("inputs");
        }
    } catch (const tr::OutOfMemory&) {
        J.trn.reset();
        const std::string e = train_pause();
        return "out of VRAM for training at T=" + std::to_string(T) + (e.empty() ? "" : "; " + e);
    }
    const size_t n = J.trn->n_params();
    if (J.P.size() == n) {
        CU(cudaMemcpy(J.trn->params(), J.P.data(), n * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(J.trn->adam_m(), J.Mo.data(), n * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(J.trn->adam_v(), J.Vo.data(), n * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(J.trn->grads(), J.G.data(), n * 4, cudaMemcpyHostToDevice));
        J.trn->adam_t() = J.t;
    } else {   // first residency: the initial A (random, or the base weights' top right singular vectors), B = 0
        if (J.svd) J.trn->init_A_svd(4);
        J.offA.assign(M.c.n_layer, {}), J.offB.assign(M.c.n_layer, {});
        for (int l = 0; l < M.c.n_layer; ++l)
            for (int s = 0; s < tr::kLoraSites; ++s) J.offA[l][s] = J.trn->off_A(l, s), J.offB[l][s] = J.trn->off_B(l, s);
        for (int s = 0; s < tr::kLoraSites; ++s) J.site_in[s] = J.trn->site_in(s), J.site_out[s] = J.trn->site_out(s);
    }
    return "";
}

// the host state, current (the resident session paused first)
std::string train_sync(TrainJob& J) {
    if (g_tres == &J) return train_pause();
    return J.P.empty() ? "the session has no state yet (TRAIN_FB first, or TRAIN_LOAD_STATE)" : "";
}

std::string kv_get(std::istringstream& in, std::map<std::string, std::string>& kv, const char* what) {
    std::string w;
    while (in >> w) {
        const size_t eq = w.find('=');
        if (eq == std::string::npos) return std::string(what) + ": " + w + " is not key=value";
        kv[w.substr(0, eq)] = w.substr(eq + 1);
    }
    return "";
}

std::string train_create(Model& M, std::istringstream& in) {
    if (!g_fast || g_off || g_dev.size() > 1 || g_two.on || g_par > 1)
        return "training needs every expert resident on one GPU, --parallel 1";
    auto J = std::make_unique<TrainJob>();
    in >> J->name;
    if (J->name.empty()) return "TRAIN_CREATE <name> [key=value ...]";
    if (g_tjobs.count(J->name)) return "a training session " + J->name + " exists (TRAIN_DELETE it first)";
    std::map<std::string, std::string> kv;
    if (std::string e = kv_get(in, kv, "TRAIN_CREATE"); !e.empty()) return e;
    J->lc.rank = 16, J->lc.alpha = 16, J->lc.train_A = true;
    for (auto& [k, v] : kv) {
        if (k == "rank") J->lc.rank = std::atoi(v.c_str());
        else if (k == "alpha") J->lc.alpha = (float) std::atof(v.c_str());
        else if (k == "max_len") J->max_len = std::atoi(v.c_str());
        else if (k == "train_a") J->lc.train_A = v == "1";
        else if (k == "init") {
            if (v != "random" && v != "svd") return "init: random or svd";
            J->svd = v == "svd";
        } else if (k == "sites") {
            const char* names = "qkvof";
            for (int s = 0; s < tr::kLoraSites; ++s) J->lc.site[s] = v.find(names[s]) != std::string::npos;
            if (v.find_first_not_of(names) != std::string::npos) return "sites: letters of qkvof";
        } else return "TRAIN_CREATE: unknown key " + k;
    }
    if (J->lc.rank < 1 || J->lc.rank > 256) return "rank: 1 .. 256";
    if (J->max_len < 64 || J->max_len > 32768) return "max_len: 64 .. 32768";
    if (!g_tview_ok) {
        use_dev(M.L[0].dev);
        CU(cudaDeviceSynchronize());
        g_tview = train_view(M, g_tview_tabs);
        g_tview_ok = true;
    }
    std::printf("TRAIN_OK %s rank=%d alpha=%g sites=%s train_a=%d init=%s max_len=%d\n", J->name.c_str(), J->lc.rank,
                J->lc.alpha, kv.count("sites") ? kv["sites"].c_str() : "qkvof", J->lc.train_A ? 1 : 0,
                J->svd ? "svd" : "random", J->max_len);
    g_tjobs[J->name] = std::move(J);
    return "";
}

struct TrainSeq {
    std::vector<int> ids;
    std::vector<float> w;
};
std::string parse_list(const std::string& s, std::vector<int>* vi, std::vector<float>* vf) {
    for (const char* p = s.c_str(); *p;) {
        char* end = nullptr;
        if (vi) vi->push_back((int) std::strtol(p, &end, 10));
        else vf->push_back(std::strtof(p, &end));
        if (end == p) return "a malformed number";
        p = end;
        if (*p == ',') ++p;
        else if (*p) return "a malformed list";
    }
    return "";
}

// forward (+ backward) of a batch file, packed into rows; the gradient accumulates in the session
std::string train_fb(Model& M, std::istringstream& in) {
    std::string name, path;
    in >> name >> path;
    auto it = g_tjobs.find(name);
    if (it == g_tjobs.end()) return "no training session " + name;
    TrainJob& J = *it->second;
    std::map<std::string, std::string> kv;
    if (std::string e = kv_get(in, kv, "TRAIN_FB"); !e.empty()) return e;
    const bool backward = !kv.count("backward") || kv["backward"] != "0";
    std::ifstream f(path);
    if (!f) return "cannot read " + path;
    std::vector<TrainSeq> seqs;
    std::string line;
    size_t n_tok = 0;
    while (std::getline(f, line)) {
        std::istringstream ls(line);
        std::string a, b;
        if (!(ls >> a >> b)) continue;
        TrainSeq q;
        if (std::string e = parse_list(a, &q.ids, nullptr); !e.empty()) return "batch line " + std::to_string(seqs.size() + 1) + ": " + e;
        if (std::string e = parse_list(b, nullptr, &q.w); !e.empty()) return "batch line " + std::to_string(seqs.size() + 1) + ": " + e;
        if (q.w.size() != q.ids.size()) return "batch line " + std::to_string(seqs.size() + 1) + ": ids and weights differ in length";
        if ((int) q.ids.size() > J.max_len)
            return "a sequence of " + std::to_string(q.ids.size()) + " tokens: longer than max_len " + std::to_string(J.max_len);
        for (int id : q.ids)
            if (id < 0 || id >= M.c.n_vocab) return "a token id out of the vocabulary";
        if (q.ids.size() < 2) continue;
        n_tok += q.ids.size();
        seqs.push_back(std::move(q));
    }
    if (seqs.empty()) return "no sequence of 2 tokens or more in " + path;
    // first-fit decreasing into rows of up to max_len tokens
    std::vector<int> order(seqs.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int) i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return seqs[a].ids.size() > seqs[b].ids.size(); });
    std::vector<std::vector<int>> rows;
    std::vector<int> fill;
    for (int i : order) {
        size_t r = 0;
        while (r < rows.size() && fill[r] + (int) seqs[i].ids.size() > J.max_len) ++r;
        if (r == rows.size()) rows.emplace_back(), fill.push_back(0);
        rows[r].push_back(i), fill[r] += (int) seqs[i].ids.size();
    }
    int T = 64;
    for (int x : fill) T = std::max(T, (x + 63) / 64 * 64);
    const double t0 = now();
    if (std::string e = train_resume(M, J, T); !e.empty()) return e;
    const int C = M.c.C;
    const size_t rb = (size_t) C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    const size_t np = J.trn->n_params();
    if (backward && g_train_preempt_on) {   // (the gradients so far, restored if a request stops this line)
        if (g_tgbak_n != np) {
            if (g_tgbak) cudaFree(g_tgbak), g_tgbak = nullptr, g_tgbak_n = 0;
            if (cudaMalloc(&g_tgbak, std::max<size_t>(np, 1) * 4) != cudaSuccess) cudaGetLastError(), g_tgbak = nullptr;
            else g_tgbak_n = np;
        }
        if (g_tgbak) CU(cudaMemcpyAsync(g_tgbak, J.trn->grads(), np * 4, cudaMemcpyDeviceToDevice, g_s));
    }
    double loss = 0, wsum = 0;
    int n_tgt = 0;
    std::vector<float> e((size_t) T * C), wt(T);
    std::vector<int> ids(T), target(T), seg(T);
    for (size_t r = 0; r < rows.size(); ++r) {
        beat("a training batch");
        int p = 0;
        for (int i : rows[r]) {
            const TrainSeq& q = seqs[i];
            const int n = (int) q.ids.size();
            for (int t = 0; t < n; ++t) {
                ids[p + t] = q.ids[t], seg[p + t] = p;
                // position p + t predicts token t + 1, weighted by w[t + 1]
                const bool has = t + 1 < n && q.w[t + 1] != 0.0f;
                target[p + t] = has ? q.ids[t + 1] : -1;
                wt[p + t] = has ? q.w[t + 1] : 0.0f;
                if (has) wsum += q.w[t + 1], ++n_tgt;
            }
            p += n;
        }
        for (int t = p; t < T; ++t) ids[t] = 0, seg[t] = p, target[t] = -1, wt[t] = 0.0f;   // (padding: its own)
        for (int t = 0; t < T; ++t) k::decode_host(M.embd_type, M.embd + (size_t) ids[t] * rb, C, e.data() + (size_t) t * C);
        CU(cudaMemcpyAsync(J.raw, e.data(), e.size() * 4, cudaMemcpyHostToDevice, g_s));
        k::rms(J.raw, M.embd_norm, T, C, M.c.eps, J.h0, g_s);
        CU(cudaStreamSynchronize(g_s));
        try {
            J.trn->set_segments(seg.data());
            loss += J.trn->run(J.h0, target.data(), wt.data(), backward);
        } catch (const tr::Preempted&) {
            if (backward && !g_tgbak) {   // (no copy to go back to: the session's last paused state, as for OOM)
                J.trn.reset();
                train_pause();
            } else if (backward) {
                CU(cudaMemcpyAsync(J.trn->grads(), g_tgbak, np * 4, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaStreamSynchronize(g_s));
            }
            std::printf("TRAIN_PREEMPTED %s s=%.3f\n", J.name.c_str(), now() - t0);
            return "";
        } catch (const tr::OutOfMemory&) {
            J.trn.reset();   // (this batch's gradient is lost with it: the session keeps its last paused state)
            const std::string pe = train_pause();
            return "out of VRAM during a batch" + (pe.empty() ? "" : "; " + pe);
        }
    }
    CU(cudaStreamSynchronize(g_s));
    const auto& st = J.trn->stats();
    std::printf("TRAIN_FB_OK %s loss=%.6f weight=%.6f targets=%d tokens=%zu sequences=%zu rows=%zu T=%d s=%.3f "
                "vram_work=%zu vram_ckpt=%zu lent=%d lent_bytes=%zu\n", J.name.c_str(), loss, wsum, n_tgt, n_tok,
                seqs.size(), rows.size(), T, now() - t0, st.vram_work, st.vram_ckpt, g_tlent ? 1 : 0, g_tlent_bytes);
    return "";
}

std::string train_optim(Model& M, std::istringstream& in) {
    std::string name;
    in >> name;
    auto it = g_tjobs.find(name);
    if (it == g_tjobs.end()) return "no training session " + name;
    TrainJob& J = *it->second;
    std::map<std::string, std::string> kv;
    if (std::string e = kv_get(in, kv, "TRAIN_OPTIM"); !e.empty()) return e;
    tr::AdamCfg a;
    for (auto& [k, v] : kv) {
        const float x = (float) std::atof(v.c_str());
        if (k == "lr") a.lr = x;
        else if (k == "b1") a.b1 = x;
        else if (k == "b2") a.b2 = x;
        else if (k == "eps") a.eps = x;
        else if (k == "wd") a.wd = x;
        else if (k == "clip") a.max_norm = x;
        else return "TRAIN_OPTIM: unknown key " + k;
    }
    if (J.P.empty() && g_tres != &J) return "no gradient yet (TRAIN_FB first)";
    if (std::string e = train_resume(M, J, J.T ? J.T : 64); !e.empty()) return e;
    J.trn->step(a);
    J.trn->zero_grad();
    CU(cudaStreamSynchronize(g_s));
    ++J.steps;
    std::printf("TRAIN_OPTIM_OK %s step=%d grad_norm=%.6g lr=%g\n", J.name.c_str(), J.trn->adam_t(),
                J.trn->stats().grad_norm, a.lr);
    return "";
}

std::string train_export(const Model& M, TrainJob& J, const std::string& path) {
    if (std::string e = train_sync(J); !e.empty()) return e;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return "cannot write " + path;
    const bool ok = std::fwrite(J.P.data(), 4, J.P.size(), f) == J.P.size();
    std::fclose(f);
    FILE* j = std::fopen((path + ".json").c_str(), "w");
    if (!ok || !j) return "cannot write " + path + (ok ? ".json" : "");
    static const char* site[tr::kLoraSites] = {"q", "k", "v", "o", "ffn"};
    std::fprintf(j, "{\"rank\": %d, \"alpha\": %g, \"layers\": [\n", J.lc.rank, J.lc.alpha);
    for (int l = 0; l < M.c.n_layer; ++l) {
        std::fprintf(j, "  {");
        for (int si = 0; si < tr::kLoraSites; ++si)
            std::fprintf(j, "%s\"%s\": {\"A\": %ld, \"B\": %ld, \"in\": %d, \"out\": %d}", si ? ", " : "", site[si],
                         J.offA[l][si], J.offB[l][si], J.site_in[si], J.site_out[si]);
        std::fprintf(j, "}%s\n", l + 1 < M.c.n_layer ? "," : "");
    }
    std::fprintf(j, "]}\n");
    std::fclose(j);
    return "";
}

// the state file: a header line, then P, Mo, Vo, G (float32, n each)
std::string train_save_state(TrainJob& J, const std::string& path) {
    if (std::string e = train_sync(J); !e.empty()) return e;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return "cannot write " + path;
    std::fprintf(f, "IK2LORASTATE 1 n=%zu t=%d rank=%d alpha=%g train_a=%d sites=%d%d%d%d%d\n", J.P.size(), J.t,
                 J.lc.rank, J.lc.alpha, J.lc.train_A ? 1 : 0, J.lc.site[0], J.lc.site[1], J.lc.site[2], J.lc.site[3],
                 J.lc.site[4]);
    bool ok = true;
    for (auto* v : {&J.P, &J.Mo, &J.Vo, &J.G}) ok = ok && std::fwrite(v->data(), 4, v->size(), f) == v->size();
    ok = std::fclose(f) == 0 && ok;
    return ok ? "" : "cannot write " + path;
}

std::string train_load_state(Model& M, TrainJob& J, const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot read " + path;
    char hdr[256] = {};
    if (!std::fgets(hdr, sizeof hdr, f)) return std::fclose(f), "not a LoRA state file";
    size_t n = 0;
    int t = 0, rank = 0, ta = 0;
    float alpha = 0;
    char sites[8] = {};
    if (std::sscanf(hdr, "IK2LORASTATE 1 n=%zu t=%d rank=%d alpha=%g train_a=%d sites=%5s", &n, &t, &rank, &alpha, &ta,
                    sites) != 6)
        return std::fclose(f), "not a LoRA state file";
    char want[8];
    std::snprintf(want, sizeof want, "%d%d%d%d%d", J.lc.site[0], J.lc.site[1], J.lc.site[2], J.lc.site[3], J.lc.site[4]);
    if (rank != J.lc.rank || std::string(sites) != want)
        return std::fclose(f), "the state's rank or sites differ from the session's";
    std::vector<float> P(n), Mo(n), Vo(n), G(n);
    bool ok = true;
    for (auto* v : {&P, &Mo, &Vo, &G}) ok = ok && std::fread(v->data(), 4, n, f) == n;
    std::fclose(f);
    if (!ok) return "a short LoRA state file";
    if (g_tres == &J)
        if (std::string e = train_pause(); !e.empty()) return e;
    if (J.offA.empty()) {   // (the offsets: from a Trainer once - a small one)
        if (std::string e = train_resume(M, J, 64); !e.empty()) return e;
        if (std::string e = train_pause(); !e.empty()) return e;
    }
    if (J.P.size() != n) return "the state has " + std::to_string(n) + " values, the session " + std::to_string(J.P.size());
    J.P = std::move(P), J.Mo = std::move(Mo), J.Vo = std::move(Vo), J.G = std::move(G), J.t = t, J.lc.alpha = alpha;
    J.lc.train_A = ta != 0;
    return "";
}

std::string rest_path(std::istringstream& in) {
    std::string path;
    std::getline(in, path);
    while (!path.empty() && std::isspace((unsigned char) path.front())) path.erase(path.begin());
    return path;
}

// the engine's TRAIN_* lines (and the pause any other line makes first); true: the line was one of them
bool train_command(Model& M, const std::string& cmd, std::istringstream& in) {
    if (cmd.rfind("TRAIN_", 0) != 0) {
        if (g_tres || g_tlent) {
            const std::string e = train_pause();
            // (requests are refused - ERR - while the pages are not mapped back; every line tries again)
            if (!e.empty()) std::fprintf(stderr, "NOTE maya-ik2: training paused, but %s; requests wait for it\n", e.c_str());
        }
        return false;
    }
    std::string e;
    auto session = [&](std::string& name) -> TrainJob* {
        in >> name;
        auto it = g_tjobs.find(name);
        if (it == g_tjobs.end()) e = "no training session " + name;
        return it == g_tjobs.end() ? nullptr : it->second.get();
    };
    std::string name;
    if (cmd == "TRAIN_CREATE") e = train_create(M, in);
    else if (cmd == "TRAIN_FB") e = train_fb(M, in);
    else if (cmd == "TRAIN_OPTIM") e = train_optim(M, in);
    else if (cmd == "TRAIN_EXPORT") {
        if (TrainJob* J = session(name)) {
            const std::string path = rest_path(in);
            e = train_export(M, *J, path);
            if (e.empty()) std::printf("TRAIN_EXPORTED %s values=%zu step=%d\n", path.c_str(), J->P.size(), J->t);
        }
    } else if (cmd == "TRAIN_SAVE_STATE" || cmd == "TRAIN_LOAD_STATE") {
        if (TrainJob* J = session(name)) {
            const std::string path = rest_path(in);
            e = cmd == "TRAIN_SAVE_STATE" ? train_save_state(*J, path) : train_load_state(M, *J, path);
            if (e.empty()) std::printf("TRAIN_STATE_OK %s step=%d values=%zu\n", name.c_str(), J->t, J->P.size());
        }
    } else if (cmd == "TRAIN_DELETE") {
        if (TrainJob* J = session(name)) {
            if (g_tres == J) e = train_pause();
            g_tjobs.erase(name);
            if (g_tjobs.empty()) tr::pinned_trim();   // (no session left: the pinned host blocks back)
            if (e.empty()) std::printf("TRAIN_DELETED %s\n", name.c_str());
        }
    } else if (cmd == "TRAIN_PAUSE") {
        e = train_pause();
        if (e.empty()) std::printf("TRAIN_PAUSED\n");
    } else e = "unknown " + cmd;
    if (!e.empty()) std::printf("ERR %s\n", e.c_str());
    std::fflush(stdout);
    return true;
}
