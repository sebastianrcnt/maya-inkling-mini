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
    int steps = 0, from = 1, rank = 16, q_chunk = 256;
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
    o.T = T, o.q_chunk = a.q_chunk, o.ckpt_host = a.host_ckpt;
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
