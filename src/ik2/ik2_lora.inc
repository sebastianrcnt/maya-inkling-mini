// src/ik2/ik2_lora.inc - LoRA adapters on the inference path (docs/ik2-lora-backward.md, docs/SETTINGS.md "LoRA
// adapters").  Included by ik2_main.cu in its anonymous namespace.
//
// Sites, as the training path (src/ik2/train) puts them: q, k, v (on their normed inputs, before the short convs), o
// (on the gated attention output) and ffn (a low-rank branch beside the MoE on its normed input, added to the MoE's
// output before its conv).  y += sum_i scale_i * alpha_i / rank_i * B_i (A_i x).
//
// Several adapters at once: the selected set's A rows are stacked, and its B columns (each times its scale) beside
// them, into one low-rank pair a site - the sum of the adapters exactly.  The set is built on the device when a request
// selects a different one than the last (host copies of every loaded adapter are kept).
//
// Nothing here runs while no adapter is selected: every hook is behind g_lora_on (host side), so the default path -
// its kernels, CUDA graphs and outputs - is the one without this file.  A request with adapters takes the plain path
// (forward(): no token graphs, no speculative / suffix decoding, no big prefill passes); one GPU only.

constexpr int kLoraSites = 5;   // q, k, v, o, ffn
constexpr int kLoraRMax = 512;  // the stacked rank a site, at most
const char* const kLoraSiteName[kLoraSites] = {"q", "k", "v", "o", "ffn"};

struct LoraPair {
    int R = 0;
    std::vector<float> A, B;   // [R][in], [out][R] (host)
};
struct LoraAdapter {
    std::string name, path;
    int rank = 0;
    float alpha = 0;
    uint64_t hash = 0;          // of the file's bytes: the prefix cache's key (with the scale)
    size_t bytes = 0;
    std::vector<std::array<LoraPair, kLoraSites>> L;   // [layer][site]
};
struct LoraDevSite {
    int R = 0;
    float *A = nullptr, *B = nullptr;   // device [R][in], [out][R] (B times scale * alpha / rank)
};

const char* lora_unsupported();   // (ik2_main.cu: why this engine's layout does not run adapters, or null)

std::vector<LoraAdapter> g_adapters;
bool g_lora_on = false;                      // the request being run selected adapters (and they are on the device)
const bool g_lora_slow = getenv("IK2_LORA_FAST") && !std::atoi(getenv("IK2_LORA_FAST"));   // (=0: adapters on the plain path, as before)
const bool g_lora_nospec = getenv("IK2_LORA_SPEC") && !std::atoi(getenv("IK2_LORA_SPEC"));   // (adapters: no drafting)
std::string g_lora_built;                    // the set on the device (its canonical text), "" none
std::vector<std::array<LoraDevSite, kLoraSites>> g_lora_dev;
float *g_lora_u = nullptr, *g_lora_uf = nullptr;   // [rows][kLoraRMax]
int g_lora_u_rows = 0;
constexpr int kLoraWinRows = 8;   // (the token path's and a speculative window's rows: kBlockMax)
int g_lora_gen = 0;   // bumped when the device set or the scratch moves: the token / window graphs with adapters re-recorded
std::vector<void*> g_lora_allocs;

int lora_in_dim(const Config& c, int s) { return s == 3 ? c.H * c.D : c.C; }
int lora_out_dim(const Config& c, int s) {
    return s == 0 ? c.H * c.D : (s == 1 || s == 2) ? c.KV * c.D : c.C;
}

__global__ void lora_down_kernel(const uint16_t* __restrict__ x16, int in, const float* __restrict__ A, int R,
                                 float* __restrict__ u) {
    extern __shared__ float xs[];
    const int t = blockIdx.x;
    for (int k = threadIdx.x; k < in; k += blockDim.x) xs[k] = __half2float(__ushort_as_half(x16[(size_t) t * in + k]));
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int j = warp; j < R; j += nw) {
        const float* a = A + (size_t) j * in;
        float s = 0.0f;
        for (int k = lane; k < in; k += 32) s = fmaf(a[k], xs[k], s);
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (!lane) u[(size_t) t * kLoraRMax + j] = s;
    }
}
__global__ void lora_up_kernel(const float* __restrict__ u, int R, const float* __restrict__ B, int out,
                               float* __restrict__ y, int ldy) {
    __shared__ float us[kLoraRMax];
    const int t = blockIdx.y;
    for (int j = threadIdx.x; j < R; j += blockDim.x) us[j] = u[(size_t) t * kLoraRMax + j];
    __syncthreads();
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out) return;
    const float* b = B + (size_t) o * R;
    float s = 0.0f;
    for (int j = 0; j < R; ++j) s = fmaf(b[j], us[j], s);
    y[(size_t) t * ldy + o] += s;
}

bool lora_rows(int T) {   // (the scratch for T rows)
    if (T <= g_lora_u_rows) return true;
    float *u = nullptr, *uf = nullptr;
    if (cudaMalloc(&u, (size_t) T * kLoraRMax * 4) != cudaSuccess) return cudaGetLastError(), false;
    if (cudaMalloc(&uf, (size_t) T * kLoraRMax * 4) != cudaSuccess) return cudaFree(u), cudaGetLastError(), false;
    CU(cudaStreamSynchronize(g_s));
    if (g_lora_u) cudaFree(g_lora_u), cudaFree(g_lora_uf);
    g_lora_u = u, g_lora_uf = uf, g_lora_u_rows = T;
    ++g_lora_gen;
    return true;
}

// ---- the resident token path and the speculative window (fast_token_launches / fast_block_launches): the same sites
// from the paths' F32 inputs (x [T] rows of ldx), inside their CUDA graphs (recorded apart from the graphs without
// adapters, again when g_lora_gen moves).  Their sums differ from the plain path's (FP16 inputs) in rounding only.
__global__ void lora_down_x32_kernel(const float* __restrict__ x, int ldx, int in, const float* __restrict__ A, int R,
                                     float* __restrict__ u) {
    const int t = blockIdx.x;
    const float* xr = x + (size_t) t * ldx;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int j = warp; j < R; j += nw) {
        const float* a = A + (size_t) j * in;
        float s = 0.0f;
        for (int k = lane; k < in; k += 32) s = fmaf(a[k], xr[k], s);
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (!lane) u[(size_t) t * kLoraRMax + j] = s;
    }
}
void lora_site32(const Config& c, int l, int s, const float* x, int ldx, int T, float* y, int ldy) {
    if (!g_lora_on || T <= 0) return;
    const LoraDevSite& d = g_lora_dev[l][s];
    if (!d.R) return;
    if (T > g_lora_u_rows) die("lora: the token path's scratch too small");   // (lora_activate sized it)
    const int in = lora_in_dim(c, s), out = lora_out_dim(c, s);
    lora_down_x32_kernel<<<T, 256, 0, g_s>>>(x, ldx, in, d.A, d.R, g_lora_u);
    lora_up_kernel<<<dim3((out + 255) / 256, T), 256, 0, g_s>>>(g_lora_u, d.R, d.B, out, y, ldy);
}
void lora_ffn_down32(const Config& c, int l, const float* x, int T) {
    if (!g_lora_on || T <= 0 || !g_lora_dev[l][4].R) return;
    if (T > g_lora_u_rows) die("lora: the token path's scratch too small");
    lora_down_x32_kernel<<<T, 256, 0, g_s>>>(x, c.C, c.C, g_lora_dev[l][4].A, g_lora_dev[l][4].R, g_lora_uf);
}
// one token: the experts' combine, the ffn site's up product onto it, the MoE's short conv (moe_combine_conv's
// arithmetic with the adapter's term in the sum)
__global__ void lora_moe_combine_conv_kernel(const float* __restrict__ y, const int* __restrict__ inv,
                                             const float* __restrict__ wt, int K, int C, const float* __restrict__ u,
                                             int R, const float* __restrict__ B, float* hist,
                                             const float* __restrict__ w, const float* res, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = 0.0f;
    for (int k = 0; k < K; ++k) a += wt[k] * y[(size_t) inv[k] * C + c];
    const float* b = B + (size_t) c * R;
    float d = 0.0f;
    for (int j = 0; j < R; ++j) d = fmaf(b[j], u[j], d);
    a += d;
    const float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
    const float* wc = w + (size_t) c * 4;
    float o = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * a;
    if (res) o += res[c];
    out[c] = o;
    hist[c] = h1;
    hist[(size_t) C + c] = h2;
    hist[(size_t) 2 * C + c] = a;
}
bool lora_ffn_on(int l) { return g_lora_on && g_lora_dev[l][4].R; }
void lora_moe_combine_conv(int C, int l, const float* y, const int* inv, const float* wt, int K, float* hist,
                           const float* w, const float* res, float* out) {
    const LoraDevSite& d = g_lora_dev[l][4];
    lora_moe_combine_conv_kernel<<<(unsigned) ((C + 127) / 128), 128, 0, g_s>>>(y, inv, wt, K, C, g_lora_uf, d.R,
                                                                                    d.B, hist, w, res, out);
}

// y [T] rows (ldy) += the selected set's site s of layer l over x16 [T][in] (the base projection's own FP16 input)
void lora_site(const Config& c, int l, int s, const uint16_t* x16, int T, float* y, int ldy, float* u = nullptr) {
    if (!g_lora_on || T <= 0) return;
    const LoraDevSite& d = g_lora_dev[l][s];
    if (!d.R) return;
    if (!lora_rows(T)) die("lora: no VRAM for the adapters' scratch");
    const int in = lora_in_dim(c, s), out = lora_out_dim(c, s);
    if (!u) u = g_lora_u;
    lora_down_kernel<<<T, 256, (size_t) in * 4, g_s>>>(x16, in, d.A, d.R, u);
    lora_up_kernel<<<dim3((out + 255) / 256, T), 256, 0, g_s>>>(u, d.R, d.B, out, y, ldy);
}
// the ffn site in two halves: its down product right after the FFN norm (x16 is reused by the experts), its up
// product onto the MoE's output
void lora_ffn_down(const Config& c, int l, const uint16_t* x16, int T) {
    if (!g_lora_on || T <= 0 || !g_lora_dev[l][4].R) return;
    if (!lora_rows(T)) die("lora: no VRAM for the adapters' scratch");
    lora_down_kernel<<<T, 256, (size_t) c.C * 4, g_s>>>(x16, c.C, g_lora_dev[l][4].A, g_lora_dev[l][4].R, g_lora_uf);
}
void lora_ffn_up(const Config& c, int l, float* y, int T) {
    if (!g_lora_on || T <= 0 || !g_lora_dev[l][4].R) return;
    lora_up_kernel<<<dim3((c.C + 255) / 256, T), 256, 0, g_s>>>(g_lora_uf, g_lora_dev[l][4].R, g_lora_dev[l][4].B, c.C,
                                                                   y, c.C);
}

// ---- a small JSON reader (the training path's adapter description, safetensors headers, PEFT's adapter_config.json)
struct Js {
    enum K { kNull, kNum, kStr, kArr, kObj, kBool } k = kNull;
    double n = 0;
    std::string s;
    std::vector<Js> a;
    std::vector<std::pair<std::string, Js>> o;
    const Js* get(const std::string& key) const {
        for (auto& kv : o)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};
bool js_parse(const char*& p, const char* e, Js& v, int depth = 0) {
    auto ws = [&]() { while (p < e && std::isspace((unsigned char) *p)) ++p; };
    ws();
    if (p >= e || depth > 64) return false;
    if (*p == '{' || *p == '[') {
        const bool obj = *p == '{';
        v.k = obj ? Js::kObj : Js::kArr;
        ++p;
        ws();
        if (p < e && *p == (obj ? '}' : ']')) return ++p, true;
        for (;;) {
            std::string key;
            if (obj) {
                Js ks;
                if (!js_parse(p, e, ks, depth + 1) || ks.k != Js::kStr) return false;
                key = ks.s;
                ws();
                if (p >= e || *p != ':') return false;
                ++p;
            }
            Js x;
            if (!js_parse(p, e, x, depth + 1)) return false;
            if (obj) v.o.emplace_back(key, std::move(x));
            else v.a.push_back(std::move(x));
            ws();
            if (p < e && *p == ',') { ++p; continue; }
            if (p < e && *p == (obj ? '}' : ']')) return ++p, true;
            return false;
        }
    }
    if (*p == '"') {
        v.k = Js::kStr;
        for (++p; p < e && *p != '"'; ++p) {
            if (*p == '\\' && p + 1 < e) {
                ++p;
                if (*p == 'u') { p += 4; v.s += '?'; continue; }   // (not in the names read here)
                v.s += *p == 'n' ? '\n' : *p == 't' ? '\t' : *p;
            } else v.s += *p;
        }
        return p < e ? (++p, true) : false;
    }
    if (!std::strncmp(p, "true", std::min<size_t>(4, e - p))) return v.k = Js::kBool, v.n = 1, p += 4, true;
    if (!std::strncmp(p, "false", std::min<size_t>(5, e - p))) return v.k = Js::kBool, v.n = 0, p += 5, true;
    if (!std::strncmp(p, "null", std::min<size_t>(4, e - p))) return v.k = Js::kNull, p += 4, true;
    char* q = nullptr;
    v.n = std::strtod(p, &q);
    if (q == p) return false;
    v.k = Js::kNum;
    p = q;
    return true;
}
bool js_read(const std::string& text, Js& v) {
    const char* p = text.data();
    return js_parse(p, text.data() + text.size(), v);
}
bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}
uint64_t fnv64(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
float half_bits(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (!m) u = s;
        else {   // subnormal
            float f = std::ldexp((float) m, -24);
            return s ? -f : f;
        }
    } else if (e == 31) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// the training path's adapters: PATH (F32 values) and PATH.json (src/ik2/train/ik2_train_bridge.inc writes both)
std::string lora_read_trainer(const Config& c, const std::string& path, LoraAdapter& ad, std::string& blob) {
    std::string meta;
    if (!read_file(path, blob)) return "cannot read " + path;
    if (!read_file(path + ".json", meta)) return "cannot read " + path + ".json";
    Js j;
    if (!js_read(meta, j) || j.k != Js::kObj) return path + ".json: not JSON";
    const Js *r = j.get("rank"), *al = j.get("alpha"), *ly = j.get("layers");
    if (!r || !al || !ly || ly->k != Js::kArr) return path + ".json: rank, alpha and layers expected";
    ad.rank = (int) r->n, ad.alpha = (float) al->n;
    if ((int) ly->a.size() != c.n_layer) return "the adapter has " + std::to_string(ly->a.size()) + " layers, the model " +
                                                 std::to_string(c.n_layer);
    const size_t nf = blob.size() / 4;
    const float* v = (const float*) blob.data();
    for (int l = 0; l < c.n_layer; ++l)
        for (int s = 0; s < kLoraSites; ++s) {
            const Js* x = ly->a[l].get(kLoraSiteName[s]);
            if (!x) continue;
            const Js *oa = x->get("A"), *ob = x->get("B"), *in = x->get("in"), *out = x->get("out");
            if (!oa || !ob || oa->n < 0 || ob->n < 0) continue;
            if (!in || !out || (int) in->n != lora_in_dim(c, s) || (int) out->n != lora_out_dim(c, s))
                return std::string("site ") + kLoraSiteName[s] + " of layer " + std::to_string(l) +
                       ": its shape does not fit the model";
            const size_t ia = (size_t) oa->n, ib = (size_t) ob->n, ni = (size_t) in->n, no = (size_t) out->n;
            const size_t R = (size_t) ad.rank;
            if (ia + R * ni > nf || ib + no * R > nf) return "the values end before the description's offsets";
            LoraPair& P = ad.L[l][s];
            P.R = ad.rank;
            P.A.assign(v + ia, v + ia + R * ni);
            P.B.assign(v + ib, v + ib + no * R);
        }
    return "";
}

// PEFT's safetensors (and adapter_config.json beside it: r, lora_alpha): ...layers.N.self_attn.{q,k,v,o}_proj (or
// attn_q / attn_k / attn_v / attn_output) .lora_A / .lora_B .weight, F32 / F16 / BF16
std::string lora_read_peft(const Config& c, const std::string& path, LoraAdapter& ad, std::string& blob) {
    if (!read_file(path, blob) || blob.size() < 8) return "cannot read " + path;
    uint64_t hn = 0;
    std::memcpy(&hn, blob.data(), 8);
    if (hn > blob.size() - 8) return path + ": not safetensors";
    Js h;
    if (!js_read(blob.substr(8, hn), h) || h.k != Js::kObj) return path + ": its header is not JSON";
    const size_t base = 8 + hn;
    ad.rank = 0;
    ad.alpha = 0;
    {
        const std::string dir = path.find('/') == std::string::npos ? "." : path.substr(0, path.rfind('/'));
        std::string cfg;
        Js cj;
        if (read_file(dir + "/adapter_config.json", cfg) && js_read(cfg, cj) && cj.k == Js::kObj) {
            if (const Js* a = cj.get("lora_alpha")) ad.alpha = (float) a->n;
            if (const Js* r = cj.get("r")) ad.rank = (int) r->n;
        }
    }
    static const char* names[4][2] = {{"q_proj", "attn_q"}, {"k_proj", "attn_k"}, {"v_proj", "attn_v"},
                                      {"o_proj", "attn_output"}};
    int n_got = 0;
    for (auto& kv : h.o) {
        const std::string& k = kv.first;
        if (k == "__metadata__") continue;
        const size_t lp = k.find("layers.");
        const size_t bp = k.find("blk.");
        const size_t at = lp != std::string::npos ? lp + 7 : bp != std::string::npos ? bp + 4 : std::string::npos;
        if (at == std::string::npos) continue;
        const int l = std::atoi(k.c_str() + at);
        int s = -1;
        for (int i = 0; i < 4 && s < 0; ++i)
            if (k.find(std::string(".") + names[i][0] + ".") != std::string::npos ||
                k.find(std::string(".") + names[i][1] + ".") != std::string::npos)
                s = i;
        const bool isA = k.find("lora_A") != std::string::npos, isB = k.find("lora_B") != std::string::npos;
        if (s < 0 || (!isA && !isB)) continue;
        if (l < 0 || l >= c.n_layer) return k + ": no such layer";
        const Js *dt = kv.second.get("dtype"), *sh = kv.second.get("shape"), *of = kv.second.get("data_offsets");
        if (!dt || !sh || !of || sh->a.size() != 2 || of->a.size() != 2) return k + ": a 2-d tensor expected";
        const int rows = (int) sh->a[0].n, cols = (int) sh->a[1].n;
        const int want_r = isA ? 0 : lora_out_dim(c, s), want_c = isA ? lora_in_dim(c, s) : 0;
        const int r = isA ? rows : cols;
        if ((isA && cols != want_c) || (isB && rows != want_r))
            return k + ": shape " + std::to_string(rows) + "x" + std::to_string(cols) + " does not map onto the model";
        if (ad.rank == 0) ad.rank = r;
        if (r != ad.rank) return k + ": rank " + std::to_string(r) + ", the others " + std::to_string(ad.rank);
        const size_t o0 = (size_t) of->a[0].n, o1 = (size_t) of->a[1].n, n = (size_t) rows * cols;
        if (base + o1 > blob.size() || o1 < o0) return k + ": its data passes the file's end";
        std::vector<float> v(n);
        const uint8_t* src = (const uint8_t*) blob.data() + base + o0;
        if (dt->s == "F32" && o1 - o0 == n * 4) std::memcpy(v.data(), src, n * 4);
        else if ((dt->s == "F16" || dt->s == "BF16") && o1 - o0 == n * 2)
            for (size_t i = 0; i < n; ++i) {
                uint16_t b;
                std::memcpy(&b, src + 2 * i, 2);
                if (dt->s == "F16") v[i] = half_bits(b);
                else {
                    const uint32_t u = (uint32_t) b << 16;
                    std::memcpy(&v[i], &u, 4);
                }
            }
        else return k + ": dtype " + dt->s + " (F32, F16 and BF16 read)";
        LoraPair& P = ad.L[l][s];
        P.R = r;
        (isA ? P.A : P.B) = std::move(v);
        ++n_got;
    }
    if (!n_got) return path + ": no q / k / v / o LoRA tensors in it";
    for (int l = 0; l < c.n_layer; ++l)
        for (int s = 0; s < kLoraSites; ++s) {
            LoraPair& P = ad.L[l][s];
            if (P.R && (P.A.empty() || P.B.empty())) return "layer " + std::to_string(l) + " " + kLoraSiteName[s] +
                                                            ": lora_A without lora_B (or the other way)";
        }
    if (ad.alpha == 0) ad.alpha = (float) ad.rank;   // (no adapter_config.json: scale 1)
    return "";
}

std::string lora_load(const Config& c, const std::string& name, const std::string& path) {
    if (name.empty() || name.find_first_of(":, =") != std::string::npos) return "a name without : , = or spaces";
    for (auto& a : g_adapters)
        if (a.name == name) return "an adapter named " + name + " is loaded (unload it first)";
    LoraAdapter ad;
    ad.name = name, ad.path = path;
    ad.L.resize(c.n_layer);
    std::string blob;
    const bool st = path.size() > 12 && path.compare(path.size() - 12, 12, ".safetensors") == 0;
    const std::string e = st ? lora_read_peft(c, path, ad, blob) : lora_read_trainer(c, path, ad, blob);
    if (!e.empty()) return e;
    if (ad.rank <= 0 || ad.rank > kLoraRMax) return "rank " + std::to_string(ad.rank);
    ad.hash = fnv64(blob.data(), blob.size(), fnv64(&ad.alpha, 4));
    for (auto& ly : ad.L)
        for (auto& P : ly) ad.bytes += (P.A.size() + P.B.size()) * 4;
    g_adapters.push_back(std::move(ad));
    return "";
}
std::string lora_unload(const std::string& name) {
    for (size_t i = 0; i < g_adapters.size(); ++i)
        if (g_adapters[i].name == name) {
            g_adapters.erase(g_adapters.begin() + (long) i);
            g_lora_built = "\x01";   // (the device set may hold it: built again at the next use)
            return "";
        }
    return "no adapter named " + name;
}

struct LoraSel {
    std::vector<std::pair<const LoraAdapter*, float>> use;
    std::string key;   // canonical: name:scale,... sorted by name
    uint64_t sig = 0;  // 0: none
};
// "name[:scale],name[:scale]" -> the selection ("" and scales of 0 select nothing)
std::string lora_select(const std::string& spec, LoraSel& sel) {
    sel = LoraSel{};
    std::vector<std::pair<std::string, float>> want;
    for (size_t p = 0; p < spec.size();) {
        size_t q = spec.find(',', p);
        if (q == std::string::npos) q = spec.size();
        std::string item = spec.substr(p, q - p);
        p = q + 1;
        if (item.empty()) continue;
        float sc = 1.0f;
        const size_t col = item.rfind(':');
        if (col != std::string::npos) {
            char* end = nullptr;
            sc = std::strtof(item.c_str() + col + 1, &end);
            if (!end || *end || !std::isfinite(sc)) return "adapter " + item + ": the scale is not a number";
            item.resize(col);
        }
        for (auto& w : want)
            if (w.first == item) return "adapter " + item + " selected twice";
        if (sc != 0.0f) want.emplace_back(item, sc);
    }
    std::sort(want.begin(), want.end());
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (auto& w : want) {
        const LoraAdapter* a = nullptr;
        for (auto& x : g_adapters)
            if (x.name == w.first) a = &x;
        if (!a) return "no adapter named " + w.first + " is loaded";
        sel.use.emplace_back(a, w.second);
        char buf[64];
        std::snprintf(buf, sizeof buf, ":%.9g,", w.second);
        sel.key += w.first + buf;
        h = fnv64(&a->hash, 8, h);
        h = fnv64(&w.second, 4, h);
    }
    sel.sig = sel.use.empty() ? 0 : (h | 1);
    return "";
}
void lora_free_dev() {
    if (!g_lora_allocs.empty()) CU(cudaStreamSynchronize(g_s));
    for (void* p : g_lora_allocs) cudaFree(p);
    g_lora_allocs.clear();
    g_lora_dev.clear();
    g_lora_built.clear();
}
// the selection on the device (the stacked pairs) and g_lora_on; "" or why not
std::string lora_activate(const Config& c, const LoraSel& sel) {
    g_lora_on = false;
    if (sel.use.empty()) return "";
    if (const char* why = lora_unsupported()) return why;
    if (g_lora_built != sel.key) {
        lora_free_dev();
        g_lora_dev.assign(c.n_layer, {});
        for (int l = 0; l < c.n_layer; ++l)
            for (int s = 0; s < kLoraSites; ++s) {
                int R = 0;
                for (auto& u : sel.use) R += u.first->L[l][s].R;
                if (!R) continue;
                if (R > kLoraRMax) return lora_free_dev(), "the selected adapters' ranks add up past 512";
                const int in = lora_in_dim(c, s), out = lora_out_dim(c, s);
                std::vector<float> A((size_t) R * in), B((size_t) out * R);
                int r0 = 0;
                for (auto& u : sel.use) {
                    const LoraPair& P = u.first->L[l][s];
                    if (!P.R) continue;
                    const float k = u.second * u.first->alpha / (float) u.first->rank;
                    std::copy(P.A.begin(), P.A.end(), A.begin() + (size_t) r0 * in);
                    for (int o = 0; o < out; ++o)
                        for (int j = 0; j < P.R; ++j) B[(size_t) o * R + r0 + j] = k * P.B[(size_t) o * P.R + j];
                    r0 += P.R;
                }
                LoraDevSite& d = g_lora_dev[l][s];
                if (cudaMalloc(&d.A, A.size() * 4) != cudaSuccess || (g_lora_allocs.push_back(d.A), false) ||
                    cudaMalloc(&d.B, B.size() * 4) != cudaSuccess) {
                    cudaGetLastError();
                    lora_free_dev();
                    return "no VRAM for the adapters";
                }
                g_lora_allocs.push_back(d.B);
                CU(cudaMemcpy(d.A, A.data(), A.size() * 4, cudaMemcpyHostToDevice));
                CU(cudaMemcpy(d.B, B.data(), B.size() * 4, cudaMemcpyHostToDevice));
                d.R = R;
            }
        g_lora_built = sel.key;
        ++g_lora_gen;
    }
    if (!lora_rows(kLoraWinRows)) return "no VRAM for the adapters' scratch";
    g_lora_on = true;
    return "";
}
// the engine's protocol lines: LORA_LOAD <name> <path> / LORA_UNLOAD <name> / LORA_LIST
bool lora_command(const Config& c, const std::string& cmd, std::istringstream& in) {
    if (cmd != "LORA_LOAD" && cmd != "LORA_UNLOAD" && cmd != "LORA_LIST") return false;
    std::string name, path, e;
    if (cmd == "LORA_LOAD") {
        in >> name;
        std::getline(in, path);
        while (!path.empty() && std::isspace((unsigned char) path.front())) path.erase(path.begin());
        e = name.empty() || path.empty() ? "LORA_LOAD <name> <path>" : lora_load(c, name, path);
        if (e.empty()) {
            const LoraAdapter& a = g_adapters.back();
            int n_sites = 0;
            for (auto& ly : a.L)
                for (auto& P : ly) n_sites += P.R > 0;
            std::printf("LORA_OK %s rank=%d alpha=%g sites=%d bytes=%zu hash=%016llx\n", name.c_str(), a.rank, a.alpha,
                        n_sites, a.bytes, (unsigned long long) a.hash);
        }
    } else if (cmd == "LORA_UNLOAD") {
        in >> name;
        e = lora_unload(name);
        if (e.empty()) std::printf("LORA_OK %s unloaded\n", name.c_str());
    } else {
        std::string s;
        for (auto& a : g_adapters) {
            char buf[96];
            std::snprintf(buf, sizeof buf, ":%d:%g:%016llx", a.rank, a.alpha, (unsigned long long) a.hash);
            s += (s.empty() ? "" : ",") + a.name + buf;
        }
        std::printf("LORA_LIST %s\n", s.c_str());
    }
    if (!e.empty()) std::printf("ERR %s\n", e.c_str());
    std::fflush(stdout);
    return true;
}
