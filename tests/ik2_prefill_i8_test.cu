// tests/ik2_prefill_i8_test.cu - k::experts_i8_* (the prompt's experts on the INT8 tensor cores) against an FP64
// reference.  Checks:
//  exact: weights whose int8 form is exact (NVFP4 with a block's four sub-block scales equal; Q8_0) - the down's y
//         against W_down . (hq * hs) in FP64 (only F32 summing error left), and h against SwiGLU of W . x_q with the
//         host's own int8 x (within half a step of h's int8 grid);
//  error: random (or real, from a file) blocks and FP16 x with outlier channels - h and y against the FP64 reference
//         of the FP16 inputs, beside the FP16 path's own error (h rounded to FP16, as the cuBLAS path's h16).
// Usage: ik2_prefill_i8_test [real_nvfp4.bin real_q8.bin]  (a blob: gate F rows, up F rows, down C rows)
#include "ik2_kernels.cuh"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = ik2::k;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

static const int C = 2304, F = 1152;
static int g_fail = 0;

static uint8_t ue4m3_byte(std::mt19937& rng, int e_lo, int e_hi) {
    std::uniform_int_distribution<int> de(e_lo, e_hi), dm(0, 7);
    uint8_t v;
    do v = (uint8_t) ((de(rng) << 3) | dm(rng));
    while (v == 0x7F);
    return v;
}
// rows x K values of `type` blocks; eq: an NVFP4 block's four sub-block scales the same
static std::vector<uint8_t> rand_blocks(int type, int rows, int K, bool eq, std::mt19937& rng) {
    std::uniform_int_distribution<int> db(0, 255);
    std::vector<uint8_t> b;
    if (type == k::kNVFP4) {
        b.resize((size_t) rows * K / 64 * 36);
        for (size_t i = 0; i < b.size(); i += 36) {
            const uint8_t s0 = ue4m3_byte(rng, 5, 9);
            for (int j = 0; j < 4; ++j) b[i + j] = eq ? s0 : ue4m3_byte(rng, 5, 9);
            for (int j = 4; j < 36; ++j) b[i + j] = (uint8_t) db(rng);
        }
    } else {
        b.resize((size_t) rows * K / 32 * 34);
        std::normal_distribution<float> dn(0.0f, 1.0f);
        for (size_t i = 0; i < b.size(); i += 34) {
            const __half d = __float2half(0.002f * (0.5f + std::fabs(dn(rng))));
            std::memcpy(&b[i], &d, 2);
            for (int j = 2; j < 34; ++j) b[i + j] = (uint8_t) db(rng);
        }
    }
    return b;
}

static float swiglu(double g, double u, double gcap, double ucap) {
    return (float) (gcap * std::tanh(g / gcap) * (1.0 / (1.0 + std::exp(-g))) * ucap * std::tanh(u / ucap));
}
static double h2d(uint16_t h) {
    __half x;
    std::memcpy(&x, &h, 2);
    return (double) __half2float(x);
}

struct Err {
    double se = 0, sr = 0, mx = 0, mr = 0;
    void add(double got, double ref) {
        const double e = got - ref;
        se += e * e, sr += ref * ref, mx = std::max(mx, std::fabs(e)), mr = std::max(mr, std::fabs(ref));
    }
    double rms() const { return std::sqrt(se / std::max(sr, 1e-300)); }
    double maxrel() const { return mx / std::max(mr, 1e-300); }
};

// one case: experts with the given blobs (gate_up rows [2F][C], down [C][F] blocks of type), counts per expert
static void run_case(const char* name, int type, const std::vector<std::vector<uint8_t>>& gu_b,
                     const std::vector<std::vector<uint8_t>>& dn_b, const std::vector<int>& cnt, int T, bool exact,
                     std::mt19937& rng) {
    const int E = (int) cnt.size();
    const int kg = k::experts_i8_group(type);
    const float gcap = 30.0f, ucap = 30.0f;
    int S = 0;
    std::vector<int> start(E + 1, 0);
    for (int e = 0; e < E; ++e) start[e + 1] = start[e] + cnt[e], S += cnt[e];
    // x: FP16 normal with a few outlier channels (or, exact: on the int8 grid of its own groups)
    std::normal_distribution<float> dn(0.0f, 1.0f);
    std::vector<uint16_t> x16((size_t) T * C);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c) {
            float v = 0.3f * dn(rng);
            if (c % 397 == 11) v *= 30.0f;
            const __half h = __float2half(v);
            std::memcpy(&x16[(size_t) t * C + c], &h, 2);
        }
    std::vector<int> gidx(S);
    std::uniform_int_distribution<int> dt(0, T - 1);
    for (int i = 0; i < S; ++i) gidx[i] = dt(rng);
    std::vector<float> sg(S), su(S);
    for (int i = 0; i < S; ++i) sg[i] = 0.8f + 0.4f * (float) (i % 7) / 7.0f, su[i] = 1.1f - 0.3f * (float) (i % 5) / 5.0f;
    std::vector<int> tiles;
    for (int e = 0; e < E; ++e)
        for (int m0 = 0; m0 < cnt[e]; m0 += 128) tiles.insert(tiles.end(), {e, start[e] + m0, std::min(128, cnt[e] - m0), 0});
    const int nt = (int) tiles.size() / 4;

    // device
    const size_t blob_gu = gu_b[0].size(), blob = blob_gu + dn_b[0].size();
    std::vector<uint8_t*> eptr_h(E);
    for (int e = 0; e < E; ++e) {
        CK(cudaMalloc(&eptr_h[e], blob));
        CK(cudaMemcpy(eptr_h[e], gu_b[e].data(), blob_gu, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(eptr_h[e] + blob_gu, dn_b[e].data(), dn_b[e].size(), cudaMemcpyHostToDevice));
    }
    uint8_t** eptr;
    int *tiles_d, *gidx_d;
    uint16_t* x_d;
    int8_t *xq, *hq;
    float *xs, *hs, *y, *sg_d, *su_d;
    CK(cudaMalloc(&eptr, E * sizeof(void*)));
    CK(cudaMemcpy(eptr, eptr_h.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&tiles_d, tiles.size() * 4));
    CK(cudaMemcpy(tiles_d, tiles.data(), tiles.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&gidx_d, S * 4));
    CK(cudaMemcpy(gidx_d, gidx.data(), S * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&sg_d, S * 4));
    CK(cudaMemcpy(sg_d, sg.data(), S * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&su_d, S * 4));
    CK(cudaMemcpy(su_d, su.data(), S * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&x_d, x16.size() * 2));
    CK(cudaMemcpy(x_d, x16.data(), x16.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&xq, (size_t) T * C));
    CK(cudaMalloc(&xs, (size_t) T * C / kg * 4));
    CK(cudaMalloc(&hq, (size_t) S * F));
    CK(cudaMalloc(&hs, (size_t) S * F / kg * 4));
    CK(cudaMalloc(&y, (size_t) S * C * 4));
    k::quant_rows_i8(x_d, T, C, kg, xq, xs, 0);
    k::experts_i8_gu((const uint8_t* const*) eptr, tiles_d, nt, type, blob_gu / 2, xq, xs, gidx_d, C, F, sg_d, su_d,
                     gcap, ucap, hq, hs, 0);
    k::experts_i8_down((const uint8_t* const*) eptr, tiles_d, nt, type, blob_gu, hq, hs, C, F, y, 0);
    CK(cudaDeviceSynchronize());
    // timing (the layer's shape at chunk 4096 is bigger; this only shows the kernels run)
    std::vector<int8_t> xq_h((size_t) T * C), hq_h((size_t) S * F);
    std::vector<float> xs_h((size_t) T * C / kg), hs_h((size_t) S * F / kg), y_h((size_t) S * C);
    CK(cudaMemcpy(xq_h.data(), xq, xq_h.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(xs_h.data(), xs, xs_h.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hq_h.data(), hq, hq_h.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs_h.data(), hs, hs_h.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_h.data(), y, y_h.size() * 4, cudaMemcpyDeviceToHost));

    // the host's int8 x (the kernel's arithmetic in F32): must match the GPU's exactly
    long x_mis = 0;
    std::vector<double> xqd((size_t) T * C);
    for (int t = 0; t < T; ++t)
        for (int g0 = 0; g0 < C; g0 += kg) {
            float a = 0.0f;
            for (int j = 0; j < kg; ++j) a = std::max(a, (float) std::fabs(h2d(x16[(size_t) t * C + g0 + j])));
            const float id = a > 0.0f ? 127.0f / a : 0.0f, d = a * (1.0f / 127.0f);
            for (int j = 0; j < kg; ++j) {
                const int q = (int) std::nearbyint((float) h2d(x16[(size_t) t * C + g0 + j]) * id);
                if (q != xq_h[(size_t) t * C + g0 + j]) ++x_mis;
                xqd[(size_t) t * C + g0 + j] = (double) q * (double) d;
            }
            if (xs_h[(size_t) t * (C / kg) + g0 / kg] != d) ++x_mis;
        }

    // reference
    Err eh, ey, ey16, eyd, ehq;
    double h_lsb_viol = 0;
    std::vector<float> wgu((size_t) 2 * F * C), wdn((size_t) C * F);
    std::vector<double> href(F), hq_ref(F), hgot(F);
    for (int e = 0; e < E; ++e) {
        k::decode_host(type, gu_b[e].data(), wgu.size(), wgu.data());
        k::decode_host(type, dn_b[e].data(), wdn.size(), wdn.data());
        for (int i = 0; i < cnt[e]; ++i) {
            const int row = start[e] + i, t = gidx[row];
            for (int f = 0; f < F; ++f) {
                double g = 0, u = 0, gq = 0, uq = 0;
                const float* wg = &wgu[(size_t) f * C];
                const float* wu = &wgu[(size_t) (F + f) * C];
                for (int c = 0; c < C; ++c) {
                    const double xv = h2d(x16[(size_t) t * C + c]), xqv = xqd[(size_t) t * C + c];
                    g += wg[c] * xv, u += wu[c] * xv, gq += wg[c] * xqv, uq += wu[c] * xqv;
                }
                href[f] = swiglu(g * sg[row], u * su[row], gcap, ucap);
                hq_ref[f] = swiglu(gq * sg[row], uq * su[row], gcap, ucap);
                hgot[f] = (double) hq_h[(size_t) row * F + f] * hs_h[(size_t) row * (F / kg) + f / kg];
                eh.add(hgot[f], href[f]);
                ehq.add(hgot[f], hq_ref[f]);
                // half a step of h's grid (plus F32 slack)
                const double step = hs_h[(size_t) row * (F / kg) + f / kg];
                h_lsb_viol = std::max(h_lsb_viol, std::fabs(hgot[f] - hq_ref[f]) / std::max(step, 1e-30));
            }
            for (int n = 0; n < C; ++n) {
                double yr = 0, y16 = 0, yd = 0;
                const float* wd = &wdn[(size_t) n * F];
                for (int f = 0; f < F; ++f) {
                    yr += wd[f] * href[f];
                    y16 += wd[f] * h2d(__half_as_ushort(__float2half((float) href[f])));
                    yd += wd[f] * hgot[f];
                }
                const double got = y_h[(size_t) row * C + n];
                ey.add(got, yr);
                ey16.add(y16, yr);
                eyd.add(got, yd);
            }
        }
    }
    std::printf("%-22s S=%4d tiles=%2d kg=%d | x int8 mismatches %ld\n", name, S, nt, kg, x_mis);
    std::printf("  h vs FP64(x fp16):   rms rel %.3e  max rel %.3e\n", eh.rms(), eh.maxrel());
    std::printf("  h vs FP64(x int8):   rms rel %.3e  max rel %.3e  max |err| / h step %.3f\n", ehq.rms(), ehq.maxrel(),
                h_lsb_viol);
    std::printf("  y vs W.(hq*hs) FP64: rms rel %.3e  max rel %.3e   (the down GEMM alone)\n", eyd.rms(), eyd.maxrel());
    std::printf("  y vs FP64 reference: rms rel %.3e  max rel %.3e   (FP16-h path: rms rel %.3e  max rel %.3e)\n",
                ey.rms(), ey.maxrel(), ey16.rms(), ey16.maxrel());
    if (x_mis) ++g_fail, std::printf("  FAIL: x quantization differs from the host's\n");
    if (exact) {
        // the weights are exact in int8: what is left is F32 summing and the group sums' conversion (the M + sum
        // bias, minus M sa rounded to F32: under one unit of a group's int sum - ~5e-5 of y here at most, against
        // ~1e-2 from the int8 inputs themselves)
        if (eyd.maxrel() > 1e-4) ++g_fail, std::printf("  FAIL: down GEMM off its exact value\n");
        if (h_lsb_viol > 0.75) ++g_fail, std::printf("  FAIL: h off its int8 grid by more than 3/4 of a step\n");
    } else {
        // (random x against real or random weights: little of a sum survives their cancellation, so the int8
        //  inputs show as 5 - 15% here; the model's own inputs are the measure - IK2_PROMPT_LP. This catches a
        //  layout fault, which is ~100%)
        if (ey.rms() > 0.3) ++g_fail, std::printf("  FAIL: y error too large\n");
    }
    for (auto p : eptr_h) cudaFree(p);
    cudaFree(eptr), cudaFree(tiles_d), cudaFree(gidx_d), cudaFree(sg_d), cudaFree(su_d), cudaFree(x_d);
    cudaFree(xq), cudaFree(xs), cudaFree(hq), cudaFree(hs), cudaFree(y);
}

static std::vector<uint8_t> read_file(const char* p) {
    std::vector<uint8_t> b;
    FILE* f = std::fopen(p, "rb");
    if (!f) {
        std::fprintf(stderr, "cannot read %s\n", p);
        std::exit(2);
    }
    std::fseek(f, 0, SEEK_END);
    b.resize(std::ftell(f));
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(b.data(), 1, b.size(), f) != b.size()) std::exit(2);
    std::fclose(f);
    return b;
}

// a timing of the shape of one layer visit at chunk 4096 (256 tokens an expert, 128 experts) on random NVFP4 blocks
static void bench(int type) {
    const int E = 128, per = 256, S = E * per, T = 4096;
    std::mt19937 rng(7);
    const size_t gu_bytes = rand_blocks(type, 2 * F, C, false, rng).size();
    std::vector<uint8_t> one = rand_blocks(type, 2 * F, C, false, rng), d1 = rand_blocks(type, C, F, false, rng);
    const size_t blob = gu_bytes + d1.size();
    uint8_t* all;
    CK(cudaMalloc(&all, blob * E));
    for (int e = 0; e < E; ++e) {
        CK(cudaMemcpy(all + blob * e, one.data(), gu_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(all + blob * e + gu_bytes, d1.data(), d1.size(), cudaMemcpyHostToDevice));
    }
    std::vector<uint8_t*> ep(E);
    for (int e = 0; e < E; ++e) ep[e] = all + blob * e;
    std::vector<int> tiles, gidx(S);
    for (int e = 0; e < E; ++e)
        for (int m0 = 0; m0 < per; m0 += 128) tiles.insert(tiles.end(), {e, e * per + m0, 128, 0});
    for (int i = 0; i < S; ++i) gidx[i] = i % T;
    const int nt = (int) tiles.size() / 4, kg = k::experts_i8_group(type);
    uint8_t** eptr;
    int *tiles_d, *gidx_d;
    uint16_t* x;
    int8_t *xq, *hq;
    float *xs, *hs, *y, *sg;
    CK(cudaMalloc(&eptr, E * sizeof(void*)));
    CK(cudaMemcpy(eptr, ep.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&tiles_d, tiles.size() * 4));
    CK(cudaMemcpy(tiles_d, tiles.data(), tiles.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&gidx_d, S * 4));
    CK(cudaMemcpy(gidx_d, gidx.data(), S * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&x, (size_t) T * C * 2));
    CK(cudaMemset(x, 0x3c, (size_t) T * C * 2));
    CK(cudaMalloc(&xq, (size_t) T * C));
    CK(cudaMalloc(&xs, (size_t) T * C / kg * 4));
    CK(cudaMalloc(&hq, (size_t) S * F));
    CK(cudaMalloc(&hs, (size_t) S * F / kg * 4));
    CK(cudaMalloc(&y, (size_t) S * C * 4));
    CK(cudaMalloc(&sg, S * 4));
    std::vector<float> ones(S, 1.0f);
    CK(cudaMemcpy(sg, ones.data(), S * 4, cudaMemcpyHostToDevice));
    cudaEvent_t a, b, c2, d2;
    cudaEventCreate(&a), cudaEventCreate(&b), cudaEventCreate(&c2), cudaEventCreate(&d2);
    float tq = 0, tg = 0, td = 0;
    const int reps = 10;
    for (int r = 0; r <= reps; ++r) {
        cudaEventRecord(a);
        k::quant_rows_i8(x, T, C, kg, xq, xs, 0);
        cudaEventRecord(b);
        k::experts_i8_gu((const uint8_t* const*) eptr, tiles_d, nt, type, gu_bytes / 2, xq, xs, gidx_d, C, F, sg, sg,
                         30.0f, 30.0f, hq, hs, 0);
        cudaEventRecord(c2);
        k::experts_i8_down((const uint8_t* const*) eptr, tiles_d, nt, type, gu_bytes, hq, hs, C, F, y, 0);
        cudaEventRecord(d2);
        CK(cudaEventSynchronize(d2));
        float x1, x2, x3;
        cudaEventElapsedTime(&x1, a, b), cudaEventElapsedTime(&x2, b, c2), cudaEventElapsedTime(&x3, c2, d2);
        if (r) tq += x1, tg += x2, td += x3;
    }
    tq /= reps, tg /= reps, td /= reps;
    const double fl_gu = 2.0 * S * 2.0 * F * C, fl_dn = 2.0 * S * C * F;
    std::printf("bench %s, a layer visit at chunk 4096 (S=%d): quant %.3f ms, gate/up %.3f ms (%.0f TOPS), down %.3f ms "
                "(%.0f TOPS)\n",
                type == k::kNVFP4 ? "NVFP4" : "Q8_0", S, tq, tg, fl_gu / tg * 1e-9, td, fl_dn / td * 1e-9);
    cudaFree(all), cudaFree(eptr), cudaFree(tiles_d), cudaFree(gidx_d), cudaFree(x), cudaFree(xq), cudaFree(xs);
    cudaFree(hq), cudaFree(hs), cudaFree(y), cudaFree(sg);
}

int main(int argc, char** argv) {
    if (!k::experts_i8_available(k::kNVFP4, k::kNVFP4, k::kNVFP4, C, F)) {
        std::printf("not available on this GPU\n");
        return 2;
    }
    if (getenv("I8_BENCH_ONLY")) {   // (profiling: the bench shapes only)
        bench(k::kNVFP4);
        return 0;
    }
    std::mt19937 rng(1234);
    const std::vector<int> cnt = {1, 70, 300, 129};
    const int T = 200, E = (int) cnt.size();
    for (int mode = 0; mode < 3; ++mode) {
        const int type = mode == 2 ? k::kQ8_0 : k::kNVFP4;
        const bool eq = mode == 0;
        std::vector<std::vector<uint8_t>> gu(E), dn(E);
        for (int e = 0; e < E; ++e) gu[e] = rand_blocks(type, 2 * F, C, eq, rng), dn[e] = rand_blocks(type, C, F, eq, rng);
        run_case(mode == 0 ? "NVFP4 equal scales" : mode == 1 ? "NVFP4 random" : "Q8_0 random", type, gu, dn, cnt, T,
                 mode != 1, rng);
    }
    for (int i = 1; i + 0 < argc && i <= 2; ++i) {   // real experts: a blob each
        const int type = i == 1 ? k::kNVFP4 : k::kQ8_0;
        const std::vector<uint8_t> b = read_file(argv[i]);
        const size_t gub = type == k::kNVFP4 ? (size_t) 2 * F * C / 64 * 36 : (size_t) 2 * F * C / 32 * 34;
        std::vector<std::vector<uint8_t>> gu(E, std::vector<uint8_t>(b.begin(), b.begin() + gub)),
            dn(E, std::vector<uint8_t>(b.begin() + gub, b.end()));
        run_case(i == 1 ? "NVFP4 real expert" : "Q8_0 real expert", type, gu, dn, cnt, T, type == k::kQ8_0, rng);
    }
    if (!getenv("I8_NO_BENCH")) {   // (the timing: on the GPU that serves - never the test card)
        bench(k::kNVFP4);
        bench(k::kQ8_0);
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
