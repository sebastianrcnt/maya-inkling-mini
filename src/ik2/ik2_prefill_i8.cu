// src/ik2/ik2_prefill_i8.cu - the prompt's routed experts on the INT8 tensor cores (IK2_PREFILL_I8=1).
//
// One launch for every expert's gate / up of a layer (SwiGLU and the INT8 quantization of h fused in), one for the
// downs, straight from the experts' NVFP4 / Q8_0 blocks: no FP16 copy of the weights.  mma.sync m16n8k32 s8 x s8 -> s32
// (Ampere and newer).  Rows: a token's pick each, grouped by expert in expert order (as run_prefill_moe sorts them);
// tiles: int4 {expert, first row, rows <= 128, 0}.
//
// The numbers (they differ from the FP16 path - see docs below):
//  - activations: x [T][C] and h [S][F] as int8 with one F32 scale a KG values of a row (amax / 127, nearest);
//  - weights: a KG-value group of a row as int8 with one scale.  Q8_0 (KG 32): its own values and scale, exact.
//    NVFP4: a code c (2 x E2M1, |c| <= 12) of sub-block i (scale d_i) becomes round(10 c d_i / dmax), dmax the
//    group's largest d (so the sub-blocks at dmax are exact, the others rounded to 1/120 of the group's largest value);
//  - a group's int32 sum to F32 (exact: |sum| < 2^22, by an M bias in the MMA accumulator) times the two
//    scales, summed in F32.
#include "ik2_kernels.cuh"

#ifndef MAYA_USE_HIP
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>

namespace ik2::k {
namespace {

constexpr int kBN = 128;            // weight rows a block (gate / up: 64 of gate and the same 64 of up)
constexpr int kBT = 128;            // rows of tokens a block
constexpr int kKS = 64;             // values of K a pipeline stage (one NVFP4 block / two Q8_0 a row)
constexpr int kLd = kKS + 16;       // smem row stride in bytes (ldmatrix without bank conflicts)
constexpr int kNS = 4;              // stages in the ring
constexpr int kProd = 4, kCons = 8; // producer / consumer warps
constexpr int kThreads = (kProd + kCons) * 32;

void check_i8(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "maya-ik2: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__host__ __device__ __forceinline__ float ue4m3_half(uint32_t x) {   // ggml_ue4m3_to_fp32 / 2 (as ik2's ue4m3)
    const uint32_t e = (x >> 3) & 0xFu, m = x & 7u;
#ifdef __CUDA_ARCH__
    const float norm_f = __uint_as_float(((e + 119u) << 23) | (m << 20));
#else
    union { uint32_t u; float f; } cv{((e + 119u) << 23) | (m << 20)};
    const float norm_f = cv.f;
#endif
    const float sub_f = (float) m * 0x1.0p-10f;
    const float v = (e == 0u) ? sub_f : norm_f;
    return ((x & 0xFFu) == 0x7Fu) ? 0.0f : v;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
    const uint32_t d = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool valid) {
    const uint32_t d = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 8 : 0));
}
__device__ __forceinline__ void cp4(void* dst, const void* src, bool valid) {
    const uint32_t d = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void mma_s8(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float s32_f32(int v) {   // exact for |v| < 2^22, without the slow I2F
    return __int_as_float(v + 0x4B400000) - 12582912.0f;
}

// NVFP4 -> int8: a sub-block's table of the 8 magnitudes round(q e) (e = 0, 1, 2, 3, 4, 6, 8, 12) and their negatives
struct NvTab {
    uint32_t p0, p1, n0, n1;
};
__device__ __forceinline__ uint32_t neg4(uint32_t p) {   // -b of each byte b in [0, 127]
    return ((p ^ 0x7F7F7F7Fu) + 0x01010101u) ^ 0x80808080u;
}
__device__ __forceinline__ NvTab nv_tab(float q) {
    constexpr float M = 12582912.0f;   // (the low byte of M + v's bits: round(v), 0 <= v < 128)
    const uint32_t a1 = __float_as_uint(fmaf(1.0f, q, M)), a2 = __float_as_uint(fmaf(2.0f, q, M)),
                   a3 = __float_as_uint(fmaf(3.0f, q, M)), a4 = __float_as_uint(fmaf(4.0f, q, M)),
                   a6 = __float_as_uint(fmaf(6.0f, q, M)), a8 = __float_as_uint(fmaf(8.0f, q, M)),
                   a12 = __float_as_uint(fmaf(12.0f, q, M));
    NvTab t;
    t.p0 = prmt(prmt(0u, a1, 0x0040u), prmt(a2, a3, 0x0040u), 0x5410u);
    t.p1 = prmt(prmt(a4, a6, 0x0040u), prmt(a8, a12, 0x0040u), 0x5410u);
    t.n0 = neg4(t.p0), t.n1 = neg4(t.p1);
    return t;
}
// the 4 low (hi = false) or high nibbles of w's bytes -> 4 int8 by the table
__device__ __forceinline__ uint32_t nv_expand(uint32_t w, const NvTab& t, bool hi) {
    uint32_t x = (hi ? (w >> 4) : w) & 0x07070707u;
    x |= x >> 4;
    const uint32_t sel = prmt(x, 0u, 0x0020u);
    const uint32_t P = prmt(t.p0, t.p1, sel), N = prmt(t.n0, t.n1, sel);
    const uint32_t m = prmt(hi ? w : (w << 4), 0u, 0xBA98u);   // (0xFF where the code's sign bit is set)
    return (P & ~m) | (N & m);
}

// x [T][C] FP16 -> int8 [T][C] and scales [T][C / KG]: a thread 8 values
template <int KG>
__global__ void quant_rows_kernel(const uint16_t* __restrict__ x, size_t n8, int8_t* __restrict__ q,
                                  float* __restrict__ s) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;   // (n8 a multiple of KG / 8: a group's lanes are all in or all out)
    const uint4 v = ((const uint4*) x)[i];
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    float f[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 p = __half22float2(*(const __half2*) &w[j]);
        f[2 * j] = p.x, f[2 * j + 1] = p.y;
    }
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) a = fmaxf(a, fabsf(f[j]));
#pragma unroll
    for (int o = 1; o < KG / 8; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float id = a > 0.0f ? 127.0f / a : 0.0f;
    uint32_t o[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int b0 = __float2int_rn(f[4 * j] * id), b1 = __float2int_rn(f[4 * j + 1] * id),
                  b2 = __float2int_rn(f[4 * j + 2] * id), b3 = __float2int_rn(f[4 * j + 3] * id);
        o[j] = (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((uint32_t) (b3 & 0xFF) << 24);
    }
    ((uint2*) q)[i] = make_uint2(o[0], o[1]);
    if ((threadIdx.x & (KG / 8 - 1)) == 0) s[i / (KG / 8)] = a * (1.0f / 127.0f);
}

// GU: h = SwiGLU(x[gidx] . gate^T sg, x[gidx] . up^T su) as int8 + scales; else y = h . down^T.
// WT: kNVFP4 or kQ8_0.  KG: 64 or 32 (Q8_0: 32).
struct I8Args {
    const uint8_t* const* eptr;
    const int4* tiles;
    size_t off;          // GU: up's bytes after gate; down: the down's offset in the slot
    const int8_t* xq;    // GU: x [T][K] by token; down: h [S][K] by row
    const float* xs;     // their scales [.][K / KG]
    const int* gidx;     // GU: row -> token
    int K, N;            // K: C (GU) / F (down); N: F (GU) / C (down)
    const float *sg, *su;
    float gcap, ucap;
    int8_t* hq;          // GU: h [S][F]
    float* hs;           // GU: [S][F / KG]
    float* y;            // down: [S][C]
};

// Warp-specialized: kProd producer warps (a thread a weight row and a token row) fill a kNS-stage ring - the stage's
// token rows by cp.async, the weights' blocks loaded a stage ahead into registers and decoded to int8 there - and
// kCons consumer warps only ldmatrix + mma + the groups' scaling.  A stage passes by named barriers: FULL (producers
// arrive, consumers wait) and EMPTY (consumers arrive, producers wait) - no block-wide barrier in the loop.
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}

template <bool GU, int WT, int KG>
__global__ void __launch_bounds__(kThreads, 1) experts_i8_kernel(const I8Args A) {
    constexpr int G = kKS / KG;                                  // scale groups a stage (1 or 2)
    constexpr int SA = kBN * kLd, SB = kBT * kLd;
    constexpr int MT = 4, NT = 4, MH = 2;                        // a consumer warp: 64 rows x 32 tokens, in 2 halves
    extern __shared__ __align__(16) uint8_t smem[];
    int8_t* As = (int8_t*) smem;                                 // [kNS][kBN][kLd]
    int8_t* Bs = As + kNS * SA;                                  // [kNS][kBT][kLd]
    float* Ws = (float*) (Bs + kNS * SB);                        // [kNS][kBN][G]
    float* Xs = Ws + kNS * kBN * G;                              // [kNS][kBT][G]

    const int4 tl = A.tiles[blockIdx.y];
    const int e = tl.x, r0 = tl.y, nt = tl.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int K = A.K, nks = K / kKS;
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;
    const int cw = warp - kProd;
    const int wrow0 = (cw & 1) * 64, wtok0 = (cw >> 1) * 32;
    const bool active = cw >= 0 && wtok0 < nt;
    const int g = lane >> 2, t4 = lane & 3;

    if (warp < kProd) {   // ---- producers: thread p = weight row p and token row p of each stage
        const int p = tid;
        const uint8_t* blob = A.eptr[e];
        const size_t rb = WT == kNVFP4 ? (size_t) (K / 64) * 36 : (size_t) (K / 32) * 34;
        const uint8_t* wrow = GU ? blob + (p < 64 ? 0 : A.off) + (size_t) (blockIdx.x * 64 + (p & 63)) * rb
                                 : blob + A.off + (size_t) (blockIdx.x * kBN + p) * rb;
        constexpr int NW = WT == kNVFP4 ? 9 : 17;   // a stage's 64 values of the row: one NVFP4 block / two Q8_0
        constexpr int SBY = WT == kNVFP4 ? 36 : 68;
        uint32_t wv[NW];
        auto load_w = [&](int ks, uint32_t* w) {
            const uint32_t* q = (const uint32_t*) (wrow + (size_t) ks * SBY);
#pragma unroll
            for (int i = 0; i < NW; ++i) w[i] = __ldg(q + i);
        };
        // the token rows: chunk c = p + 128 j of the stage's 128 x 64 bytes - token c / 4, 16 bytes c % 4
        const int8_t* bsrc[4];
        bool bok[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = (p >> 2) + 32 * j;
            bok[j] = t < nt;
            const int row = bok[j] ? (GU ? A.gidx[r0 + t] : r0 + t) : 0;
            bsrc[j] = A.xq + (size_t) row * K + (p & 3) * 16;
        }
        const bool sok = p < nt;
        const float* ssrc = A.xs + (size_t) (sok ? (GU ? A.gidx[r0 + p] : r0 + p) : 0) * (K / KG);
        load_w(0, wv);
        for (int ks = 0; ks < nks; ++ks) {
            const int s = ks % kNS;
            uint32_t wn[NW];
            if (ks + 1 < nks) load_w(ks + 1, wn);
            if (ks >= kNS) bar_sync(1 + kNS + s, kThreads);   // (EMPTY: the consumers are done with this stage)
            int8_t* bs = Bs + s * SB;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                cp16(bs + ((p >> 2) + 32 * j) * kLd + (p & 3) * 16, bsrc[j] + ks * kKS, bok[j]);
            if (G == 1) cp4(Xs + s * kBT + p, ssrc + ks, sok);
            else cp8(Xs + (s * kBT + p) * 2, ssrc + 2 * ks, sok);
            cp_commit();
            int8_t* dst = As + s * SA + p * kLd;
            float* ws = Ws + (s * kBN + p) * G;
            if constexpr (WT == kNVFP4) {
                float d[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) d[i] = ue4m3_half((wv[0] >> (8 * i)) & 0xFFu);
#pragma unroll
                for (int gq = 0; gq < G; ++gq) {
                    constexpr int NS = KG / 16;   // sub-blocks a group: 4 or 2
                    float dm = 0.0f;
#pragma unroll
                    for (int i = 0; i < NS; ++i) dm = fmaxf(dm, d[gq * NS + i]);
                    const float inv = dm > 0.0f ? 10.0f / dm : 0.0f;
                    ws[gq] = dm * 0.1f;
#pragma unroll
                    for (int i = 0; i < NS; ++i) {
                        const int sb = gq * NS + i;
                        const NvTab t = nv_tab(d[sb] * inv);
                        const uint32_t w0 = wv[1 + 2 * sb], w1 = wv[2 + 2 * sb];
                        *(uint4*) (dst + sb * 16) = make_uint4(nv_expand(w0, t, false), nv_expand(w1, t, false),
                                                              nv_expand(w0, t, true), nv_expand(w1, t, true));
                    }
                }
            } else {   // Q8_0 (KG 32): two 34-byte blocks from a 4-byte aligned start
                ws[0] = __half2float(__ushort_as_half((uint16_t) (wv[0] & 0xFFFFu)));
                ws[1] = __half2float(__ushort_as_half((uint16_t) (wv[8] >> 16)));
                uint32_t q0[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) q0[j] = prmt(wv[j], wv[j + 1], 0x5432u);
                *(uint4*) (dst) = make_uint4(q0[0], q0[1], q0[2], q0[3]);
                *(uint4*) (dst + 16) = make_uint4(q0[4], q0[5], q0[6], q0[7]);
                *(uint4*) (dst + 32) = make_uint4(wv[9], wv[10], wv[11], wv[12]);
                *(uint4*) (dst + 48) = make_uint4(wv[13], wv[14], wv[15], wv[16]);
            }
            cp_wait_all();
            bar_arrive(1 + s, kThreads);   // (FULL)
            if (ks + 1 < nks)
#pragma unroll
                for (int i = 0; i < NW; ++i) wv[i] = wn[i];
        }
    } else {   // ---- consumers
        for (int ks = 0; ks < nks; ++ks) {
            const int s = ks % kNS;
            bar_sync(1 + s, kThreads);
            if (active) {
                const int8_t* as = As + s * SA;
                const int8_t* bs = Bs + s * SB;
                const float* ws = Ws + s * kBN * G;
                const float* xs = Xs + s * kBT * G;
#pragma unroll 1   // (one group at a time: no spill at G 2)
                for (int gi = 0; gi < G; ++gi) {
                    float sa[NT][2];
#pragma unroll
                    for (int n = 0; n < NT; ++n)
                        sa[n][0] = xs[(wtok0 + n * 8 + 2 * t4) * G + gi], sa[n][1] = xs[(wtok0 + n * 8 + 2 * t4 + 1) * G + gi];
#pragma unroll
                    for (int mh = 0; mh < MH; ++mh) {
                        constexpr int MM = MT / MH;
                        int ci[MM][NT][4];
#pragma unroll
                        for (int a = 0; a < MM; ++a)
#pragma unroll
                            for (int b = 0; b < NT; ++b)
#pragma unroll
                                for (int c = 0; c < 4; ++c) ci[a][b][c] = 0x4B400000;   // (M + sum in F32 bits)
#pragma unroll
                        for (int kk = 0; kk < KG / 32; ++kk) {
                            const int k0 = gi * KG + kk * 32;
                            uint32_t af[MM][4], bf[NT][2];
#pragma unroll
                            for (int m = 0; m < MM; ++m)
                                ldsm4(af[m], as + (wrow0 + (mh * MM + m) * 16 + (lane & 15)) * kLd + k0 + (lane >> 4) * 16);
#pragma unroll
                            for (int q = 0; q < NT / 2; ++q) {
                                uint32_t r[4];
                                ldsm4(r, bs + (wtok0 + q * 16 + (lane & 7) + ((lane >> 4) << 3)) * kLd + k0 +
                                             ((lane >> 3) & 1) * 16);
                                bf[2 * q][0] = r[0], bf[2 * q][1] = r[1], bf[2 * q + 1][0] = r[2], bf[2 * q + 1][1] = r[3];
                            }
#pragma unroll
                            for (int m = 0; m < MM; ++m)
#pragma unroll
                                for (int n = 0; n < NT; ++n) mma_s8(ci[m][n], af[m], bf[n][0], bf[n][1]);
                        }
#pragma unroll
                        for (int m = 0; m < MM; ++m) {
                            const int mt = mh * MM + m;
                            const float sw0 = ws[(wrow0 + mt * 16 + g) * G + gi], sw1 = ws[(wrow0 + mt * 16 + g + 8) * G + gi];
#pragma unroll
                            for (int n = 0; n < NT; ++n)
#pragma unroll
                                for (int c = 0; c < 4; ++c)   // (exact: the int sum, then its two scales)
                                    acc[mt][n][c] = fmaf(__int_as_float(ci[m][n][c]) - 12582912.0f,
                                                         (c >> 1 ? sw1 : sw0) * sa[n][c & 1], acc[mt][n][c]);
                        }
                    }
                }
            }
            if (ks + kNS < nks) bar_arrive(1 + kNS + s, kThreads);   // (EMPTY - only where a producer waits for it)
        }
    }
    __syncthreads();

    constexpr int NWARP = kThreads / 32;
    float* Cs = (float*) smem;
    if (GU) {   // Cs [kBN][kBT + 1]: weight row major
        constexpr int ld = kBT + 1;
        if (active)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int n = 0; n < NT; ++n)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        Cs[(wrow0 + mt * 16 + g + (c >> 1) * 8) * ld + wtok0 + n * 8 + 2 * t4 + (c & 1)] = acc[mt][n][c];
        __syncthreads();
        const int F = A.N, j0 = blockIdx.x * 64;
        for (int tk = warp; tk < nt; tk += NWARP) {
            const int row = r0 + tk;
            const float sgv = A.sg ? A.sg[row] : 1.0f, suv = A.su ? A.su[row] : 1.0f;
            float h[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int f = lane + 32 * j;
                const float gg = Cs[f * ld + tk] * sgv, u = Cs[(64 + f) * ld + tk] * suv;
                h[j] = A.gcap * tanhf(gg / A.gcap) * (1.0f / (1.0f + expf(-gg))) * A.ucap * tanhf(u / A.ucap);
            }
            int8_t* hq = A.hq + (size_t) row * F + j0;
            float* hs = A.hs + (size_t) row * (F / KG) + j0 / KG;
            if (KG == 64) {
                float a = fmaxf(fabsf(h[0]), fabsf(h[1]));
#pragma unroll
                for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
                const float id = a > 0.0f ? 127.0f / a : 0.0f;
                hq[lane] = (int8_t) __float2int_rn(h[0] * id);
                hq[lane + 32] = (int8_t) __float2int_rn(h[1] * id);
                if (lane == 0) hs[0] = a * (1.0f / 127.0f);
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float a = fabsf(h[j]);
#pragma unroll
                    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
                    const float id = a > 0.0f ? 127.0f / a : 0.0f;
                    hq[lane + 32 * j] = (int8_t) __float2int_rn(h[j] * id);
                    if (lane == 0) hs[j] = a * (1.0f / 127.0f);
                }
            }
        }
    } else {   // Cs [kBT][kBN + 4]: token major, then rows of y written with float4
        constexpr int ld = kBN + 4;
        if (active)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int n = 0; n < NT; ++n)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        Cs[(wtok0 + n * 8 + 2 * t4 + (c & 1)) * ld + wrow0 + mt * 16 + g + (c >> 1) * 8] = acc[mt][n][c];
        __syncthreads();
        const int C = A.N, n0 = blockIdx.x * kBN;
        for (int tk = warp; tk < nt; tk += NWARP)
            ((float4*) (A.y + (size_t) (r0 + tk) * C + n0))[lane] = ((const float4*) (Cs + tk * ld))[lane];
    }
}

constexpr size_t smem_bytes(int KG) {
    return (size_t) kNS * (kBN + kBT) * kLd + (size_t) kNS * (kBN + kBT) * (kKS / KG) * 4;
}

template <bool GU, int WT, int KG>
void launch_i8(const I8Args& a, int n_tiles, cudaStream_t s) {
    static bool set = false;
    const size_t sm = smem_bytes(KG);
    if (!set) {
        cudaFuncSetAttribute(experts_i8_kernel<GU, WT, KG>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        set = true;
    }
    const dim3 grid(GU ? a.N / 64 : a.N / kBN, n_tiles);
    experts_i8_kernel<GU, WT, KG><<<grid, kThreads, sm, s>>>(a);
    check_i8(GU ? "experts_i8_gu" : "experts_i8_down");
}

}  // namespace

bool experts_i8_available(int ty_gate, int ty_up, int ty_down, int C, int F) {
    if (arch_class() < 80) return false;
    if (ty_gate != ty_up || ty_gate != ty_down) return false;
    if (ty_gate != kNVFP4 && ty_gate != kQ8_0) return false;
    return C % kKS == 0 && F % kKS == 0 && C % kBN == 0 && F % 64 == 0;
}
int experts_i8_group(int ty) {
    if (ty == kQ8_0) return 32;
    static const int kg = getenv("IK2_PREFILL_I8_KG") && std::atoi(getenv("IK2_PREFILL_I8_KG")) == 32 ? 32 : 64;
    return kg;
}

void quant_rows_i8(const uint16_t* x16, int T, int C, int kg, int8_t* q, float* s, cudaStream_t st) {
    const size_t n8 = (size_t) T * C / 8;
    if (!n8) return;
    const int blocks = (int) ((n8 + 255) / 256);
    if (kg == 32) quant_rows_kernel<32><<<blocks, 256, 0, st>>>(x16, n8, q, s);
    else quant_rows_kernel<64><<<blocks, 256, 0, st>>>(x16, n8, q, s);
    check_i8("quant_rows_i8");
}

void experts_i8_gu(const uint8_t* const* eptr, const int* tiles, int n_tiles, int ty, size_t off_up,
                   const int8_t* xq, const float* xs, const int* gidx, int C, int F, const float* sg,
                   const float* su, float gcap, float ucap, int8_t* hq, float* hs, cudaStream_t s) {
    if (n_tiles <= 0) return;
    I8Args a{};
    a.eptr = eptr, a.tiles = (const int4*) tiles, a.off = off_up, a.xq = xq, a.xs = xs, a.gidx = gidx;
    a.K = C, a.N = F, a.sg = sg, a.su = su, a.gcap = gcap, a.ucap = ucap, a.hq = hq, a.hs = hs;
    const int kg = experts_i8_group(ty);
    if (ty == kQ8_0) launch_i8<true, kQ8_0, 32>(a, n_tiles, s);
    else if (kg == 32) launch_i8<true, kNVFP4, 32>(a, n_tiles, s);
    else launch_i8<true, kNVFP4, 64>(a, n_tiles, s);
}

void experts_i8_down(const uint8_t* const* eptr, const int* tiles, int n_tiles, int ty, size_t off_down,
                     const int8_t* hq, const float* hs, int C, int F, float* y32, cudaStream_t s) {
    if (n_tiles <= 0) return;
    I8Args a{};
    a.eptr = eptr, a.tiles = (const int4*) tiles, a.off = off_down, a.xq = hq, a.xs = hs, a.gidx = nullptr;
    a.K = F, a.N = C, a.y = y32;
    const int kg = experts_i8_group(ty);
    if (ty == kQ8_0) launch_i8<false, kQ8_0, 32>(a, n_tiles, s);
    else if (kg == 32) launch_i8<false, kNVFP4, 32>(a, n_tiles, s);
    else launch_i8<false, kNVFP4, 64>(a, n_tiles, s);
}

}  // namespace ik2::k
#else   // (AMD: not this path - its own matrix-core kernels, ik2_rdna.inc)
namespace ik2::k {
bool experts_i8_available(int, int, int, int, int) { return false; }
int experts_i8_group(int) { return 64; }
void quant_rows_i8(const uint16_t*, int, int, int, int8_t*, float*, cudaStream_t) {}
void experts_i8_gu(const uint8_t* const*, const int*, int, int, size_t, const int8_t*, const float*, const int*, int,
                   int, const float*, const float*, float, float, int8_t*, float*, cudaStream_t) {}
void experts_i8_down(const uint8_t* const*, const int*, int, int, size_t, const int8_t*, const float*, int, int,
                     float*, cudaStream_t) {}
}  // namespace ik2::k
#endif
