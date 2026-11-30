// src/ik2/train/ik2_train_kernels.cu - the training path's kernels: every op of Inkling 2's forward that lies between
// the loss and the LoRA parameters, forward (as the backward recomputes it) and backward.  F32 throughout; the frozen
// weights are read as the engine holds them and decoded in registers / shared memory, never stored decoded.
// The derivations are in docs/ik2-lora-backward.md; tests/ik2_train/ holds each one to torch's float64 autograd.
#include <cuda_bf16.h>
#include <string>
#include "ik2_train.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <functional>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ik2::train {
int g_qgemm_mode = -1;   // (qgemm_mode)
void set_qgemm_mode(int m) { g_qgemm_mode = m; }
namespace {

#define TCU(x)                                                                                                         \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "ik2_train: CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);       \
            std::abort();                                                                                              \
        }                                                                                                              \
    } while (0)
#define TCB(x)                                                                                                         \
    do {                                                                                                               \
        cublasStatus_t e_ = (x);                                                                                       \
        if (e_ != CUBLAS_STATUS_SUCCESS) {                                                                             \
            std::fprintf(stderr, "ik2_train: cuBLAS %d at %s:%d\n", (int) e_, __FILE__, __LINE__);                     \
            std::abort();                                                                                              \
        }                                                                                                              \
    } while (0)

inline unsigned nblk(size_t n, int b = 256) { return (unsigned) ((n + b - 1) / b); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// the sum over the block (blockDim a multiple of 32, <= 1024) of v, to every thread
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    __shared__ float res;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    if (w == 0) {
        float x = lane < nw ? sh[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) res = x;
    }
    __syncthreads();
    return res;
}
__device__ float block_max(float v) {
    __shared__ float sh[32];
    __shared__ float res;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    if (w == 0) {
        float x = lane < nw ? sh[lane] : -INFINITY;
        x = warp_max(x);
        if (lane == 0) res = x;
    }
    __syncthreads();
    return res;
}
// n <= 128 sums at once over the block: v[i] (per thread) -> out[i] (shared, to every thread).  sh: [32][n] scratch.
template <int NMAX>
__device__ void block_sums(float* v, int n, float* sh, float* out) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if constexpr (NMAX <= 32) {   // (unrolled: v stays in registers)
#pragma unroll
        for (int i = 0; i < NMAX; ++i)
            if (i < n) {
                const float x = warp_sum(v[i]);
                if (lane == 0) sh[w * NMAX + i] = x;
            }
    } else {
        for (int i = 0; i < n; ++i) {
            const float x = warp_sum(v[i]);
            if (lane == 0) sh[w * NMAX + i] = x;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float x = 0.0f;
        for (int j = 0; j < nw; ++j) x += sh[j * NMAX + i];
        out[i] = x;
    }
    __syncthreads();
}

// ---- weight decodes (ggml's arithmetic, as ik2_kernels.cu's decode_value)
__host__ __device__ __forceinline__ float ue4m3(uint8_t x) {
    const uint32_t e = (x >> 3) & 0xFu, m = x & 7u;
    float norm_f;
    const uint32_t bits = ((e + 119u) << 23) | (m << 20);
#ifdef __CUDA_ARCH__
    norm_f = __uint_as_float(bits);
#else
    std::memcpy(&norm_f, &bits, 4);
#endif
    const float sub_f = (float) m * 0x1.0p-10f;
    const float v = (e == 0u) ? sub_f : norm_f;
    return (x == 0x7Fu) ? 0.0f : v;
}
__host__ __device__ __forceinline__ float h2f_bits(uint16_t h) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float f;
    if (e == 0) f = std::ldexp((float) m, -24);
    else if (e == 31) f = m ? NAN : INFINITY;
    else f = std::ldexp((float) (m | 1024), (int) e - 25);
    return s ? -f : f;
#endif
}
__host__ __device__ __forceinline__ float bf2f_bits(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}
// value k of row `row` (rowp: the row's first byte; d: kTQ8P's scales)
template <int TY>
__host__ __device__ __forceinline__ float wval(const uint8_t* rowp, const uint16_t* d, int row, int K, int k) {
    if constexpr (TY == kTF32) {
        return ((const float*) rowp)[k];
    } else if constexpr (TY == kTF16) {
        return h2f_bits(((const uint16_t*) rowp)[k]);
    } else if constexpr (TY == kTBF16) {
        return bf2f_bits(((const uint16_t*) rowp)[k]);
    } else if constexpr (TY == kTQ8_0) {
        const uint8_t* b = rowp + (k >> 5) * 34;
        return h2f_bits((uint16_t) (b[0] | (b[1] << 8))) * (float) (int8_t) b[2 + (k & 31)];
    } else if constexpr (TY == kTNVFP4) {
        const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        const uint8_t* b = rowp + (k >> 6) * 36;
        const int i = k & 63, sb = i >> 4, j = i & 15;
        const uint8_t byte = b[4 + sb * 8 + (j & 7)];
        return (float) kv[j < 8 ? (byte & 0xF) : (byte >> 4)] * ue4m3(b[sb]);
    } else {   // kTQ8P
        return h2f_bits(d[(size_t) row * (K >> 5) + (k >> 5)]) * (float) ((const int8_t*) rowp)[k];
    }
}

// ---- the quantized GEMM: 64 x 64 output tiles, k-steps of 32, 256 threads of 4 x 4 outputs; the weight tile decoded
// into shared memory as it is loaded (each value decoded once a tile, used 64 times)
constexpr int QBM = 64, QBN = 64, QBK = 32;
template <int TY, bool TRANS>
__global__ __launch_bounds__(256) void qgemm_kernel(int WN, int WK, const uint8_t* wp, const uint16_t* wd, size_t rb,
                                                    const uint8_t* const* base, const int* tile_g, const int* tile_r0,
                                                    const int* tile_r1, int M, const float* __restrict__ A, int lda,
                                                    const int* __restrict__ arow, float* Cm, int ldc,
                                                    const float* __restrict__ alpha, float beta) {
    const int Nout = TRANS ? WK : WN, Kd = TRANS ? WN : WK;
    int r0, r1;
    const uint8_t* W = wp;
    if (tile_g) {
        r0 = tile_r0[blockIdx.x], r1 = tile_r1[blockIdx.x];
        W = base[tile_g[blockIdx.x]];
    } else {
        r0 = blockIdx.x * QBM, r1 = min(M, r0 + QBM);
    }
    const int n0 = blockIdx.y * QBN;
    __shared__ float As[QBK][QBM + 1];
    __shared__ float Bs[QBK][QBN + 1];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    // this thread's A rows (column tid & 31 of the k-step, rows (tid >> 5) + 8 i)
    const float* ap[8];
    bool aok[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = r0 + (tid >> 5) + 8 * i;
        aok[i] = row < r1;
        ap[i] = aok[i] ? A + (size_t) (arow ? arow[row] : row) * lda : A;
    }
    for (int k0 = 0; k0 < Kd; k0 += QBK) {
        {
            const int kk = tid & 31;
            const bool kin = k0 + kk < Kd;
#pragma unroll
            for (int i = 0; i < 8; ++i) As[kk][(tid >> 5) + 8 * i] = (aok[i] && kin) ? __ldg(ap[i] + k0 + kk) : 0.0f;
        }
        if constexpr (!TRANS) {   // Bs[kk][nn] = W[n0 + nn][k0 + kk]
            const int kk = tid & 31;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int nn = (tid >> 5) + 8 * i, n = n0 + nn, k = k0 + kk;
                Bs[kk][nn] = (n < Nout && k < Kd) ? wval<TY>(W + (size_t) n * rb, wd, n, WK, k) : 0.0f;
            }
        } else {   // Bs[kk][nn] = W[k0 + kk][n0 + nn]
            const int nn = tid & 63;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int kk = (tid >> 6) + 4 * i, n = n0 + nn, k = k0 + kk;
                Bs[kk][nn] = (n < Nout && k < Kd) ? wval<TY>(W + (size_t) k * rb, wd, k, WK, n) : 0.0f;
            }
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < QBK; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = As[kk][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Bs[kk][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = r0 + ty + 16 * i;
        if (row >= r1) continue;
        const float al = alpha ? alpha[row] : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + tx + 16 * j;
            if (col >= Nout) continue;
            float* c = Cm + (size_t) row * ldc + col;
            const float v = acc[i][j] * al;
            *c = beta == 0.0f ? v : beta * *c + v;
        }
    }
}

// ---- the same GEMM on the tensor cores (mma.sync m16n8k16, BF16 inputs, FP32 accumulation; sm_80+).  Each value
// of A and of the decoded weight is split into bf16 hi + lo (lo = the rounding rest), and SPLIT = 3 sums hi hi + hi lo +
// lo hi: about 16 mantissa bits a product, close to the FP32 SIMT kernel above (the reference); SPLIT = 1: hi hi only
// (plain BF16 inputs).  Same tiles (64 x 64, k-steps of 32, 256 threads), the weight decoded once a tile as above;
// 8 warps of 32 x 16 outputs.  Selected by IK2_TRAIN_GEMM (qgemm_mode below).
constexpr int TPAD = 40;   // a shared row: 32 bf16 + 8 of padding (80 bytes: the fragment loads spread over the banks)
__device__ __forceinline__ void split_bf16(float x, __nv_bfloat16& hi, __nv_bfloat16& lo) {
    hi = __float2bfloat16_rn(x);
    lo = __float2bfloat16_rn(x - __bfloat162float(hi));
}
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
template <int TY, bool TRANS, int SPLIT>
__global__ __launch_bounds__(256) void qgemm_tc_kernel(int WN, int WK, const uint8_t* wp, const uint16_t* wd, size_t rb,
                                                       const uint8_t* const* base, const int* tile_g,
                                                       const int* tile_r0, const int* tile_r1, int M,
                                                       const float* __restrict__ A, int lda,
                                                       const int* __restrict__ arow, float* Cm, int ldc,
                                                       const float* __restrict__ alpha, float beta) {
    constexpr int NS = SPLIT == 3 ? 2 : 1;
    const int Nout = TRANS ? WK : WN, Kd = TRANS ? WN : WK;
    int r0, r1;
    const uint8_t* W = wp;
    if (tile_g) {
        r0 = tile_r0[blockIdx.x], r1 = tile_r1[blockIdx.x];
        W = base[tile_g[blockIdx.x]];
    } else {
        r0 = blockIdx.x * QBM, r1 = min(M, r0 + QBM);
    }
    const int n0 = blockIdx.y * QBN;
    __shared__ __align__(16) __nv_bfloat16 As[NS][QBM][TPAD];   // [m][k]
    __shared__ __align__(16) __nv_bfloat16 Bs[NS][QBN][TPAD];   // [n][k]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp >> 2) * 32, wn = (warp & 3) * 16, g = lane >> 2, t4 = lane & 3;
    float acc[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;
    const float* ap[8];
    bool aok[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = r0 + (tid >> 5) + 8 * i;
        aok[i] = row < r1;
        ap[i] = aok[i] ? A + (size_t) (arow ? arow[row] : row) * lda : A;
    }
    for (int k0 = 0; k0 < Kd; k0 += QBK) {
        {
            const int kk = tid & 31;
            const bool kin = k0 + kk < Kd;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = (aok[i] && kin) ? __ldg(ap[i] + k0 + kk) : 0.0f;
                __nv_bfloat16 hi, lo;
                split_bf16(x, hi, lo);
                As[0][(tid >> 5) + 8 * i][kk] = hi;
                if constexpr (NS == 2) As[1][(tid >> 5) + 8 * i][kk] = lo;
            }
        }
        if constexpr (!TRANS) {
            const int kk = tid & 31;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int nn = (tid >> 5) + 8 * i, n = n0 + nn, k = k0 + kk;
                const float x = (n < Nout && k < Kd) ? wval<TY>(W + (size_t) n * rb, wd, n, WK, k) : 0.0f;
                __nv_bfloat16 hi, lo;
                split_bf16(x, hi, lo);
                Bs[0][nn][kk] = hi;
                if constexpr (NS == 2) Bs[1][nn][kk] = lo;
            }
        } else {
            const int nn = tid & 63;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int kk = (tid >> 6) + 4 * i, n = n0 + nn, k = k0 + kk;
                const float x = (n < Nout && k < Kd) ? wval<TY>(W + (size_t) k * rb, wd, k, WK, n) : 0.0f;
                __nv_bfloat16 hi, lo;
                split_bf16(x, hi, lo);
                Bs[0][nn][kk] = hi;
                if constexpr (NS == 2) Bs[1][nn][kk] = lo;
            }
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < QBK; ks += 16) {
            uint32_t af[NS][2][4], bf[NS][2][2];
#pragma unroll
            for (int s = 0; s < NS; ++s) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int r = wm + mt * 16 + g;
                    af[s][mt][0] = *(const uint32_t*) &As[s][r][ks + 2 * t4];
                    af[s][mt][1] = *(const uint32_t*) &As[s][r + 8][ks + 2 * t4];
                    af[s][mt][2] = *(const uint32_t*) &As[s][r][ks + 2 * t4 + 8];
                    af[s][mt][3] = *(const uint32_t*) &As[s][r + 8][ks + 2 * t4 + 8];
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int c = wn + nt * 8 + g;
                    bf[s][nt][0] = *(const uint32_t*) &Bs[s][c][ks + 2 * t4];
                    bf[s][nt][1] = *(const uint32_t*) &Bs[s][c][ks + 2 * t4 + 8];
                }
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    if constexpr (NS == 2) {   // (the small terms first)
                        mma_bf16(acc[mt][nt], af[1][mt], bf[0][nt]);
                        mma_bf16(acc[mt][nt], af[0][mt], bf[1][nt]);
                    }
                    mma_bf16(acc[mt][nt], af[0][mt], bf[0][nt]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = r0 + wm + mt * 16 + g + 8 * h;
            if (row >= r1) continue;
            const float al = alpha ? alpha[row] : 1.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int col = n0 + wn + nt * 8 + 2 * t4 + q;
                    if (col >= Nout) continue;
                    float* c = Cm + (size_t) row * ldc + col;
                    const float v = acc[mt][nt][2 * h + q] * al;
                    *c = beta == 0.0f ? v : beta * *c + v;
                }
        }
}
int qgemm_mode();

// ---- the same tensor-core GEMM from decoded copies (IK2_TRAIN_QK=1, the default; 0: decoded on the fly as above).
// The kernel above decodes each weight value once per 64-row tile and splits each A value once per 64-column tile;
// here both are done once per call - A's rows split into BF16 hi / lo, the weights (the call's experts, a batch at a
// time) decoded into BF16 hi (and lo where a value is not a BF16 number: an NVFP4 or BF16 weight is one, its lo 0 and
// its hi-lo products left out) - and the GEMM reads them with cp.async, two stages, 64 x 128 tiles, 8 warps of 32 x 32.
// Each output's sums are the kernel above's in its order (k-steps of 32, two m16n8k16 a step, lo hi + hi lo + hi hi):
// the same bits.
struct DevBuf {
    void* p = nullptr;
    size_t n = 0;
};
DevBuf g_qa, g_qb, g_qi;
bool qbuf(DevBuf& b, size_t bytes) {
    if (bytes <= b.n) return true;
    if (b.p) cudaFree(b.p), b.p = nullptr, b.n = 0;
    if (cudaMalloc(&b.p, bytes) != cudaSuccess) return cudaGetLastError(), false;
    b.n = bytes;
    return true;
}
__global__ void split_rows_kernel(const float* __restrict__ A, int lda, const int* __restrict__ arow, int K,
                                  __nv_bfloat16* hi, __nv_bfloat16* lo, const float* rscale = nullptr) {
    const int r = blockIdx.x;
    const float* a = A + (size_t) (arow ? arow[r] : r) * lda;
    const float sc = rscale ? rscale[r] : 1.0f;
    if ((K & 3) == 0 && ((uintptr_t) a & 15) == 0) {   // (4 at a time: the same values, fewer transactions)
        const float4* a4 = (const float4*) a;
        for (int k = threadIdx.x; k < K / 4; k += blockDim.x) {
            float4 v = a4[k];
            if (rscale) v.x *= sc, v.y *= sc, v.z *= sc, v.w *= sc;
            __nv_bfloat16 h[4], l[4];
            split_bf16(v.x, h[0], l[0]);
            split_bf16(v.y, h[1], l[1]);
            split_bf16(v.z, h[2], l[2]);
            split_bf16(v.w, h[3], l[3]);
            *(uint2*) (hi + (size_t) r * K + 4 * k) = *(const uint2*) h;
            if (lo) *(uint2*) (lo + (size_t) r * K + 4 * k) = *(const uint2*) l;
        }
        return;
    }
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        __nv_bfloat16 h, l;
        split_bf16(rscale ? a[k] * sc : a[k], h, l);
        hi[(size_t) r * K + k] = h;
        if (lo) lo[(size_t) r * K + k] = l;
    }
}
// 8 consecutive values c0 .. c0 + 7 (c0 a multiple of 8) of a row, as wval decodes them
template <int TY>
__device__ __forceinline__ void decode8(const uint8_t* rowp, const uint16_t* d, int row, int K, int c0, float* v) {
    if constexpr (TY == kTNVFP4) {
        const uint8_t* b = rowp + (c0 >> 6) * 36;
        const int i = c0 & 63, sb = i >> 4, j0 = i & 15;   // (j0: 0 or 8 - the low or the high nibbles)
        const float sc = ue4m3(b[sb]);
        const uint32_t* q = (const uint32_t*) (b + 4 + sb * 8);   // (36-byte blocks: 4-byte aligned)
        const uint32_t w[2] = {q[0], q[1]};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t byte = (w[t >> 2] >> (8 * (t & 3))) & 0xFFu;
            const uint32_t code = j0 ? byte >> 4 : byte & 0xFu;
            const uint32_t m = code & 7u;
            const float mag = m < 5u ? (float) m : m == 5u ? 6.0f : m == 6u ? 8.0f : 12.0f;
            v[t] = (code & 8u ? -mag : mag) * sc;
        }
    } else if constexpr (TY == kTQ8_0) {
        const uint8_t* b = rowp + (c0 >> 5) * 34;
        const float sc = h2f_bits((uint16_t) (b[0] | (b[1] << 8)));
#pragma unroll
        for (int t = 0; t < 8; ++t) v[t] = sc * (float) (int8_t) b[2 + (c0 & 31) + t];
    } else {
#pragma unroll
        for (int t = 0; t < 8; ++t) v[t] = wval<TY>(rowp, d, row, K, c0 + t);
    }
}
// matrix j of the batch (the weight at base[ids[j]], or wp) decoded: out [j][Nout][Kd] (trans: W^T); 64 x 64 tiles
// of W (rows r, columns c) a block, through shared memory when transposed
template <int TY>
__global__ __launch_bounds__(256) void dequant_bf16_kernel(const uint8_t* wp, const uint16_t* wd, size_t rb,
                                                           const uint8_t* const* base, const int* ids, int WN, int WK,
                                                           bool trans, __nv_bfloat16* hi, __nv_bfloat16* lo) {
    __shared__ __nv_bfloat16 th[64][66], tl[64][66];
    const int j = blockIdx.z;
    const uint8_t* W = base ? base[ids[j]] : wp;
    const size_t off = (size_t) j * WN * WK;
    const int R0 = blockIdx.y * 64, C0 = blockIdx.x * 64;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int q = threadIdx.x + 256 * h, rr = q >> 3, cc = (q & 7) * 8, r = R0 + rr, c = C0 + cc;
        if (r >= WN || c >= WK) continue;
        float v[8];
        decode8<TY>(W + (size_t) r * rb, wd, r, WK, c, v);
        __nv_bfloat16 hv[8], lv[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) split_bf16(v[t], hv[t], lv[t]);
        if (!trans) {
            *(uint4*) (hi + off + (size_t) r * WK + c) = *(const uint4*) hv;
            if (lo) *(uint4*) (lo + off + (size_t) r * WK + c) = *(const uint4*) lv;
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) th[cc + t][rr] = hv[t], tl[cc + t][rr] = lv[t];
        }
    }
    if (!trans) return;
    __syncthreads();
    // out [c][r]: row c of W^T, 64 values of r
    for (int q = threadIdx.x; q < 64 * 64; q += 256) {
        const int cc = q >> 6, rr = q & 63, r = R0 + rr, c = C0 + cc;
        if (r >= WN || c >= WK) continue;
        hi[off + (size_t) c * WN + r] = th[cc][rr];
        if (lo) lo[off + (size_t) c * WN + r] = tl[cc][rr];
    }
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(n));
}
constexpr int QBN2 = 128;
// tiles: tile_x[3 i .. 3 i + 2] = (the batch's matrix, r0, r1); none: 64-row tiles of M rows, matrix 0
template <int NS, int NB, int BM>
__global__ __launch_bounds__(256) void bgemm_kernel(int Nout, int Kd, const __nv_bfloat16* __restrict__ Ah,
                                                    const __nv_bfloat16* __restrict__ Al,
                                                    const __nv_bfloat16* __restrict__ Bh,
                                                    const __nv_bfloat16* __restrict__ Bl, size_t bstride,
                                                    const int* tile_x, int M, float* Cm, int ldc,
                                                    const float* __restrict__ alpha, float beta) {
    extern __shared__ __align__(16) unsigned char smem[];
    constexpr int SA = NS * BM * TPAD, SB = NB * QBN2 * TPAD, ST = SA + SB;   // (bf16 values a stage)
    constexpr int MT = BM / 32;   // (16-row m-tiles a warp: 8 warps as 2 x 4, warp tiles BM / 2 x 32)
    __nv_bfloat16* sm = (__nv_bfloat16*) smem;
    int r0, r1, mj = 0;
    if (tile_x) mj = tile_x[3 * blockIdx.y], r0 = tile_x[3 * blockIdx.y + 1], r1 = tile_x[3 * blockIdx.y + 2];
    else r0 = blockIdx.y * BM, r1 = min(M, r0 + BM);
    const int n0 = blockIdx.x * QBN2;   // (x: the column tiles - a row tile's blocks run together, its A and its group's weights read from L2)
    const __nv_bfloat16* Bsrc[2] = {Bh + (size_t) mj * bstride, NB == 2 ? Bl + (size_t) mj * bstride : nullptr};
    const __nv_bfloat16* Asrc[2] = {Ah, Al};
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp >> 2) * (BM / 2), wn = (warp & 3) * 32, g = lane >> 2, t4 = lane & 3;
    auto load = [&](int st, int k0) {
        __nv_bfloat16* sa = sm + (size_t) st * ST;
        __nv_bfloat16* sb = sa + SA;
#pragma unroll
        for (int h = 0; h < BM / 64; ++h) {
            const int i = tid + 256 * h, row = i >> 2, c4 = i & 3;
            const bool ok = r0 + row < r1;
            const size_t ro = (size_t) (ok ? r0 + row : r0) * Kd + k0 + c4 * 8;
#pragma unroll
            for (int s = 0; s < NS; ++s) cp16(sa + ((size_t) s * BM + row) * TPAD + c4 * 8, Asrc[s] + ro, ok);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = tid + 256 * h, row = i >> 2, c4 = i & 3;
            const size_t ro = (size_t) (n0 + row) * Kd + k0 + c4 * 8;
#pragma unroll
            for (int s = 0; s < NB; ++s) cp16(sb + ((size_t) s * QBN2 + row) * TPAD + c4 * 8, Bsrc[s] + ro, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[MT][4][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;
    const int nk = Kd / QBK;
    load(0, 0);
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) {
            load((kt + 1) & 1, (kt + 1) * QBK);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const __nv_bfloat16* sa = sm + (size_t) (kt & 1) * ST;
        const __nv_bfloat16* sb = sa + SA;
#pragma unroll
        for (int ks = 0; ks < QBK; ks += 16) {
            uint32_t af[NS][MT][4], bf[NB][4][2];
#pragma unroll
            for (int s = 0; s < NS; ++s)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const __nv_bfloat16* a0 = sa + ((size_t) s * BM + wm + mt * 16 + g) * TPAD + ks + 2 * t4;
                    af[s][mt][0] = *(const uint32_t*) a0;
                    af[s][mt][1] = *(const uint32_t*) (a0 + 8 * TPAD);
                    af[s][mt][2] = *(const uint32_t*) (a0 + 8);
                    af[s][mt][3] = *(const uint32_t*) (a0 + 8 * TPAD + 8);
                }
#pragma unroll
            for (int s = 0; s < NB; ++s)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const __nv_bfloat16* b0 = sb + ((size_t) s * QBN2 + wn + nt * 8 + g) * TPAD + ks + 2 * t4;
                    bf[s][nt][0] = *(const uint32_t*) b0;
                    bf[s][nt][1] = *(const uint32_t*) (b0 + 8);
                }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if constexpr (NS == 2) {
                        mma_bf16(acc[mt][nt], af[1][mt], bf[0][nt]);
                        if constexpr (NB == 2) mma_bf16(acc[mt][nt], af[0][mt], bf[1][nt]);
                    }
                    mma_bf16(acc[mt][nt], af[0][mt], bf[0][nt]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = r0 + wm + mt * 16 + g + 8 * h;
            if (row >= r1) continue;
            const float al = alpha ? alpha[row] : 1.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int col = n0 + wn + nt * 8 + 2 * t4 + q;
                    float* c = Cm + (size_t) row * ldc + col;
                    // (rounded as the tc kernel compiles it: acc al + beta c, the first product fused)
                    *c = beta == 0.0f ? acc[mt][nt][2 * h + q] * al : fmaf(acc[mt][nt][2 * h + q], al, __fmul_rn(beta, *c));
                }
        }
}
template <int NS, int NB, int BM>
void bgemm_launch(dim3 grid, int Nout, int Kd, const __nv_bfloat16* Ah, const __nv_bfloat16* Al,
                  const __nv_bfloat16* Bh, const __nv_bfloat16* Bl, size_t bstride, const int* tx, int M, float* Cm,
                  int ldc, const float* alpha, float beta, cudaStream_t s) {
    const size_t sm = (size_t) 2 * (NS * BM + NB * QBN2) * TPAD * 2;
    static bool attr = false;
    if (!attr) {
        TCU(cudaFuncSetAttribute(bgemm_kernel<NS, NB, BM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        attr = true;
    }
    bgemm_kernel<NS, NB, BM><<<grid, 256, sm, s>>>(Nout, Kd, Ah, Al, Bh, Bl, bstride, tx, M, Cm, ldc, alpha, beta);
}

// ---- NVFP4 weights decoded inside the GEMM (IK2_TRAIN_QFUSE=1, the default): each stage copies the tile's raw blocks
// (k-steps of 64: one NVFP4 block a row; transposed, 64 rows of W x two blocks) with cp.async, decodes them to BF16 in
// shared memory and runs the same m16n8k16 sums as bgemm_kernel in the same order - the same bits, without the decoded
// copy's write and reads.  tiles: (expert, r0, r1); wp: the dense weight (no tiles)
constexpr int FBK = 64, FAP = FBK + 8, FRAW = 4608;
constexpr int TBP = 128 + 8;   // (the transposed path's decoded tile: [64 k][TBP], 128 n)   // (raw bytes a stage: 128 rows x 36, or 64 rows x 72)
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src));
}
template <int NS, int BM, bool TR>
__global__ __launch_bounds__(256) void fp4gemm_kernel(int Nout, int Kd, const __nv_bfloat16* __restrict__ Ah,
                                                      const __nv_bfloat16* __restrict__ Al, const uint8_t* const* base,
                                                      const uint8_t* wp, size_t rb, const int* tile_x, int M,
                                                      float* Cm, int ldc, const float* __restrict__ alpha, float beta) {
    extern __shared__ __align__(16) unsigned char smem[];
    constexpr int SA = NS * BM * FAP;   // (bf16 values of A a stage)
    constexpr int MT = BM / 32;
    __nv_bfloat16* sA = (__nv_bfloat16*) smem;                           // [2][NS][BM][FAP]
    uint8_t* raw = smem + (size_t) 2 * SA * 2;                            // [2][FRAW]
    __nv_bfloat16* sB = (__nv_bfloat16*) (raw + 2 * FRAW);                // [128][FAP]
    int r0, r1;
    const uint8_t* W = wp;
    if (tile_x) W = base[tile_x[3 * blockIdx.y]], r0 = tile_x[3 * blockIdx.y + 1], r1 = tile_x[3 * blockIdx.y + 2];
    else r0 = blockIdx.y * BM, r1 = min(M, r0 + BM);
    const int n0 = blockIdx.x * QBN2;
    const __nv_bfloat16* Asrc[2] = {Ah, Al};
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp >> 2) * (BM / 2), wn = (warp & 3) * 32, g = lane >> 2, t4 = lane & 3;
    auto load = [&](int st, int k0) {
        __nv_bfloat16* sa = sA + (size_t) st * SA;
#pragma unroll
        for (int h = 0; h < BM / 32; ++h) {
            const int i = tid + 256 * h, row = i >> 3, c8 = i & 7;
            const bool ok = r0 + row < r1;
            const size_t ro = (size_t) (ok ? r0 + row : r0) * Kd + k0 + c8 * 8;
#pragma unroll
            for (int q = 0; q < NS; ++q) cp16(sa + ((size_t) q * BM + row) * FAP + c8 * 8, Asrc[q] + ro, ok);
        }
        uint8_t* rw = raw + st * FRAW;
        for (int i = tid; i < FRAW / 4; i += 256) {
            const uint8_t* src;
            if constexpr (!TR) src = W + (size_t) (n0 + i / 9) * rb + (size_t) (k0 / 64) * 36 + 4 * (i % 9);
            else src = W + (size_t) (k0 + i / 18) * rb + (size_t) (n0 / 64) * 36 + 4 * (i % 18);
            cp4(rw + 4 * i, src);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto decode = [&](int st) {
        const uint8_t* rw = raw + st * FRAW;
        float v[8];
        __nv_bfloat16 hv[8], lv[8];
        if constexpr (!TR) {
            const int row = tid >> 1, c0 = (tid & 1) * 32;
#pragma unroll
            for (int j = 0; j < 32; j += 8) {
                decode8<kTNVFP4>(rw + row * 36, nullptr, 0, 64, c0 + j, v);
#pragma unroll
                for (int t = 0; t < 8; ++t) split_bf16(v[t], hv[t], lv[t]);
                *(uint4*) (sB + (size_t) row * FAP + c0 + j) = *(const uint4*) hv;
            }
        } else {   // (W's rows k as they are: sB [64 k][128 n + 8]; the fragments by ldmatrix .trans)
            const int kr = tid >> 2, q = tid & 3, blk = q >> 1, c0 = (q & 1) * 32;
#pragma unroll
            for (int j = 0; j < 32; j += 8) {
                decode8<kTNVFP4>(rw + kr * 72 + blk * 36, nullptr, 0, 64, c0 + j, v);
#pragma unroll
                for (int t = 0; t < 8; ++t) split_bf16(v[t], hv[t], lv[t]);
                *(uint4*) (sB + (size_t) kr * TBP + q * 32 + j) = *(const uint4*) hv;
            }
        }
    };
    float acc[MT][4][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;
    const int nk = Kd / FBK;
    load(0, 0);
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) {
            load((kt + 1) & 1, (kt + 1) * FBK);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        decode(kt & 1);
        __syncthreads();
        const __nv_bfloat16* sa = sA + (size_t) (kt & 1) * SA;
#pragma unroll
        for (int ks = 0; ks < FBK; ks += 16) {
            uint32_t af[NS][MT][4], bf[4][2];
#pragma unroll
            for (int q = 0; q < NS; ++q)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const __nv_bfloat16* a0 = sa + ((size_t) q * BM + wm + mt * 16 + g) * FAP + ks + 2 * t4;
                    af[q][mt][0] = *(const uint32_t*) a0;
                    af[q][mt][1] = *(const uint32_t*) (a0 + 8 * FAP);
                    af[q][mt][2] = *(const uint32_t*) (a0 + 8);
                    af[q][mt][3] = *(const uint32_t*) (a0 + 8 * FAP + 8);
                }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if constexpr (!TR) {
                    const __nv_bfloat16* b0 = sB + (size_t) (wn + nt * 8 + g) * FAP + ks + 2 * t4;
                    bf[nt][0] = *(const uint32_t*) b0;
                    bf[nt][1] = *(const uint32_t*) (b0 + 8);
                } else {
                    const __nv_bfloat16* p = sB + (size_t) (ks + (lane & 15)) * TBP + wn + nt * 8;
                    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                                 : "=r"(bf[nt][0]), "=r"(bf[nt][1])
                                 : "r"(a));
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if constexpr (NS == 2) mma_bf16(acc[mt][nt], af[1][mt], bf[nt]);   // (lo hi; the weight's lo is 0)
                    mma_bf16(acc[mt][nt], af[0][mt], bf[nt]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = r0 + wm + mt * 16 + g + 8 * h;
            if (row >= r1) continue;
            const float al = alpha ? alpha[row] : 1.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int col = n0 + wn + nt * 8 + 2 * t4 + q;
                    float* c = Cm + (size_t) row * ldc + col;
                    // (rounded as the tc kernel compiles it: acc al + beta c, the first product fused)
                    *c = beta == 0.0f ? acc[mt][nt][2 * h + q] * al : fmaf(acc[mt][nt][2 * h + q], al, __fmul_rn(beta, *c));
                }
        }
}
template <int NS, int BM, bool TR>
void fp4gemm_launch(dim3 grid, int Nout, int Kd, const __nv_bfloat16* Ah, const __nv_bfloat16* Al,
                    const uint8_t* const* base, const uint8_t* wp, size_t rb, const int* tx, int M, float* Cm, int ldc,
                    const float* alpha, float beta, cudaStream_t s) {
    const size_t sm = (size_t) 2 * NS * BM * FAP * 2 * 2 + 2 * FRAW + (size_t) QBN2 * FAP * 2;
    static bool attr = false;
    if (!attr) {
        TCU(cudaFuncSetAttribute(fp4gemm_kernel<NS, BM, TR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        attr = true;
    }
    fp4gemm_kernel<NS, BM, TR><<<grid, 256, sm, s>>>(Nout, Kd, Ah, Al, base, wp, rb, tx, M, Cm, ldc, alpha, beta);
}

// the same for Y = A W^T with the weight fragments decoded straight from the raw blocks in shared memory (no decoded
// tile, no extra barrier, a third less shared memory): fragment (k 2 t4, 2 t4 + 1) of a sub-block is the low nibbles of
// its bytes 2 t4, 2 t4 + 1 and (k + 8, k + 9) their high nibbles.  Values as wval decodes them - the same bits
__device__ __forceinline__ uint32_t fp4_pair(uint32_t two, int hi, float sc) {
    // two: bytes b0, b1 in the low 16 bits; hi: the high nibbles; -> bf16x2 (b0's value low)
    const uint32_t c0 = hi ? (two >> 4) & 0xFu : two & 0xFu, c1 = hi ? (two >> 12) & 0xFu : (two >> 8) & 0xFu;
    // signed magnitudes 0 1 2 3 4 6 8 12, -0 .. -12 as int8 bytes
    const uint32_t l0 = 0x03020100u, l1 = 0x0C080604u, l2 = 0xFDFEFF00u, l3 = 0xF4F8FAFCu;
    const int v0 = (int) (int8_t) (c0 < 8 ? __byte_perm(l0, l1, c0) : __byte_perm(l2, l3, c0 - 8));
    const int v1 = (int) (int8_t) (c1 < 8 ? __byte_perm(l0, l1, c1) : __byte_perm(l2, l3, c1 - 8));
    const __nv_bfloat162 h = __floats2bfloat162_rn((float) v0 * sc, (float) v1 * sc);
    return *(const uint32_t*) &h;
}
template <int NS, int BM>
__global__ __launch_bounds__(256) void fp4gemm_direct_kernel(int Nout, int Kd, const __nv_bfloat16* __restrict__ Ah,
                                                             const __nv_bfloat16* __restrict__ Al,
                                                             const uint8_t* const* base, const uint8_t* wp, size_t rb,
                                                             const int* tile_x, int M, float* Cm, int ldc,
                                                             const float* __restrict__ alpha, float beta) {
    extern __shared__ __align__(16) unsigned char smem[];
    constexpr int SA = NS * BM * FAP;
    constexpr int MT = BM / 32;
    __nv_bfloat16* sA = (__nv_bfloat16*) smem;
    uint8_t* raw = smem + (size_t) 2 * SA * 2;
    int r0, r1;
    const uint8_t* W = wp;
    if (tile_x) W = base[tile_x[3 * blockIdx.y]], r0 = tile_x[3 * blockIdx.y + 1], r1 = tile_x[3 * blockIdx.y + 2];
    else r0 = blockIdx.y * BM, r1 = min(M, r0 + BM);
    const int n0 = blockIdx.x * QBN2;
    const __nv_bfloat16* Asrc[2] = {Ah, Al};
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp >> 2) * (BM / 2), wn = (warp & 3) * 32, g = lane >> 2, t4 = lane & 3;
    auto load = [&](int st, int k0) {
        __nv_bfloat16* sa = sA + (size_t) st * SA;
#pragma unroll
        for (int h = 0; h < BM / 32; ++h) {
            const int i = tid + 256 * h, row = i >> 3, c8 = i & 7;
            const bool ok = r0 + row < r1;
            const size_t ro = (size_t) (ok ? r0 + row : r0) * Kd + k0 + c8 * 8;
#pragma unroll
            for (int q = 0; q < NS; ++q) cp16(sa + ((size_t) q * BM + row) * FAP + c8 * 8, Asrc[q] + ro, ok);
        }
        uint8_t* rw = raw + st * FRAW;
        for (int i = tid; i < FRAW / 4; i += 256)
            cp4(rw + 4 * i, W + (size_t) (n0 + i / 9) * rb + (size_t) (k0 / 64) * 36 + 4 * (i % 9));
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[MT][4][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;
    const int nk = Kd / FBK;
    load(0, 0);
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) {
            load((kt + 1) & 1, (kt + 1) * FBK);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const __nv_bfloat16* sa = sA + (size_t) (kt & 1) * SA;
        const uint8_t* rw = raw + (kt & 1) * FRAW;
#pragma unroll
        for (int ks = 0; ks < FBK; ks += 16) {
            const int sb = ks >> 4;
            uint32_t af[NS][MT][4], bf[4][2];
#pragma unroll
            for (int q = 0; q < NS; ++q)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const __nv_bfloat16* a0 = sa + ((size_t) q * BM + wm + mt * 16 + g) * FAP + ks + 2 * t4;
                    af[q][mt][0] = *(const uint32_t*) a0;
                    af[q][mt][1] = *(const uint32_t*) (a0 + 8 * FAP);
                    af[q][mt][2] = *(const uint32_t*) (a0 + 8);
                    af[q][mt][3] = *(const uint32_t*) (a0 + 8 * FAP + 8);
                }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint8_t* blk = rw + (wn + nt * 8 + g) * 36;
                const float sc = ue4m3(blk[sb]);
                const uint32_t two = *(const uint16_t*) (blk + 4 + sb * 8 + 2 * t4);
                bf[nt][0] = fp4_pair(two, 0, sc);
                bf[nt][1] = fp4_pair(two, 1, sc);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if constexpr (NS == 2) mma_bf16(acc[mt][nt], af[1][mt], bf[nt]);
                    mma_bf16(acc[mt][nt], af[0][mt], bf[nt]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = r0 + wm + mt * 16 + g + 8 * h;
            if (row >= r1) continue;
            const float al = alpha ? alpha[row] : 1.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int col = n0 + wn + nt * 8 + 2 * t4 + q;
                    float* c = Cm + (size_t) row * ldc + col;
                    *c = beta == 0.0f ? acc[mt][nt][2 * h + q] * al
                                      : fmaf(acc[mt][nt][2 * h + q], al, __fmul_rn(beta, *c));
                }
        }
}
template <int NS, int BM>
void fp4direct_launch(dim3 grid, int Nout, int Kd, const __nv_bfloat16* Ah, const __nv_bfloat16* Al,
                      const uint8_t* const* base, const uint8_t* wp, size_t rb, const int* tx, int M, float* Cm,
                      int ldc, const float* alpha, float beta, cudaStream_t s) {
    const size_t sm = (size_t) 2 * NS * BM * FAP * 2 * 2 + 2 * FRAW;
    static bool attr = false;
    if (!attr) {
        TCU(cudaFuncSetAttribute(fp4gemm_direct_kernel<NS, BM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        attr = true;
    }
    fp4gemm_direct_kernel<NS, BM><<<grid, 256, sm, s>>>(Nout, Kd, Ah, Al, base, wp, rb, tx, M, Cm, ldc, alpha, beta);
}
size_t qk_scratch_bytes() {
    static const size_t b = (getenv("IK2_TRAIN_QSCRATCH_MB") ? (size_t) std::atol(getenv("IK2_TRAIN_QSCRATCH_MB"))
                                                             : (size_t) 384) << 20;
    return b;
}
// the decoded-copy path; false: not taken (shapes, memory) - the caller runs the kernel above.  tiles: host (g, r0, r1)
// triples sorted by g, or empty (dense: M rows, wp)

// ---- fast mode (IK2_TRAIN_GEMM=bf16) and IK2_TRAIN_QCUBLAS (default 1): the experts' GEMMs by cuBLAS on decoded BF16
// copies (a batch of experts decoded, then one BF16 GEMM an expert, FP32 accumulation); A's rows times alpha before
// the cast.  Not the tc kernel's sums (the exact path never comes here)
cublasHandle_t blas_tc() {
    static cublasHandle_t h = nullptr;
    if (!h) {
        TCB(cublasCreate(&h));
        TCB(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
    }
    return h;
}
bool qgemm_cublas(const QMat& W, bool trans, const uint8_t* const* base, const std::vector<int>& tiles, int M,
                  const float* A, int lda, const int* arow, float* Cm, int ldc, const float* alpha, float beta,
                  cudaStream_t s) {
    const int Nout = trans ? W.K : W.N, Kd = trans ? W.N : W.K;
    // groups: (expert, first row, end row) from the tiles (sorted by expert, each expert's rows contiguous)
    std::vector<int> gid, g0, g1;
    if (tiles.empty()) gid.push_back(-1), g0.push_back(0), g1.push_back(M);
    for (size_t i = 0; i < tiles.size(); i += 3) {
        if (gid.empty() || gid.back() != tiles[i]) gid.push_back(tiles[i]), g0.push_back(tiles[i + 1]), g1.push_back(tiles[i + 2]);
        else g0.back() = std::min(g0.back(), tiles[i + 1]), g1.back() = std::max(g1.back(), tiles[i + 2]);
    }
    int rows = 0;
    for (int x : g1) rows = std::max(rows, x);
    if (rows <= 0) return true;
    const size_t mat = (size_t) Nout * Kd;
    const int G = tiles.empty() ? 1 : (int) std::max<size_t>(1, qk_scratch_bytes() / (mat * 2));
    if (!qbuf(g_qa, (size_t) rows * Kd * 2) || !qbuf(g_qb, mat * 2 * (size_t) G)) return false;
    const int ng = (int) gid.size();
    if (!tiles.empty() && !qbuf(g_qi, (size_t) ng * 4)) return false;
    auto* ah = (__nv_bfloat16*) g_qa.p;
    auto* bh = (__nv_bfloat16*) g_qb.p;
    split_rows_kernel<<<rows, 256, 0, s>>>(A, lda, arow, Kd, ah, nullptr, alpha);
    int* ids = nullptr;
    if (!tiles.empty()) {
        ids = (int*) g_qi.p;
        TCU(cudaMemcpyAsync(ids, gid.data(), (size_t) ng * 4, cudaMemcpyHostToDevice, s));
    }
    const size_t rb = row_bytes(W.type, W.K);
    cublasHandle_t h = blas_tc();
    TCB(cublasSetStream(h, s));
    const float one = 1.0f;
    constexpr int kMaxStr = 8;
    static const int nstr = std::max(1, std::min(kMaxStr, getenv("IK2_TRAIN_QSTREAMS") ? std::atoi(getenv("IK2_TRAIN_QSTREAMS")) : 4));
    static cudaStream_t qs[kMaxStr];
    static cublasHandle_t hs[kMaxStr];
    static cudaEvent_t ev_go, ev_done[kMaxStr];
    static bool made = false;
    if (!made) {
        for (int q = 0; q < nstr; ++q) {
            TCU(cudaStreamCreateWithFlags(&qs[q], cudaStreamNonBlocking));
            TCB(cublasCreate(&hs[q]));
            TCB(cublasSetMathMode(hs[q], CUBLAS_DEFAULT_MATH));
            TCU(cudaEventCreateWithFlags(&ev_done[q], cudaEventDisableTiming));
        }
        TCU(cudaEventCreateWithFlags(&ev_go, cudaEventDisableTiming));
        made = true;
    }
    for (int b0 = 0; b0 < ng; b0 += G) {
        const int n = std::min(G, ng - b0);
        const dim3 dg((unsigned) ((W.K + 63) / 64), (unsigned) ((W.N + 63) / 64), (unsigned) n);
#define DQ(TY) dequant_bf16_kernel<TY><<<dg, 256, 0, s>>>((const uint8_t*) W.p, W.d, rb, base, ids ? ids + b0 : nullptr, W.N, W.K, trans, bh, nullptr)
        switch (W.type) {
            case kTF32: DQ(kTF32); break;
            case kTF16: DQ(kTF16); break;
            case kTBF16: DQ(kTBF16); break;
            case kTQ8_0: DQ(kTQ8_0); break;
            case kTNVFP4: DQ(kTNVFP4); break;
            case kTQ8P: DQ(kTQ8P); break;
            default: std::abort();
        }
#undef DQ
        // the experts' GEMMs are small (a few hundred rows): on NSTR streams at once (each writes its own rows)
        TCU(cudaEventRecord(ev_go, s));
        for (int q = 0; q < nstr; ++q) TCU(cudaStreamWaitEvent(qs[q], ev_go, 0));
        for (int j = 0; j < n; ++j) {
            const int r0 = g0[b0 + j], m = g1[b0 + j] - r0;
            if (m <= 0) continue;
            const int q = j % nstr;
            TCB(cublasSetStream(hs[q], qs[q]));
            // row-major C [m][Nout] = A [m][Kd] B^T, B [Nout][Kd]: column-major C^T = B^T(op T) A^T
            TCB(cublasGemmEx(hs[q], CUBLAS_OP_T, CUBLAS_OP_N, Nout, m, Kd, &one, bh + (size_t) j * mat, CUDA_R_16BF, Kd,
                             ah + (size_t) r0 * Kd, CUDA_R_16BF, Kd, &beta, Cm + (size_t) r0 * ldc, CUDA_R_32F, ldc,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        for (int q = 0; q < nstr; ++q) {
            TCU(cudaEventRecord(ev_done[q], qs[q]));
            TCU(cudaStreamWaitEvent(s, ev_done[q], 0));
        }
    }
    TCU(cudaGetLastError());
    return true;
}

// ---- fast mode's MoE backward (IK2_TRAIN_QBWD1, default 1): a batch of experts' gate/up and down decoded once each
// (as stored, [N][K]) for the three GEMMs - gate/up recomputed, dh = dout W_d, d_x = d_gu W_gu - with the per-row work
// between them (mid1, mid2) on the batch's rows.  cuBLAS takes the transposes
namespace {
struct BlasPool {
    static constexpr int kMax = 8;
    int n = 0;
    cudaStream_t q[kMax];
    cublasHandle_t h[kMax];
    cudaEvent_t go, done[kMax];
    void init() {
        if (n) return;
        n = std::max(1, std::min(kMax, getenv("IK2_TRAIN_QSTREAMS") ? std::atoi(getenv("IK2_TRAIN_QSTREAMS")) : 4));
        for (int i = 0; i < n; ++i) {
            TCU(cudaStreamCreateWithFlags(&q[i], cudaStreamNonBlocking));
            TCB(cublasCreate(&h[i]));
            TCB(cublasSetMathMode(h[i], CUBLAS_DEFAULT_MATH));
            TCB(cublasSetStream(h[i], q[i]));
            TCU(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
        }
        TCU(cudaEventCreateWithFlags(&go, cudaEventDisableTiming));
    }
    void fork(cudaStream_t s) {
        TCU(cudaEventRecord(go, s));
        for (int i = 0; i < n; ++i) TCU(cudaStreamWaitEvent(q[i], go, 0));
    }
    void join(cudaStream_t s) {
        for (int i = 0; i < n; ++i) {
            TCU(cudaEventRecord(done[i], q[i]));
            TCU(cudaStreamWaitEvent(s, done[i], 0));
        }
    }
};
BlasPool g_pool;
void decode_bf16(const QMat& W, const uint8_t* const* base, const int* ids, int n, __nv_bfloat16* dst, cudaStream_t s) {
    const size_t rb = row_bytes(W.type, W.K);
    const dim3 dg((unsigned) ((W.K + 63) / 64), (unsigned) ((W.N + 63) / 64), (unsigned) n);
#define DQ(TY) dequant_bf16_kernel<TY><<<dg, 256, 0, s>>>((const uint8_t*) W.p, W.d, rb, base, ids, W.N, W.K, false, dst, nullptr)
    switch (W.type) {
        case kTF32: DQ(kTF32); break;
        case kTF16: DQ(kTF16); break;
        case kTBF16: DQ(kTBF16); break;
        case kTQ8_0: DQ(kTQ8_0); break;
        case kTNVFP4: DQ(kTNVFP4); break;
        case kTQ8P: DQ(kTQ8P); break;
        default: std::abort();
    }
#undef DQ
}
// rows [r0, r1) of C (row-major, ldc) = A' rows (bf16, [r1 - r0][Kd] from row 0) times W (decoded [N][K]) ^T, or W if trans
void gemm_rows(const __nv_bfloat16* w, int N, int K, bool trans, const __nv_bfloat16* a, int m, float* c, int ldc,
               float beta, int q) {
    const float one = 1.0f;
    if (!trans)   // C [m][N] = A [m][K] W^T
        TCB(cublasGemmEx(g_pool.h[q], CUBLAS_OP_T, CUBLAS_OP_N, N, m, K, &one, w, CUDA_R_16BF, K, a, CUDA_R_16BF, K, &beta,
                         c, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    else          // C [m][K] = A [m][N] W
        TCB(cublasGemmEx(g_pool.h[q], CUBLAS_OP_N, CUBLAS_OP_N, K, m, N, &one, w, CUDA_R_16BF, K, a, CUDA_R_16BF, N, &beta,
                         c, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
}  // namespace

bool moe_bwd_fast_on_impl() {
    static const bool on = !(getenv("IK2_TRAIN_QBWD1") && !std::atoi(getenv("IK2_TRAIN_QBWD1"))) &&
                           !(getenv("IK2_TRAIN_QCUBLAS") && !std::atoi(getenv("IK2_TRAIN_QCUBLAS"))) &&
                           !(getenv("IK2_TRAIN_QK") && !std::atoi(getenv("IK2_TRAIN_QK")));
    return on && qgemm_mode() == 2;
}
bool moe_bwd_fast_impl(const QMat& Wg, const uint8_t* const* gb, const QMat& Wd, const uint8_t* const* db,
                  const std::vector<int>& tiles, const float* x, int ldx, const int* xrow, float* gu, int ldgu,
                  const float* dout, int ldo, const int* orow, const float* osc, float* dh, int lddh, const float* dgu,
                  float* dx, int lddx, const std::function<void(int, int)>& mid1,
                  const std::function<void(int, int)>& mid2, cudaStream_t s) {
    if (tiles.empty()) return true;
    g_pool.init();
    std::vector<int> gid, g0, g1;
    for (size_t i = 0; i < tiles.size(); i += 3) {
        if (gid.empty() || gid.back() != tiles[i]) gid.push_back(tiles[i]), g0.push_back(tiles[i + 1]), g1.push_back(tiles[i + 2]);
        else g0.back() = std::min(g0.back(), tiles[i + 1]), g1.back() = std::max(g1.back(), tiles[i + 2]);
    }
    const int ng = (int) gid.size();
    const size_t mg = (size_t) Wg.N * Wg.K, md = (size_t) Wd.N * Wd.K;
    const int G = (int) std::max<size_t>(1, qk_scratch_bytes() / ((mg + md) * 2));
    int maxr = 0;
    for (int b0 = 0; b0 < ng; b0 += G) maxr = std::max(maxr, g1[std::min(ng, b0 + G) - 1] - g0[b0]);
    const int Kmax = std::max({Wg.K, Wd.N, Wg.N});
    if (!qbuf(g_qa, (size_t) maxr * Kmax * 2) || !qbuf(g_qb, (mg + md) * 2 * (size_t) G) || !qbuf(g_qi, (size_t) ng * 4))
        return false;
    auto* ah = (__nv_bfloat16*) g_qa.p;
    auto* bg = (__nv_bfloat16*) g_qb.p;
    auto* bd = bg + mg * G;
    int* ids = (int*) g_qi.p;
    TCU(cudaMemcpyAsync(ids, gid.data(), (size_t) ng * 4, cudaMemcpyHostToDevice, s));
    for (int b0 = 0; b0 < ng; b0 += G) {
        const int n = std::min(G, ng - b0), R0 = g0[b0], R1 = g1[b0 + n - 1];
        if (R1 <= R0) continue;
        decode_bf16(Wg, gb, ids + b0, n, bg, s);
        decode_bf16(Wd, db, ids + b0, n, bd, s);
        auto run = [&](const __nv_bfloat16* w, size_t mat, int N, int K, bool trans, const float* A, int lda,
                       const int* arow, const float* asc, float* C, int ldc) {
            const int Kd = trans ? N : K;
            split_rows_kernel<<<R1 - R0, 256, 0, s>>>(arow ? A : A + (size_t) R0 * lda, lda, arow ? arow + R0 : nullptr,
                                                       Kd, ah, nullptr, asc ? asc + R0 : nullptr);
            g_pool.fork(s);
            for (int j = 0; j < n; ++j) {
                const int r0 = g0[b0 + j], m = g1[b0 + j] - r0;
                if (m > 0) gemm_rows(w + (size_t) j * mat, N, K, trans, ah + (size_t) (r0 - R0) * Kd, m,
                                     C + (size_t) r0 * ldc, ldc, 0.0f, j % g_pool.n);
            }
            g_pool.join(s);
        };
        run(bg, mg, Wg.N, Wg.K, false, x, ldx, xrow, nullptr, gu, ldgu);
        mid1(R0, R1);
        run(bd, md, Wd.N, Wd.K, true, dout, ldo, orow, osc, dh, lddh);
        mid2(R0, R1);
        run(bg, mg, Wg.N, Wg.K, true, dgu, ldgu, nullptr, nullptr, dx, lddx);
    }
    TCU(cudaGetLastError());
    return true;
}
bool qgemm_fast(const QMat& W, bool trans, const uint8_t* const* base, const std::vector<int>& tiles, int M,
                const float* A, int lda, const int* arow, float* Cm, int ldc, const float* alpha, float beta,
                cudaStream_t s) {
    static const bool on = !(getenv("IK2_TRAIN_QK") && !std::atoi(getenv("IK2_TRAIN_QK")));
    const int mode = qgemm_mode();
    if (!on || mode == 0) return false;
    static const bool cub = !(getenv("IK2_TRAIN_QCUBLAS") && !std::atoi(getenv("IK2_TRAIN_QCUBLAS")));
    if (mode == 2 && cub) return qgemm_cublas(W, trans, base, tiles, M, A, lda, arow, Cm, ldc, alpha, beta, s);
    const int Nout = trans ? W.K : W.N, Kd = trans ? W.N : W.K;
    if (Nout % QBN2 || Kd % QBK) return false;
    const int NS = mode == 1 ? 2 : 1;
    const bool wlo = NS == 2 && W.type != kTNVFP4 && W.type != kTBF16;
    const int NB = wlo ? 2 : 1;
    int rows = M;
    if (!tiles.empty()) {
        rows = 0;
        for (size_t i = 0; i < tiles.size(); i += 3) rows = std::max(rows, tiles[i + 2]);
    }
    if (rows <= 0) return true;
    const size_t mat = (size_t) Nout * Kd;
    const size_t per = mat * 2 * NB;
    int G = tiles.empty() ? 1 : (int) std::max<size_t>(1, qk_scratch_bytes() / per);
    if (!qbuf(g_qa, (size_t) rows * Kd * 2 * NS) || !qbuf(g_qb, per * (size_t) G)) return false;
    auto* ah = (__nv_bfloat16*) g_qa.p;
    auto* al = NS == 2 ? ah + (size_t) rows * Kd : nullptr;
    const size_t rb = row_bytes(W.type, W.K);
    split_rows_kernel<<<rows, 256, 0, s>>>(A, lda, arow, Kd, ah, al);
    static const int fuse = getenv("IK2_TRAIN_QFUSE") ? std::atoi(getenv("IK2_TRAIN_QFUSE")) : 1;
    if (fuse && W.type == kTNVFP4 && Kd % FBK == 0) {
        // the tiles merged to BM rows (one expert each), uploaded once; one launch
        const int BMf = NS == 2 ? 64 : (fuse == 2 ? 64 : 128);
        std::vector<int> tx;
        for (size_t i = 0; i < tiles.size(); i += 3) {
            const size_t n = tx.size();
            if (n && tx[n - 3] == tiles[i] && tx[n - 1] == tiles[i + 1] && tiles[i + 2] - tx[n - 2] <= BMf)
                tx[n - 1] = tiles[i + 2];
            else tx.push_back(tiles[i]), tx.push_back(tiles[i + 1]), tx.push_back(tiles[i + 2]);
        }
        int* d = nullptr;
        if (!tx.empty()) {
            if (!qbuf(g_qi, tx.size() * 4)) return false;
            d = (int*) g_qi.p;
            TCU(cudaMemcpyAsync(d, tx.data(), tx.size() * 4, cudaMemcpyHostToDevice, s));
        }
        const dim3 grid((unsigned) (Nout / QBN2), (unsigned) (d ? tx.size() / 3 : (rows + BMf - 1) / BMf));
        const auto* wp = (const uint8_t*) W.p;
#define FG(ns, bm, tr) fp4gemm_launch<ns, bm, tr>(grid, Nout, Kd, ah, al, base, wp, rb, d, rows, Cm, ldc, alpha, beta, s)
        static const bool direct = !(getenv("IK2_TRAIN_QDIRECT") && !std::atoi(getenv("IK2_TRAIN_QDIRECT")));
#define FD(ns, bm) fp4direct_launch<ns, bm>(grid, Nout, Kd, ah, al, base, wp, rb, d, rows, Cm, ldc, alpha, beta, s)
        if (direct && !trans) {
            if (NS == 2) FD(2, 64);
            else if (BMf == 128) FD(1, 128);
            else FD(1, 64);
        } else if (NS == 2) {
            if (trans) FG(2, 64, true);
            else FG(2, 64, false);
        } else if (BMf == 128) {
            if (trans) FG(1, 128, true);
            else FG(1, 128, false);
        } else {
            if (trans) FG(1, 64, true);
            else FG(1, 64, false);
        }
#undef FG
#undef FD
        TCU(cudaGetLastError());
        return true;
    }
    auto* bh = (__nv_bfloat16*) g_qb.p;
    auto* bl = NB == 2 ? bh + mat * G : nullptr;
    auto dequant = [&](const int* ids_d, int n) {
        const dim3 dg((unsigned) ((W.K + 63) / 64), (unsigned) ((W.N + 63) / 64), (unsigned) n);
#define DQ(TY) dequant_bf16_kernel<TY><<<dg, 256, 0, s>>>((const uint8_t*) W.p, W.d, rb, base, ids_d, W.N, W.K, trans, bh, bl)
        switch (W.type) {
            case kTF32: DQ(kTF32); break;
            case kTF16: DQ(kTF16); break;
            case kTBF16: DQ(kTBF16); break;
            case kTQ8_0: DQ(kTQ8_0); break;
            case kTNVFP4: DQ(kTNVFP4); break;
            case kTQ8P: DQ(kTQ8P); break;
            default: std::abort();
        }
#undef DQ
    };
    // 128-row tiles (each weight tile read half as often) when the groups average 128 rows or more
    static const int bm_env = getenv("IK2_TRAIN_QBM") ? std::atoi(getenv("IK2_TRAIN_QBM")) : 0;
    int n_groups = 1;
    if (!tiles.empty()) {
        n_groups = 0;
        for (size_t i = 0; i < tiles.size(); i += 3) n_groups += i == 0 || tiles[i] != tiles[i - 3];
    }
    const int BM = bm_env == 64 || bm_env == 128 ? bm_env : rows >= 128 * n_groups ? 128 : 64;
    auto gemm = [&](const int* tx, int nt) {
        const dim3 grid((unsigned) (Nout / QBN2), (unsigned) (tx ? nt : (rows + BM - 1) / BM));
#define BG(a, b, m) bgemm_launch<a, b, m>(grid, Nout, Kd, ah, al, bh, bl, mat, tx, rows, Cm, ldc, alpha, beta, s)
        if (BM == 128) {
            if (NS == 2 && NB == 2) BG(2, 2, 128);
            else if (NS == 2) BG(2, 1, 128);
            else BG(1, 1, 128);
        } else {
            if (NS == 2 && NB == 2) BG(2, 2, 64);
            else if (NS == 2) BG(2, 1, 64);
            else BG(1, 1, 64);
        }
#undef BG
    };
    if (tiles.empty()) {
        dequant(nullptr, 1);
        gemm(nullptr, 0);
    } else {
        // batches of up to G experts: their ids, then their tiles (the batch's index, r0, r1)
        std::vector<int> buf;
        size_t i = 0;
        while (i < tiles.size()) {
            std::vector<int> ids, tx;
            size_t j = i;
            while (j < tiles.size()) {
                const int g = tiles[j];
                if (ids.empty() || ids.back() != g) {
                    if ((int) ids.size() == G) break;
                    ids.push_back(g);
                }
                const int ix = (int) ids.size() - 1;
                const size_t n = tx.size();
                if (n && tx[n - 3] == ix && tx[n - 1] == tiles[j + 1] && tiles[j + 2] - tx[n - 2] <= BM)
                    tx[n - 1] = tiles[j + 2];   // (the group's next 64 rows joined to its tile)
                else tx.push_back(ix), tx.push_back(tiles[j + 1]), tx.push_back(tiles[j + 2]);
                j += 3;
            }
            buf.assign(ids.begin(), ids.end());
            buf.insert(buf.end(), tx.begin(), tx.end());
            if (!qbuf(g_qi, buf.size() * 4)) return false;   // (only the first batch can fail here: nothing written yet)
            int* d = (int*) g_qi.p;
            TCU(cudaMemcpyAsync(d, buf.data(), buf.size() * 4, cudaMemcpyHostToDevice, s));
            dequant(d, (int) ids.size());
            gemm(d + ids.size(), (int) tx.size() / 3);
            if (j < tiles.size()) TCU(cudaStreamSynchronize(s));   // (buf and the scratch reused by the next batch)
            i = j;
        }
    }
    TCU(cudaGetLastError());
    return true;
}

// IK2_TRAIN_GEMM: simt (the FP32 kernel: the reference), tc (the tensor cores, 3-term split: the default), bf16 (the
// tensor cores, BF16 inputs)
int qgemm_mode() {
    if (g_qgemm_mode < 0) {
        const char* e = getenv("IK2_TRAIN_GEMM");
        const std::string v = e ? e : "tc";
        g_qgemm_mode = v == "simt" ? 0 : v == "bf16" ? 2 : 1;
    }
    return g_qgemm_mode;
}

template <bool TRANS>
void qgemm_launch(const QMat& W, const uint8_t* const* base, const int* tg, const int* tr0, const int* tr1,
                  int n_tiles, int M, const float* A, int lda, const int* arow, float* Cm, int ldc,
                  const float* alpha, float beta, cudaStream_t s) {
    const int Nout = TRANS ? W.K : W.N;
    const dim3 grid(tg ? n_tiles : (unsigned) ((M + QBM - 1) / QBM), (unsigned) ((Nout + QBN - 1) / QBN));
    if (grid.x == 0 || grid.y == 0) return;
    const size_t rb = row_bytes(W.type, W.K);
    const auto* wp = (const uint8_t*) W.p;
    const int mode = qgemm_mode();
#define QG(TY)                                                                                                         \
    do {                                                                                                               \
        if (mode == 1)                                                                                                 \
            qgemm_tc_kernel<TY, TRANS, 3><<<grid, 256, 0, s>>>(W.N, W.K, wp, W.d, rb, base, tg, tr0, tr1, M, A, lda,   \
                                                               arow, Cm, ldc, alpha, beta);                            \
        else if (mode == 2)                                                                                            \
            qgemm_tc_kernel<TY, TRANS, 1><<<grid, 256, 0, s>>>(W.N, W.K, wp, W.d, rb, base, tg, tr0, tr1, M, A, lda,   \
                                                               arow, Cm, ldc, alpha, beta);                            \
        else                                                                                                           \
            qgemm_kernel<TY, TRANS><<<grid, 256, 0, s>>>(W.N, W.K, wp, W.d, rb, base, tg, tr0, tr1, M, A, lda, arow,   \
                                                         Cm, ldc, alpha, beta);                                        \
    } while (0)
    switch (W.type) {
        case kTF32: QG(kTF32); break;
        case kTF16: QG(kTF16); break;
        case kTBF16: QG(kTBF16); break;
        case kTQ8_0: QG(kTQ8_0); break;
        case kTNVFP4: QG(kTNVFP4); break;
        case kTQ8P: QG(kTQ8P); break;
        default: std::fprintf(stderr, "ik2_train: qgemm type %d\n", W.type), std::abort();
    }
#undef QG
    TCU(cudaGetLastError());
}

// ---- row ops
__global__ void rms_fwd_kernel(const float* x, const float* w, int D, float eps, float* y) {
    const float* xr = x + (size_t) blockIdx.x * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
    const float rs = rsqrtf(block_sum(ss) / D + eps);
    float* yr = y + (size_t) blockIdx.x * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * rs * (w ? w[i] : 1.0f);
}
__global__ void rms_bwd_kernel(const float* x, const float* w, const float* dy, int D, float eps, float* dx, bool acc) {
    const size_t o = (size_t) blockIdx.x * D;
    float ss = 0.0f, dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float xi = x[o + i], g = dy[o + i] * (w ? w[i] : 1.0f);
        ss += xi * xi, dot += g * xi;
    }
    ss = block_sum(ss);
    dot = block_sum(dot);
    const float rs = rsqrtf(ss / D + eps), c = rs * rs * rs * dot / D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float g = dy[o + i] * (w ? w[i] : 1.0f), v = rs * g - x[o + i] * c;
        dx[o + i] = acc ? dx[o + i] + v : v;
    }
}

// a warp a group
__global__ void l2clip_fwd_kernel(const float* x, const float* scale, int rows, int G, int D, float th,
                                  const float* tau, float* y) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= rows * G) return;
    const int row = warp / G, g = warp % G;
    const float* xr = x + (size_t) warp * D;
    const float* sc = scale ? scale + (size_t) g * D : nullptr;
    float ss = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float v = xr[i] * (sc ? sc[i] : 1.0f);
        ss += v * v;
    }
    const float n = sqrtf(warp_sum(ss));
    const float c = fminf(1.0f, th / (n + 1e-6f)) * (tau ? tau[row] : 1.0f);
    for (int i = lane; i < D; i += 32) y[(size_t) warp * D + i] = xr[i] * (sc ? sc[i] : 1.0f) * c;
}
__global__ void l2clip_bwd_kernel(const float* x, const float* scale, const float* dy, int rows, int G, int D,
                                  float th, const float* tau, float* dx, bool acc) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= rows * G) return;
    const int row = warp / G, g = warp % G;
    const size_t o = (size_t) warp * D;
    const float* sc = scale ? scale + (size_t) g * D : nullptr;
    float ss = 0.0f, vd = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float v = x[o + i] * (sc ? sc[i] : 1.0f);
        ss += v * v, vd += v * dy[o + i];
    }
    const float n = sqrtf(warp_sum(ss));
    vd = warp_sum(vd);
    const float t = tau ? tau[row] : 1.0f, ne = n + 1e-6f;
    const bool clipped = th / ne < 1.0f;
    const float a = clipped ? t * th / ne : t, b = clipped ? t * th * vd / (n * ne * ne) : 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float s = sc ? sc[i] : 1.0f, v = x[o + i] * s;
        const float r = (a * dy[o + i] - b * v) * s;
        dx[o + i] = acc ? dx[o + i] + r : r;
    }
}
__global__ void log_tau_kernel(int T, int pos0, float alpha, float n_floor, float* tau, const int* seg) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos = seg ? t - seg[t] : pos0 + t;   // (packed: the position inside the token's own sequence)
    if (t < T) tau[t] = 1.0f + alpha * logf(fmaxf(1.0f, (float) (pos + 1) / n_floor));
}

__global__ void conv4_fwd_kernel(const float* x, const float* w, const float* dyn, int heads, int T, int C, float* y,
                                 const int* seg) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * C) return;
    const int t = (int) (i / C), c = (int) (i % C);
    const int lo = seg ? seg[t] : 0;   // (packed sequences: no tap reaches into the sequence before)
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int ts = t - 3 + j;
        if (ts >= lo) a = fmaf(w[c * 4 + j], x[(size_t) ts * C + c], a);
    }
    if (dyn) {
        const int h = c / (C / heads);
        const float* dr = dyn + (size_t) t * heads * 4 + h * 4;
#pragma unroll
        for (int lag = 0; lag < 4; ++lag)
            if (t - lag >= lo) a = fmaf(dr[lag], x[(size_t) (t - lag) * C + c], a);
    }
    y[i] = a;
}
__global__ void conv4_bwd_dx_kernel(const float* w, const float* dyn, int heads, int T, int C, const float* dy,
                                    float* dx, bool acc, const int* seg) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * C) return;
    const int t = (int) (i / C), c = (int) (i % C);
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {   // y[t'] used x[t] with t' - 3 + j = t
        const int tp = t + 3 - j;
        if (tp < T && (!seg || t >= seg[tp])) a = fmaf(w[c * 4 + j], dy[(size_t) tp * C + c], a);
    }
    if (dyn) {
        const int h = c / (C / heads);
#pragma unroll
        for (int lag = 0; lag < 4; ++lag) {
            const int tp = t + lag;
            if (tp < T && (!seg || t >= seg[tp])) a = fmaf(dyn[(size_t) tp * heads * 4 + h * 4 + lag], dy[(size_t) tp * C + c], a);
        }
    }
    dx[i] = acc ? dx[i] + a : a;
}
// ddyn[t][h * 4 + lag] = sum_{c of head h} dy[t][c] x[t - lag][c]: a block a token, a warp an output
__global__ void conv4_bwd_dyn_kernel(const float* x, const float* dy, int heads, int T, int C, float* ddyn,
                                     const int* seg) {
    const int t = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int lo = seg ? seg[t] : 0;
    const int ch = C / heads;
    for (int o = w; o < heads * 4; o += nw) {
        const int h = o / 4, lag = o % 4;
        float a = 0.0f;
        if (t - lag >= lo)
            for (int c = lane; c < ch; c += 32)
                a += dy[(size_t) t * C + h * ch + c] * x[(size_t) (t - lag) * C + h * ch + c];
        a = warp_sum(a);
        if (lane == 0) ddyn[(size_t) t * heads * 4 + o] = a;
    }
}

// ---- the attention residual, a block a token
constexpr int kNqMax = 4;
// the sums of v (slots i + kResMax k, k: 0 the norms, then NK q / dout groups of n) into red at the runtime layout
// (i + n k) - each sum as block_sums forms it; with the slots at compile-time indices v stays in registers
template <int NMAX, int NK>
__device__ __forceinline__ void res_sums(const float* v, int n, float* sh, float* red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int x = 0; x < kResMax * (1 + NK); ++x) {
        const int i = x % kResMax, kk = x / kResMax;
        if (i >= n) continue;
        const float y = warp_sum(v[x]);
        if (lane == 0) sh[w * NMAX + kk * n + i] = y;
    }
    __syncthreads();
    const int nv = n * (1 + NK);
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
        float x = 0.0f;
        for (int j = 0; j < nw; ++j) x += sh[j * NMAX + i];
        red[i] = x;
    }
    __syncthreads();
}
// NQ: nq at compile time (0: runtime, the register-unfriendly loop)
template <int NQ>
__global__ void attn_res_fwd_kernel(StatePtrs st, int n, const float* q, int nq, int T, int C, float eps, float* out) {
    const int t = blockIdx.x;
    __shared__ float sh[32 * 64];
    __shared__ float red[64];
    __shared__ float p[kNqMax][kResMax];
    __shared__ float rs[kResMax];
    if constexpr (NQ > 0) {
        float v[kResMax * (1 + NQ)];
#pragma unroll
        for (int i = 0; i < kResMax * (1 + NQ); ++i) v[i] = 0.0f;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
#pragma unroll
            for (int i = 0; i < kResMax; ++i)
                if (i < n) {
                    const float s = st.p[i][(size_t) t * C + c];
                    v[i] += s * s;
#pragma unroll
                    for (int j = 0; j < NQ; ++j) v[kResMax * (1 + j) + i] += q[(size_t) j * C + c] * s;
                }
        }
        res_sums<64, NQ>(v, n, sh, red);
    } else {
        float v[kResMax + kNqMax * kResMax];
        const int nv = n + nq * n;
        for (int i = 0; i < nv; ++i) v[i] = 0.0f;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            for (int i = 0; i < n; ++i) {
                const float s = st.p[i][(size_t) t * C + c];
                v[i] += s * s;
                for (int j = 0; j < nq; ++j) v[n + j * n + i] += q[(size_t) j * C + c] * s;
            }
        }
        block_sums<64>(v, nv, sh, red);
    }
    if (threadIdx.x == 0) {
        for (int i = 0; i < n; ++i) rs[i] = rsqrtf(red[i] / C + eps);
        const float isc = rsqrtf((float) C);
        for (int j = 0; j < nq; ++j) {
            float mx = -INFINITY;
            for (int i = 0; i < n; ++i) mx = fmaxf(mx, red[n + j * n + i] * rs[i] * isc);
            float sum = 0.0f;
            for (int i = 0; i < n; ++i) sum += (p[j][i] = expf(red[n + j * n + i] * rs[i] * isc - mx));
            for (int i = 0; i < n; ++i) p[j][i] /= sum;
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float s[kResMax];
#pragma unroll
        for (int i = 0; i < kResMax; ++i)
            if (i < n) s[i] = st.p[i][(size_t) t * C + c] * rs[i];
#pragma unroll
        for (int j = 0; j < (NQ ? NQ : kNqMax); ++j)
            if (NQ || j < nq) {
                float a = 0.0f;
#pragma unroll
                for (int i = 0; i < kResMax; ++i)
                    if (i < n) a += p[j][i] * s[i];
                out[((size_t) j * T + t) * C + c] = a;
            }
    }
}
template <int NQ>
__global__ void attn_res_bwd_kernel(StatePtrs st, int n, const float* q, int nq, int T, int C, float eps,
                                    const float* dout, GradPtrs gr) {
    const int t = blockIdx.x;
    __shared__ float sh[32 * 128];
    __shared__ float red[128];
    __shared__ float p[kNqMax][kResMax], da[kNqMax][kResMax];
    __shared__ float rs[kResMax], cdot[kResMax];
    // sums: |s_i|^2, q_j . st_i, dout_j . st_i
    if constexpr (NQ > 0) {
        float v[kResMax * (1 + 2 * NQ)];
#pragma unroll
        for (int i = 0; i < kResMax * (1 + 2 * NQ); ++i) v[i] = 0.0f;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
#pragma unroll
            for (int i = 0; i < kResMax; ++i)
                if (i < n) {
                    const float s = st.p[i][(size_t) t * C + c];
                    v[i] += s * s;
#pragma unroll
                    for (int j = 0; j < NQ; ++j) {
                        v[kResMax * (1 + j) + i] += q[(size_t) j * C + c] * s;
                        v[kResMax * (1 + NQ + j) + i] += dout[((size_t) j * T + t) * C + c] * s;
                    }
                }
        }
        res_sums<128, 2 * NQ>(v, n, sh, red);
    } else {
        float v[kResMax + 2 * kNqMax * kResMax];
        const int nv = n + 2 * nq * n;
        for (int i = 0; i < nv; ++i) v[i] = 0.0f;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            for (int i = 0; i < n; ++i) {
                const float s = st.p[i][(size_t) t * C + c];
                v[i] += s * s;
                for (int j = 0; j < nq; ++j) {
                    v[n + j * n + i] += q[(size_t) j * C + c] * s;
                    v[n + nq * n + j * n + i] += dout[((size_t) j * T + t) * C + c] * s;
                }
            }
        }
        block_sums<128>(v, nv, sh, red);
    }
    if (threadIdx.x == 0) {
        const float isc = rsqrtf((float) C);
        for (int i = 0; i < n; ++i) rs[i] = rsqrtf(red[i] / C + eps), cdot[i] = 0.0f;
        for (int j = 0; j < nq; ++j) {
            float mx = -INFINITY;
            for (int i = 0; i < n; ++i) mx = fmaxf(mx, red[n + j * n + i] * rs[i] * isc);
            float sum = 0.0f;
            for (int i = 0; i < n; ++i) sum += (p[j][i] = expf(red[n + j * n + i] * rs[i] * isc - mx));
            float pd = 0.0f;
            for (int i = 0; i < n; ++i) p[j][i] /= sum, pd += p[j][i] * red[n + nq * n + j * n + i] * rs[i];
            // dp_ji = dout_j . s_i (s normed); da_ji = p (dp - sum_k p dp); ds_i = sum_j p dout_j + da q_j / sqrt C
            for (int i = 0; i < n; ++i) {
                da[j][i] = p[j][i] * (red[n + nq * n + j * n + i] * rs[i] - pd);
                // (ds_i . st_i, for the norm's backward)
                cdot[i] += p[j][i] * red[n + nq * n + j * n + i] + da[j][i] * red[n + j * n + i] * isc;
            }
        }
    }
    __syncthreads();
    const float isc = rsqrtf((float) C);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float dq[kNqMax], qc[kNqMax];
#pragma unroll
        for (int j = 0; j < (NQ ? NQ : kNqMax); ++j)
            if (NQ || j < nq) dq[j] = dout[((size_t) j * T + t) * C + c], qc[j] = q[(size_t) j * C + c] * isc;
#pragma unroll
        for (int i = 0; i < kResMax; ++i) {
            if (i >= n || !gr.p[i]) continue;
            float ds = 0.0f;
#pragma unroll
            for (int j = 0; j < (NQ ? NQ : kNqMax); ++j)
                if (NQ || j < nq) ds += p[j][i] * dq[j] + da[j][i] * qc[j];
            const float x = st.p[i][(size_t) t * C + c];
            gr.p[i][(size_t) t * C + c] += rs[i] * ds - x * rs[i] * rs[i] * rs[i] * cdot[i] / C;
        }
    }
}

__global__ void sig_gate_fwd_kernel(const float* o, const float* g, size_t n, float* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = o[i] / (1.0f + expf(-g[i]));
}
__global__ void sig_gate_bwd_kernel(const float* o, const float* g, const float* dy, size_t n, float* d_o, float* dg) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = 1.0f / (1.0f + expf(-g[i]));
    d_o[i] = dy[i] * s;
    dg[i] = dy[i] * o[i] * s * (1.0f - s);
}
__global__ void add_kernel(const float* a, const float* b, size_t n, float* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}
__global__ void acc_kernel(const float* x, size_t n, float* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}
__global__ void scale_kernel(float* y, size_t n, float a) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= a;
}
__global__ void copy_rows_kernel(const float* x, int ldx, int rows, int n, float* y, int ldy, bool acc) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) rows * n) return;
    const size_t r = i / n, c = i % n;
    if (acc) y[r * ldy + c] += x[r * ldx + c];
    else y[r * ldy + c] = x[r * ldx + c];
}

// ---- the loop gate's elementwise parts
__global__ void row_rs_kernel(const float* x, int C, float eps, float* rs) {
    const float* xr = x + (size_t) blockIdx.x * C;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss);
    if (threadIdx.x == 0) rs[blockIdx.x] = rsqrtf(ss / C + eps);
}
__global__ void gate_mix_kernel(const float* a1, const float* a2, const float* rsx, const float* rsm, int T, int R,
                                float* g) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * R) return;
    const size_t t = i / R;
    g[i] = a1[i] * rsx[t] + a2[i] * rsm[t];
}
__global__ void gate_blend_kernel(const float* x, const float* m, const float* f, const float* gn, size_t n, float* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (1.0f - tanhf(f[i])) * x[i] + tanhf(gn[i]) * m[i];
}
// dy -> dx += (1 - tanh f) dy, dm += tanh(gn) dy; f <- df, gn <- dgn
__global__ void gate_blend_bwd_kernel(const float* x, const float* m, float* f, float* gn, const float* dy, size_t n,
                                      float* dx, float* dm) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float tf = tanhf(f[i]), tg = tanhf(gn[i]), d = dy[i];
    if (dx) dx[i] += (1.0f - tf) * d;
    if (dm) dm[i] += tg * d;
    f[i] = -d * x[i] * (1.0f - tf * tf);
    gn[i] = d * m[i] * (1.0f - tg * tg);
}

// ---- the attention's rows: a block a row of the chunk [GQA * Tq][nk], row i: head g GQA + i / Tq, token t0 + i % Tq
struct ChunkRows {
    int t0, Tq, g, GQA, k0, nk, H, d_rel, extent, window;
    float qk_scale;
    const int* seg;   // (packed sequences: [T] the first token of each token's own sequence, else null)
};
// DR: d_rel known at compile time (0: cr.d_rel) - the same sums, unrolled, the dlogits sums in registers
// the logit of row i's column c (masked: -inf): q k scale + r . proj[dist]
template <int DR>
__device__ __forceinline__ float attn_logit(const ChunkRows& cr, int t, int c, float raw, const float* rr,
                                            const float* proj, int nrel) {
    const int dist = t - (cr.k0 + c);
    float l = -INFINITY;
    if (dist >= 0 && dist < cr.window && (!cr.seg || cr.k0 + c >= cr.seg[t])) {
        l = raw * cr.qk_scale;
        if (dist < cr.extent) {
            const float* pr = proj + (size_t) dist * nrel;
            float b = 0.0f;
            if constexpr (DR % 4 == 0 && DR > 0) {
#pragma unroll
                for (int d = 0; d < DR; d += 4) {
                    const float4 p4 = __ldg((const float4*) (pr + d));
                    b = fmaf(rr[d], p4.x, b), b = fmaf(rr[d + 1], p4.y, b);
                    b = fmaf(rr[d + 2], p4.z, b), b = fmaf(rr[d + 3], p4.w, b);
                }
            } else {
#pragma unroll
                for (int d = 0; d < (DR ? DR : 32); ++d)
                    if (DR || d < nrel) b = fmaf(rr[d], pr[d], b);
            }
            l += b;
        }
    }
    return l;
}
// DR: d_rel known at compile time (0: cr.d_rel); NPT > 0: the row (nk <= 256 NPT) held in registers, one read and one
// write of it - the same values per thread (column c = thread + 256 j) and the same sums as the global-memory loop
template <int DR, int NPT = 0>
__global__ __launch_bounds__(256) void attn_probs_kernel(ChunkRows cr, float* L, const float* r, const float* sink,
                                                         const float* proj, float* psink) {
    const int nrel = DR ? DR : cr.d_rel;
    const int i = blockIdx.x, j = i / cr.Tq, t = cr.t0 + i % cr.Tq, h = cr.g * cr.GQA + j;
    __shared__ float rr[32];
    if (threadIdx.x < cr.d_rel) rr[threadIdx.x] = r[((size_t) t * cr.H + h) * cr.d_rel + threadIdx.x];
    __syncthreads();
    float* row = L + (size_t) i * cr.nk;
    float mx = -INFINITY;
    const float sk = sink[(size_t) t * cr.H + h];
    if constexpr (NPT > 0) {
        float v[NPT];
#pragma unroll
        for (int q = 0; q < NPT; ++q) {
            const int c = threadIdx.x + 256 * q;
            v[q] = -INFINITY;
            if (c < cr.nk) {
                v[q] = attn_logit<DR>(cr, t, c, row[c], rr, proj, nrel);
                mx = fmaxf(mx, v[q]);
            }
        }
        mx = fmaxf(block_max(mx), sk);
        float sum = 0.0f;
#pragma unroll
        for (int q = 0; q < NPT; ++q) {
            const int c = threadIdx.x + 256 * q;
            if (c < cr.nk) {
                v[q] = v[q] == -INFINITY ? 0.0f : expf(v[q] - mx);
                sum += v[q];
            }
        }
        const float es = expf(sk - mx);
        sum = block_sum(sum) + es;
        const float inv = 1.0f / sum;
#pragma unroll
        for (int q = 0; q < NPT; ++q) {
            const int c = threadIdx.x + 256 * q;
            if (c < cr.nk) row[c] = v[q] * inv;
        }
        if (threadIdx.x == 0 && psink) psink[i] = es * inv;
        return;
    }
    for (int c = threadIdx.x; c < cr.nk; c += blockDim.x) {
        const float l = attn_logit<DR>(cr, t, c, row[c], rr, proj, nrel);
        row[c] = l;
        mx = fmaxf(mx, l);
    }
    mx = fmaxf(block_max(mx), sk);
    float sum = 0.0f;
    for (int c = threadIdx.x; c < cr.nk; c += blockDim.x) {
        const float e = row[c] == -INFINITY ? 0.0f : expf(row[c] - mx);
        row[c] = e;
        sum += e;
    }
    const float es = expf(sk - mx);
    sum = block_sum(sum) + es;
    const float inv = 1.0f / sum;
    for (int c = threadIdx.x; c < cr.nk; c += blockDim.x) row[c] *= inv;
    if (threadIdx.x == 0 && psink) psink[i] = es * inv;
}
// dP -> dL qk_scale in place; dsink, dr written
template <int DR>
__global__ void attn_dlogits_kernel(ChunkRows cr, const float* P, float* dP, const float* psink, const float* proj,
                                    float* dr, float* dsink) {
    const int nrel = DR ? DR : cr.d_rel;
    const int i = blockIdx.x, j = i / cr.Tq, t = cr.t0 + i % cr.Tq, h = cr.g * cr.GQA + j;
    const float* pr = P + (size_t) i * cr.nk;
    float* dp = dP + (size_t) i * cr.nk;
    float delta = 0.0f;
    for (int c = threadIdx.x; c < cr.nk; c += blockDim.x) delta += pr[c] * dp[c];
    delta = block_sum(delta);
    float a[32];
#pragma unroll
    for (int d = 0; d < 32; ++d) a[d] = 0.0f;
    for (int c = threadIdx.x; c < cr.nk; c += blockDim.x) {
        const float dl = pr[c] * (dp[c] - delta);
        dp[c] = dl * cr.qk_scale;
        const int dist = t - (cr.k0 + c);
        if (dl != 0.0f && dist >= 0 && dist < cr.extent && dist < cr.window) {
            const float* pj = proj + (size_t) dist * nrel;
#pragma unroll
            for (int d = 0; d < (DR ? DR : 32); ++d)
                if (DR || d < nrel) a[d] = fmaf(dl, pj[d], a[d]);
        }
    }
    __shared__ float sh[32 * 32];
    __shared__ float red[32];
    block_sums<32>(a, nrel, sh, red);
    if (threadIdx.x < cr.d_rel) dr[((size_t) t * cr.H + h) * cr.d_rel + threadIdx.x] = red[threadIdx.x];
    if (threadIdx.x == 0) dsink[(size_t) t * cr.H + h] = -psink[i] * delta;
}

// ---- the router (k::route's arithmetic) and its backward
constexpr int kKMax = 16;
__global__ void route_fwd_kernel(const float* logits, const float* bias, int E, int K, float scale, int* top,
                                 float* w) {
    extern __shared__ float v[];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int ch[kKMax];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const float* l = logits + (size_t) t * E;
    for (int e = tid; e < E; e += blockDim.x) v[e] = 1.0f / (1.0f + expf(-l[e])) + bias[e];
    __syncthreads();
    for (int k = 0; k < K; ++k) {
        float best = -INFINITY;
        int idx = 0x7fffffff;
        for (int e = tid; e < E; e += blockDim.x)
            if (v[e] > best || (v[e] == best && e < idx)) best = v[e], idx = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ob > best || (ob == best && oi < idx)) best = ob, idx = oi;
        }
        if (lane == 0) bv[warp] = best, bi[warp] = idx;
        __syncthreads();
        if (tid == 0) {
            float b = bv[0];
            int i = bi[0];
            for (int j = 1; j < nw; ++j)
                if (bv[j] > b || (bv[j] == b && bi[j] < i)) b = bv[j], i = bi[j];
            ch[k] = i;
            v[i] = -INFINITY;
        }
        __syncthreads();
    }
    if (tid == 0) {
        int c[kKMax];
        for (int k = 0; k < K; ++k) c[k] = ch[k];
        for (int a = 1; a < K; ++a) {
            const int x = c[a];
            int b = a - 1;
            for (; b >= 0 && c[b] > x; --b) c[b + 1] = c[b];
            c[b + 1] = x;
        }
        float sc[kKMax], sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += (sc[k] = 1.0f / (1.0f + expf(-l[c[k]])));
        for (int k = 0; k < K; ++k) top[(size_t) t * K + k] = c[k], w[(size_t) t * K + k] = sc[k] / (sum + 1e-20f) * scale;
    }
}
__global__ void route_bwd_kernel(const float* logits, const int* top, int E, int K, float scale, const float* dw,
                                 float* dl) {
    const int t = blockIdx.x;
    float* dr = dl + (size_t) t * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) dr[e] = 0.0f;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s[kKMax], sum = 0.0f, sd = 0.0f;
        for (int k = 0; k < K; ++k) sum += (s[k] = 1.0f / (1.0f + expf(-logits[(size_t) t * E + top[t * K + k]])));
        const float S = sum + 1e-20f;
        for (int k = 0; k < K; ++k) sd += dw[t * K + k] * s[k];
        for (int k = 0; k < K; ++k) {
            const float ds = scale * (dw[t * K + k] / S - sd / (S * S));
            dr[top[t * K + k]] = ds * s[k] * (1.0f - s[k]);
        }
    }
}

__global__ void swiglu_fwd_kernel(const float* gu, int n, int F, const float* sg, const float* su, float gcap,
                                  float ucap, float* h) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * F) return;
    const size_t r = i / F, f = i % F;
    const float g = gu[r * 2 * F + f] * (sg ? sg[r] : 1.0f), u = gu[r * 2 * F + F + f] * (su ? su[r] : 1.0f);
    h[i] = gcap * tanhf(g / gcap) / (1.0f + expf(-g)) * ucap * tanhf(u / ucap);
}
__global__ void swiglu_bwd_kernel(const float* gu, int n, int F, const float* sg, const float* su, float gcap,
                                  float ucap, const float* dh, float* dgu) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * F) return;
    const size_t r = i / F, f = i % F;
    const float a = sg ? sg[r] : 1.0f, b = su ? su[r] : 1.0f;
    const float g = gu[r * 2 * F + f] * a, u = gu[r * 2 * F + F + f] * b;
    const float tg = tanhf(g / gcap), S = 1.0f / (1.0f + expf(-g)), tu = tanhf(u / ucap);
    const float A = gcap * tg, B = ucap * tu, d = dh[i];
    const float dg = d * B * ((1.0f - tg * tg) * S + A * S * (1.0f - S));
    const float du = d * A * S * (1.0f - tu * tu);
    dgu[r * 2 * F + f] = dg * a;
    dgu[r * 2 * F + F + f] = du * b;
}
__global__ void slots_to_tokens_kernel(const float* y, const int* inv, int T, int K, int s0, int n, int C, float* out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * C) return;
    const int t = (int) (i / C), c = (int) (i % C);
    float a = 0.0f;
    bool any = false;
    for (int k = 0; k < K; ++k) {
        const int s = inv[t * K + k];
        if (s >= s0 && s < s0 + n) a += y[(size_t) (s - s0) * C + c], any = true;
    }
    if (any) out[i] += a;
}
__global__ void row_dot_kernel(const float* a, const float* b, int C, float* d) {
    const size_t o = (size_t) blockIdx.x * C;
    float x = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) x += a[o + c] * b[o + c];
    x = block_sum(x);
    if (threadIdx.x == 0) d[blockIdx.x] = x;
}
__global__ void row_scale_kernel(float* y, const float* a, int rows, int C) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t) rows * C) y[i] *= a[i / C];
}

// ---- the head's cross entropy
__global__ void ce_stats_kernel(const float* z, int nv, int v0, int n_vocab, float cap, const int* target, float* m,
                                float* sum, float* tgt) {
    const int r = blockIdx.x;
    const float* zr = z + (size_t) r * nv;
    const int nvv = min(nv, n_vocab - v0);
    float mx = -INFINITY;
    for (int v = threadIdx.x; v < nvv; v += blockDim.x) mx = fmaxf(mx, cap * tanhf(zr[v] / cap));
    mx = block_max(mx);
    const float m_old = m[r], m_new = fmaxf(m_old, mx);
    float s = 0.0f;
    for (int v = threadIdx.x; v < nvv; v += blockDim.x) s += expf(cap * tanhf(zr[v] / cap) - m_new);
    s = block_sum(s);
    if (threadIdx.x == 0) {
        sum[r] = (m_old == -INFINITY ? 0.0f : sum[r] * expf(m_old - m_new)) + s;
        m[r] = m_new;
        const int y = target[r];
        if (y >= v0 && y < v0 + nvv) tgt[r] = cap * tanhf(zr[y - v0] / cap);
    }
}
__global__ void ce_grad_kernel(float* z, int nv, int v0, int n_vocab, float cap, const int* target, const float* m,
                               const float* sum, const float* wt) {
    const int r = blockIdx.x;
    float* zr = z + (size_t) r * nv;
    const float lse = m[r] + logf(sum[r]), w = wt[r];
    const int y = target[r];
    for (int v = threadIdx.x; v < nv; v += blockDim.x) {
        if (v0 + v >= n_vocab) {
            zr[v] = 0.0f;
            continue;
        }
        const float th = tanhf(zr[v] / cap);
        const float p = expf(cap * th - lse);
        zr[v] = (p - (v0 + v == y ? 1.0f : 0.0f)) * w * (1.0f - th * th);
    }
}
__global__ void ce_loss_kernel(const float* m, const float* sum, const float* tgt, const float* wt, int R, float* loss) {
    float a = 0.0f;
    for (int r = threadIdx.x; r < R; r += blockDim.x) a += wt[r] * (m[r] + logf(sum[r]) - tgt[r]);
    a = block_sum(a);
    if (threadIdx.x == 0) *loss = a;
}

// ---- the optimizer
__global__ void sum_sq_kernel(const float* g, size_t n, double* acc) {
    double a = 0.0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        a += (double) g[i] * g[i];
    const float af = block_sum((float) a);   // (per block in F32, the blocks summed in F64)
    if (threadIdx.x == 0) atomicAdd(acc, (double) af);
}
__global__ void sq_final_kernel(const double* acc, float* sq) { *sq = (float) *acc; }
__global__ void adamw_kernel(float* p, const float* g, float* m, float* v, size_t n, float lr, float b1, float b2,
                             float eps, float wd, float c1, float c2, const float* sq, float max_norm,
                             const uint8_t* mask) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (mask && !mask[i])) return;
    float cf = 1.0f;
    if (max_norm > 0.0f && sq) {
        const float nrm = sqrtf(*sq);
        if (nrm > max_norm) cf = max_norm / (nrm + 1e-6f);
    }
    const float gi = g[i] * cf;
    const float mi = b1 * m[i] + (1.0f - b1) * gi, vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi, v[i] = vi;
    p[i] -= lr * ((mi / c1) / (sqrtf(vi / c2) + eps) + wd * p[i]);
}

cublasHandle_t blas() {
    static cublasHandle_t h = nullptr;
    if (!h) {
        TCB(cublasCreate(&h));
        TCB(cublasSetMathMode(h, getenv("IK2_TRAIN_TF32") && atoi(getenv("IK2_TRAIN_TF32"))
                                     ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));
    }
    return h;
}

}   // namespace

// ---- the API
size_t row_bytes(int type, int K) {
    switch (type) {
        case kTF32: return (size_t) K * 4;
        case kTF16: case kTBF16: return (size_t) K * 2;
        case kTQ8_0: return (size_t) K / 32 * 34;
        case kTNVFP4: return (size_t) K / 64 * 36;
        case kTQ8P: return (size_t) K;
        default: std::fprintf(stderr, "ik2_train: row_bytes type %d\n", type), std::abort();
    }
    return 0;
}
QMat rows(const QMat& m, int r0, int n) {
    QMat o = m;
    o.p = (const uint8_t*) m.p + (size_t) r0 * row_bytes(m.type, m.K);
    if (m.type == kTQ8P) o.d = m.d + (size_t) r0 * (m.K / 32);
    o.N = n;
    return o;
}
float qvalue_host(const QMat& m, int n, int k) {
    const uint8_t* rp = (const uint8_t*) m.p + (size_t) n * row_bytes(m.type, m.K);
    switch (m.type) {
        case kTF32: return wval<kTF32>(rp, m.d, n, m.K, k);
        case kTF16: return wval<kTF16>(rp, m.d, n, m.K, k);
        case kTBF16: return wval<kTBF16>(rp, m.d, n, m.K, k);
        case kTQ8_0: return wval<kTQ8_0>(rp, m.d, n, m.K, k);
        case kTNVFP4: return wval<kTNVFP4>(rp, m.d, n, m.K, k);
        default: return wval<kTQ8P>(rp, m.d, n, m.K, k);
    }
}
void qgemm(const QMat& W, bool trans, const float* A, int lda, const int* arow, int M, float* Cm, int ldc,
           const float* alpha, float beta, cudaStream_t s) {
    if (M <= 0) return;
    if (qgemm_fast(W, trans, nullptr, {}, M, A, lda, arow, Cm, ldc, alpha, beta, s)) return;
    if (trans) qgemm_launch<true>(W, nullptr, nullptr, nullptr, nullptr, 0, M, A, lda, arow, Cm, ldc, alpha, beta, s);
    else qgemm_launch<false>(W, nullptr, nullptr, nullptr, nullptr, 0, M, A, lda, arow, Cm, ldc, alpha, beta, s);
}
void qgemm_grouped_h(const QMat& W, bool trans, const uint8_t* const* base, const int* tile_g, const int* tile_r0,
                     const int* tile_r1, const std::vector<int>& tiles_h, const float* A, int lda, const int* arow,
                     float* Cm, int ldc, const float* alpha, float beta, cudaStream_t s) {
    if (tiles_h.empty()) return;
    if (qgemm_fast(W, trans, base, tiles_h, 0, A, lda, arow, Cm, ldc, alpha, beta, s)) return;
    qgemm_grouped(W, trans, base, tile_g, tile_r0, tile_r1, (int) tiles_h.size() / 3, A, lda, arow, Cm, ldc, alpha,
                  beta, s);
}
void qgemm_release() {
    for (DevBuf* b : {&g_qa, &g_qb, &g_qi})
        if (b->p) cudaFree(b->p), b->p = nullptr, b->n = 0;
}
void qgemm_grouped(const QMat& W, bool trans, const uint8_t* const* base, const int* tile_g, const int* tile_r0,
                   const int* tile_r1, int n_tiles, const float* A, int lda, const int* arow, float* Cm, int ldc,
                   const float* alpha, float beta, cudaStream_t s) {
    if (n_tiles <= 0) return;
    if (W.type == kTQ8P) std::fprintf(stderr, "ik2_train: grouped kTQ8P\n"), std::abort();
    if (trans) qgemm_launch<true>(W, base, tile_g, tile_r0, tile_r1, n_tiles, 0, A, lda, arow, Cm, ldc, alpha, beta, s);
    else qgemm_launch<false>(W, base, tile_g, tile_r0, tile_r1, n_tiles, 0, A, lda, arow, Cm, ldc, alpha, beta, s);
}

void rms_fwd(const float* x, const float* w, int rows, int D, float eps, float* y, cudaStream_t s) {
    if (rows > 0) rms_fwd_kernel<<<rows, 256, 0, s>>>(x, w, D, eps, y);
}
void rms_bwd(const float* x, const float* w, const float* dy, int rows, int D, float eps, float* dx, bool acc,
             cudaStream_t s) {
    if (rows > 0) rms_bwd_kernel<<<rows, 256, 0, s>>>(x, w, dy, D, eps, dx, acc);
}
void l2clip_fwd(const float* x, const float* scale, int rows, int G, int D, float th, const float* tau, float* y,
                cudaStream_t s) {
    const size_t thr = (size_t) rows * G * 32;
    if (thr) l2clip_fwd_kernel<<<nblk(thr), 256, 0, s>>>(x, scale, rows, G, D, th, tau, y);
}
void l2clip_bwd(const float* x, const float* scale, const float* dy, int rows, int G, int D, float th,
                const float* tau, float* dx, bool acc, cudaStream_t s) {
    const size_t thr = (size_t) rows * G * 32;
    if (thr) l2clip_bwd_kernel<<<nblk(thr), 256, 0, s>>>(x, scale, dy, rows, G, D, th, tau, dx, acc);
}
void log_tau(int T, int pos0, float alpha, float n_floor, float* tau, cudaStream_t s, const int* seg) {
    if (T > 0) log_tau_kernel<<<nblk(T), 256, 0, s>>>(T, pos0, alpha, n_floor, tau, seg);
}
void conv4_fwd(const float* x, const float* w, const float* dyn, int heads, int T, int C, float* y, cudaStream_t s,
               const int* seg) {
    const size_t n = (size_t) T * C;
    if (n) conv4_fwd_kernel<<<nblk(n), 256, 0, s>>>(x, w, dyn, heads, T, C, y, seg);
}
void conv4_bwd(const float* x, const float* w, const float* dyn, int heads, int T, int C, const float* dy, float* dx,
               bool acc, float* ddyn, cudaStream_t s, const int* seg) {
    const size_t n = (size_t) T * C;
    if (!n) return;
    if (dx) conv4_bwd_dx_kernel<<<nblk(n), 256, 0, s>>>(w, dyn, heads, T, C, dy, dx, acc, seg);
    if (dyn && ddyn) conv4_bwd_dyn_kernel<<<T, 256, 0, s>>>(x, dy, heads, T, C, ddyn, seg);
}
void attn_res_fwd(const StatePtrs& st, int n, const float* q, int nq, int T, int C, float eps, float* out,
                  cudaStream_t s) {
    if (n > kResMax || nq > kNqMax || n + nq * n > 64) std::fprintf(stderr, "ik2_train: attn_res n %d nq %d\n", n, nq), std::abort();
    if (T <= 0) return;
    if (nq == 1) attn_res_fwd_kernel<1><<<T, 256, 0, s>>>(st, n, q, nq, T, C, eps, out);
    else if (nq == 2) attn_res_fwd_kernel<2><<<T, 256, 0, s>>>(st, n, q, nq, T, C, eps, out);
    else if (nq == 3) attn_res_fwd_kernel<3><<<T, 256, 0, s>>>(st, n, q, nq, T, C, eps, out);
    else attn_res_fwd_kernel<0><<<T, 256, 0, s>>>(st, n, q, nq, T, C, eps, out);
}
void attn_res_bwd(const StatePtrs& st, int n, const float* q, int nq, int T, int C, float eps, const float* dout,
                  const GradPtrs& grads, cudaStream_t s) {
    if (n > kResMax || nq > kNqMax || n + 2 * nq * n > 128) std::fprintf(stderr, "ik2_train: attn_res n %d nq %d\n", n, nq), std::abort();
    if (T <= 0) return;
    if (nq == 1) attn_res_bwd_kernel<1><<<T, 256, 0, s>>>(st, n, q, nq, T, C, eps, dout, grads);
    else if (nq == 2) attn_res_bwd_kernel<2><<<T, 256, 0, s>>>(st, n, q, nq, T, C, eps, dout, grads);
    else if (nq == 3) attn_res_bwd_kernel<3><<<T, 256, 0, s>>>(st, n, q, nq, T, C, eps, dout, grads);
    else attn_res_bwd_kernel<0><<<T, 256, 0, s>>>(st, n, q, nq, T, C, eps, dout, grads);
}
void sig_gate_fwd(const float* o, const float* g, size_t n, float* y, cudaStream_t s) {
    if (n) sig_gate_fwd_kernel<<<nblk(n), 256, 0, s>>>(o, g, n, y);
}
void sig_gate_bwd(const float* o, const float* g, const float* dy, size_t n, float* d_o, float* dg, cudaStream_t s) {
    if (n) sig_gate_bwd_kernel<<<nblk(n), 256, 0, s>>>(o, g, dy, n, d_o, dg);
}
void add(const float* a, const float* b, size_t n, float* y, cudaStream_t s) {
    if (n) add_kernel<<<nblk(n), 256, 0, s>>>(a, b, n, y);
}
void acc(const float* x, size_t n, float* y, cudaStream_t s) {
    if (n) acc_kernel<<<nblk(n), 256, 0, s>>>(x, n, y);
}
void scale(float* y, size_t n, float a, cudaStream_t s) {
    if (n) scale_kernel<<<nblk(n), 256, 0, s>>>(y, n, a);
}
void zero(float* y, size_t n, cudaStream_t s) {
    if (n) TCU(cudaMemsetAsync(y, 0, n * 4, s));
}
void copy_rows(const float* x, int ldx, int rows, int n, float* y, int ldy, cudaStream_t s) {
    const size_t k = (size_t) rows * n;
    if (k) copy_rows_kernel<<<nblk(k), 256, 0, s>>>(x, ldx, rows, n, y, ldy, false);
}
void acc_rows(const float* x, int ldx, int rows, int n, float* y, int ldy, cudaStream_t s) {
    const size_t k = (size_t) rows * n;
    if (k) copy_rows_kernel<<<nblk(k), 256, 0, s>>>(x, ldx, rows, n, y, ldy, true);
}

void sgemm(bool ta, bool tb, int M, int N, int K, float alpha, const float* A, int lda, const float* B, int ldb,
           float beta, float* Cm, int ldc, cudaStream_t s) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {   // (cuBLAS with k 0: C = beta C)
        if (beta == 0.0f) for (int r = 0; r < M; ++r) TCU(cudaMemsetAsync(Cm + (size_t) r * ldc, 0, (size_t) N * 4, s));
        else if (beta != 1.0f) std::abort();
        return;
    }
    cublasHandle_t h = blas();
    TCB(cublasSetStream(h, s));
    // row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T
    TCB(cublasSgemm(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, ldb, A, lda,
                    &beta, Cm, ldc));
}
// `batch` GEMMs as sgemm's, operand i at A + i sa, B + i sb, C + i sc (each its own C: sc covers it)
void sgemm_batched(bool ta, bool tb, int M, int N, int K, float alpha, const float* A, int lda, long long sa,
                   const float* B, int ldb, long long sb, float beta, float* Cm, int ldc, long long sc, int batch,
                   cudaStream_t s) {
    if (M <= 0 || N <= 0 || batch <= 0) return;
    if (K <= 0 || batch == 1) {
        for (int i = 0; i < batch; ++i)
            sgemm(ta, tb, M, N, K, alpha, A + i * sa, lda, B + i * sb, ldb, beta, Cm + i * sc, ldc, s);
        return;
    }
    cublasHandle_t h = blas();
    TCB(cublasSetStream(h, s));
    TCB(cublasSgemmStridedBatched(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha,
                                  B, ldb, sb, A, lda, sa, &beta, Cm, ldc, sc, batch));
}

size_t loop_gate_scratch(int T, int C, int R) { return (size_t) T * (4 * R + 4 * C + 2); }
namespace {
struct GateSc {
    float *a1, *a2, *g, *f, *gn, *d1, *d2, *rsx, *rsm;
};
GateSc gate_sc(float* sc, int T, int C, int R) {
    GateSc o;
    o.a1 = sc, o.a2 = o.a1 + (size_t) T * R, o.g = o.a2 + (size_t) T * R;
    o.f = o.g + (size_t) T * R + (size_t) T * R;   // (one T R spare: dg)
    o.gn = o.f + (size_t) T * C, o.d1 = o.gn + (size_t) T * C, o.d2 = o.d1 + (size_t) T * C;
    o.rsx = o.d2 + (size_t) T * C, o.rsm = o.rsx + T;
    return o;
}
void gate_inner(const float* x, const float* m, const float* D, const float* F, const float* G, int T, int C, int R,
                float eps, const GateSc& g, cudaStream_t s) {
    row_rs_kernel<<<T, 256, 0, s>>>(x, C, eps, g.rsx);
    row_rs_kernel<<<T, 256, 0, s>>>(m, C, eps, g.rsm);
    sgemm(false, true, T, R, C, 1.0f, x, C, D, 2 * C, 0.0f, g.a1, R, s);
    sgemm(false, true, T, R, C, 1.0f, m, C, D + C, 2 * C, 0.0f, g.a2, R, s);
    gate_mix_kernel<<<nblk((size_t) T * R), 256, 0, s>>>(g.a1, g.a2, g.rsx, g.rsm, T, R, g.g);
    sgemm(false, false, T, C, R, 1.0f, g.g, R, F, C, 0.0f, g.f, C, s);
    sgemm(false, false, T, C, R, 1.0f, g.g, R, G, C, 0.0f, g.gn, C, s);
}
}   // namespace
void loop_gate_fwd(const float* x, const float* m, const float* D, const float* F, const float* G, int T, int C, int R,
                   float eps, float* y, float* sc, cudaStream_t s) {
    if (T <= 0) return;
    const GateSc g = gate_sc(sc, T, C, R);
    gate_inner(x, m, D, F, G, T, C, R, eps, g, s);
    gate_blend_kernel<<<nblk((size_t) T * C), 256, 0, s>>>(x, m, g.f, g.gn, (size_t) T * C, y);
}
void loop_gate_bwd(const float* x, const float* m, const float* D, const float* F, const float* G, int T, int C, int R,
                   float eps, const float* dy, float* dx, float* dm, float* sc, cudaStream_t s) {
    if (T <= 0) return;
    const GateSc g = gate_sc(sc, T, C, R);
    gate_inner(x, m, D, F, G, T, C, R, eps, g, s);
    gate_blend_bwd_kernel<<<nblk((size_t) T * C), 256, 0, s>>>(x, m, g.f, g.gn, dy, (size_t) T * C, dx, dm);
    float* dg = g.g + (size_t) T * R;
    sgemm(false, true, T, R, C, 1.0f, g.f, C, F, C, 0.0f, dg, R, s);   // dg = df F^T + dgn G^T
    sgemm(false, true, T, R, C, 1.0f, g.gn, C, G, C, 1.0f, dg, R, s);
    sgemm(false, false, T, C, R, 1.0f, dg, R, D, 2 * C, 0.0f, g.d1, C, s);       // d rms(x) = dg D_x
    sgemm(false, false, T, C, R, 1.0f, dg, R, D + C, 2 * C, 0.0f, g.d2, C, s);   // d rms(m) = dg D_m
    if (dx) rms_bwd(x, nullptr, g.d1, T, C, eps, dx, true, s);
    if (dm) rms_bwd(m, nullptr, g.d2, T, C, eps, dm, true, s);
}

#define ATTN_DR(K, n, st, ...)                                                       \
    do {                                                                             \
        if (cr.d_rel == 32) K<32><<<n, 256, 0, st>>>(__VA_ARGS__);                   \
        else if (cr.d_rel == 16) K<16><<<n, 256, 0, st>>>(__VA_ARGS__);              \
        else K<0><<<n, 256, 0, st>>>(__VA_ARGS__);                                   \
    } while (0)
#define ATTN_PROBS_NPT(D, n, st, ...)                                                                   \
    do {                                                                                                 \
        if (cr.nk <= 1024) attn_probs_kernel<D, 4><<<n, 256, 0, st>>>(__VA_ARGS__);                   \
        else if (cr.nk <= 2048) attn_probs_kernel<D, 8><<<n, 256, 0, st>>>(__VA_ARGS__);              \
        else if (cr.nk <= 4096) attn_probs_kernel<D, 16><<<n, 256, 0, st>>>(__VA_ARGS__);             \
        else attn_probs_kernel<D, 0><<<n, 256, 0, st>>>(__VA_ARGS__);                                  \
    } while (0)
#define ATTN_PROBS(n, st, ...)                                                                          \
    do {                                                                                                 \
        if (cr.d_rel == 32) ATTN_PROBS_NPT(32, n, st, __VA_ARGS__);                                      \
        else if (cr.d_rel == 16) ATTN_PROBS_NPT(16, n, st, __VA_ARGS__);                                 \
        else ATTN_PROBS_NPT(0, n, st, __VA_ARGS__);                                                      \
    } while (0)
#define ATTN_DLOGITS(n, st, ...) ATTN_DR(attn_dlogits_kernel, n, st, __VA_ARGS__)

// ---- fused attention forward (IK2_TRAIN_TF32=1 and IK2_TRAIN_FLASH, default 1; D 128, d_rel 16 or 32): TF32 tensor
// cores, online softmax, only the key tiles a query tile can see; writes o and each row's log-sum-exp (with the sink)
// for the backward, which then forms the probabilities in one pass (attn_dlogits_lse_kernel)
__device__ __forceinline__ uint32_t f2tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <int DR>
__global__ __launch_bounds__(128) void flash_fwd_kernel(AttnShape a, const float* __restrict__ q,
                                                        const float* __restrict__ k, const float* __restrict__ v,
                                                        const float* __restrict__ r, const float* __restrict__ sink,
                                                        const float* __restrict__ proj, float* o, float* lse) {
    constexpr int D = 128, BQ = 64, BK = 32, KS = 132, VS = 136, PS = 36;
    __shared__ __align__(16) float Ks[BK * KS];
    __shared__ __align__(16) float Vs[BK * VS];
    __shared__ float Ps[4][16 * PS];
    const int T = a.T, HD = a.H * D, KD = a.KV * D, GQA = a.H / a.KV;
    const int h = blockIdx.y, kvh = h / GQA, qt0 = blockIdx.x * BQ;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t4 = lane & 3;
    int tr[2] = {qt0 + w * 16 + g, qt0 + w * 16 + g + 8};
    const bool vr[2] = {tr[0] < T, tr[1] < T};
    uint32_t qf[16][4];
    {
        const float* qa = q + (size_t) min(tr[0], T - 1) * HD + h * D;
        const float* qb = q + (size_t) min(tr[1], T - 1) * HD + h * D;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            qf[ks][0] = f2tf32(qa[ks * 8 + t4]), qf[ks][1] = f2tf32(qb[ks * 8 + t4]);
            qf[ks][2] = f2tf32(qa[ks * 8 + t4 + 4]), qf[ks][3] = f2tf32(qb[ks * 8 + t4 + 4]);
        }
    }
    float rr[2][DR];
    int sg[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = min(tr[i], T - 1);
#pragma unroll
        for (int d = 0; d < DR; ++d) rr[i][d] = r[((size_t) t * a.H + h) * DR + d];
        sg[i] = a.seg ? a.seg[t] : 0;
    }
    const int last = min(T, qt0 + BQ) - 1;
    int kmin = a.window >= T ? 0 : max(0, qt0 - a.window + 1);
    if (a.seg) kmin = max(kmin, a.seg[qt0]);
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float oacc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) oacc[i][j] = 0.0f;
    float* P = Ps[w];
    for (int kt = kmin; kt <= last; kt += BK) {
        for (int i = tid; i < BK * 32; i += 128) {
            const int row = i >> 5, c4 = i & 31, kk = kt + row;
            float4 kx = make_float4(0.f, 0.f, 0.f, 0.f), vx = kx;
            if (kk <= last) {
                kx = *(const float4*) (k + (size_t) kk * KD + kvh * D + c4 * 4);
                vx = *(const float4*) (v + (size_t) kk * KD + kvh * D + c4 * 4);
            }
            *(float4*) (Ks + row * KS + c4 * 4) = kx;
            *(float4*) (Vs + row * VS + c4 * 4) = vx;
        }
        __syncthreads();
        float sacc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) sacc[nt][e] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float* kb = Ks + (nt * 8 + g) * KS + ks * 8 + t4;
                const uint32_t b[2] = {f2tf32(kb[0]), f2tf32(kb[4])};
                mma_tf32(sacc[nt], qf[ks], b);
            }
        float tmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int ri = e >> 1, kk = kt + nt * 8 + 2 * t4 + (e & 1), t = tr[ri], dist = t - kk;
                float x = -INFINITY;
                if (vr[ri] && kk <= last && dist >= 0 && dist < a.window && kk >= sg[ri]) {
                    x = sacc[nt][e] * a.qk_scale;
                    if (dist < a.extent) {
                        const float* pr = proj + (size_t) dist * DR;
                        float b = 0.0f;
#pragma unroll
                        for (int d = 0; d < DR; d += 4) {
                            const float4 p4 = __ldg((const float4*) (pr + d));
                            b = fmaf(rr[ri][d], p4.x, b), b = fmaf(rr[ri][d + 1], p4.y, b);
                            b = fmaf(rr[ri][d + 2], p4.z, b), b = fmaf(rr[ri][d + 3], p4.w, b);
                        }
                        x += b;
                    }
                }
                sacc[nt][e] = x;
                tmax[ri] = fmaxf(tmax[ri], x);
            }
        float al[2];
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            float x = tmax[ri];
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
            const float mn = fmaxf(m[ri], x);
            al[ri] = mn == -INFINITY ? 1.0f : expf(m[ri] - mn);
            m[ri] = mn;
            l[ri] *= al[ri];
        }
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) oacc[nt][0] *= al[0], oacc[nt][1] *= al[0], oacc[nt][2] *= al[1], oacc[nt][3] *= al[1];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int ri = e >> 1;
                const float pv = sacc[nt][e] == -INFINITY ? 0.0f : expf(sacc[nt][e] - m[ri]);
                l[ri] += pv;
                P[(g + 8 * ri) * PS + nt * 8 + 2 * t4 + (e & 1)] = pv;
            }
        __syncwarp();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t af[4] = {f2tf32(P[g * PS + ks * 8 + t4]), f2tf32(P[(g + 8) * PS + ks * 8 + t4]),
                                    f2tf32(P[g * PS + ks * 8 + t4 + 4]), f2tf32(P[(g + 8) * PS + ks * 8 + t4 + 4])};
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const uint32_t b[2] = {f2tf32(Vs[(ks * 8 + t4) * VS + nt * 8 + g]),
                                       f2tf32(Vs[(ks * 8 + t4 + 4) * VS + nt * 8 + g])};
                mma_tf32(oacc[nt], af, b);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        float x = l[ri];
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        if (!vr[ri]) continue;
        const int t = tr[ri];
        const float sk = sink[(size_t) t * a.H + h], mf = fmaxf(m[ri], sk);
        const float sc = m[ri] == -INFINITY ? 0.0f : expf(m[ri] - mf);
        const float lf = x * sc + expf(sk - mf), fac = sc / lf;
        float* orow = o + (size_t) t * HD + h * D;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt)
            *(float2*) (orow + nt * 8 + 2 * t4) = make_float2(oacc[nt][2 * ri] * fac, oacc[nt][2 * ri + 1] * fac);
        if (t4 == 0) lse[(size_t) t * a.H + h] = mf + logf(lf);
    }
}
// the backward's probabilities from the forward's log-sum-exp, then dlogits as attn_dlogits_kernel: L (raw q k) -> P,
// dP -> dlogits (times the scale); dr, dsink.  The row in registers (nk <= 256 NPT)
template <int DR, int NPT>
__global__ __launch_bounds__(256) void attn_dlogits_lse_kernel(ChunkRows cr, float* L, float* dP, const float* lse,
                                                               const float* r, const float* sink, const float* proj,
                                                               float* dr, float* dsink) {
    const int i = blockIdx.x, j = i / cr.Tq, t = cr.t0 + i % cr.Tq, h = cr.g * cr.GQA + j;
    __shared__ float rr[32];
    if (threadIdx.x < DR) rr[threadIdx.x] = r[((size_t) t * cr.H + h) * DR + threadIdx.x];
    __syncthreads();
    float* row = L + (size_t) i * cr.nk;
    float* dp = dP + (size_t) i * cr.nk;
    const float ls = lse[(size_t) t * cr.H + h];
    float pv[NPT], dv[NPT], delta = 0.0f;
#pragma unroll
    for (int q = 0; q < NPT; ++q) {
        const int c = threadIdx.x + 256 * q;
        pv[q] = 0.0f, dv[q] = 0.0f;
        if (c < cr.nk) {
            const float x = attn_logit<DR>(cr, t, c, row[c], rr, proj, DR);
            pv[q] = x == -INFINITY ? 0.0f : expf(x - ls);
            dv[q] = dp[c];
            row[c] = pv[q];
            delta += pv[q] * dv[q];
        }
    }
    delta = block_sum(delta);
    float acc[DR];
#pragma unroll
    for (int d = 0; d < DR; ++d) acc[d] = 0.0f;
#pragma unroll
    for (int q = 0; q < NPT; ++q) {
        const int c = threadIdx.x + 256 * q;
        if (c < cr.nk) {
            const float dl = pv[q] * (dv[q] - delta);
            dp[c] = dl * cr.qk_scale;
            const int dist = t - (cr.k0 + c);
            if (dl != 0.0f && dist >= 0 && dist < cr.extent && dist < cr.window) {
                const float* pj = proj + (size_t) dist * DR;
#pragma unroll
                for (int d = 0; d < DR; ++d) acc[d] = fmaf(dl, pj[d], acc[d]);
            }
        }
    }
    __shared__ float sh[32 * 32];
    __shared__ float red[32];
    block_sums<32>(acc, DR, sh, red);
    if (threadIdx.x < DR) dr[((size_t) t * cr.H + h) * DR + threadIdx.x] = red[threadIdx.x];
    if (threadIdx.x == 0) dsink[(size_t) t * cr.H + h] = -expf(sink[(size_t) t * cr.H + h] - ls) * delta;
}

// the same with the relative bias as a table: rp[dist] = r . proj[dist] once a row (not per logit), and dr from the
// row's dlogits laid out by distance (g[dist]) - extent <= kRelTab
constexpr int kRelTab = 2048;
template <int DR, int NPT>
__global__ __launch_bounds__(256) void attn_dlogits_lse_tab_kernel(ChunkRows cr, float* L, float* dP, const float* lse,
                                                                   const float* r, const float* sink,
                                                                   const float* proj, float* dr, float* dsink) {
    const int i = blockIdx.x, j = i / cr.Tq, t = cr.t0 + i % cr.Tq, h = cr.g * cr.GQA + j;
    __shared__ float rr[DR];
    __shared__ float rp[kRelTab], gd[kRelTab];
    __shared__ float part[256];
    if (threadIdx.x < DR) rr[threadIdx.x] = r[((size_t) t * cr.H + h) * DR + threadIdx.x];
    const int ne = min(cr.extent, cr.window);
    __syncthreads();
    for (int d = threadIdx.x; d < ne; d += 256) {
        const float* pr = proj + (size_t) d * DR;
        float b = 0.0f;
#pragma unroll
        for (int x = 0; x < DR; ++x) b = fmaf(rr[x], pr[x], b);
        rp[d] = b, gd[d] = 0.0f;
    }
    __syncthreads();
    float* row = L + (size_t) i * cr.nk;
    float* dp = dP + (size_t) i * cr.nk;
    const float ls = lse[(size_t) t * cr.H + h];
    float pv[NPT], dv[NPT], delta = 0.0f;
#pragma unroll
    for (int q = 0; q < NPT; ++q) {
        const int c = threadIdx.x + 256 * q;
        pv[q] = 0.0f, dv[q] = 0.0f;
        if (c < cr.nk) {
            const int dist = t - (cr.k0 + c);
            if (dist >= 0 && dist < cr.window && (!cr.seg || cr.k0 + c >= cr.seg[t])) {
                const float x = row[c] * cr.qk_scale + (dist < cr.extent ? rp[dist] : 0.0f);
                pv[q] = expf(x - ls);
            }
            dv[q] = dp[c];
            row[c] = pv[q];
            delta += pv[q] * dv[q];
        }
    }
    delta = block_sum(delta);
#pragma unroll
    for (int q = 0; q < NPT; ++q) {
        const int c = threadIdx.x + 256 * q;
        if (c < cr.nk) {
            const float dl = pv[q] * (dv[q] - delta);
            dp[c] = dl * cr.qk_scale;
            const int dist = t - (cr.k0 + c);
            if (dl != 0.0f && dist >= 0 && dist < ne) gd[dist] = dl;
        }
    }
    __syncthreads();
    // dr[d] = sum_dist gd[dist] proj[dist][d]: thread (d = tid % DR, lane of 256 / DR) a strided share, then summed
    {
        constexpr int NP = 256 / DR;
        const int d = threadIdx.x % DR, pp = threadIdx.x / DR;
        float a = 0.0f;
        for (int x = pp; x < ne; x += NP) a = fmaf(gd[x], proj[(size_t) x * DR + d], a);
        part[threadIdx.x] = a;
        __syncthreads();
        if (threadIdx.x < DR) {
            float sum = 0.0f;
            for (int y = 0; y < NP; ++y) sum += part[y * DR + threadIdx.x];
            dr[((size_t) t * cr.H + h) * DR + threadIdx.x] = sum;
        }
    }
    if (threadIdx.x == 0) dsink[(size_t) t * cr.H + h] = -expf(sink[(size_t) t * cr.H + h] - ls) * delta;
}
// fast mode (IK2_TRAIN_TF32=1): the attention GEMMs batched over a group's heads (dk, dv over their rows stacked);
// otherwise one GEMM a head, as before - the exact path's bits unchanged
bool attn_fast() {
    static const bool on = getenv("IK2_TRAIN_TF32") && std::atoi(getenv("IK2_TRAIN_TF32"));
    return on;
}
bool flash_ok(const AttnShape& a) {
    static const bool on = getenv("IK2_TRAIN_TF32") && std::atoi(getenv("IK2_TRAIN_TF32")) &&
                           !(getenv("IK2_TRAIN_FLASH") && !std::atoi(getenv("IK2_TRAIN_FLASH")));
    return on && a.D == 128 && (a.d_rel == 16 || a.d_rel == 32) && a.H % a.KV == 0;
}
size_t attn_scratch(const AttnShape& a, int q_chunk) {
    const int GQA = a.H / a.KV, Tq = std::min(q_chunk, a.T);
    const int nk = a.window >= a.T ? a.T : std::min(a.T, a.window + Tq - 1);
    return (size_t) GQA * Tq * nk * 2 + (size_t) GQA * Tq + (size_t) 2 * GQA * Tq * a.D;   // (+ the stacked q, dout)
}
namespace {
ChunkRows chunk_rows(const AttnShape& a, int t0, int Tq, int g) {
    ChunkRows cr;
    cr.t0 = t0, cr.Tq = Tq, cr.g = g, cr.GQA = a.H / a.KV;
    cr.k0 = a.window >= a.T ? 0 : std::max(0, t0 - a.window + 1);
    cr.nk = t0 + Tq - cr.k0;
    cr.H = a.H, cr.d_rel = a.d_rel, cr.extent = a.extent, cr.window = a.window, cr.qk_scale = a.qk_scale;
    cr.seg = a.seg;
    return cr;
}
}   // namespace
void attn_fwd(const AttnShape& a, const float* q, const float* k, const float* v, const float* r, const float* sink,
              const float* proj, float* o, float* scratch, int q_chunk, cudaStream_t s, float* lse) {
    const int HD = a.H * a.D, KD = a.KV * a.D, GQA = a.H / a.KV;
    if (lse && flash_ok(a)) {
        const dim3 grid((unsigned) ((a.T + 63) / 64), (unsigned) a.H);
        if (a.d_rel == 16) flash_fwd_kernel<16><<<grid, 128, 0, s>>>(a, q, k, v, r, sink, proj, o, lse);
        else flash_fwd_kernel<32><<<grid, 128, 0, s>>>(a, q, k, v, r, sink, proj, o, lse);
        TCU(cudaGetLastError());
        return;
    }
    if (a.d_rel > 32) std::abort();
    for (int t0 = 0; t0 < a.T; t0 += q_chunk) {
        const int Tq = std::min(q_chunk, a.T - t0);
        for (int g = 0; g < a.KV; ++g) {
            const ChunkRows cr = chunk_rows(a, t0, Tq, g);
            float* L = scratch;
            const int h0 = g * GQA;   // (the group's heads, one batched call each: head j's q / o columns at j D)
            if (attn_fast()) {
                sgemm_batched(false, true, Tq, cr.nk, a.D, 1.0f, q + (size_t) t0 * HD + h0 * a.D, HD, a.D,
                              k + (size_t) cr.k0 * KD + g * a.D, KD, 0, 0.0f, L, cr.nk, (long long) Tq * cr.nk, GQA, s);
            } else {
                for (int j = 0; j < GQA; ++j)
                    sgemm(false, true, Tq, cr.nk, a.D, 1.0f, q + (size_t) t0 * HD + (h0 + j) * a.D, HD,
                          k + (size_t) cr.k0 * KD + g * a.D, KD, 0.0f, L + (size_t) j * Tq * cr.nk, cr.nk, s);
            }
            ATTN_PROBS(GQA * Tq, s, cr, L, r, sink, proj, nullptr);
            if (attn_fast()) {
                sgemm_batched(false, false, Tq, a.D, cr.nk, 1.0f, L, cr.nk, (long long) Tq * cr.nk,
                              v + (size_t) cr.k0 * KD + g * a.D, KD, 0, 0.0f, o + (size_t) t0 * HD + h0 * a.D, HD, a.D,
                              GQA, s);
            } else {
                for (int j = 0; j < GQA; ++j)
                    sgemm(false, false, Tq, a.D, cr.nk, 1.0f, L + (size_t) j * Tq * cr.nk, cr.nk,
                          v + (size_t) cr.k0 * KD + g * a.D, KD, 0.0f, o + (size_t) t0 * HD + (h0 + j) * a.D, HD, s);
            }
        }
    }
}
void attn_bwd(const AttnShape& a, const float* q, const float* k, const float* v, const float* r, const float* sink,
              const float* proj, const float* dout, float* dq, float* dk, float* dv, float* dr, float* dsink,
              float* scratch, int q_chunk, cudaStream_t s, const float* lse) {
    const bool fl = lse && flash_ok(a);   // (the forward ran fused: its log-sum-exp gives the probabilities)
    if (fl) {   // (fused probabilities: smaller query chunks cost little and skip more of the masked rectangle)
        static const int qb = getenv("IK2_TRAIN_QCHUNK_BWD") ? std::atoi(getenv("IK2_TRAIN_QCHUNK_BWD")) : 0;
        if (qb >= 16 && qb < q_chunk) q_chunk = qb;
    }
    const int HD = a.H * a.D, KD = a.KV * a.D, GQA = a.H / a.KV;
    zero(dk, (size_t) a.T * KD, s);
    zero(dv, (size_t) a.T * KD, s);
    const size_t half = (attn_scratch(a, q_chunk) - (size_t) GQA * std::min(q_chunk, a.T) * (1 + 2 * (size_t) a.D)) / 2;
    for (int t0 = 0; t0 < a.T; t0 += q_chunk) {
        const int Tq = std::min(q_chunk, a.T - t0);
        for (int g = 0; g < a.KV; ++g) {
            const ChunkRows cr = chunk_rows(a, t0, Tq, g);
            float *P = scratch, *dP = scratch + half, *ps = scratch + 2 * half;
            float* qs = ps + (size_t) GQA * std::min(q_chunk, a.T);   // (the group's q rows stacked: [GQA Tq][D])
            float* ds = qs + (size_t) GQA * Tq * a.D;                  // (and dout's)
            const float* Kg = k + (size_t) cr.k0 * KD + g * a.D;
            const float* Vg = v + (size_t) cr.k0 * KD + g * a.D;
            const int h0 = g * GQA;
            const long long LS = (long long) Tq * cr.nk;
            if (attn_fast()) {
                sgemm_batched(false, true, Tq, cr.nk, a.D, 1.0f, q + (size_t) t0 * HD + h0 * a.D, HD, a.D, Kg, KD, 0,
                              0.0f, P, cr.nk, LS, GQA, s);
                sgemm_batched(false, true, Tq, cr.nk, a.D, 1.0f, dout + (size_t) t0 * HD + h0 * a.D, HD, a.D, Vg, KD, 0,
                              0.0f, dP, cr.nk, LS, GQA, s);
            } else {
                for (int j = 0; j < GQA; ++j) {
                    sgemm(false, true, Tq, cr.nk, a.D, 1.0f, q + (size_t) t0 * HD + (h0 + j) * a.D, HD, Kg, KD, 0.0f,
                          P + (size_t) j * LS, cr.nk, s);
                    sgemm(false, true, Tq, cr.nk, a.D, 1.0f, dout + (size_t) t0 * HD + (h0 + j) * a.D, HD, Vg, KD,
                          0.0f, dP + (size_t) j * LS, cr.nk, s);
                }
            }
            if (fl && cr.nk <= 4096) {
                static const bool tab = getenv("IK2_TRAIN_RELTAB") && std::atoi(getenv("IK2_TRAIN_RELTAB"));
#define DLSE(D, N)                                                                                               \
    do {                                                                                                         \
        if (tab && std::min(cr.extent, cr.window) <= kRelTab)                                                    \
            attn_dlogits_lse_tab_kernel<D, N><<<GQA * Tq, 256, 0, s>>>(cr, P, dP, lse, r, sink, proj, dr, dsink); \
        else attn_dlogits_lse_kernel<D, N><<<GQA * Tq, 256, 0, s>>>(cr, P, dP, lse, r, sink, proj, dr, dsink);   \
    } while (0)
                if (a.d_rel == 16) {
                    if (cr.nk <= 1024) DLSE(16, 4);
                    else if (cr.nk <= 2048) DLSE(16, 8);
                    else DLSE(16, 16);
                } else {
                    if (cr.nk <= 1024) DLSE(32, 4);
                    else if (cr.nk <= 2048) DLSE(32, 8);
                    else DLSE(32, 16);
                }
#undef DLSE
            } else {
                ATTN_PROBS(GQA * Tq, s, cr, P, r, sink, proj, ps);
                ATTN_DLOGITS(GQA * Tq, s, cr, P, dP, ps, proj, dr, dsink);
            }
            if (!attn_fast()) {   // (as before: dq, dk, dv a head at a time)
                for (int j = 0; j < GQA; ++j) {
                    const int h = h0 + j;
                    const float* Pj = P + (size_t) j * LS;
                    const float* dLj = dP + (size_t) j * LS;
                    sgemm(false, false, Tq, a.D, cr.nk, 1.0f, dLj, cr.nk, Kg, KD, 0.0f,
                          dq + (size_t) t0 * HD + h * a.D, HD, s);
                    sgemm(true, false, cr.nk, a.D, Tq, 1.0f, dLj, cr.nk, q + (size_t) t0 * HD + h * a.D, HD, 1.0f,
                          dk + (size_t) cr.k0 * KD + g * a.D, KD, s);
                    sgemm(true, false, cr.nk, a.D, Tq, 1.0f, Pj, cr.nk, dout + (size_t) t0 * HD + h * a.D, HD, 1.0f,
                          dv + (size_t) cr.k0 * KD + g * a.D, KD, s);
                }
                continue;
            }
            sgemm_batched(false, false, Tq, a.D, cr.nk, 1.0f, dP, cr.nk, LS, Kg, KD, 0, 0.0f,
                          dq + (size_t) t0 * HD + h0 * a.D, HD, a.D, GQA, s);
            // dk += sum_j dL_j^T q_j and dv += sum_j P_j^T dout_j: one GEMM each over the heads' rows stacked
            for (int j = 0; j < GQA; ++j) {
                copy_rows(q + (size_t) t0 * HD + (h0 + j) * a.D, HD, Tq, a.D, qs + (size_t) j * Tq * a.D, a.D, s);
                copy_rows(dout + (size_t) t0 * HD + (h0 + j) * a.D, HD, Tq, a.D, ds + (size_t) j * Tq * a.D, a.D, s);
            }
            sgemm(true, false, cr.nk, a.D, GQA * Tq, 1.0f, dP, cr.nk, qs, a.D, 1.0f, dk + (size_t) cr.k0 * KD + g * a.D,
                  KD, s);
            sgemm(true, false, cr.nk, a.D, GQA * Tq, 1.0f, P, cr.nk, ds, a.D, 1.0f, dv + (size_t) cr.k0 * KD + g * a.D,
                  KD, s);
        }
    }
}

void route_fwd(const float* logits, const float* bias, int T, int E, int K, float scale, int* top, float* w,
               cudaStream_t s) {
    if (K > kKMax) std::abort();
    if (T > 0) route_fwd_kernel<<<T, 128, E * 4, s>>>(logits, bias, E, K, scale, top, w);
}
void route_bwd(const float* logits, const int* top, int T, int E, int K, float scale, const float* dw, float* dlogits,
               cudaStream_t s) {
    if (T > 0) route_bwd_kernel<<<T, 128, 0, s>>>(logits, top, E, K, scale, dw, dlogits);
}
void swiglu_fwd(const float* gu, int n, int F, const float* sg, const float* su, float gcap, float ucap, float* h,
                cudaStream_t s) {
    const size_t k = (size_t) n * F;
    if (k) swiglu_fwd_kernel<<<nblk(k), 256, 0, s>>>(gu, n, F, sg, su, gcap, ucap, h);
}
void swiglu_bwd(const float* gu, int n, int F, const float* sg, const float* su, float gcap, float ucap,
                const float* dh, float* dgu, cudaStream_t s) {
    const size_t k = (size_t) n * F;
    if (k) swiglu_bwd_kernel<<<nblk(k), 256, 0, s>>>(gu, n, F, sg, su, gcap, ucap, dh, dgu);
}
void slots_to_tokens(const float* y, const int* inv, int T, int K, int s0, int n, int C, float* out, cudaStream_t s) {
    const size_t k = (size_t) T * C;
    if (k && n > 0) slots_to_tokens_kernel<<<nblk(k), 256, 0, s>>>(y, inv, T, K, s0, n, C, out);
}
void row_dot(const float* a, const float* b, int rows, int C, float* d, cudaStream_t s) {
    if (rows > 0) row_dot_kernel<<<rows, 256, 0, s>>>(a, b, C, d);
}
void row_scale(float* y, const float* a, int rows, int C, cudaStream_t s) {
    const size_t k = (size_t) rows * C;
    if (k) row_scale_kernel<<<nblk(k), 256, 0, s>>>(y, a, rows, C);
}
void ce_chunk_stats(const float* z, int R, int nv, int v0, int n_vocab, float cap, const int* target, float* m,
                    float* sum, float* tgt_logit, cudaStream_t s) {
    if (R > 0 && v0 < n_vocab) ce_stats_kernel<<<R, 256, 0, s>>>(z, nv, v0, n_vocab, cap, target, m, sum, tgt_logit);
}
void ce_chunk_grad(float* z, int R, int nv, int v0, int n_vocab, float cap, const int* target, const float* m,
                   const float* sum, const float* wt, cudaStream_t s) {
    if (R > 0) ce_grad_kernel<<<R, 256, 0, s>>>(z, nv, v0, n_vocab, cap, target, m, sum, wt);
}
void ce_loss(const float* m, const float* sum, const float* tgt_logit, const float* wt, int R, float* loss,
             cudaStream_t s) {
    ce_loss_kernel<<<1, 256, 0, s>>>(m, sum, tgt_logit, wt, R, loss);
}

void lora_fwd(const float* x, int ldx, int T, int in, int out, int r, const float* A, const float* B, float s,
              float* u, float* y, int ldy, cudaStream_t st) {
    sgemm(false, true, T, r, in, 1.0f, x, ldx, A, in, 0.0f, u, r, st);
    sgemm(false, true, T, out, r, s, u, r, B, r, 1.0f, y, ldy, st);
}
void lora_bwd(const float* x, int ldx, int T, int in, int out, int r, const float* A, const float* B, float s,
              const float* u, const float* dy, int ldy, float* dA, float* dB, float* dx, int lddx, float* du,
              cudaStream_t st) {
    sgemm(true, false, out, r, T, s, dy, ldy, u, r, 1.0f, dB, r, st);
    sgemm(false, false, T, r, out, s, dy, ldy, B, r, 0.0f, du, r, st);
    if (dA) sgemm(true, false, r, in, T, 1.0f, du, r, x, ldx, 1.0f, dA, in, st);
    if (dx) sgemm(false, false, T, in, r, 1.0f, du, r, A, in, 1.0f, dx, lddx, st);
}

void sum_sq(const float* g, size_t n, float* sq, cudaStream_t s) {
    static double* acc_d = nullptr;
    if (!acc_d) TCU(cudaMalloc(&acc_d, sizeof(double)));
    TCU(cudaMemsetAsync(acc_d, 0, sizeof(double), s));
    if (n) sum_sq_kernel<<<(unsigned) std::min<size_t>(1024, nblk(n)), 256, 0, s>>>(g, n, acc_d);
    sq_final_kernel<<<1, 1, 0, s>>>(acc_d, sq);
}
void adamw(float* p, const float* g, float* m, float* v, size_t n, float lr, float b1, float b2, float eps, float wd,
           int t, const float* sq, float max_norm, const uint8_t* mask, cudaStream_t s) {
    const float c1 = 1.0f - std::pow(b1, (float) t), c2 = 1.0f - std::pow(b2, (float) t);
    if (n) adamw_kernel<<<nblk(n), 256, 0, s>>>(p, g, m, v, n, lr, b1, b2, eps, wd, c1, c2, sq, max_norm, mask);
}

bool moe_bwd_fast_on() { return moe_bwd_fast_on_impl(); }
bool moe_bwd_fast(const QMat& Wg, const uint8_t* const* gb, const QMat& Wd, const uint8_t* const* db,
                  const std::vector<int>& tiles, const float* x, int ldx, const int* xrow, float* gu, int ldgu,
                  const float* dout, int ldo, const int* orow, const float* osc, float* dh, int lddh, const float* dgu,
                  float* dx, int lddx, const std::function<void(int, int)>& mid1,
                  const std::function<void(int, int)>& mid2, cudaStream_t s) {
    return moe_bwd_fast_impl(Wg, gb, Wd, db, tiles, x, ldx, xrow, gu, ldgu, dout, ldo, orow, osc, dh, lddh, dgu, dx, lddx,
                             mid1, mid2, s);
}

}   // namespace ik2::train
