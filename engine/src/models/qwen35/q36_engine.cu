// src/qwen35/q36_engine.cu - strata-q36: the engine path for Qwen3.6-35B-A3B (GGUF architecture qwen35moe),
// NEW-MODELS-PLAN.md T1.  A driver of its own beside Flash-Next's (generate/verify/prefill stay untouched, so the
// Flash-Next identity gate cannot move), built from Strata's kernels:
//
//   * weights straight from the GGUF: dense Q8_0 / K-quant matrices in their blocks (native MMVQ), the 1-D tensors and
//     the F32 projections (ssm_alpha/beta, the router, the shared-expert gate) as f32, the routed experts repacked at
//     load into native expert blobs [gate | up | down] per (layer, expert) for `native_expert_grouped`;
//   * the plain pre-norm residual layer driver: x += mixer(rms(x) * attn_norm); x += moe(rms(x) * post_attention_norm);
//   * GDN: fused conv + L2 and the fused step with the SiLU-gated norm (per token, the state carried);
//   * attention without an indexer: dense, 16 query heads over 2 KV heads, split-K over 256-cell chunks with a
//     log-sum-exp merge, causal for a batch of queries (the prompt) and for one (decode);
//   * MoE: the native router (256 / top-8), the experts grouped per expert on the device (one weight read per expert
//     for the whole batch), the shared expert with its sigmoid gate, the native combine;
//   * the prompt read in chunks of --chunk tokens through the same driver (batched matmuls, ncols <= 8 per launch);
//   * decode one token at a time from a captured graph (positions on the device), or with --no-graph eagerly.
//
// Modes: --serve (serve/server.py's engine protocol: READY / GEN / T / DONE / STOP / PP), --tokens IDS [--n N]
// [--force IDS] [--dump-full-logits F] (tools/qwen35/kl.py's reference interface), --bench-pp N / --bench-tg N.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/modality_plugin.hpp"
#include "strata/core/multimodal_prompt.hpp"
#include "strata/core/hidden_stream.hpp"
#include "strata/models/minicpmo/plugin.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/q36_prompt_route.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/fused_tile_rule.hpp"
#include "strata/prefill/moe_fused_q36.hpp"
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/qwen35/context_fit.hpp"
#include "strata/qwen35/engine.hpp"
#include "strata/qwen35/sampling.hpp"
#include "q36_kernels.cuh"
#if defined(STRATA_Q36_CPU_POOL)
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {

namespace K = strata::kernels;
namespace MMQ = strata::prefill::mmq;
namespace PF = strata::prefill::fused;          // the grouping and the int8 sizes (shape-free)
namespace FQ = strata::prefill::fused_q36;      // the fused kernels for Qwen3.6's shape (CUDA)

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "strata-q36: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int kThreads = 256;
constexpr int kChunkCells = 256;   // attention split-K chunk
constexpr int kPageCells = kChunkCells;   // paged KV: cells per page (one split-K chunk)
constexpr int kConvTile = 16;     // tokens per block of the prompt conv (k_conv_seq tile mode)

// ------------------------------------------------------------------------------------------------ small kernels
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.f ? v : log1pf(expf(v)); }

__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

/// y[r] = rms(x[r]) * w, one block per row of n.
__global__ void k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
/// x[r] += y[r]; h[r] = rms(x[r]) * w (one block per row of n): the residual add and the next norm in one launch.
/// out[r * ld_out + i] = rms(x[r * ldx + ..]) * w (one block per row of n): a norm into a slice of a wider row.
__global__ void k_rms_ld(const float* x, int ldx, const float* w, float* out, int ld_out, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = out + (size_t) blockIdx.x * ld_out;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
__global__ void k_add_rms(float* x, const float* y, const float* w, float* h, int n, float eps) {
    __shared__ float sh[kThreads];
    float* xr = x + (size_t) blockIdx.x * n;
    const float* yr = y + (size_t) blockIdx.x * n;
    float* hr = h + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s += v * v;
    }
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] = xr[i] * r * w[i];
}
/// The MoE block's end for one token row (block per row): x += sum_k w_k part_k (in pick order, FMA after the first
/// product, as native_moe_combine) + sigmoid(sgate) * shared; then, with `wn`, h = rms(x) * wn (the next layer's
/// attention norm).  Replaces combine + gate + add + rms.
__global__ void k_moe_out(float* x, const float* parts, const int32_t* prow, const float* wts, int K_,
                          const float* shared, const float* sgate, int sg_stride, const float* wn, float* h, int n,
                          float eps) {
    __shared__ float sh[kThreads];
    __shared__ const float* pk[16];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    if (threadIdx.x < K_)   // pick k's row: t * K + k, or its sorted row (`prow`, the prompt's MMQ order)
        pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigm(sgate[(size_t) t * sg_stride]);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc += gs * shared[(size_t) t * n + i];
        const float v = xr[i] + acc;
        xr[i] = v;
        s += v * v;
    }
    if (wn == nullptr) return;
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[(size_t) t * n + i] = xr[i] * r * wn[i];
}
/// GDN alpha and beta for T <= 8 rows in one launch, their epilogues applied: rows [0, HV) of the output are
/// softplus(alpha . x + dt) * ssm_a, rows [HV, 2 HV) sigmoid(beta . x).  Warp per row (grid (ceil(2 HV / 8), T)).
__global__ void k_gdn_ab(const float* Wa, const float* Wb, const float* x, const float* dt, const float* ssm_a,
                         float* alpha, float* beta, int n_in, int HV) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= 2 * HV) return;
    const bool isb = o >= HV;
    const int r = isb ? o - HV : o;
    const float4* wr = (const float4*) ((isb ? Wb : Wa) + (size_t) r * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane != 0) return;
    if (isb) beta[(size_t) blockIdx.y * HV + r] = sigm(acc);
    else alpha[(size_t) blockIdx.y * HV + r] = softplus(acc + dt[r]) * ssm_a[r];
}
__global__ void k_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
__global__ void k_swiglu(const float* g, const float* u, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}
/// y[t][o] = W[o] . x[t] for f32 W [n_out][n_in], n_in a multiple of 128: one warp per row, float4 loads, 8 rows per
/// block (grid (ceil(n_out / 8), T)).
__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const float4* wr = (const float4*) (W + (size_t) o * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
unsigned rows8(int n) { return (unsigned) ((n + 7) / 8); }
/// GDN gate / beta in place for T rows of HV: alpha -> softplus(alpha + dt) * ssm_a, beta -> sigmoid(beta).
__global__ void k_gdn_gb(float* alpha, const float* dt, const float* ssm_a, float* beta, int HV, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HV * T) return;
    const int h = i % HV;
    alpha[i] = softplus(alpha[i] + dt[h]) * ssm_a[h];
    beta[i] = sigm(beta[i]);
}
/// sh[t] *= sigmoid(gate[t]) (the shared expert's scalar gate), rows of n.
__global__ void k_gate_rows(float* sh, const float* gate, int n, int T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n * T) return;
    sh[i] *= sigm(gate[i / n]);
}

/// Batch rows (several sessions decoded in one window, one token each): row t reads and writes the cache of session
/// slot[t] at cell[t]; its rotary position is cell[t] + delta[t].  Every field null: one session, the rows are its
/// consecutive cells *pos0 + t (the prompt, a verify window, a decode step).
struct RowSel {
    const int32_t* cell = nullptr;   // device [T]
    const int32_t* slot = nullptr;   // device [T]
    const int32_t* delta = nullptr;  // device [T]
    // Paged KV: device page tables ([n_sess][page_blocks] for batch rows, one session's row otherwise),
    // device array of page base pointers, and this layer's K / V offsets inside a page.
    const int32_t* page_tabs = nullptr;
    int page_blocks = 0;
    void* const* kv_ptrs = nullptr;
    size_t layer_k_off = 0, layer_v_off = 0;
    size_t layer_ks_off = 0, layer_vs_off = 0;   // INT8 KV: per-(head, cell) scales inside the page
};

constexpr int KV_F32 = 0, KV_F16 = 1, KV_I8 = 2;
template<int KV> struct KvTraits;
template<> struct KvTraits<KV_F32> { using type = float; };
template<> struct KvTraits<KV_F16> { using type = __half; };
template<> struct KvTraits<KV_I8> { using type = int8_t; };
template<int KV> __device__ inline float kv_load(typename KvTraits<KV>::type v) {
    if constexpr (KV == KV_F16) return __half2float(v);
    else if constexpr (KV == KV_I8) return (float) v;
    else return v;
}
template<int KV> __device__ inline typename KvTraits<KV>::type kv_store_val(float v) {
    if constexpr (KV == KV_F16) return __float2half(v);
    else if constexpr (KV == KV_I8) return (int8_t) v;
    else return v;
}

/// The attention layer's per-token preparation for T rows at positions *pos0 + t: q (from the [q | gate] pairs) and k
/// RMS-normed per head with their weights, NEOX RoPE over the first n_rot dims, k / v into the paged cache, the gate kept.
/// Rotary position of a cell: the cell itself (text) plus *rdelta (what the pictures before a text run did not use
/// of their cells, see mrope), or, with `mtab` (a request's prompt cells, device int32 [cell][3] = t, h, w), the
/// interleaved M-RoPE position (llama.cpp's IMROPE with sections 11 / 11 / 10: pair p takes stream p % 3).
/// grid (H + HKV, T), block 256 (HD <= 256).
template<int KV>
__global__ void k_attn_prep(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                            float* q, float* gate, int H, int HKV, int HD, int n_rot,
                            const int32_t* pos0, int ctx, float base, float eps, const int32_t* rdelta,
                            const int32_t* mtab, RowSel rs) {
    __shared__ float sh[kThreads];
    __shared__ float buf[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? __ldg(mtab + (size_t) pos * 3 + p % 3) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else {
        const int kh = head - H;
        const int block = pos / kPageCells, inpage = pos % kPageCells;
        const int32_t* tab = rs.slot ? (rs.page_tabs + (size_t) rs.slot[t] * rs.page_blocks) : rs.page_tabs;
        const int32_t pid = tab ? tab[block] : -1;
        const uint8_t* base_p = (pid >= 0 && rs.kv_ptrs) ? (const uint8_t*) rs.kv_ptrs[pid] : nullptr;
        if (base_p) {
            const size_t off = ((size_t) kh * kPageCells + inpage) * HD + i;
            const float vv = vx[((size_t) t * HKV + kh) * HD + i];
            if constexpr (KV == KV_I8) {
                // per-(head, cell) symmetric INT8 scales; blockDim == HD == 256 (checked at startup)
                const float kmax = block_max(fabsf(v), sh);
                const float vmax = block_max(fabsf(vv), sh);
                const float ks = kmax > 0.f ? kmax / 127.f : 1.f;
                const float vs = vmax > 0.f ? vmax / 127.f : 1.f;
                int kq = (int) lrintf(v / ks);
                int vq = (int) lrintf(vv / vs);
                kq = kq < -127 ? -127 : kq > 127 ? 127 : kq;
                vq = vq < -127 ? -127 : vq > 127 ? 127 : vq;
                ((int8_t*) (base_p + rs.layer_k_off))[off] = (int8_t) kq;
                ((int8_t*) (base_p + rs.layer_v_off))[off] = (int8_t) vq;
                if (i == 0) {
                    const size_t sidx = (size_t) kh * kPageCells + inpage;
                    ((float*) (base_p + rs.layer_ks_off))[sidx] = ks;
                    ((float*) (base_p + rs.layer_vs_off))[sidx] = vs;
                }
            } else {
                using T = typename KvTraits<KV>::type;
                ((T*) (base_p + rs.layer_k_off))[off] = kv_store_val<KV>(v);
                ((T*) (base_p + rs.layer_v_off))[off] = kv_store_val<KV>(vv);
            }
        }
    }
}

/// Split-K paged attention, one block per (page of 256 cells, query row): query row qi = t * H + h (t from t0) sees the
/// cells [0, *pos0 + t].  Writes the page's partial accumulator, max and sum; pages past the query's cells write
/// nothing (the merge stops before them).  grid (n_chunk, n_rows), block 256, HD == 256.
template<int KV>
__global__ void k_attn_part(const float* q, const int32_t* pos0, int t0, int H, int HKV, int ctx,
                            float scale, int n_chunk, float* pacc, float* pm, float* pl, RowSel rs) {
    constexpr int HD = 256;
    __shared__ float qs[HD], sc[kChunkCells], sh[kThreads];
    const int c = blockIdx.x, row = blockIdx.y;
    const int t = t0 + row / H, h = row % H, kvh = h / (H / HKV);
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    const int p0 = c * kPageCells;
    if (p0 >= npos) return;
    const int j = threadIdx.x;
    qs[j] = q[((size_t) t * H + h) * HD + j];
    __syncthreads();
    const int32_t* tab = rs.slot ? (rs.page_tabs + (size_t) rs.slot[t] * rs.page_blocks) : rs.page_tabs;
    const int32_t pid = tab ? tab[c] : -1;
    const uint8_t* page = (pid >= 0 && rs.kv_ptrs) ? (const uint8_t*) rs.kv_ptrs[pid] : nullptr;
    const int p = p0 + j;
    float s = -INFINITY;
    if (p < npos && page) {
        float a = 0.f;
        if constexpr (KV == KV_I8) {
            const int8_t* kr = ((const int8_t*) (page + rs.layer_k_off)) + ((size_t) kvh * kPageCells + j) * HD;
            const float ks = ((const float*) (page + rs.layer_ks_off))[(size_t) kvh * kPageCells + j];
            for (int i = 0; i < HD; ++i) a += qs[i] * ((float) kr[i] * ks);
        } else {
            using T = typename KvTraits<KV>::type;
            const T* kr = ((const T*) (page + rs.layer_k_off)) + ((size_t) kvh * kPageCells + j) * HD;
            for (int i = 0; i < HD; ++i) a += qs[i] * kv_load<KV>(kr[i]);
        }
        s = a * scale;
    }
    const float m = block_max(s, sh);
    const float e = p < npos ? expf(s - m) : 0.f;
    sc[j] = e;
    const float l = block_sum(e, sh);
    const int n = min(kPageCells, npos - p0);
    float acc = 0.f;
    if (page) {
        if constexpr (KV == KV_I8) {
            const int8_t* vb = ((const int8_t*) (page + rs.layer_v_off)) + (size_t) kvh * kPageCells * HD + j;
            const float* vsc = ((const float*) (page + rs.layer_vs_off)) + (size_t) kvh * kPageCells;
            for (int k = 0; k < n; ++k) acc += sc[k] * ((float) vb[(size_t) k * HD] * vsc[k]);
        } else {
            using T = typename KvTraits<KV>::type;
            const T* vr = ((const T*) (page + rs.layer_v_off)) + (size_t) kvh * kPageCells * HD + j;
            for (int k = 0; k < n; ++k) acc += sc[k] * kv_load<KV>(vr[(size_t) k * HD]);
        }
    }
    const size_t o = (size_t) row * n_chunk + c;
    pacc[o * HD + j] = acc;
    if (j == 0) {
        pm[o] = m;
        pl[o] = l;
    }
}

/// The chunks merged, times sigmoid(gate): grid (n_rows), block HD.
__global__ void k_attn_merge(const float* pacc, const float* pm, const float* pl, const float* gate,
                             const int32_t* pos0, int t0, int H, int n_chunk, float* out, RowSel rs) {
    constexpr int HD = 256;
    const int row = blockIdx.x, t = t0 + row / H, h = row % H, d = threadIdx.x;
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    const int nc = (npos + kChunkCells - 1) / kChunkCells;
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, pm[(size_t) row * n_chunk + c]);
    float num = 0.f, den = 0.f;
    for (int c = 0; c < nc; ++c) {
        const size_t o = (size_t) row * n_chunk + c;
        const float w = expf(pm[o] - M);
        num += w * pacc[o * HD + d];
        den += w * pl[o];
    }
    const size_t gi = ((size_t) t * H + h) * HD + d;
    out[gi] = num / den * sigm(gate[gi]);
}

/// The routed entries (T tokens x K picks, entry e = t * K + k) grouped per expert, on the device: one group per
/// expert used (ascending id), its blob address, its entries in entry order.  One block.
__global__ void k_group(const int32_t* ids, int n_ent, int K_, int n_expert, const uint8_t* blobs, unsigned long long blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                        int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) x * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// k_group for the hybrid mode: only the entries whose expert has a VRAM slot (slot_of[x] >= 0) are grouped, each
/// group's blob at blobs + slot * blob; the others are the CPU pool's (their rows come from k_merge_cpu).  One block.
__global__ void k_group_hy(const int32_t* ids, int n_ent, int K_, int n_expert, const int32_t* slot_of,
                           const uint8_t* blobs, unsigned long long blob, unsigned long long* grp_ptr, int32_t* grp_start,
                           int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x)
        if (slot_of[ids[e]] >= 0) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) slot_of[x] * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            if (slot_of[ids[e]] < 0) continue;
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// The CPU pool's expert rows into the entries' rows: parts[e] = cpu[e] where miss[e].  grid (n_ent), block 256.
__global__ void k_merge_cpu(float* parts, const float* cpu, const int32_t* miss, int n) {
    const int e = blockIdx.x;
    if (!miss[e]) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) parts[(size_t) e * n + i] = cpu[(size_t) e * n + i];
}
/// The prompt attention's FP16 operands: cells [0, P) of each KV head's K / V (from the paged cache) into compact
/// [kvh][P][HD] halves.  grid1(HKV * P * HD).
template<int KV>
__global__ void k_kv_f16(const int32_t* page_tab, void* const* kv_ptrs, size_t k_off, size_t v_off,
                         size_t ks_off, size_t vs_off, __half* k16, __half* v16, int P, int HD, int HKV) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) HKV * P * HD;
    if (i >= total) return;
    const int64_t per = (int64_t) P * HD;
    const int64_t kvh = i / per, rest = i % per;
    const int64_t cell = rest / HD, dim = rest % HD;
    const int block = (int) (cell / kPageCells), inpage = (int) (cell % kPageCells);
    const int32_t pid = page_tab ? page_tab[block] : -1;
    const uint8_t* page = (pid >= 0 && kv_ptrs) ? (const uint8_t*) kv_ptrs[pid] : nullptr;
    if (!page) {
        k16[i] = __float2half(0.f);
        v16[i] = __float2half(0.f);
        return;
    }
    const size_t off = ((size_t) kvh * kPageCells + inpage) * HD + dim;
    if constexpr (KV == KV_I8) {
        const size_t sidx = (size_t) kvh * kPageCells + inpage;
        const float ks = ((const float*) (page + ks_off))[sidx];
        const float vs = ((const float*) (page + vs_off))[sidx];
        k16[i] = __float2half((float) ((const int8_t*) (page + k_off))[off] * ks);
        v16[i] = __float2half((float) ((const int8_t*) (page + v_off))[off] * vs);
    } else {
        using T = typename KvTraits<KV>::type;
        k16[i] = __float2half(kv_load<KV>(((const T*) (page + k_off))[off]));
        v16[i] = __float2half(kv_load<KV>(((const T*) (page + v_off))[off]));
    }
}
/// The prompt's causal softmax: row (h, t) of S (ld floats, P cells) -> softmax(S * scale) over the cells
/// [0, pos0 + t], 0 past them, as FP16 probabilities (S16, the same row offsets, ld halves).  grid (T, H), block 256.
__global__ void k_attn_softmax16(const float* S, __half* S16, int ld, int T, int P, int pos0, float scale) {
    __shared__ float sh[kThreads];
    const int t = blockIdx.x, h = blockIdx.y;
    const float* row = S + ((size_t) h * T + t) * ld;
    __half* out = S16 + ((size_t) h * T + t) * ld;
    const int n = min(P, pos0 + t + 1);
    float mx = -INFINITY;
    for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, row[p] * scale);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) sum += expf(row[p] * scale - mx);
    sum = block_sum(sum, sh);
    const float inv = 1.0f / sum;
    for (int p = threadIdx.x; p < P; p += blockDim.x) out[p] = __float2half(p < n ? expf(row[p] * scale - mx) * inv : 0.f);
}
/// Per-row argmax over one output-head slice (vocabulary rows [row0, row0+rows)); out value/index on the caller's
/// device, used to combine the slices of --head-split without gathering the full logits.
__global__ void k_head_max(const float* x, int rows, float* ov, int32_t* oi) {
    __shared__ float bv[kThreads];
    __shared__ int bi[kThreads];
    const int row = blockIdx.x;
    const float* xr = x + (size_t) row * rows;
    float v = -INFINITY;
    int id = 0x7fffffff;
    for (int i = threadIdx.x; i < rows; i += blockDim.x)
        if (xr[i] > v) { v = xr[i]; id = i; }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = id;
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ovv = bv[threadIdx.x + s];
            const int oii = bi[threadIdx.x + s];
            if (ovv > bv[threadIdx.x] || (ovv == bv[threadIdx.x] && oii < bi[threadIdx.x])) {
                bv[threadIdx.x] = ovv;
                bi[threadIdx.x] = oii;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        ov[row] = bv[0];
        oi[row] = bi[0];
    }
}

/// att *= sigmoid(gate) (the attention output gate), n values.
__global__ void k_gate_mul(float* att, const float* gate, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) att[i] *= sigm(gate[i]);
}

/// Picture rows over the embeddings of a chunk: x[r] = img[map[r]] for the rows with map[r] >= 0 (the rows of a picture's
/// <|image_pad|> cells).  grid (T), block 256.
__global__ void k_put_rows(float* x, const float* img, const int32_t* map, int n) {
    const int r = blockIdx.x;
    const int m = map[r];
    if (m < 0) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[(size_t) r * n + i] = img[(size_t) m * n + i];
}

/// The prompt's routed entries sorted by expert for MMQ: bounds[x] .. bounds[x + 1] are expert x's rows; sorted row r
/// holds entry dst[r] (= t * K + k, the row of the per-slot outputs) of token src[r].  The order inside an expert is the
/// atomics' (no output depends on it: every row's products are its own).  cnt / cur: n_expert ints of scratch.
__global__ void k_route_count(const int32_t* ids, int n_ent, int32_t* cnt) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_ent) atomicAdd(&cnt[ids[e]], 1);
}
__global__ void k_route_scan(const int32_t* cnt, int n_expert, int32_t* bounds, int32_t* cur, int32_t* max_rows) {
    if (threadIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int x = 0; x < n_expert; ++x) {
        bounds[x] = pos;
        cur[x] = pos;
        pos += cnt[x];
        mx = max(mx, cnt[x]);
    }
    bounds[n_expert] = pos;
    *max_rows = mx;
}
__global__ void k_route_scatter(const int32_t* ids, int n_ent, int K_, int32_t* cur, int32_t* dst, int32_t* src,
                                int32_t* inv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_ent) return;
    const int r = atomicAdd(&cur[ids[e]], 1);
    dst[r] = e;
    src[r] = e / K_;
    inv[e] = r;   // entry e's sorted row: where its down product lands
}

/// The greedy pick of one logits row: out = argmax (lowest id on ties).  Stage 1: `gridDim.x` blocks each write the
/// best of their stride into (pv, pi); stage 2 (one block, n = the stage-1 block count) reads those.
__global__ void k_argmax(const float* x, int n, int32_t* out, float* pv, int32_t* pi, bool stage2) {
    __shared__ float bv[kThreads];
    __shared__ int bi[kThreads];
    // row blockIdx.y: its logits (stage 1, n = the vocabulary) and its kArgBlocks partials
    x += (size_t) blockIdx.y * (stage2 ? 0 : n);
    pv += (size_t) blockIdx.y * 128;
    pi += (size_t) blockIdx.y * 128;
    out += blockIdx.y;
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (stage2) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (pv[i] > v || (pv[i] == v && pi[i] < id)) { v = pv[i]; id = pi[i]; }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            if (x[i] > v) { v = x[i]; id = i; }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = id;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (stage2) *out = bi[0];
        else { pv[blockIdx.x] = bv[0]; pi[blockIdx.x] = bi[0]; }
    }
}
constexpr int kArgBlocks = 128;   // (the row stride of k_argmax's partials)

unsigned grid1(int64_t n, int b = kThreads) { return (unsigned) ((n + b - 1) / b); }

/// out[t][o] = W[o] . x[t] in FP32 for a prompt chunk's small F32 projections (the router, the GDN alpha / beta,
/// the shared expert's gate: n_out <= 256): a (16 TM) x 64 output tile per block, K in steps of 16 through shared
/// memory, TM x 4 outputs per thread (TM = 4 for the router, 1 for the 32-wide alpha / beta: more blocks).  hipBLAS
/// picked 8 x 8 / 16 x 16 tiles for these shapes (~10% of a prompt).  K % 4 == 0.
template <int TM>
__global__ void __launch_bounds__(256) k_sgemm_nt(const float* __restrict__ W, const float* __restrict__ x,
                                                  float* __restrict__ out, int K, int n_out, int T, int ldo, int kz) {
    constexpr int BM = 16 * TM, BN = 64, BK = 16;
    const int kb = blockIdx.z * kz, ke = min(K, kb + kz);   // split-K: this block's K range, its own partial
    out += (size_t) blockIdx.z * T * ldo;
    __shared__ float As[BK][BM + 4], Bs[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tm = (tid / 16) * TM, tn = (tid % 16) * 4;
    const int lr = tid / 4, lk = (tid % 4) * 4;   // this thread's loads: row lr of each tile, k lk .. lk + 3
    float acc[TM][4] = {};
    for (int k0 = kb; k0 < ke; k0 += BK) {
        if (lr < BM) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + lr < T && k0 + lk < ke) a = *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr) * K + k0 + lk);
            As[lk][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        }
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n0 + lr < n_out && k0 + lk < ke) b = *reinterpret_cast<const float4*>(W + (size_t) (n0 + lr) * K + k0 + lk);
        Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ar[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = As[k][tm + i];
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tn]);
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (m0 + tm + i < T && n0 + tn + j < n_out) out[(size_t) (m0 + tm + i) * ldo + n0 + tn + j] = acc[i][j];
}

/// out[i] = the sum of the split-K partials part[z][i] in order (deterministic), n values each.
__global__ void k_sum_splits(const float* part, float* out, int64_t n, int splits) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.f;
    for (int z = 0; z < splits; ++z) a += part[(size_t) z * n + i];
    out[i] = a;
}

/// x f32 -> FP16 bits (the prompt GEMMs' activations).
__global__ void k_to_f16(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

/// The GDN conv for T tokens in ONE launch (the prompt): one block per 128-channel head, thread = channel, the
/// 3-entry history carried in registers across the tokens and written back at the end; SiLU, then the L2 norm of the
/// q/k heads (block < qk_heads) per token - fused_gdn_conv_l2's arithmetic, token after token.  History [channel][3].
__global__ void __launch_bounds__(128) k_conv_seq(float* hist, const float* qkv, const float* w, float* h, int C,
                                                  int qk_heads, float eps, int T, bool write,
                                                  float* const* hist_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                  const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    __shared__ float part[4];
    if (hist_tab) {   // batch rows, grid y = group: group g's history is session slot_rows[g]'s; its rows are
                      // grow0[g] .. + gcnt[g] - 1 (one row at row g when there are no group arrays)
        const int g = blockIdx.y, r0 = grow0 ? grow0[g] : g;
        hist = hist_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        qkv += (size_t) r0 * C;
        h += (size_t) r0 * C;
    }
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    // TILE mode (a prompt chunk: grid y > 1, no batch tables): the tiles of kConvTile tokens run side by side.  A tile's history
    // is the three inputs before its first token (exactly the values the sequential loop carries); tile 0 reads the old history,
    // and, as the only writer, stores the new one: the last three of (old history, inputs).  The arithmetic per token is the same.
    int t_first = 0, t_end = T;
    const bool tiled = hist_tab == nullptr && gridDim.y > 1;
    if (tiled) {
        t_first = (int) blockIdx.y * kConvTile;
        t_end = min(T, t_first + kConvTile);
        if (t_first == 0 && write) {
            const float o0 = v0, o1 = v1, o2 = v2;
            const float old3[3] = {o0, o1, o2};
            for (int k = 0; k < 3; ++k) {
                const int idx = T - 3 + k;
                hist[c * 3 + k] = idx >= 0 ? qkv[(size_t) idx * C + c] : old3[idx + 3];
            }
        }
        if (t_first > 0) {
            v0 = qkv[(size_t) (t_first - 3) * C + c];
            v1 = qkv[(size_t) (t_first - 2) * C + c];
            v2 = qkv[(size_t) (t_first - 1) * C + c];
        }
        if (t_first >= T) return;
    }
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = (int) blockIdx.x < qk_heads;
    for (int t = t_first; t < t_end; ++t) {
        const float x = qkv[(size_t) t * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = sum / (1.0f + __expf(-sum));
        if (qk) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            __syncthreads();
            y *= rsqrtf(ss + eps);
        }
        h[(size_t) t * C + c] = y;
    }
    if (!write || tiled) return;   // a verify window: the history is commit()'s to move; tiles: tile 0 stored it
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

/// The gated delta rule + SiLU-gated norm for T tokens in ONE launch (the prompt): fused_gdn_step_norm's kernel
/// (block = one V head, 128 columns x 4 row groups, state [row][head][col]) with its 32 state rows per thread kept in
/// registers across the tokens.  h (T, C) = q | k | v, gate / beta (T, HV), z / y (T, ZV).
__global__ void __launch_bounds__(512) k_gdn_seq(float* state, const float* h, int C, const float* gate,
                                                 const float* beta, const float* z, const float* gamma, float eps,
                                                 float* y, int h_k, int h_v, int T, bool write,
                                                 float* const* state_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                 const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    constexpr int S = 128, RG = 4, RPG = 32;
    if (state_tab) {   // batch rows, grid y = group (see k_conv_seq)
        const int g = blockIdx.y, r = grow0 ? grow0[g] : g;
        state = state_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        h += (size_t) r * C;
        gate += (size_t) r * h_v;
        beta += (size_t) r * h_v;
        z += (size_t) r * h_v * S;
        if (y) y += (size_t) r * h_v * S;
    }
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { sk[tid] = ht[h_k * S + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0 && y != nullptr) {   // (the commit runs without outputs)
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * ZV + head * S + col];
            y[(size_t) t * ZV + head * S + col] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
        }
        __syncthreads();   // sk / sq / the reductions are rewritten by the next token
    }
    if (!write) return;   // a verify window: the state is commit()'s to write
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

/// The prompt's gated delta rule with more parallelism: a state column's update needs only that column (kv, delta and
/// the output o all reduce over the rows), so a V head splits into kGdnColGroups blocks of 128 / kGdnColGroups columns,
/// each with 16 row groups of 8 rows (512 threads, 8 state values per thread in registers).  Writes the raw outputs
/// o (T, HV * 128); k_gdn_norm applies the SiLU-gated RMS norm.  grid (HV, kGdnColGroups), block (32, 16).
constexpr int kGdnColGroups = 4;
__global__ void __launch_bounds__(512) k_gdn_seq_cols(float* state, const float* h, int C, const float* gate,
                                                      const float* beta, float* o_raw, int h_k, int h_v, int T) {
    constexpr int S = 128, NC = S / kGdnColGroups, RG = 16, RPG = S / RG;
    // two barriers per token (was three): sk / sq are double-buffered, and the output sum of token t is done after token t + 1's first
    // barrier, off the chain of the recurrence (red_o is read between that barrier and the next one, written after it)
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][NC];
    __shared__ float red_o[RG][NC];
    const int head = blockIdx.x, cl = threadIdx.x, rg = threadIdx.y, tid = rg * NC + cl;
    const int col = blockIdx.y * NC + cl;
    const int qh = head % h_k;
    float sv[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) sv[r] = base[r * row_stride];
    // the next token's inputs are loaded while this one is computed (the loads were the head of every iteration)
    float nsk = 0.0f, nsq = 0.0f, nvv = 0.0f, ngate = 0.0f, nbeta = 0.0f;
    auto load = [&](int t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { nsk = ht[h_k * S + qh * S + tid]; nsq = ht[qh * S + tid]; }
        nvv = ht[2 * h_k * S + head * S + col];
        ngate = gate[(size_t) t * h_v + head];
        nbeta = beta[(size_t) t * h_v + head];
    };
    if (T > 0) load(0);
    for (int t = 0; t < T; ++t) {
        const int par = t & 1;
        if (tid < S) { sk[par][tid] = nsk; sq[par][tid] = nsq; }
        const float vcur = nvv, gcur = ngate, bcur = nbeta;
        if (t + 1 < T) load(t + 1);
        __syncthreads();
        if (t > 0 && rg == 0) {   // token t - 1's output
            float oc = 0.0f;
#pragma unroll
            for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
            o_raw[(size_t) (t - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
        }
        const float g = __expf(gcur);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(sv[r], sk[par][rg * RPG + r], kv);
        red_kv[rg][cl] = kv;
        __syncthreads();
        float kv_col = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) kv_col += red_kv[i][cl];
        const float delta = (vcur - g * kv_col) * bcur;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            sv[r] = fmaf(g, sv[r], sk[par][rg * RPG + r] * delta);
            o = fmaf(sv[r], sq[par][rg * RPG + r], o);
        }
        red_o[rg][cl] = o;
    }
    __syncthreads();
    if (T > 0 && rg == 0) {   // the last token's output
        float oc = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
        o_raw[(size_t) (T - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = sv[r];
}
/// y = rms(o) * gamma * SiLU(z) per (token, V head): grid (HV, T), block 128.
__global__ void __launch_bounds__(128) k_gdn_norm(const float* o_raw, const float* z, const float* gamma, float eps,
                                                  float* y, int h_v) {
    __shared__ float part[4];
    const size_t i = ((size_t) blockIdx.y * h_v + blockIdx.x) * 128 + threadIdx.x;
    const float oc = o_raw[i];
    float sq = oc * oc;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    const float scale = rsqrtf(ss / 128.0f + eps);
    const float zz = z[i];
    y[i] = oc * scale * gamma[threadIdx.x] * (zz / (1.0f + __expf(-zz)));
}

// ------------------------------------------------------------------------------------------------ the model
struct MatSlice {
    int device = 0;
    int row0 = 0, rows = 0;
    uint8_t* d = nullptr;         // device slice, GGUF blocks
};
struct Mat {
    const uint8_t* d = nullptr;   // device, GGUF blocks (the first slice when split)
    int type = -1;
    int n_in = 0, n_out = 0;
    std::vector<MatSlice> slices; // --dense-split: output-row slices on several GPUs (empty: one device)
    bool split() const { return !slices.empty(); }
};
struct PackedCopy {
    const uint8_t* d = nullptr;
    uint8_t* pd = nullptr;
    size_t bytes = 0;
    int device = 0;
};

struct Layer {
    bool attn = false;
    const float *attn_norm = nullptr, *post_norm = nullptr;
    // GDN
    Mat qkv, zg, ssm_out;
    const float *alpha = nullptr, *beta = nullptr, *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *ssm_norm = nullptr;
    // attention
    Mat wq, wk, wv, wo;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // MoE
    const float* router = nullptr;   // [n_expert][N] f32
    float* router_ext = nullptr;     // the same with the shared expert's gate row appended: [n_expert + 1][N]
    Mat sh_gate, sh_up, sh_down;
    const float* sh_gate_inp = nullptr;   // [N]
    K::NativeExpertLayout L;
    uint8_t* blobs = nullptr;   // n_expert blobs, `stride` bytes apart (L.bytes rounded up to whole blocks of every
    size_t stride = 0;          // part's type, so MMQ can step over them by blocks), then kMmqTail zero bytes
                                // (hybrid mode: n_slots slots, see place_experts)
    // the GGUF's expert tensors (the mapped file stays open): place_experts builds the blobs from them
    const uint8_t *src_g = nullptr, *src_u = nullptr, *src_d = nullptr;
    size_t src_gsz = 0, src_dsz = 0;
    uint8_t* hblobs = nullptr;  // hybrid mode: every expert's blob in host memory, `stride` apart
    int n_slots = 0;            // hybrid mode: the experts resident in VRAM
    int device = 0;             // --layer-pipeline: CUDA device holding this layer's weights and state
};

struct Model {
    strata::core::ModelGeometry g;
    std::shared_ptr<strata::GgufModel> file;   // kept mapped: the experts are placed after the engine's buffers
    bool hybrid = false;                       // not every expert fits in VRAM: slots + the CPU pool
    // the packed Q8_0 decode copies (gguf weights, packed copy, bytes): given back when that lets every expert fit
    std::vector<PackedCopy> packed;
    // --dense-split: every dense layer matrix (GDN / attention / shared expert / MTP eh_proj) is split by output rows
    // across several GPUs; the peers' slices are dispatched on their own streams against the GPU0 activation image.
    bool dense_split = false;
    std::vector<int> dense_devs;
    std::vector<double> dense_weights;
    int dense_shared_dev = -1;   // --dense-split: the shared expert lives whole on this peer card (off GPU0)
    // the GGUF-native MTP block (blk.<n_layers>, loaded with --mtp): eh_proj over [enorm(e) | hnorm(h)], then an
    // attention + MoE layer, shared_head_norm, the main head
    bool has_mtp = false;
    Layer mtp;
    Mat eh_proj;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_shnorm = nullptr;
    int64_t top_k = 8;
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64;
    std::vector<Layer> layers;
    const float* out_norm = nullptr;
    Mat head;
    struct HeadPart { Mat w; int row0 = 0, rows = 0; };
    std::vector<HeadPart> head_parts;   // --head-split: vocabulary-row slices on several GPUs
    std::vector<int> head_devs;
    const uint8_t* embd = nullptr;
    int embd_type = -1;
    size_t embd_row = 0;
    // --layer-pipeline: contiguous layer stages on several GPUs (each stage holds its layers' dense and full experts)
    bool pipeline = false;
    int n_stages = 1;
    std::vector<int> stage_devices;        // [n_stages]
    std::vector<int> stage_l0, stage_l1;   // layer range [l0, l1) of each stage
    int stage_of_layer(int l) const {
        for (int i = 0; i < (int) stage_l0.size(); ++i)
            if (l >= stage_l0[(size_t) i] && l < stage_l1[(size_t) i]) return i;
        return 0;
    }
    int last_stage() const { return n_stages - 1; }
    int last_device() const { return stage_devices.empty() ? 0 : stage_devices.back(); }
};

constexpr size_t kMmqTail = 4096;
size_t gcd_sz(size_t a, size_t b) { return b ? gcd_sz(b, a % b) : a; }
size_t lcm_sz(size_t a, size_t b) { return a / gcd_sz(a, b) * b; }
size_t block_bytes(int type) {
    int be = 0, bb = 0;
    return strata::block_geometry((uint32_t) type, be, bb) ? (size_t) bb : 1;
}   // zeroed bytes after the last expert (MMQ reads a little past a matrix)

size_t row_bytes(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!strata::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE binary16 -> f32 by hand. __ushort_as_half is a __device__ intrinsic and
// upload_f32 runs on the host, so a CUDA toolkit older than 12.5 refuses the
// call; widen the bits here instead, the way bf16_to_f32 does.
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t exponent = (h >> 10) & 0x1f;
    const uint32_t mantissa = h & 0x3ff;
    uint32_t u;
    if (exponent == 0) {
        if (mantissa == 0) {
            u = sign;                                               // +-0
        } else {
            uint32_t m = mantissa, shift = 0;                        // subnormal: normalize it
            while ((m & 0x400) == 0) {
                m <<= 1;
                ++shift;
            }
            u = sign | ((uint32_t) (127 - 14 - shift) << 23) | ((m & 0x3ff) << 13);
        }
    } else if (exponent == 0x1f) {
        u = sign | 0x7f800000u | (mantissa << 13);                   // inf / nan
    } else {
        u = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// A tensor as f32 on the device (F32 as it is, BF16 / F16 widened).
float* upload_f32(const strata::TensorInfo& t, const uint8_t* src) {
    std::vector<float> h((size_t) t.elements());
    if (t.type == 0) std::memcpy(h.data(), src, h.size() * 4);
    else if (t.type == 30)
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 1)   // F16
        for (size_t i = 0; i < h.size(); ++i)
            h[i] = f16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 8 && h.size() % 32 == 0) {
        // Q8_0 (the Q8_0 file stores ssm_alpha / ssm_beta so): blocks of an fp16 scale and 32 int8, widened here
        for (size_t b = 0; b < h.size() / 32; ++b) {
            const uint8_t* q = src + b * 34;
            const float d = f16_to_f32((uint16_t) (q[0] | (q[1] << 8)));
            for (int j = 0; j < 32; ++j) h[b * 32 + j] = d * (float) (int8_t) q[2 + j];
        }
    } else if (t.type == 12 && h.size() % 256 == 0) {
        // Q4_K (Q4_K_M stores ssm_alpha / ssm_beta as Q4_K): 144-byte blocks of 256 values, widened here
        const uint8_t* p = src;
        size_t out = 0;
        for (size_t b = 0; b < h.size() / 256; ++b, p += 144) {
            const float d = f16_to_f32((uint16_t) (p[0] | (p[1] << 8)));
            const float mn = f16_to_f32((uint16_t) (p[2] | (p[3] << 8)));
            const uint8_t* scales = p + 4;
            const uint8_t* q = p + 16;
            auto get_scale_min = [&](int j, uint8_t& sc, uint8_t& m) {
                if (j < 4) {
                    sc = scales[j] & 63;
                    m = scales[j + 4] & 63;
                } else {
                    sc = (uint8_t) ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4));
                    m = (uint8_t) ((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
                }
            };
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min(is, sc1, m1);
                get_scale_min(is + 1, sc2, m2);
                const float d1 = d * sc1, mn1 = mn * m1, d2 = d * sc2, mn2 = mn * m2;
                for (int l = 0; l < 32; ++l) h[out++] = d1 * (float) (q[l] & 0xF) - mn1;
                for (int l = 0; l < 32; ++l) h[out++] = d2 * (float) (q[l] >> 4) - mn2;
                q += 32;
                is += 2;
            }
        }
    } else {
        std::fprintf(stderr, "strata-q36: %s is %s, expected F32, BF16, F16, Q8_0 or Q4_K\n", t.name.c_str(), t.type_name());
        std::exit(1);
    }
    float* d = nullptr;
    CK(cudaMalloc(&d, h.size() * 4));
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

bool load(const std::string& path, Model& m, std::string& err, bool want_mtp, const std::vector<int>& head_devs = {},
          const std::vector<int>& dense_devs = {}, const std::vector<double>& dense_weights = {},
          const std::vector<int>& pipeline_devices = {}, const std::vector<int>& pipeline_layer_counts = {}) {
    const auto t0 = Clock::now();
    m.pipeline = !pipeline_devices.empty();
    m.dense_split = !dense_devs.empty();
    m.dense_devs = dense_devs;
    m.dense_weights = dense_weights;
    m.dense_shared_dev = dense_devs.size() >= 2 ? dense_devs.back() : -1;
    m.file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    const strata::GgufModel& gm = *m.file;
    if (!strata::core::geometry_from_gguf(gm.meta(), m.g, m.top_k, err)) return false;
    if (m.g.family != strata::ModelFamily::Qwen35Moe) {
        err = "strata-q36 runs Qwen3.6-35B-A3B (qwen35moe) files only";
        return false;
    }
    size_t checked = 0;
    if (!strata::core::check_gguf_layout(gm, m.g, err, &checked)) return false;
    const auto& g = m.g;
    if (g.head_dim != 256 || g.ssm_state_size != 128 || g.ssm_d_conv != 4 || g.n_expert > 512 || m.top_k > 15) {
        err = "a geometry this driver's kernels do not take (head 256, state 128, conv 4, <= 512 experts, top-k <= 15)";
        return false;
    }
    const std::string p = "qwen35moe.";
    if (const strata::MetaValue* v = gm.meta().get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.dimension_count")) m.n_rot = (int) v->u;
    uint64_t bytes = 0;
    auto find = [&](const std::string& name, size_t& s) -> const strata::TensorInfo* {
        const strata::TensorInfo* t = gm.find(name, &s);
        if (!t) {
            std::fprintf(stderr, "strata-q36: missing %s\n", name.c_str());
            std::exit(1);
        }
        return t;
    };
    auto f32 = [&](const std::string& name) -> const float* {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        bytes += t->elements() * 4;
        return upload_f32(*t, gm.shard(s).tensor_data(*t));
    };
    auto mat = [&](const std::string& name) -> Mat {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        Mat w;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        if (!K::native_mmvq_supported(w.type)) {
            std::fprintf(stderr, "strata-q36: %s is %s, which the native MMVQ does not take\n", name.c_str(), t->type_name());
            std::exit(1);
        }
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        const uint8_t* src = gm.shard(s).tensor_data(*t);
        const bool shexp = name.find("_shexp.") != std::string::npos;
        if (m.dense_split && name != "output.weight" && shexp && m.dense_shared_dev > 0) {
            const size_t rb = row_bytes(w.type, w.n_in);
            if (!rb) {
                std::fprintf(stderr, "strata-q36: %s row size unknown for dense split\n", name.c_str());
                std::exit(1);
            }
            const int dev = m.dense_shared_dev;
            const size_t sb = (size_t) w.n_out * rb;
            CK(cudaSetDevice(dev));
            uint8_t* d = nullptr;
            CK(cudaMalloc((void**) &d, sb));
            CK(cudaMemcpy(d, src, sb, cudaMemcpyHostToDevice));
            bytes += sb;
            if (w.type == 8 && K::native_q8_0_packed_enabled() && K::native_q8_0_packed_eligible(w.n_in, w.n_out)) {
                std::vector<uint8_t> packed(sb);
                K::native_q8_0_pack_host(src, packed.data(), w.n_in, w.n_out);
                uint8_t* pd = nullptr;
                CK(cudaMalloc((void**) &pd, sb));
                CK(cudaMemcpy(pd, packed.data(), sb, cudaMemcpyHostToDevice));
                K::native_q8_0_packed_register(d, pd, w.n_in, w.n_out);
                m.packed.push_back(PackedCopy{d, pd, sb, dev});
                bytes += sb;
            }
            CK(cudaSetDevice(0));
            w.slices.push_back(MatSlice{dev, 0, w.n_out, d});
            w.d = d;
            return w;
        }
        const bool dense_skip = name == "output.weight";
        if (m.dense_split && !dense_skip) {
            const size_t rb = row_bytes(w.type, w.n_in);
            if (!rb) {
                std::fprintf(stderr, "strata-q36: %s row size unknown for dense split\n", name.c_str());
                std::exit(1);
            }
            const int nd = (int) m.dense_devs.size();
            std::vector<double> wts((size_t) nd, 1.0);
            if (m.dense_weights.size() == (size_t) nd) {
                bool ok = true;
                for (double v : m.dense_weights) ok = ok && v > 0.0;
                if (ok) wts = m.dense_weights;
            }
            double sw = 0.0;
            for (double v : wts) sw += v;
            std::vector<int> rows((size_t) nd, 0);
            int left = w.n_out;
            for (int i = 0; i < nd; ++i) {
                if (i + 1 == nd) {
                    rows[(size_t) i] = left;
                } else {
                    int r = (int) std::floor((double) w.n_out * wts[(size_t) i] / sw);
                    if (r < 1 && w.n_out >= nd) r = 1;
                    const int later = nd - 1 - i;
                    if (r > left - later) r = std::max(0, left - later);
                    rows[(size_t) i] = r;
                    left -= r;
                }
            }
            int row0 = 0;
            for (int i = 0; i < nd; ++i) {
                const int r = rows[(size_t) i];
                if (r <= 0) continue;
                const int dev = m.dense_devs[(size_t) i];
                CK(cudaSetDevice(dev));
                uint8_t* d = nullptr;
                const size_t sb = (size_t) r * rb;
                CK(cudaMalloc((void**) &d, sb));
                CK(cudaMemcpy(d, src + (size_t) row0 * rb, sb, cudaMemcpyHostToDevice));
                bytes += sb;
                if (w.type == 8 && K::native_q8_0_packed_enabled() && K::native_q8_0_packed_eligible(w.n_in, r)) {
                    std::vector<uint8_t> packed(sb);
                    K::native_q8_0_pack_host(src + (size_t) row0 * rb, packed.data(), w.n_in, r);
                    uint8_t* pd = nullptr;
                    CK(cudaMalloc((void**) &pd, sb));
                    CK(cudaMemcpy(pd, packed.data(), sb, cudaMemcpyHostToDevice));
                    K::native_q8_0_packed_register(d, pd, w.n_in, r);
                    m.packed.push_back(PackedCopy{d, pd, sb, dev});
                    bytes += sb;
                }
                w.slices.push_back(MatSlice{dev, row0, r, d});
                row0 += r;
            }
            CK(cudaSetDevice(0));
            if (w.slices.empty()) {
                std::fprintf(stderr, "strata-q36: %s: dense split produced no slices\n", name.c_str());
                std::exit(1);
            }
            w.d = w.slices[0].d;
            return w;
        }
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
        bytes += nb;
        w.d = d;
        // STRATA_Q8_PACKED (on by default here): the lossless qs / d plane copy the Q8_0 decode kernels read instead,
        // bitwise the same outputs
        if (w.type == 8 && K::native_q8_0_packed_enabled() && K::native_q8_0_packed_eligible(w.n_in, w.n_out)) {
            std::vector<uint8_t> packed(nb);
            K::native_q8_0_pack_host(src, packed.data(), w.n_in, w.n_out);
            uint8_t* pd = nullptr;
            CK(cudaMalloc(&pd, nb));
            CK(cudaMemcpy(pd, packed.data(), nb, cudaMemcpyHostToDevice));
            K::native_q8_0_packed_register(d, pd, w.n_in, w.n_out);
            int curd = 0;
            if (cudaGetDevice(&curd) != cudaSuccess) { (void) cudaGetLastError(); curd = 0; }
            m.packed.push_back(PackedCopy{d, pd, (size_t) nb, curd});
            bytes += nb;
        }
        return w;
    };
    auto L = [](int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    m.layers.resize((size_t) g.n_layers);
    // the MTP block whenever the file has one, with or without drafts (--mtp): the VRAM it takes is then the same
    // either way, so the hybrid mode's slot tables - and with them the greedy text - do not depend on --mtp
    (void) want_mtp;
    m.has_mtp = g.n_mtp_layers > 0 && !m.pipeline;
    if (m.pipeline) {
        const int nst = (int) pipeline_devices.size();
        if (nst < 2) { err = "--layer-pipeline needs at least two devices"; return false; }
        std::vector<int> counts = pipeline_layer_counts;
        if (counts.empty()) {
            counts.assign((size_t) nst, 0);
            if (nst == 3 && g.n_layers >= 9) {
                const int c0 = (int) ((g.n_layers + 2) / 3);
                const int c1 = c0;
                const int c2 = (int) g.n_layers - c0 - c1;
                if (c2 > 0) {
                    counts = {c0, c1, c2};
                } else {
                    counts[0] = counts[1] = counts[2] = (int) g.n_layers / 3;
                    for (int i = 0; i < (int) (g.n_layers % 3); ++i) counts[(size_t) i]++;
                }
            } else {
                int left = (int) g.n_layers;
                for (int i = 0; i < nst; ++i) {
                    int c = (int) (((int64_t) g.n_layers * (i + 1)) / nst) - (int) (((int64_t) g.n_layers * i) / nst);
                    if (i + 1 == nst) c = left;
                    c = std::max(0, std::min(c, left));
                    counts[(size_t) i] = c;
                    left -= c;
                }
            }
        }
        if ((int) counts.size() != nst) { err = "--layer-pipeline-layers: one count per device"; return false; }
        int sum = 0;
        for (int c : counts) { if (c <= 0) { err = "--layer-pipeline: empty stage"; return false; } sum += c; }
        if (sum != (int) g.n_layers) {
            err = "--layer-pipeline-layers sum " + std::to_string(sum) + " != layers " + std::to_string(g.n_layers);
            return false;
        }
        m.n_stages = nst;
        m.stage_devices = pipeline_devices;
        m.stage_l0.assign((size_t) nst, 0);
        m.stage_l1.assign((size_t) nst, 0);
        int l0 = 0;
        for (int i = 0; i < nst; ++i) {
            m.stage_l0[(size_t) i] = l0;
            m.stage_l1[(size_t) i] = l0 + counts[(size_t) i];
            for (int l = l0; l < l0 + counts[(size_t) i]; ++l) m.layers[(size_t) l].device = pipeline_devices[(size_t) i];
            l0 += counts[(size_t) i];
        }
        std::fprintf(stderr, "strata-q36: layer pipeline load: %lld layers across devices (MTP block disabled in this mode)\n",
                     (long long) g.n_layers);
    }
    for (int64_t l = 0; l < g.n_layers + (m.has_mtp ? 1 : 0); ++l) {
        const bool is_mtp = l == g.n_layers;
        Layer& y = is_mtp ? m.mtp : m.layers[(size_t) l];
        if (m.pipeline) CK(cudaSetDevice(y.device));
        y.attn = is_mtp || strata::core::is_qsa_layer(g, l);
        y.attn_norm = f32(L(l, "attn_norm.weight"));
        y.post_norm = f32(L(l, "post_attention_norm.weight"));
        if (!y.attn) {
            y.qkv = mat(L(l, "attn_qkv.weight"));
            y.zg = mat(L(l, "attn_gate.weight"));
            y.ssm_out = mat(L(l, "ssm_out.weight"));
            y.alpha = f32(L(l, "ssm_alpha.weight"));
            y.beta = f32(L(l, "ssm_beta.weight"));
            y.dt = f32(L(l, "ssm_dt.bias"));
            y.ssm_a = f32(L(l, "ssm_a"));
            y.conv = f32(L(l, "ssm_conv1d.weight"));
            y.ssm_norm = f32(L(l, "ssm_norm.weight"));
        } else {
            y.wq = mat(L(l, "attn_q.weight"));
            y.wk = mat(L(l, "attn_k.weight"));
            y.wv = mat(L(l, "attn_v.weight"));
            y.wo = mat(L(l, "attn_output.weight"));
            y.q_norm = f32(L(l, "attn_q_norm.weight"));
            y.k_norm = f32(L(l, "attn_k_norm.weight"));
        }
        y.router = f32(L(l, "ffn_gate_inp.weight"));
        y.sh_gate = mat(L(l, "ffn_gate_shexp.weight"));
        y.sh_up = mat(L(l, "ffn_up_shexp.weight"));
        y.sh_down = mat(L(l, "ffn_down_shexp.weight"));
        y.sh_gate_inp = f32(L(l, "ffn_gate_inp_shexp.weight"));
        CK(cudaMalloc(&y.router_ext, (size_t) (g.n_expert + 1) * g.n_embd * 4));
        CK(cudaMemcpy(y.router_ext, y.router, (size_t) g.n_expert * g.n_embd * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(y.router_ext + (size_t) g.n_expert * g.n_embd, y.sh_gate_inp, (size_t) g.n_embd * 4,
                      cudaMemcpyDeviceToDevice));
        bytes += (size_t) (g.n_expert + 1) * g.n_embd * 4;
        // the routed experts: [gate | up | down] per expert, the native expert layout
        size_t sg = 0, su = 0, sd = 0;
        const strata::TensorInfo* tg = find(L(l, "ffn_gate_exps.weight"), sg);
        const strata::TensorInfo* tu = find(L(l, "ffn_up_exps.weight"), su);
        const strata::TensorInfo* td = find(L(l, "ffn_down_exps.weight"), sd);
        if (tg->type != tu->type) {
            err = L(l, "ffn_gate_exps / ffn_up_exps differ in type");
            return false;
        }
        if (!K::native_expert_supported((int) tg->type, (int) td->type, g.n_embd, g.n_ff)) {
            err = L(l, "experts are ") + tg->type_name() + "/" + td->type_name() + ", which the native expert kernels " +
                  "do not take (build with -DSTRATA_Q6K_EXPERTS=ON for Q6_K)";
            return false;
        }
        y.L = K::native_expert_layout((int) tg->type, (int) td->type, g.n_embd, g.n_ff);
        const size_t gsz = (size_t) g.n_ff * y.L.gu_row, dsz = (size_t) g.n_embd * y.L.d_row;
        // a stride in whole blocks of both parts' types (MMQ steps over the experts by blocks), 16-byte aligned
        const size_t al = lcm_sz(lcm_sz(block_bytes(y.L.gu_type), block_bytes(y.L.d_type)), 16);
        y.stride = (y.L.bytes + al - 1) / al * al;
        y.src_g = gm.shard(sg).tensor_data(*tg);
        y.src_u = gm.shard(su).tensor_data(*tu);
        y.src_d = gm.shard(sd).tensor_data(*td);
        y.src_gsz = gsz;
        y.src_dsz = dsz;
    }
    if (m.pipeline) {
        const int last_dev = m.last_device();
        CK(cudaSetDevice(last_dev));
    }
    if (m.has_mtp) {
        const int64_t l = g.n_layers;
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));
        m.mtp_enorm = f32(L(l, "nextn.enorm.weight"));
        m.mtp_hnorm = f32(L(l, "nextn.hnorm.weight"));
        m.mtp_shnorm = f32(L(l, "nextn.shared_head_norm.weight"));
    }
    m.out_norm = f32("output_norm.weight");
    if (head_devs.size() >= 2 && !m.has_mtp) {
        size_t hs = 0;
        const strata::TensorInfo* ht = find("output.weight", hs);
        Mat base;
        base.type = (int) ht->type;
        base.n_in = (int) ht->shape[0];
        const int n_out = (int) ht->shape[1];
        if (!K::native_mmvq_supported(base.type) || base.n_in != (int) g.n_embd) {
            err = "output.weight is not a native MMVQ matrix of n_embd inputs";
            return false;
        }
        const int be = 0, bb = 0;
        (void) be; (void) bb;
        const size_t rb = row_bytes(base.type, base.n_in);
        if (!rb) { err = "output.weight row size unknown"; return false; }
        const uint8_t* src = gm.shard(hs).tensor_data(*ht);
        const int nd = (int) head_devs.size();
        int row0 = 0;
        for (int i = 0; i < nd; ++i) {
            const int rows = n_out / nd + (i < n_out % nd ? 1 : 0);
            if (rows <= 0) continue;
            const int dev = head_devs[(size_t) i];
            CK(cudaSetDevice(dev));
            uint8_t* d = nullptr;
            CK(cudaMalloc((void**) &d, (size_t) rows * rb));
            CK(cudaMemcpy(d, src + (size_t) row0 * rb, (size_t) rows * rb, cudaMemcpyHostToDevice));
            if (base.type == 8 && K::native_q8_0_packed_enabled() && K::native_q8_0_packed_eligible(base.n_in, rows)) {
                const size_t nb = (size_t) rows * rb;
                std::vector<uint8_t> packed(nb);
                K::native_q8_0_pack_host(src + (size_t) row0 * rb, packed.data(), base.n_in, rows);
                uint8_t* pd = nullptr;
                CK(cudaMalloc((void**) &pd, nb));
                CK(cudaMemcpy(pd, packed.data(), nb, cudaMemcpyHostToDevice));
                K::native_q8_0_packed_register(d, pd, base.n_in, rows);
            }
            CK(cudaSetDevice(0));
            Model::HeadPart hp;
            hp.w = base;
            hp.w.d = d;
            hp.w.n_out = rows;
            hp.row0 = row0;
            hp.rows = rows;
            m.head_parts.push_back(hp);
            row0 += rows;
            bytes += (size_t) rows * rb;
        }
        m.head_devs = head_devs;
        m.head = m.head_parts[0].w;
    } else {
        m.head = mat("output.weight");
    }
    if (m.pipeline) CK(cudaSetDevice(m.stage_devices.front()));
    {
        size_t s = 0;
        const strata::TensorInfo* t = find("token_embd.weight", s);
        m.embd_type = (int) t->type;
        m.embd_row = row_bytes(m.embd_type, (int64_t) t->shape[0]);
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        m.embd = d;
        bytes += nb;
    }
    if (m.pipeline) CK(cudaSetDevice(0));
    std::fprintf(stderr, "strata-q36: %s: %zu tensors (layout checked), %.2f GiB on the GPU in %.1f s (the routed "
                 "experts are placed after the engine's buffers)\n", path.c_str(), checked, (double) bytes / (1 << 30),
                 ms_since(t0) / 1000.0);
    return true;
}

/// Expert e of layer L as its native blob [gate | up | down] (L.L.bytes) at dst (host memory).
void expert_blob(const Layer& L, int64_t e, uint8_t* dst) {
    std::memcpy(dst, L.src_g + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.up_off, L.src_u + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.down_off, L.src_d + (size_t) e * L.src_dsz, L.src_dsz);
}

// ------------------------------------------------------------------------------------------------ the engine
float* dalloc(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc(&p, n * 4));
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
template <class T> T* dalloc_t(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

/// A picture in a prompt: its first cell, its rows, and the hash the conversation cache compares it by.
struct ImgKey {
    int64_t cell = 0, n = 0;
    uint64_t hash = 0;
    bool operator==(const ImgKey& o) const { return cell == o.cell && n == o.n && hash == o.hash; }
};

struct Engine {
    const Model* m = nullptr;
    // ---- --layer-pipeline: per-stage device view.  The Engine's scratch members below are the ACTIVE stage's; switching
    // stages (use_stage) saves them into stage_views[active] and loads the target's, after cudaSetDevice.  Session / KV
    // metadata (sess, kv_pages, page ids) stay shared in this one Engine; per-layer state pointers live on their stage's
    // device and per-stage page-table / stream fields live in the view.
    struct StageView {
        int device = 0;
        cudaStream_t st = nullptr;
        strata::prefill::Gemm* gemm = nullptr;
        cublasHandle_t blas = nullptr;
        MMQ::Context* mctx = nullptr;
        float *x=nullptr,*h=nullptr,*y=nullptr,*qkv=nullptr,*hc=nullptr,*z=nullptr,*alpha=nullptr,*beta=nullptr,
            *gdn_y=nullptr,*qg=nullptr,*kx=nullptr,*vx=nullptr,*q=nullptr,*gate=nullptr,*att=nullptr,*logits_r=nullptr,
            *eparts=nullptr,*moe_out=nullptr,*sg=nullptr,*su=nullptr,*shh=nullptr,*sy=nullptr,*sgate=nullptr,*ewts=nullptr,
            *logits=nullptr;
        float* hmain = nullptr;
        void *q8=nullptr, *xq=nullptr, *escr=nullptr;
        int32_t *ids=nullptr, *grp_start=nullptr, *n_groups=nullptr, *ent_dst=nullptr, *ent_tok=nullptr, *tok=nullptr,
            *pos0=nullptr, *pick=nullptr;
        unsigned long long* grp_ptr = nullptr;
        float *pacc=nullptr, *pm=nullptr, *pl=nullptr, *amv=nullptr;
        int32_t* ami = nullptr;
        float *att_s=nullptr, *sk_part=nullptr;
        __half *att_p16=nullptr, *k16=nullptr, *v16=nullptr, *q16=nullptr;
        __half* x16 = nullptr;
        void *i8x=nullptr;
        void *f_scr=nullptr, *f_xq=nullptr, *f_ha=nullptr;
        int32_t *f_slot=nullptr, *f_src=nullptr;
        int32_t *rcnt=nullptr, *rcur=nullptr, *rbounds=nullptr, *rmax=nullptr, *ident=nullptr, *rinv=nullptr;
        void *mq_x=nullptr, *mq_hq=nullptr;
        float *mq_gu=nullptr, *mq_h=nullptr;
        void** d_kv_ptrs = nullptr;
        int32_t* d_page_tabs = nullptr;
        std::vector<size_t> kv_koff, kv_voff, kv_ksoff, kv_vsoff;
        size_t kv_page_bytes = 0;
        float **d_conv_tab = nullptr, **d_S_tab = nullptr;
        int32_t *d_rcell=nullptr, *d_rslot=nullptr, *d_rdelta=nullptr, *d_gslot=nullptr, *d_grow0=nullptr, *d_gcnt=nullptr;
        int32_t* d_mtab = nullptr;
        const int32_t* mtab_now = nullptr;
        int32_t* d_delta = nullptr;
        float* d_img = nullptr;
        size_t img_cap = 0;
        int32_t* d_map = nullptr;
        bool map_on = false;
        bool xq_ready = false, xq_post = false, grouped_by_route = false;
        bool rows_mode = false;
        int rows_G = 0;
        float* vbuf = nullptr;
        void* vq = nullptr;
        float *vx_ = nullptr, *vh_ = nullptr;
    };
    std::vector<StageView> stage_views;
    int active_stage = 0;
    bool pipeline = false;
    int n_stages = 1;
    std::vector<std::unique_ptr<strata::prefill::Gemm>> gemm_owners;
    std::vector<std::unique_ptr<MMQ::Context>> mctx_owners;
    // pipeline chunk scheduler: pinned rings (depth kPipeDepth) and boundary events
    static constexpr int kPipeDepth = 3;
    static constexpr int kPipeStages = 4;   // max supported stages for the event table
    std::vector<float*> pipe_hidden_pin;   // [n_stages * kPipeDepth]
    std::vector<int32_t*> pipe_tok_pin;    // [kPipeDepth]
    std::vector<int32_t*> pipe_pos_pin;    // [n_stages * kPipeDepth]
    std::vector<int32_t*> pipe_pgt_pin;    // unused
    std::vector<int32_t*> pipe_map_pin;    // [kPipeDepth] (tmax ints)
    cudaEvent_t pipe_ev_out[kPipeStages][kPipeDepth] = {};
    cudaEvent_t pipe_ev_done[kPipeDepth] = {};
    int pipe_depth = kPipeDepth;
    std::vector<float*> pipe_hidden_dev_scratch;   // unused
    struct PipeEGraph {
        cudaGraphExec_t g1 = nullptr;                 // per-session decode graph for this stage
        std::map<int, cudaGraphExec_t> row;           // row-window graphs of this stage (by key)
    };
    std::vector<std::vector<PipeEGraph>> pgraph;      // [n_stages][n_sess]
    cudaStream_t st = nullptr;
    int ctx = 32768, tmax = 512;
    int64_t pos = 0;   // cells holding a processed token
    // activations [tmax][...]
    float *x, *h, *y, *qkv, *hc, *z, *alpha, *beta, *gdn_y, *qg, *kx, *vx, *q, *gate, *att, *logits_r, *eparts, *moe_out,
        *sg, *su, *shh, *sy, *sgate, *ewts, *logits;
    float* hmain = nullptr;   // [tmax][N] the main model's final normed hidden of each row (the MTP seeds)
    float* hlast = nullptr;   // [N] that of the last processed position (zeros before the first): the current session's
    void *q8, *xq, *escr;
    int32_t *ids, *grp_start, *n_groups, *ent_dst, *ent_tok, *tok, *pos0, *pick;
    int32_t* hpin = nullptr;   // pinned staging: [0] decode token, [1] position, [2..9] picks, [10] max rows, [16..] tokens
    unsigned long long* grp_ptr;
    float *pacc, *pm, *pl, *amv;
    int32_t* ami;
    int n_chunk = 0, att_rows = 0;   // attention partials: att_rows query rows x n_chunk chunks
    std::vector<float*> conv, S, kc, vc;   // per layer; the MTP block's K / V at index n_layers: the CURRENT session's (select)
    // verify windows (T <= kVerify): the GDN inputs of every row per layer, kept for the commit
    // rows per decode window / batch slots: follows the build's STRATA_WINDOW_MAX_T (8, 12 or 16;
    // build with -DSTRATA_WINDOW_MAX_T=16 for --batch 16; must match the kernels' STRATA_VERIFY_MAX_T).
    static constexpr int kVerify = strata::kernels::kWindowMaxT;
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;
    // the MTP block (when loaded)
    float *mtp_cat = nullptr, *hmtp = nullptr, *logits_m = nullptr;
    int32_t *tok_m = nullptr, *pos0_m = nullptr, *pick_m = nullptr;
    // graphs: [0] the decode step, [T] a verify window of T rows, mtp1 the MTP draft step
    // (the graphs hold the current session's state pointers as kernel arguments: one set per session)
    struct GSet {
        cudaGraphExec_t g1 = nullptr, gv[kVerify + 1] = {}, gm1 = nullptr;
    };
    std::vector<GSet> gsets;
    GSet& gs() { return gsets[(size_t) cur]; }
    strata::prefill::Gemm* gemm = nullptr;
    cublasHandle_t blas = nullptr;
    float* att_s = nullptr;            // the prompt attention's scores / probabilities, kAttScoreFloats floats
    static constexpr int kSplitK = 16;
    float* sk_part = nullptr;          // the split-K partials of the F32 projections: [kSplitK][tmax][<= 257]
    __half* att_p16 = nullptr;         // the probabilities in FP16 (kAttScoreFloats halves)
    __half *k16 = nullptr, *v16 = nullptr, *q16 = nullptr;   // the prompt attention's FP16 operands
    size_t kAttScoreFloats = (size_t) 64 << 20;   // 256 MB (16 M floats when the experts' fit is close)
    // the prompt's experts on Strata's fused int8 kernels (moe_fused_iq_q36.cu, CUDA): per layer (fused_on), the rest on MMQ
    // where it has a tile, else the native grouped kernels.  use_pf: every layer's prompt chunks have one of the two, so the
    // hybrid mode streams each layer's experts for a chunk (the strategy MMQ had alone before)
    std::vector<char> fused_on;   // by state index (the MTP block last)
    // our int8 expert kernels (native_expert_i8) for the layers neither the fused kernels nor MMQ take (q36_layer_route, include/strata/kernels/q36_prompt_route.hpp): the layer's
    // rows are quantized once, the groups come from group_entries, the output is the grouped kernels' (eparts by entry); a chunk with few rows per expert takes the grouped kernels
    std::vector<char> i8_on;      // by state index
    size_t n_i8 = 0;
    int i8_few = 0;               // native_expert_i8_few_rows_limit()
    void* i8x = nullptr;          // the activation image native_expert_i8 reads (native_expert_i8_quantize)
    bool use_pf = false;
    void* f_scr = nullptr;        // the grouping tables (fused::group_bytes)
    void *f_xq = nullptr, *f_ha = nullptr;   // the layer's input and H in the kernels' int8 form (fused::act_bytes)
    int32_t *f_slot = nullptr, *f_src = nullptr;
    // the prompt's MMQ experts
    bool use_mmq = false;
    MMQ::Context* mctx = nullptr;
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    void *mq_x = nullptr, *mq_hq = nullptr;
    float *mq_gu = nullptr, *mq_h = nullptr;
    __half* x16 = nullptr;
    bool use_graph = true;
    int mtp_d = 0;   // MTP drafts per speculative step (0: none; greedy requests only)

    // ---- sessions: the conversation states.  One for a single-request engine; --batch N keeps N, each with its own
    // recurrent state and KV cache, so N requests run at once: their rows share one decode window (forward_rows).  The
    // members conv / S / kc / vc / pos / hlast above are the CURRENT session's (select() swaps them).
    struct Sess {
        std::vector<float*> conv, S;
        float* hlast = nullptr;
        int64_t pos = 0;
        int32_t rdelta = 0;                 // rotary offset of the text after the last picture (see k_attn_prep)
        std::vector<int32_t> live;          // the tokens whose state it holds (cell i = live[i])
        std::vector<ImgKey> imgs;           // the pictures among them
        std::vector<int> kv_page;           // page id per 256-cell block (-1: not allocated)
        std::vector<void*> conv_h, S_h;     // pinned host copies of the GDN states (--offload-idle)
        bool state_host = false;            // the GDN conv / S states are currently parked in host memory
        bool active = false;                // a batch slot is decoding in it
        uint64_t used = 0;                  // when it was last used (the LRU pick)
    };
    std::vector<Sess> sess;
    // ---- paged KV cache: each page holds 256 cells of every attention layer's K and V.  Sessions reference pages
    // through per-session page tables (device d_page_tabs); full prefix blocks are shared on copy_session (SharedKV)
    // and reference-counted; idle private pages can be parked in pinned host memory (--offload-idle).
    struct KvPage {
        std::vector<uint8_t*> dev;          // per stage (pipeline: n_stages; else 1)
        std::vector<uint8_t*> host;         // pinned host copy while offloaded
        int refs = 0;
    };
    std::vector<KvPage> kv_pages;
    std::vector<int> kv_free;
    void** d_kv_ptrs = nullptr;             // device [max_pages]: page base pointers
    int32_t* d_page_tabs = nullptr;         // device [n_sess][page_blocks]
    int page_blocks = 0, max_pages = 0;
    std::vector<size_t> kv_koff, kv_voff;   // per state index: K / V byte offset inside a page
    std::vector<size_t> kv_ksoff, kv_vsoff; // INT8 KV: per state index K / V scale offsets
    size_t kv_page_bytes = 0;
    bool kv_fp16 = false;
    bool kv_q8 = false;
    bool offload_idle = false;
    struct HeadDev {
        int device = 0, row0 = 0, rows = 0;
        cudaStream_t stream = nullptr;
        void* q8_dev = nullptr;
        float* logits = nullptr;
        float* max_v = nullptr;
        int32_t* max_i = nullptr;
        float* max_v_h = nullptr;
        int32_t* max_i_h = nullptr;
        Mat w;
    };
    std::vector<HeadDev> head_devs;
    bool head_inited = false, head_fail = false;
    void* head_q8_host = nullptr;
    size_t head_q8_host_bytes = 0;
    int32_t* head_pick_host = nullptr;
    int head_max_rows = 0;
    int kv_pages_arg = 0;
    // ---- dense multi-GPU split (--dense-split): the dense matrices' output-row slices live on m->dense_devs (the
    // first slice on GPU0, the others on the peer cards).  Each peer has its own input image, output buffer and stream;
    // the partial outputs come back through pinned host slots and are scattered into the GPU0 full output with 2D copies.
    struct DensePeer {
        int device = -1;
        cudaStream_t stream = nullptr;
        void* q8_in = nullptr;
        __half* x16_in = nullptr;
        float* part = nullptr;
        // shared expert run whole on this peer card (dense_shared_dev): local scratch buffers
        void* sh_q8 = nullptr;
        void* sh_x16 = nullptr;
        void* sh_hq = nullptr;
        float *sh_g = nullptr, *sh_u = nullptr, *sh_h = nullptr, *sh_sy = nullptr;
        std::unique_ptr<strata::prefill::Gemm> gemm;
        struct Slot {
            void* host = nullptr;
            cudaEvent_t ready = nullptr, free = nullptr;
        };
        std::vector<Slot> slots;
        int slot_next = 0;
        int max_rows = 0;
        uint64_t staged_gen = 0;
    };
    std::vector<DensePeer> dense_peers;
    bool dense_mode = false;
    uint64_t dense_gen = 1, dense_pub_gen = 0;
    size_t dense_pub_bytes = 0;
    bool dense_pub_q8 = true;
    void* dense_in_host = nullptr;
    size_t dense_in_bytes = 0;
    float* dense_part0 = nullptr;
    size_t dense_part0_bytes = 0;
    int dense0_rows = 0;
    cudaEvent_t dense_ev_in = nullptr;
    int dense_shared_pi = -1;
    void* sh_in_host = nullptr;
    size_t sh_in_bytes = 0;
    float* sh_out_host = nullptr;
    cudaEvent_t sh_ev_in = nullptr, sh_ready = nullptr, sh_out_free = nullptr;
    static constexpr int kDenseSlots = 4;
    int kv_type() const { return kv_q8 ? KV_I8 : (kv_fp16 ? KV_F16 : KV_F32); }
    size_t kv_elem_bytes() const { return kv_fp16 ? 2 : 4; }
    size_t kv_bytes_per_cell(size_t n_attn) const {
        const auto& g = m->g;
        const size_t hkv = (size_t) g.n_head_kv, hd = (size_t) g.head_dim;
        const size_t per_layer = kv_q8 ? 2 * (hkv * hd + hkv * 4) : (2 * hkv * hd * kv_elem_bytes());
        return per_layer * n_attn;
    }
    int n_sess = 1, cur = 0;
    bool advertise_batch = false;   // --batch: advertise batch slots to the server; --sessions is single-request multi-cache
    uint64_t use_clock = 0;
    // device tables for batch rows: per state index (layer, then the MTP block) the session pointers
    float **d_conv_tab = nullptr, **d_S_tab = nullptr, **d_kc_tab = nullptr, **d_vc_tab = nullptr;
    int32_t *d_rcell = nullptr, *d_rslot = nullptr, *d_rdelta = nullptr;   // [kVerify] the rows' cell / session / rotary offset
    // the GDN layers run a slot's rows in sequence: per group (a slot) its session, its first row and its row count
    int32_t *d_gslot = nullptr, *d_grow0 = nullptr, *d_gcnt = nullptr;
    int rows_G = 0;                                                        // groups of the rows being run
    int32_t* hrow = nullptr;                                                // pinned staging for the rows
    // hrow layout: 8 sections of kVerify int32 (tokens | cells | slots | deltas | picks | gslot | grow0 | gcnt)
    static constexpr int kRowStride = kVerify;
    int32_t* hrow_tok()   { return hrow + 0 * kRowStride; }
    int32_t* hrow_cell()  { return hrow + 1 * kRowStride; }
    int32_t* hrow_slot()  { return hrow + 2 * kRowStride; }
    int32_t* hrow_delta() { return hrow + 3 * kRowStride; }
    int32_t* hrow_pick()  { return hrow + 4 * kRowStride; }
    int32_t* hrow_gslot() { return hrow + 5 * kRowStride; }
    int32_t* hrow_grow0() { return hrow + 6 * kRowStride; }
    int32_t* hrow_gcnt()  { return hrow + 7 * kRowStride; }
    bool rows_mode = false;                                                 // layer(): the rows are sessions' (not consecutive cells)
    bool bmtp = false;                                                      // --batch-mtp: batch windows verify MTP proposals
    int64_t rows_pmax = 0;                                                  // (eager) the highest cell of the rows
    // pictures (--vision): the request's rows replace the embeddings of its <|image_pad|> cells; M-RoPE
    bool vision = false;
    int32_t* d_mtab = nullptr;          // [ctx][3] t, h, w of the current request's prompt cells (vision)
    const int32_t* mtab_now = nullptr;  // set for a forward over prompt cells that need it, else null
    int32_t* d_delta = nullptr;         // device scalar: the current session's rotary offset (decode graphs read it)
    float* d_img = nullptr;             // the request's picture rows [n][N]
    size_t img_cap = 0;                 // floats
    int32_t* d_map = nullptr;           // [tmax] a chunk's row -> picture row (or -1)
    int32_t* h_map = nullptr;           // pinned
    bool map_on = false;                // this forward's embeddings take picture rows
    std::vector<int32_t> img_map;       // the request's cell -> picture row (-1: text)
    int64_t img_prompt_cells = 0;       // the request's prompt length: cells below it use the table

    // ---- the hybrid mode (Model::hybrid): per state index (the layers, then the MTP block) the slot tables; a
    // batch of up to hybrid_t rows runs its VRAM-resident experts on the GPU and the others on the CPU pool, side by
    // side; a bigger prompt chunk streams each layer's experts into a staging buffer for MMQ (two, double-buffered)
    struct Hy {
        std::vector<int> slot_of, exp_in_slot;
        std::vector<double> score;   // routing counts, halved at each rebalance
        int32_t* slot_of_d = nullptr;
#if defined(STRATA_Q36_CPU_POOL)
        strata::kernels::cpu::NativeFmt fmt;
#endif
    };
    std::vector<Hy> hy;
    // --peer-device N: routed experts on a second CUDA card (Q8_0 etc. that overflow one card).  Mirrors the
    // upstream qwen35 peer-expert tier: an expert arena on the peer card and per-layer slot tables; the batch
    // (rows) path computes the peer's entries on that card, writing rows straight into the pinned cpu_out buffer.
    struct PeerTier {
        int device = -1;
        int slots = 0;
        int64_t resident = 0;
        uint8_t* arena = nullptr;
        size_t bytes = 0;
        std::vector<size_t> off, stride;
        std::vector<std::vector<int>> slot_of, exp_in_slot;
        bool has(int li, int64_t e) const {
            return li >= 0 && (size_t) li < slot_of.size() && e >= 0 && (size_t) e < slot_of[(size_t) li].size() &&
                   slot_of[(size_t) li][(size_t) e] >= 0;
        }
        const uint8_t* slot_ptr(int li, int64_t e) const {
            if (!has(li, e)) return nullptr;
            const size_t s = (size_t) slot_of[(size_t) li][(size_t) e];
            return arena + off[(size_t) li] + s * stride[(size_t) li];
        }
        cudaStream_t comp = nullptr;          // peer card stream
        cudaStream_t cpy = nullptr;           // card 0 copy stream for xq staging (no P2P on GeForce)
        cudaEvent_t ev_xq = nullptr, ev_done = nullptr, ev_xq_staged = nullptr;
        void* xq = nullptr;
        size_t xq_bytes = 0;
        void* xq_stage = nullptr;
        void* escr = nullptr;
        size_t escr_bytes = 0;
        void* tab = nullptr;
        void* tab_h = nullptr;
        size_t off_ng = 0, off_gs = 0, off_ed = 0, off_et = 0, off_gp = 0, tab_bytes = 0;
        int64_t cap_ent = 0, cap_groups = 0;
        int64_t entries = 0, launches = 0;
        bool xq_peer_copy = true;
    };
    std::vector<PeerTier> peers;
    std::vector<int> peer_devices, peer_slots_arg;
    int peer_reserve_mib = 600;
    struct PeerRunner {
        Engine* E = nullptr;
        int pidx = 0;
        std::atomic<int> state{0};   // 0 idle, 1 job pending, 2 launched, 3 quit
        std::atomic<size_t> li{0};
        std::atomic<int> T{0};
        std::atomic<int> last_n{0};
        std::thread thread;
    };
    std::vector<std::unique_ptr<PeerRunner>> peer_runners;
#define ENGINE_VIEW_FIELDS(X) \
        X(x) X(h) X(y) X(qkv) X(hc) X(z) X(alpha) X(beta) X(gdn_y) X(qg) X(kx) X(vx) X(q) X(gate) X(att) \
        X(logits_r) X(eparts) X(moe_out) X(sg) X(su) X(shh) X(sy) X(sgate) X(ewts) X(logits) X(hmain) \
        X(q8) X(xq) X(escr) X(ids) X(grp_start) X(n_groups) X(ent_dst) X(ent_tok) X(tok) X(pos0) X(pick) X(grp_ptr) \
        X(pacc) X(pm) X(pl) X(amv) X(ami) X(att_s) X(sk_part) X(att_p16) X(k16) X(v16) X(q16) X(x16) \
        X(i8x) X(f_scr) X(f_xq) X(f_ha) X(f_slot) X(f_src) X(rcnt) X(rcur) X(rbounds) X(rmax) X(ident) X(rinv) \
        X(mq_x) X(mq_hq) X(mq_gu) X(mq_h) X(d_kv_ptrs) X(d_page_tabs) X(d_conv_tab) X(d_S_tab) \
        X(d_rcell) X(d_rslot) X(d_rdelta) X(d_gslot) X(d_grow0) X(d_gcnt) X(d_mtab) X(mtab_now) X(d_delta) \
        X(d_img) X(img_cap) X(d_map) X(map_on) X(xq_ready) X(xq_post) X(grouped_by_route) X(rows_mode) X(rows_G) \
        X(vbuf) X(vq) X(vx_) X(vh_)
    void capture_view(StageView& v) {
#define X(name) v.name = name;
        ENGINE_VIEW_FIELDS(X)
#undef X
        v.device = active_stage < (int) stage_views.size() ? stage_views[(size_t) active_stage].device : 0;
        v.st = st;
        v.gemm = gemm;
        v.blas = blas;
        v.mctx = mctx;
        v.kv_koff = kv_koff; v.kv_voff = kv_voff; v.kv_ksoff = kv_ksoff; v.kv_vsoff = kv_vsoff;
        v.kv_page_bytes = kv_page_bytes;
    }
    void apply_view(const StageView& v) {
#define X(name) name = v.name;
        ENGINE_VIEW_FIELDS(X)
#undef X
        st = v.st;
        gemm = v.gemm;
        blas = v.blas;
        mctx = v.mctx;
        kv_koff = v.kv_koff; kv_voff = v.kv_voff; kv_ksoff = v.kv_ksoff; kv_vsoff = v.kv_vsoff;
        kv_page_bytes = v.kv_page_bytes;
    }
#undef ENGINE_VIEW_FIELDS
    void use_stage(int s) {
        if (!pipeline || stage_views.empty()) {
            CK(cudaSetDevice(0));
            return;
        }
        if (s != active_stage) {
            capture_view(stage_views[(size_t) active_stage]);
            apply_view(stage_views[(size_t) s]);
            active_stage = s;
        }
        CK(cudaSetDevice(stage_views[(size_t) s].device));
    }
    int layer_device(int l) const {
        return (m && m->pipeline && l >= 0 && l < (int) m->layers.size()) ? m->layers[(size_t) l].device : 0;
    }
    int stage_device(int s) const {
        if (m && m->pipeline && s >= 0 && s < m->n_stages) return m->stage_devices[(size_t) s];
        return 0;
    }
    /// Lazy CUDA-graph capture/launch of one stage's layer body on its own stream.
    template <class F>
    void pipe_graph_exec(cudaGraphExec_t& gx, cudaStream_t stream, F body) {
        if (!use_graph) { body(); return; }
        if (!gx) {
            CK(cudaStreamSynchronize(stream));
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            body();
            CK(cudaStreamEndCapture(stream, &graph));
            CK(cudaGraphInstantiate(&gx, graph, 0));
            CK(cudaGraphDestroy(graph));
        }
        CK(cudaGraphLaunch(gx, stream));
    }
    void invalidate_pipe_g1(int slot) {
        if (!pipeline || pgraph.empty()) return;
        for (int stg = 0; stg < n_stages && stg < (int) pgraph.size(); ++stg) {
            auto& v = pgraph[(size_t) stg];
            if (slot < 0 || slot >= (int) v.size()) continue;
            if (v[(size_t) slot].g1) {
                CK(cudaSetDevice(stage_device(stg)));
                CK(cudaGraphExecDestroy(v[(size_t) slot].g1));
                v[(size_t) slot].g1 = nullptr;
            }
        }
        CK(cudaSetDevice(stage_device(active_stage)));
    }
    /// Synchronize every stage's stream (pipeline) or the single stream.
    void sync_stages() {
        if (!pipeline || stage_views.empty()) { CK(cudaStreamSynchronize(st)); return; }
        for (int s = 0; s < n_stages; ++s) {
            CK(cudaSetDevice(stage_device(s)));
            CK(cudaStreamSynchronize(stage_views[(size_t) s].st));
        }
        CK(cudaSetDevice(stage_device(active_stage)));
    }

    ~Engine() {
        for (auto& R : peer_runners) {
            if (!R) continue;
            R->state.store(3, std::memory_order_release);
            if (R->thread.joinable()) R->thread.join();
        }
        for (DensePeer& dp : dense_peers) {
            if (dp.device > 0 && cudaSetDevice(dp.device) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            dp.gemm.reset();
            for (auto& sl : dp.slots) {
                if (sl.ready) (void) cudaEventDestroy(sl.ready);
                if (sl.free) (void) cudaEventDestroy(sl.free);
                if (sl.host) (void) cudaFreeHost(sl.host);
            }
            if (dp.stream) (void) cudaStreamDestroy(dp.stream);
            if (dp.part) (void) cudaFree(dp.part);
            if (dp.q8_in) (void) cudaFree(dp.q8_in);
            if (dp.x16_in) (void) cudaFree(dp.x16_in);
            if (dp.device > 0) (void) cudaSetDevice(0);
        }
    }
    std::vector<std::vector<int8_t>> peer_owner;   // [layer][expert] -> peer tier index (-1: none); built after placement
    bool peer_has(int li, int x) const {
        for (const PeerTier& P : peers)
            if (P.comp != nullptr && P.has(li, x)) return true;
        return false;
    }
    std::vector<int8_t> h_kind;
    std::vector<int> peer_ent;
    // Shared prefill/decode expert-input prefetch: xq is staged once for all peer tiers on a card-0 copy stream,
    // and h_h (CPU tail input) is copied on its own stream in parallel with the GPU0 expert kernel.
    cudaStream_t xq_cpy = nullptr, h_cpy = nullptr;
    cudaEvent_t ev_xq_ready = nullptr, ev_xq_staged = nullptr, ev_h_ready = nullptr, ev_h_staged = nullptr;
    void* xq_stage_shared = nullptr;
    int hybrid_t = 32;
    int cpu_assist_pct = 0, cpu_assist_min_rows = 4;   // route a slice of peer-owned entries to the CPU pool for T>=min_rows
    bool main_hybrid = false;   // some main layer is hybrid (else only the MTP block is: the decode graph stays)
    bool peer_all_covered = false;   // GPU0 slots + peer slots cover every main-layer expert (CPU pool idle)
    bool mtp_graph = true;      // the MTP draft step may be a graph (not when its layer is hybrid)
    /// state index li's layer runs hybrid (its experts not all in VRAM)
    bool lhy(size_t li) const {
        if (!m->hybrid) return false;
        const Layer& L = li < m->layers.size() ? m->layers[li] : m->mtp;
        return L.n_slots < (int) m->g.n_expert;
    }
#if defined(STRATA_Q36_CPU_POOL)
    std::unique_ptr<strata::kernels::cpu::ExpertPool> pool;
    std::vector<strata::kernels::cpu::ExpertJobMulti> jobs;
#endif
    float *h_h = nullptr, *cpu_out = nullptr, *ecpu = nullptr;
    int32_t *h_ids = nullptr, *h_miss = nullptr, *d_miss = nullptr, *h_cnt = nullptr;
    uint8_t* acts = nullptr;   // per token: its quantized activation (kNativeActBytes)
    cudaEvent_t ev_route = nullptr;
    uint8_t* stage[2] = {};
    cudaStream_t cst = nullptr;
    cudaEvent_t ev_copy[2] = {}, ev_used[2] = {};
    std::vector<int> stream_seq;   // the state indices a streamed forward visits, in order
    int stream_pos = 0;
    long long hy_cpu = 0, hy_gpu = 0, hy_swaps = 0;   // entries computed on the CPU / GPU, slot replacements
    double hy_cpu_ms = 0;
    bool prof_on = false;
    double prof_route_wait_ms = 0, prof_peer_build_ms = 0, prof_peer_wait_ms = 0, prof_merge_ms = 0, prof_gpu_func_ms = 0;
    long long prof_layers = 0;
    // decode / verify rows: their routing is counted once the rows are kept (commit), so a verify window's rejected
    // drafts never move the slots; the slots follow the counts at every kRebalanceEvery-th position exactly (a
    // window never steps over one), so plain and speculative decoding see the same slot tables at every position
    static constexpr int kRebalanceEvery = 32;
    bool rows_deferred = false;          // set while a decode step or a verify window runs
    std::vector<std::vector<int32_t>> row_ids;   // [main layer][row * top_k + k] of the last such call
    void count_rows(int n) {
        const int Kp = (int) m->top_k;
        for (size_t li = 0; li < row_ids.size() && li < hy.size(); ++li)
            if (!row_ids[li].empty())
                for (int e = 0; e < n * Kp; ++e) hy[li].score[(size_t) row_ids[li][(size_t) e]] += 1.0;
    }
    void after_rows(int n) {   // a decode step / verify window kept n rows: count them, rebalance at the boundary
        if (!m->hybrid) return;
        count_rows(n);
        if (pos % kRebalanceEvery == 0) {
            CK(cudaStreamSynchronize(st));
            rebalance(8);
        }
    }

    void alloc_session(Sess& ss) const {
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels;
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const Layer& L = m->layers[l];
            if (L.attn) {
                ss.conv.push_back(nullptr);
                ss.S.push_back(nullptr);
            } else {
                if (m->pipeline) CK(cudaSetDevice(L.device));
                ss.conv.push_back(dalloc(C * (g.ssm_d_conv - 1)));
                ss.S.push_back(dalloc((size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size));
            }
        }
        if (m->has_mtp) {   // the MTP block's own state (its K / V live in the paged cache)
            ss.conv.push_back(nullptr);
            ss.S.push_back(nullptr);
        }
        ss.kv_page.assign((size_t) ((ctx + kPageCells - 1) / kPageCells), -1);
        if (m->pipeline) CK(cudaSetDevice(m->last_device()));
        ss.hlast = dalloc((size_t) g.n_embd);
        if (m->pipeline) CK(cudaSetDevice(prev));
    }

    /// The current session: `i`'s state, cache and position become the engine's (conv / S / kc / vc / pos / hlast).
    void select(int i) {
        if (i == cur) return;
        sess[(size_t) cur].pos = pos;
        cur = i;
        load_cur();
    }
    void load_cur() {
        Sess& ss = sess[(size_t) cur];
        conv = ss.conv; S = ss.S;
        hlast = ss.hlast;
        pos = ss.pos;
        ss.used = ++use_clock;
        set_delta(ss.rdelta);
    }
    /// The rotary offset the decode graphs read (a device scalar), for the current session.
    void set_delta(int32_t d) {
        sess[(size_t) cur].rdelta = d;
        if (pipeline) {
            for (int stg = 0; stg < n_stages; ++stg) {
                int32_t* dp = stage_views[(size_t) stg].d_delta;
                if (!dp) continue;
                CK(cudaSetDevice(stage_views[(size_t) stg].device));
                CK(cudaMemcpyAsync(dp, &d, 4, cudaMemcpyHostToDevice, stage_views[(size_t) stg].st));
                CK(cudaStreamSynchronize(stage_views[(size_t) stg].st));
            }
            CK(cudaSetDevice(stage_device(active_stage)));
            return;
        }
        if (!d_delta) return;
        hpin[60] = d;
        CK(cudaMemcpyAsync(d_delta, hpin + 60, 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));   // (the pinned word is reused)
    }

    // ---- paged KV helpers.  In --layer-pipeline a page is a set of per-stage segments (each stage holds the K/V of
    // its own attention layers, compact offsets); the page id, refcount and session page table stay shared.
    void kv_upload_page_row(int s, bool sync = false) {
        if (s < 0 || s >= n_sess) return;
        Sess& ss = sess[(size_t) s];
        if (pipeline) {
            for (int stg = 0; stg < n_stages; ++stg) {
                int32_t* tabs = stage_views[(size_t) stg].d_page_tabs;
                if (!tabs) continue;
                CK(cudaSetDevice(stage_views[(size_t) stg].device));
                void* dst = (uint8_t*) tabs + (size_t) s * page_blocks * 4;
                CK(cudaMemcpy(dst, ss.kv_page.data(), (size_t) page_blocks * 4, cudaMemcpyHostToDevice));
            }
            CK(cudaSetDevice(stage_device(active_stage)));
            (void) sync;
            return;
        }
        if (!d_page_tabs) return;
        void* dst = (uint8_t*) d_page_tabs + (size_t) s * page_blocks * 4;
        if (sync) CK(cudaMemcpy(dst, ss.kv_page.data(), (size_t) page_blocks * 4, cudaMemcpyHostToDevice));
        else CK(cudaMemcpyAsync(dst, ss.kv_page.data(), (size_t) page_blocks * 4, cudaMemcpyHostToDevice, st));
    }
    void kv_ptr_set(int pid) {
        if (pipeline) {
            for (int stg = 0; stg < n_stages; ++stg) {
                KvPage& pg = kv_pages[(size_t) pid];
                void* p = pg.dev.empty() ? nullptr : pg.dev[(size_t) stg];
                void** tbl = stage_views[(size_t) stg].d_kv_ptrs;
                if (!tbl) continue;
                CK(cudaSetDevice(stage_views[(size_t) stg].device));
                CK(cudaMemcpy(tbl + pid, &p, sizeof(void*), cudaMemcpyHostToDevice));
            }
            CK(cudaSetDevice(stage_device(active_stage)));
            return;
        }
        void* p = kv_pages[(size_t) pid].dev.empty() ? nullptr : kv_pages[(size_t) pid].dev[0];
        CK(cudaMemcpy(d_kv_ptrs + pid, &p, sizeof(void*), cudaMemcpyHostToDevice));
    }
    void kv_ensure_dev(int pid) {
        if (pid < 0 || pid >= (int) kv_pages.size()) return;
        KvPage& pg = kv_pages[(size_t) pid];
        if (pipeline) {
            for (int stg = 0; stg < n_stages; ++stg) {
                if (pg.dev[(size_t) stg]) continue;
                const int dev = stage_views[(size_t) stg].device;
                const size_t bytes = stage_views[(size_t) stg].kv_page_bytes;
                CK(cudaSetDevice(dev));
                CK(cudaMalloc((void**) &pg.dev[(size_t) stg], bytes));
                if (pg.host[(size_t) stg]) {
                    CK(cudaMemcpy(pg.dev[(size_t) stg], pg.host[(size_t) stg], bytes, cudaMemcpyHostToDevice));
                    CK(cudaFreeHost(pg.host[(size_t) stg]));
                    pg.host[(size_t) stg] = nullptr;
                }
            }
            CK(cudaSetDevice(stage_device(active_stage)));
            kv_ptr_set(pid);
            return;
        }
        if (pg.dev[0]) return;
        CK(cudaMalloc((void**) &pg.dev[0], kv_page_bytes));
        if (pg.host[0]) {
            CK(cudaMemcpy(pg.dev[0], pg.host[0], kv_page_bytes, cudaMemcpyHostToDevice));
            CK(cudaFreeHost(pg.host[0]));
            pg.host[0] = nullptr;
        }
        kv_ptr_set(pid);
    }
    int kv_take_page() {
        if (kv_free.empty()) return -1;
        const int pid = kv_free.back();
        kv_free.pop_back();
        KvPage& pg = kv_pages[(size_t) pid];
        pg.refs = 1;
        kv_ensure_dev(pid);
        return pid;
    }
    void kv_release_page(int pid) {
        if (pid < 0 || pid >= (int) kv_pages.size()) return;
        KvPage& pg = kv_pages[(size_t) pid];
        if (pg.refs > 0) --pg.refs;
        if (pg.refs == 0) {
            for (size_t i = 0; i < pg.host.size(); ++i)
                if (pg.host[i]) {
                    CK(cudaFreeHost(pg.host[i]));
                    pg.host[i] = nullptr;
                }
            kv_free.push_back(pid);
        }
    }
    void release_session_pages(int s) {
        if (s < 0 || s >= n_sess) return;
        Sess& ss = sess[(size_t) s];
        for (int& pid : ss.kv_page) {
            if (pid >= 0) kv_release_page(pid);
            pid = -1;
        }
        kv_upload_page_row(s, true);
    }
    /// Make sure the session has pages for cells [0, cells_needed) resident on the GPU.
    void ensure_session_pages(int s, int64_t cells_needed) {
        if (s < 0 || s >= n_sess) return;
        if (pipeline) sync_stages();
        ensure_session_state(s);
        Sess& ss = sess[(size_t) s];
        const int nb = (int) std::min<int64_t>((int64_t) page_blocks, (cells_needed + kPageCells - 1) / kPageCells);
        bool changed = false;
        for (int b = 0; b < nb; ++b) {
            if (ss.kv_page[(size_t) b] < 0) {
                if (kv_free.empty()) {
                    if (!evict_idle_pages(s)) {
                        std::fprintf(stderr, "strata-q36: paged KV pool exhausted (%d pages)\n", max_pages);
                        std::exit(1);
                    }
                }
                const int pid = kv_take_page();
                if (pid < 0) {
                    std::fprintf(stderr, "strata-q36: paged KV pool exhausted (%d pages)\n", max_pages);
                    std::exit(1);
                }
                ss.kv_page[(size_t) b] = pid;
                changed = true;
            } else {
                const int pid = ss.kv_page[(size_t) b];
                bool missing = false;
                if (pipeline) {
                    for (int stg = 0; stg < n_stages; ++stg)
                        if (!kv_pages[(size_t) pid].dev[(size_t) stg]) missing = true;
                } else {
                    missing = !kv_pages[(size_t) pid].dev[0];
                }
                if (missing) kv_ensure_dev(pid);
            }
        }
        if (changed) kv_upload_page_row(s, pipeline);
    }
    /// Update this session's conv / S pointers in the batch-row device tables (--batch).
    void sync_gdn_tables(int s) {
        if (n_sess <= 1) return;
        const size_t ns = sess[(size_t) s].conv.size();
        if (pipeline) {
            for (int stg = 0; stg < n_stages; ++stg) {
                float** ct = stage_views[(size_t) stg].d_conv_tab;
                float** stt = stage_views[(size_t) stg].d_S_tab;
                if (!ct || !stt) continue;
                CK(cudaSetDevice(stage_views[(size_t) stg].device));
                const int l0 = m->stage_l0[(size_t) stg], l1 = m->stage_l1[(size_t) stg];
                for (int li = l0; li < l1; ++li) {
                    float* c = sess[(size_t) s].conv[(size_t) li];
                    float* st = sess[(size_t) s].S[(size_t) li];
                    CK(cudaMemcpy(ct + (size_t) li * (size_t) n_sess + (size_t) s, &c, sizeof(float*),
                                  cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(stt + (size_t) li * (size_t) n_sess + (size_t) s, &st, sizeof(float*),
                                  cudaMemcpyHostToDevice));
                }
            }
            CK(cudaSetDevice(stage_device(active_stage)));
            return;
        }
        if (!d_conv_tab || !d_S_tab) return;
        for (size_t li = 0; li < ns; ++li) {
            float* c = sess[(size_t) s].conv[li];
            float* st = sess[(size_t) s].S[li];
            CK(cudaMemcpy(d_conv_tab + li * (size_t) n_sess + (size_t) s, &c, sizeof(float*),
                          cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_S_tab + li * (size_t) n_sess + (size_t) s, &st, sizeof(float*),
                          cudaMemcpyHostToDevice));
        }
    }
    /// Bring a session's GDN conv / S states back to the GPU (from pinned host memory after --offload-idle).
    void ensure_session_state(int s) {
        if (s < 0 || s >= n_sess) return;
        Sess& ss = sess[(size_t) s];
        if (!ss.state_host) return;
        const auto& g = m->g;
        const size_t cbytes = (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4;
        const size_t sbytes = (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4;
        if (pipeline) sync_stages();
        else CK(cudaStreamSynchronize(st));
        if (ss.conv_h.size() < ss.conv.size()) {
            ss.conv_h.resize(ss.conv.size(), nullptr);
            ss.S_h.resize(ss.S.size(), nullptr);
        }
        if (!pipeline) {
            for (size_t l = 0; l < ss.conv.size(); ++l) {
                if (!ss.conv_h[l] && !ss.S_h[l]) continue;   // attention layer (no GDN state)
                if (!ss.conv[l]) CK(cudaMalloc((void**) &ss.conv[l], cbytes));
                if (!ss.S[l]) CK(cudaMalloc((void**) &ss.S[l], sbytes));
                if (ss.conv_h[l]) CK(cudaMemcpy(ss.conv[l], ss.conv_h[l], cbytes, cudaMemcpyHostToDevice));
                if (ss.S_h[l]) CK(cudaMemcpy(ss.S[l], ss.S_h[l], sbytes, cudaMemcpyHostToDevice));
            }
        } else {
            const int prev = stage_device(active_stage);
            for (size_t l = 0; l < ss.conv.size(); ++l) {
                if (!ss.conv_h[l] && !ss.S_h[l]) continue;
                CK(cudaSetDevice(layer_device((int) l)));
                if (!ss.conv[l]) CK(cudaMalloc((void**) &ss.conv[l], cbytes));
                if (!ss.S[l]) CK(cudaMalloc((void**) &ss.S[l], sbytes));
                if (ss.conv_h[l]) CK(cudaMemcpy(ss.conv[l], ss.conv_h[l], cbytes, cudaMemcpyHostToDevice));
                if (ss.S_h[l]) CK(cudaMemcpy(ss.S[l], ss.S_h[l], sbytes, cudaMemcpyHostToDevice));
            }
            CK(cudaSetDevice(prev));
        }
        ss.state_host = false;
        sync_gdn_tables(s);
        invalidate_pipe_g1(s);
        if (s == cur) load_cur();
        if (pipeline) sync_stages();
        else CK(cudaStreamSynchronize(st));
    }
    /// Park a session's GDN conv / S states in pinned host memory and free the device copies (--offload-idle).
    void offload_session_state(int s) {
        if (s < 0 || s >= n_sess) return;
        Sess& ss = sess[(size_t) s];
        if (ss.active || ss.state_host) return;
        const auto& g = m->g;
        const size_t cbytes = (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4;
        const size_t sbytes = (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4;
        if (s == cur) ss.pos = pos;
        if (pipeline) sync_stages();
        else CK(cudaStreamSynchronize(st));
        if (ss.conv_h.size() < ss.conv.size()) {
            ss.conv_h.resize(ss.conv.size(), nullptr);
            ss.S_h.resize(ss.S.size(), nullptr);
        }
        bool any = false;
        const int prev = stage_device(active_stage);
        for (size_t l = 0; l < ss.conv.size(); ++l) {
            if (!ss.conv[l] && !ss.S[l]) continue;
            if (pipeline) CK(cudaSetDevice(layer_device((int) l)));
            if (!ss.conv_h[l]) CK(cudaHostAlloc(&ss.conv_h[l], cbytes, cudaHostAllocDefault));
            if (!ss.S_h[l]) CK(cudaHostAlloc(&ss.S_h[l], sbytes, cudaHostAllocDefault));
            if (ss.conv[l]) {
                CK(cudaMemcpy(ss.conv_h[l], ss.conv[l], cbytes, cudaMemcpyDeviceToHost));
                CK(cudaFree(ss.conv[l]));
                ss.conv[l] = nullptr;
            }
            if (ss.S[l]) {
                CK(cudaMemcpy(ss.S_h[l], ss.S[l], sbytes, cudaMemcpyDeviceToHost));
                CK(cudaFree(ss.S[l]));
                ss.S[l] = nullptr;
            }
            any = true;
        }
        if (pipeline) CK(cudaSetDevice(prev));
        if (!any) return;
        ss.state_host = true;
        sync_gdn_tables(s);
        invalidate_pipe_g1(s);
        if (s == cur) load_cur();
        if (pipeline) sync_stages();
        else CK(cudaStreamSynchronize(st));
    }

    /// Move private pages of an inactive session to pinned host memory (frees VRAM).
    void offload_session_pages(int s) {
        if (s < 0 || s >= n_sess) return;
        Sess& ss = sess[(size_t) s];
        if (ss.active) return;
        if (pipeline) sync_stages();
        else CK(cudaStreamSynchronize(st));
        bool any = false;
        const int prev = stage_device(active_stage);
        const int stages = pipeline ? n_stages : 1;
        for (int& pid : ss.kv_page) {
            if (pid < 0) continue;
            KvPage& pg = kv_pages[(size_t) pid];
            if (pg.refs != 1) continue;
            bool off = false;
            for (int stg = 0; stg < stages; ++stg) {
                if (!pg.dev[(size_t) stg]) continue;
                const size_t bytes = pipeline ? stage_views[(size_t) stg].kv_page_bytes : kv_page_bytes;
                const int dev = pipeline ? stage_views[(size_t) stg].device : 0;
                if (pipeline) CK(cudaSetDevice(dev));
                if (!pg.host[(size_t) stg]) CK(cudaHostAlloc((void**) &pg.host[(size_t) stg], bytes, cudaHostAllocDefault));
                CK(cudaMemcpy(pg.host[(size_t) stg], pg.dev[(size_t) stg], bytes, cudaMemcpyDeviceToHost));
                CK(cudaFree(pg.dev[(size_t) stg]));
                pg.dev[(size_t) stg] = nullptr;
                off = true;
            }
            if (off) {
                if (pipeline) CK(cudaSetDevice(prev));
                kv_ptr_set(pid);
                any = true;
            }
        }
        (void) any;
        offload_session_state(s);
    }
    /// On pool exhaustion: offload private pages of an inactive session; returns true when something was freed.
    bool evict_idle_pages(int except_s) {
        int victim = -1;
        size_t best_live = SIZE_MAX;
        for (int i = 0; i < n_sess; ++i) {
            if (i == except_s || i == cur) continue;
            const Sess& ss = sess[(size_t) i];
            if (ss.active || ss.kv_page.empty()) continue;
            int owned = 0;
            for (int pid : ss.kv_page) if (pid >= 0 && kv_pages[(size_t) pid].refs == 1) ++owned;
            if (owned > 0 && (victim < 0 || ss.live.size() < best_live)) { victim = i; best_live = ss.live.size(); }
        }
        if (victim < 0) return false;
        // drop the victim's private pages (its prefix state cannot continue; it is reset on next use)
        Sess& ss = sess[(size_t) victim];
        for (int& pid : ss.kv_page) {
            if (pid >= 0 && kv_pages[(size_t) pid].refs == 1) { kv_release_page(pid); pid = -1; }
        }
        ss.live.clear();
        ss.imgs.clear();
        ss.pos = 0;
        kv_upload_page_row(victim, true);
        return true;
    }

    void dense_touch() {
        if (dense_mode) ++dense_gen;
    }
    void dense_init() {
        dense_peers.clear();
        dense_mode = m && m->dense_split && !m->dense_devs.empty();
        if (!dense_mode) return;
        if (m->dense_devs[0] != 0) {
            std::fprintf(stderr, "strata-q36: dense split needs GPU0 as its first device\n");
            std::exit(1);
        }
        const auto& g = m->g;
        const size_t T = (size_t) tmax;
        const size_t max_in = (size_t) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, g.n_ff_shexp});
        const size_t qmax = K::native_q8_1_bytes((int) max_in, 1) * T;
        const size_t xmax = max_in * T * 2;
        dense_in_bytes = std::max(qmax, xmax);
        CK(cudaHostAlloc(&dense_in_host, dense_in_bytes, cudaHostAllocDefault));
        CK(cudaEventCreateWithFlags(&dense_ev_in, cudaEventDisableTiming));
        const int nd = (int) m->dense_devs.size();
        std::vector<size_t> max_rows((size_t) nd, 0), max_elems((size_t) nd, 0);
        auto scan = [&](const Mat& w) {
            if (!w.split()) return;
            for (const MatSlice& sl : w.slices) {
                int di = -1;
                for (int i = 0; i < nd; ++i)
                    if (m->dense_devs[(size_t) i] == sl.device) { di = i; break; }
                if (di < 0) continue;
                max_rows[(size_t) di] = std::max(max_rows[(size_t) di], (size_t) sl.rows);
                max_elems[(size_t) di] = std::max(max_elems[(size_t) di], (size_t) w.n_in * (size_t) sl.rows);
            }
        };
        auto scan_layer = [&](const Layer& L) {
            for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down})
                scan(*w);
        };
        for (const Layer& L : m->layers) scan_layer(L);
        if (m->has_mtp) {
            scan_layer(m->mtp);
            scan(m->eh_proj);
        }
        scan(m->head);
        std::vector<size_t> group_rows((size_t) nd, 0);
        auto srows_dev = [&](const Mat& w, int dev) -> size_t {
            if (!w.split()) return 0;
            for (const MatSlice& sl : w.slices)
                if (sl.device == dev) return (size_t) sl.rows;
            return 0;
        };
        auto scan_groups = [&](const Layer& L) {
            for (int di = 0; di < nd; ++di) {
                const int dev = m->dense_devs[(size_t) di];
                const size_t g1 = srows_dev(L.qkv, dev) + srows_dev(L.zg, dev);
                const size_t g2 = srows_dev(L.wq, dev) + srows_dev(L.wk, dev) + srows_dev(L.wv, dev);
                group_rows[(size_t) di] = std::max(group_rows[(size_t) di], std::max(g1, g2));
            }
        };
        for (const Layer& L : m->layers) scan_groups(L);
        if (m->has_mtp) scan_groups(m->mtp);
        dense0_rows = (int) max_rows[0];
        dense_part0_bytes = T * (size_t) std::max(1, dense0_rows) * 4;
        CK(cudaMalloc((void**) &dense_part0, dense_part0_bytes));
        CK(cudaMemset(dense_part0, 0, dense_part0_bytes));
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
        std::string desc;
        for (int i = 1; i < nd; ++i) {
            DensePeer dp;
            dp.device = m->dense_devs[(size_t) i];
            dp.max_rows = (int) std::max(max_rows[(size_t) i], group_rows[(size_t) i]);
            const size_t rows = (size_t) std::max(1, dp.max_rows);
            const size_t outb = T * rows * 4;
            CK(cudaSetDevice(dp.device));
            CK(cudaStreamCreateWithFlags(&dp.stream, cudaStreamNonBlocking));
            CK(cudaMalloc(&dp.q8_in, qmax));
            CK(cudaMalloc((void**) &dp.x16_in, xmax));
            CK(cudaMalloc((void**) &dp.part, outb));
            CK(cudaMemset(dp.part, 0, outb));
            dp.gemm = std::make_unique<strata::prefill::Gemm>();
            std::string gerr;
            if (!dp.gemm->init(dp.stream, (int64_t) max_elems[(size_t) i], gerr)) {
                std::fprintf(stderr, "strata-q36: dense split GEMM on CUDA%d: %s\n", dp.device, gerr.c_str());
                std::exit(1);
            }
            for (int s = 0; s < kDenseSlots; ++s) {
                DensePeer::Slot slot;
                CK(cudaHostAlloc(&slot.host, outb, cudaHostAllocDefault));
                CK(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming));
                CK(cudaSetDevice(0));
                CK(cudaEventCreateWithFlags(&slot.free, cudaEventDisableTiming));
                CK(cudaEventRecord(slot.free, st));
                CK(cudaSetDevice(dp.device));
                dp.slots.push_back(slot);
            }
            CK(cudaSetDevice(prev));
            if (i > 1) desc += ", ";
            desc += "CUDA" + std::to_string(dp.device) + "(" + std::to_string(dp.max_rows) + " rows)";
            dense_peers.push_back(std::move(dp));
        }
        CK(cudaSetDevice(0));
        if (dense_part0 && dense0_rows <= 0) {
            std::fprintf(stderr, "strata-q36: dense split has no GPU0 slice\n");
            std::exit(1);
        }
        dense_shared_pi = -1;
        if (m->dense_shared_dev > 0) {
            for (int i = 0; i < (int) dense_peers.size(); ++i)
                if (dense_peers[(size_t) i].device == m->dense_shared_dev) { dense_shared_pi = i; break; }
            if (dense_shared_pi >= 0) {
                DensePeer& dp = dense_peers[(size_t) dense_shared_pi];
                const size_t N = (size_t) g.n_embd, FS = (size_t) g.n_ff_shexp;
                const size_t shq = K::native_q8_1_bytes((int) N, 1) * T;
                const size_t shx = N * T * 2;
                const size_t shhq = K::native_q8_1_bytes((int) FS, 1) * T;
                CK(cudaSetDevice(dp.device));
                CK(cudaMalloc(&dp.sh_q8, shq));
                CK(cudaMalloc(&dp.sh_x16, shx));
                CK(cudaMalloc(&dp.sh_hq, shhq));
                CK(cudaMalloc((void**) &dp.sh_g, T * FS * 4));
                CK(cudaMalloc((void**) &dp.sh_u, T * FS * 4));
                CK(cudaMalloc((void**) &dp.sh_h, T * FS * 4));
                CK(cudaMalloc((void**) &dp.sh_sy, T * N * 4));
                CK(cudaMemset(dp.sh_sy, 0, T * N * 4));
                CK(cudaSetDevice(0));
                sh_in_bytes = std::max(shq, shx);
                CK(cudaHostAlloc(&sh_in_host, sh_in_bytes, cudaHostAllocDefault));
                CK(cudaHostAlloc((void**) &sh_out_host, T * N * 4, cudaHostAllocDefault));
                CK(cudaEventCreateWithFlags(&sh_ev_in, cudaEventDisableTiming));
                CK(cudaSetDevice(dp.device));
                CK(cudaEventCreateWithFlags(&sh_ready, cudaEventDisableTiming));
                CK(cudaSetDevice(0));
                CK(cudaEventCreateWithFlags(&sh_out_free, cudaEventDisableTiming));
                CK(cudaEventRecord(sh_out_free, st));
            }
        }
        std::fprintf(stderr, "strata-q36: dense split across %d GPUs: CUDA0(%d rows), %s "
                     "(attention/GDN row slices; shared expert on CUDA%d; MTP eh_proj)\n",
                     nd, dense0_rows, desc.c_str(), m->dense_shared_dev);
    }

    /// Allocate one pipeline stage's scratch buffers (same shapes as the stage-0 block in init), on its own device.
    void alloc_pipeline_stage(StageView& v) {
        const auto& g = m->g;
        const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) m->top_k, FF = (size_t) g.n_ff;
        const size_t C = (size_t) g.ssm_conv_channels;
        const int prev = 0;
        CK(cudaSetDevice(v.device));
        CK(cudaStreamCreateWithFlags(&v.st, cudaStreamNonBlocking));
        v.x = dalloc(T * N); v.h = dalloc(T * N); v.y = dalloc(T * N); v.hmain = dalloc(T * N);
        v.qkv = dalloc(T * C); v.hc = dalloc(T * C); v.z = dalloc(T * g.ssm_value_dim);
        v.alpha = dalloc(T * g.ssm_v_heads); v.beta = dalloc(T * g.ssm_v_heads); v.gdn_y = dalloc(T * g.ssm_value_dim);
        v.qg = dalloc(T * 2 * g.n_head * g.head_dim); v.kx = dalloc(T * g.n_head_kv * g.head_dim);
        v.vx = dalloc(T * g.n_head_kv * g.head_dim); v.q = dalloc(T * g.n_head * g.head_dim);
        v.gate = dalloc(T * g.n_head * g.head_dim); v.att = dalloc(T * g.n_head * g.head_dim);
        v.logits_r = dalloc(T * (g.n_expert + 1));
        v.eparts = dalloc(T * Kp * N); v.moe_out = dalloc(T * N);
        v.sg = dalloc(T * g.n_ff_shexp); v.su = dalloc(T * g.n_ff_shexp); v.shh = dalloc(T * g.n_ff_shexp);
        v.sy = dalloc(T * N);
        v.sgate = dalloc(T); v.ewts = dalloc(T * Kp); v.logits = dalloc((size_t) kVerify * g.n_vocab);
        const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, g.n_ff_shexp});
        CK(cudaMalloc(&v.q8, K::native_q8_1_bytes(max_in, 1) * T));
        CK(cudaMalloc(&v.xq, K::native_q8_1_bytes((int) N, 1) * T));
        v.x16 = dalloc_t<__half>(T * (size_t) max_in);
        if (cublasCreate(&v.blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(v.blas, v.st) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "strata-q36: cuBLAS handle failed on CUDA%d\n", v.device);
            std::exit(1);
        }
        v.att_s = dalloc(kAttScoreFloats);
        v.sk_part = dalloc((size_t) kSplitK * T * (g.n_expert + 1));
        v.att_p16 = dalloc_t<__half>(kAttScoreFloats);
        v.k16 = dalloc_t<__half>((size_t) g.n_head_kv * ctx * g.head_dim);
        v.v16 = dalloc_t<__half>((size_t) g.n_head_kv * ctx * g.head_dim);
        v.q16 = dalloc_t<__half>(T * g.n_head * g.head_dim);
        if (n_i8 > 0) CK(cudaMalloc(&v.i8x, K::native_q8_1_bytes((int) N, 1) * T));
        if (use_pf) {
            const int64_t ne = (int64_t) T * Kp;
            v.rcnt = dalloc_t<int32_t>((size_t) g.n_expert);
            v.rcur = dalloc_t<int32_t>((size_t) g.n_expert);
            v.rbounds = dalloc_t<int32_t>((size_t) g.n_expert + 1);
            v.rmax = dalloc_t<int32_t>(1);
            v.rinv = dalloc_t<int32_t>((size_t) ne);
            // (n_fused computed in init; recompute count of fused layers for this model)
            size_t nfu = 0;
            for (size_t i = 0; i < fused_on.size(); ++i) nfu += fused_on[i] ? 1 : 0;
            if (nfu > 0) {
                CK(cudaMalloc(&v.f_scr, PF::group_bytes(ne, (int) g.n_expert)));
                CK(cudaMalloc(&v.f_xq, PF::act_bytes((int64_t) T, g.n_embd)));
                CK(cudaMalloc(&v.f_ha, PF::act_bytes(ne, g.n_ff)));
                v.f_slot = dalloc_t<int32_t>((size_t) ne);
                v.f_src = dalloc_t<int32_t>((size_t) ne);
            }
        }
        if (use_mmq) {
            const int64_t ne = (int64_t) T * Kp;
            mctx_owners.emplace_back(std::make_unique<MMQ::Context>());
            v.mctx = mctx_owners.back().get();
            const int64_t ids_rows = (int64_t) MMQ::mmq_ids_table_rows((uint64_t) ne, (uint64_t) T);
            v.ident = dalloc_t<int32_t>((size_t) ids_rows);
            CK(cudaDeviceSynchronize());
            MMQ::iota(v.ident, ids_rows, v.st);
            CK(cudaMalloc(&v.mq_x, MMQ::q8_bytes(ne, g.n_embd)));
            CK(cudaMalloc(&v.mq_hq, MMQ::q8_bytes(ne, g.n_ff)));
            v.mq_gu = dalloc((size_t) ne * 2 * FF);
            v.mq_h = dalloc((size_t) ne * FF);
        }
        {
            std::string gerr;
            int64_t big = 0;
            for (const Layer& L : m->layers)
                for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down})
                    big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
            gemm_owners.emplace_back(std::make_unique<strata::prefill::Gemm>());
            v.gemm = gemm_owners.back().get();
            if (!v.gemm->init(v.st, big, gerr)) {
                std::fprintf(stderr, "strata-q36: prompt GEMM on CUDA%d: %s\n", v.device, gerr.c_str());
                std::exit(1);
            }
        }
        CK(cudaMalloc(&v.escr, K::native_expert_scratch_bytes((int64_t) (T * Kp), (int64_t) FF)));
        v.ids = dalloc_t<int32_t>(T * Kp);
        v.grp_ptr = dalloc_t<unsigned long long>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        v.grp_start = dalloc_t<int32_t>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        v.n_groups = dalloc_t<int32_t>(1);
        v.ent_dst = dalloc_t<int32_t>(T * Kp);
        v.ent_tok = dalloc_t<int32_t>(T * Kp);
        v.tok = dalloc_t<int32_t>(T);
        v.pos0 = dalloc_t<int32_t>(1);
        v.pick = dalloc_t<int32_t>(kVerify);
        v.amv = dalloc((size_t) kArgBlocks * kVerify);
        v.ami = dalloc_t<int32_t>((size_t) kArgBlocks * kVerify);
        v.pacc = dalloc((size_t) att_rows * n_chunk * g.head_dim);
        v.pm = dalloc((size_t) att_rows * n_chunk);
        v.pl = dalloc((size_t) att_rows * n_chunk);
        CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(prev));
    }

    void init(const Model& model, int ctx_, int tmax_, int n_sessions = 1, bool vision_ = false) {
        m = &model;
        pipeline = m->pipeline;
        n_stages = pipeline ? m->n_stages : 1;
        stage_views.assign((size_t) n_stages, StageView{});
        for (int s = 0; s < n_stages; ++s) stage_views[(size_t) s].device = pipeline ? m->stage_devices[(size_t) s] : 0;
        active_stage = 0;
        CK(cudaSetDevice(0));
        ctx = ctx_;
        n_sess = std::max(1, std::min(n_sessions, kVerify));
        vision = vision_;
        tmax = std::max(tmax_, kVerify);
        const auto& g = m->g;
        const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) m->top_k, FF = (size_t) g.n_ff;
        const size_t C = (size_t) g.ssm_conv_channels;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        x = dalloc(T * N); h = dalloc(T * N); y = dalloc(T * N); hmain = dalloc(T * N);
        qkv = dalloc(T * C); hc = dalloc(T * C); z = dalloc(T * g.ssm_value_dim);
        alpha = dalloc(T * g.ssm_v_heads); beta = dalloc(T * g.ssm_v_heads); gdn_y = dalloc(T * g.ssm_value_dim);
        qg = dalloc(T * 2 * g.n_head * g.head_dim); kx = dalloc(T * g.n_head_kv * g.head_dim);
        vx = dalloc(T * g.n_head_kv * g.head_dim); q = dalloc(T * g.n_head * g.head_dim);
        gate = dalloc(T * g.n_head * g.head_dim); att = dalloc(T * g.n_head * g.head_dim);
        logits_r = dalloc(T * (g.n_expert + 1));
        eparts = dalloc(T * Kp * N); moe_out = dalloc(T * N);
        sg = dalloc(T * g.n_ff_shexp); su = dalloc(T * g.n_ff_shexp); shh = dalloc(T * g.n_ff_shexp); sy = dalloc(T * N);
        sgate = dalloc(T); ewts = dalloc(T * Kp); logits = dalloc((size_t) kVerify * g.n_vocab);
        const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, g.n_ff_shexp});
        CK(cudaMalloc(&q8, K::native_q8_1_bytes(max_in, 1) * T));
        CK(cudaMalloc(&xq, K::native_q8_1_bytes((int) N, 1) * T));
        x16 = dalloc_t<__half>(T * (size_t) max_in);
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, st) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "strata-q36: cuBLAS handle failed\n");
            std::exit(1);
        }
        att_s = dalloc(kAttScoreFloats);
        sk_part = dalloc((size_t) kSplitK * T * (g.n_expert + 1));
        att_p16 = dalloc_t<__half>(kAttScoreFloats);
        k16 = dalloc_t<__half>((size_t) g.n_head_kv * ctx * g.head_dim);
        v16 = dalloc_t<__half>((size_t) g.n_head_kv * ctx * g.head_dim);
        q16 = dalloc_t<__half>(T * g.n_head * g.head_dim);
        const bool mmq_avail = MMQ::built() && std::getenv("STRATA_Q36_NO_MMQ") == nullptr;
        auto mmq_ok = [&](const Layer& L) {
            return MMQ::supported(L.L.gu_type) && MMQ::supported(L.L.d_type) && MMQ::fits(L.L.gu_type, 2 * g.n_ff) &&
                   MMQ::fits(L.L.d_type, g.n_embd);
        };
        const size_t n_state = m->layers.size() + (m->has_mtp ? 1 : 0);
        fused_on.assign(n_state, 0);
        // (HIP: gfx12 only, STRATA_PF_FUSED=1, which this engine sets itself in a build without MMQ: fused_tile::q36_takes_gfx12)
        // Strata's fused kernels where they cover the layer's pair on this card: the default on the cards the Flash-Next engine's rule takes (sm_86-class and sm_120 cards
        // with 80+ SMs, the staged launches on 40-79 SMs: fused_tile::q36_takes, the rule of takes_by_default), STRATA_PF_FUSED=1 on every card that covers the pair,
        // STRATA_PF_FUSED=0 keeps every layer on MMQ; HIP builds, cards under 40 SMs and compute capability below 8 are as before (MMQ)
        if (g.n_embd == FQ::kQ36Embd && g.n_ff == FQ::kQ36FF)
            for (size_t i = 0; i < n_state; ++i) {
                const Layer& L = layer_at((int) i);
                fused_on[i] = FQ::native_layer_ext(L.L.gu_type, L.L.d_type) ? 1 : 0;
            }
        // the route of each layer (q36_layer_route): fused > our int8 kernels (STRATA_EXPERT_I8=1) > MMQ > our int8 kernels > the grouped kernels.  A build without MMQ reads an unset
        // STRATA_EXPERT_I8 as 1 (the standalone engine does not link prefill.cpp's start-up list, so it tells the kernel library itself).
        const bool mmq_free = !MMQ::built();
        if (mmq_free) K::native_expert_i8_set_mmq_free();
        const int i8_raw = K::i8_switch_parse(std::getenv("STRATA_EXPERT_I8"));
        i8_on.assign(n_state, 0);
        i8_few = K::native_expert_i8_few_rows_limit();
        use_pf = true;
        bool any_mmq = false;
        size_t n_fused = 0, n_grouped = 0;
        for (size_t i = 0; i < n_state; ++i) {
            const Layer& Li = layer_at((int) i);
            const bool mmq_takes = !fused_on[i] && mmq_avail && mmq_ok(Li);
            const K::Q36Route r = K::q36_layer_route(fused_on[i] != 0, i8_raw, mmq_free, mmq_takes, !fused_on[i] && K::native_expert_i8_supported(Li.L));
            const bool mq = r == K::Q36Route::Mmq;
            i8_on[i] = r == K::Q36Route::Int8 ? 1 : 0;
            if (r == K::Q36Route::Grouped) ++n_grouped;
            any_mmq = any_mmq || mq;
            n_fused += fused_on[i] ? 1 : 0;
            n_i8 += i8_on[i];
        }
        use_pf = K::q36_prompt_path_ok((int) n_state, (int) n_grouped);
        if (!use_pf) {   // a layer has no route faster than the grouped kernels: every prompt chunk on the native grouped kernels, as before
            std::fill(fused_on.begin(), fused_on.end(), 0);
            std::fill(i8_on.begin(), i8_on.end(), 0);
            n_fused = 0;
            n_i8 = 0;
            any_mmq = false;
        }
        use_mmq = use_pf && any_mmq;
        if (n_i8 > 0) CK(cudaMalloc(&i8x, K::native_q8_1_bytes((int) N, 1) * T));
        if (use_pf) {
            const int64_t ne = (int64_t) T * Kp;
            rcnt = dalloc_t<int32_t>((size_t) g.n_expert);
            rcur = dalloc_t<int32_t>((size_t) g.n_expert);
            rbounds = dalloc_t<int32_t>((size_t) g.n_expert + 1);
            rmax = dalloc_t<int32_t>(1);
            rinv = dalloc_t<int32_t>((size_t) ne);
            if (n_fused > 0) {
                CK(cudaMalloc(&f_scr, PF::group_bytes(ne, (int) g.n_expert)));
                CK(cudaMalloc(&f_xq, PF::act_bytes((int64_t) T, g.n_embd)));
                CK(cudaMalloc(&f_ha, PF::act_bytes(ne, g.n_ff)));
                f_slot = dalloc_t<int32_t>((size_t) ne);
                f_src = dalloc_t<int32_t>((size_t) ne);
            }
        }
        if (use_mmq) {
            const int64_t ne = (int64_t) T * Kp;
            mctx_owners.emplace_back(std::make_unique<MMQ::Context>());
            mctx = mctx_owners.back().get();
            // The row table (ids) is read past its end by llama.cpp's MMQ: mul_mat_q copies ids_dst[col_low + jt*J + j] for a whole J-column tile before it
            // compares the tile with the expert's rows, and its stream-k fixup does the same for every tile up to roundup(max_rows, J) from an expert's first row,
            // which can be the table's last (mmq.cuh; J goes to 128).  mmq_ids_table_rows adds roundup(max_rows, 128) + 128 entries, max_rows <= T (an expert takes at
            // most one row per token): the margin the Flash-Next prompt path already uses (prefill.cpp mmq_ids_rows, PR #5108).  An exact table of ne ints (64 KB at the
            // default chunk) was read past its end: compute-sanitizer on the same size in the Qwen3.6 one-layer test (z440-20261111-2224-d478), 311 invalid reads of size 4
            // in mul_mat_q<Q8_0, 96>, 29 to 57+ bytes after a 65,536-byte allocation.  The identity is written over the whole table, as there.
            const int64_t ids_rows = (int64_t) MMQ::mmq_ids_table_rows((uint64_t) ne, (uint64_t) T);
            if (ids_rows <= 0) { std::fprintf(stderr, "strata-q36: the MMQ row table does not fit\n"); std::exit(1); }
            ident = dalloc_t<int32_t>((size_t) ids_rows);
            CK(cudaDeviceSynchronize());   // ident's cudaMemset (legacy stream) before the iota on the non-blocking stream
            MMQ::iota(ident, ids_rows, st);
            CK(cudaMalloc(&mq_x, MMQ::q8_bytes(ne, g.n_embd)));
            CK(cudaMalloc(&mq_hq, MMQ::q8_bytes(ne, g.n_ff)));
            mq_gu = dalloc((size_t) ne * 2 * FF);
            mq_h = dalloc((size_t) ne * FF);
        }
        if (n_i8 > 0)
            std::fprintf(stderr, "strata-q36: prompt experts: %zu of %zu layers on the fused int8 kernels, %zu on our int8 kernels, %zu on MMQ (int8)\n", n_fused, n_state, n_i8,
                         n_state - n_fused - n_i8);
        else if (n_fused == n_state)
            std::fprintf(stderr, "strata-q36: prompt experts on the fused int8 kernels\n");
        else if (n_fused > 0)
            std::fprintf(stderr, "strata-q36: prompt experts on the fused int8 kernels (%zu of %zu layers), the rest on MMQ (int8)\n",
                         n_fused, n_state);
        else
            std::fprintf(stderr, "strata-q36: prompt experts on %s\n", use_mmq ? "MMQ (int8)" : "the native grouped kernels");
        {
            std::string gerr;
            int64_t big = 0;
            auto take = [&](const Layer& L) {
                for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down})
                    big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
            };
            for (const Layer& L : m->layers) take(L);
            if (m->has_mtp) {
                take(m->mtp);
                big = std::max<int64_t>(big, (int64_t) m->eh_proj.n_in * m->eh_proj.n_out);
            }
            gemm_owners.emplace_back(std::make_unique<strata::prefill::Gemm>());
            gemm = gemm_owners.back().get();
            if (!gemm->init(st, big, gerr)) {
                std::fprintf(stderr, "strata-q36: prompt GEMM: %s\n", gerr.c_str());
                std::exit(1);
            }
        }
        CK(cudaMalloc(&escr, K::native_expert_scratch_bytes((int64_t) (T * Kp), (int64_t) FF)));
        ids = dalloc_t<int32_t>(T * Kp);
        grp_ptr = dalloc_t<unsigned long long>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        grp_start = dalloc_t<int32_t>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        n_groups = dalloc_t<int32_t>(1);
        ent_dst = dalloc_t<int32_t>(T * Kp);
        ent_tok = dalloc_t<int32_t>(T * Kp);
        tok = dalloc_t<int32_t>(T);
        pos0 = dalloc_t<int32_t>(1);
        pick = dalloc_t<int32_t>(kVerify);
        amv = dalloc((size_t) kArgBlocks * kVerify);
        ami = dalloc_t<int32_t>((size_t) kArgBlocks * kVerify);
        CK(cudaHostAlloc((void**) &hpin, 64 * sizeof(int32_t), cudaHostAllocDefault));
        n_chunk = (ctx + kChunkCells - 1) / kChunkCells;
        att_rows = (int) (g.n_head * std::min<int64_t>((int64_t) T, 64));   // 64 query tokens per attention batch
        pacc = dalloc((size_t) att_rows * n_chunk * g.head_dim);
        pm = dalloc((size_t) att_rows * n_chunk);
        pl = dalloc((size_t) att_rows * n_chunk);
        for (const Layer& L : m->layers) {   // the verify windows' GDN inputs (one set, whichever session runs)
            if (pipeline) CK(cudaSetDevice(L.device));
            if (L.attn) {
                for (auto* v : {&v_qkv, &v_hc, &v_alpha, &v_beta}) v->push_back(nullptr);
            } else {
                v_qkv.push_back(dalloc((size_t) kVerify * C));
                v_hc.push_back(dalloc((size_t) kVerify * C));
                v_alpha.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
                v_beta.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
            }
        }
        if (pipeline) CK(cudaSetDevice(0));
        if (m->has_mtp) {
            mtp_cat = dalloc(T * 2 * N);
            hmtp = dalloc(T * N);
            logits_m = dalloc((size_t) g.n_vocab);
            tok_m = dalloc_t<int32_t>(T);
            pos0_m = dalloc_t<int32_t>(1);
            pick_m = dalloc_t<int32_t>(1);
        }
        sess.resize((size_t) n_sess);
        gsets.resize((size_t) n_sess);
        // paged KV layout: a page holds 256 cells of every attention layer's K and V
        page_blocks = (ctx + kPageCells - 1) / kPageCells;
        max_pages = std::max(1, n_sess * page_blocks);
        if (kv_pages_arg > 0) max_pages = std::min(max_pages, kv_pages_arg);
        {
            const size_t elem = kv_elem_bytes();
            const size_t nb_states = m->layers.size() + (m->has_mtp ? 1 : 0);
            if (pipeline) {
                for (int stg = 0; stg < n_stages; ++stg) {
                    StageView& v = stage_views[(size_t) stg];
                    v.kv_koff.assign(nb_states, 0);
                    v.kv_voff.assign(nb_states, 0);
                    v.kv_ksoff.assign(nb_states, 0);
                    v.kv_vsoff.assign(nb_states, 0);
                    size_t off = 0;
                    auto add_layer = [&](size_t li, bool attn) {
                        if (!attn) return;
                        if (kv_q8) {
                            const size_t vals = (size_t) g.n_head_kv * kPageCells * g.head_dim;
                            const size_t sc = (size_t) g.n_head_kv * kPageCells * 4;
                            v.kv_koff[li] = off; off += vals;
                            v.kv_ksoff[li] = off; off += sc;
                            v.kv_voff[li] = off; off += vals;
                            v.kv_vsoff[li] = off; off += sc;
                        } else {
                            const size_t sz = (size_t) g.n_head_kv * kPageCells * g.head_dim * elem;
                            v.kv_koff[li] = off; off += sz;
                            v.kv_voff[li] = off; off += sz;
                        }
                    };
                    for (int li = m->stage_l0[(size_t) stg]; li < m->stage_l1[(size_t) stg]; ++li)
                        add_layer((size_t) li, m->layers[(size_t) li].attn);
                    v.kv_page_bytes = off;
                }
                kv_koff = stage_views[0].kv_koff; kv_voff = stage_views[0].kv_voff;
                kv_ksoff = stage_views[0].kv_ksoff; kv_vsoff = stage_views[0].kv_vsoff;
                kv_page_bytes = stage_views[0].kv_page_bytes;
            } else {
                kv_koff.assign(nb_states, 0);
                kv_voff.assign(nb_states, 0);
                kv_ksoff.assign(nb_states, 0);
                kv_vsoff.assign(nb_states, 0);
                size_t off = 0;
                auto add_layer = [&](size_t li, bool attn) {
                    if (!attn) return;
                    if (kv_q8) {
                        const size_t vals = (size_t) g.n_head_kv * kPageCells * g.head_dim;   // int8 bytes
                        const size_t sc = (size_t) g.n_head_kv * kPageCells * 4;
                        kv_koff[li] = off; off += vals;
                        kv_ksoff[li] = off; off += sc;
                        kv_voff[li] = off; off += vals;
                        kv_vsoff[li] = off; off += sc;
                    } else {
                        const size_t sz = (size_t) g.n_head_kv * kPageCells * g.head_dim * elem;
                        kv_koff[li] = off; off += sz;
                        kv_voff[li] = off; off += sz;
                    }
                };
                for (size_t li = 0; li < m->layers.size(); ++li) add_layer(li, m->layers[li].attn);
                if (m->has_mtp) add_layer(m->layers.size(), m->mtp.attn);
                kv_page_bytes = off;
                stage_views[0].kv_koff = kv_koff; stage_views[0].kv_voff = kv_voff;
                stage_views[0].kv_ksoff = kv_ksoff; stage_views[0].kv_vsoff = kv_vsoff;
                stage_views[0].kv_page_bytes = kv_page_bytes;
            }
        }
        if (!pipeline) {   // the sessions' caches: said before they fail (a slot's paged K / V at the context, for the attention
            // layers and the MTP block, and its recurrent state)
            size_t n_attn = m->has_mtp ? 1 : 0, n_gdn = 0;
            for (const Layer& L : m->layers) (L.attn ? n_attn : n_gdn) += 1;
            const size_t per = kv_bytes_per_cell(n_attn) * (size_t) ctx +
                               (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4 * n_gdn;
            size_t fr0 = 0, tot0 = 0;
            CK(cudaMemGetInfo(&fr0, &tot0));
            if (n_sess > 1)
                std::fprintf(stderr, "strata-q36: %d sessions (--batch): %.2f GiB of VRAM each at a context of %d (%.2f GiB in "
                             "all), paged KV %d pages x %.2f MiB, %.2f GiB free before them\n", n_sess, (double) per / (1 << 30), ctx,
                             (double) per * n_sess / (1 << 30), max_pages, (double) kv_page_bytes / (1024.0 * 1024.0),
                             (double) fr0 / (1 << 30));
            if (n_sess > 1 && per * (size_t) n_sess + ((size_t) 1 << 30) > fr0) {
                std::fprintf(stderr, "strata-q36: not enough VRAM for %d slots at a context of %d (%.2f GiB each, %.2f GiB "
                             "free): use fewer slots (\"parallel\" / --batch) or a shorter --max-context\n", n_sess, ctx,
                             (double) per / (1 << 30), (double) fr0 / (1 << 30));
                std::exit(1);
            }
            if (n_sess == 1) {   // #5715: one session whose context cannot fit, said in words before the allocation fails
                const size_t shared_tok = (size_t) g.n_head_kv * g.head_dim * 2 * 2;   // the fp16 K / V copy (k16 / v16 above)
                const size_t kv_tok = kv_bytes_per_cell(n_attn);
                const size_t ne = (size_t) g.n_expert;
                size_t total_main = 0, max_layer = 0, packed = 0;
                for (const Layer& L : m->layers) {
                    total_main += L.stride * ne + kMmqTail;
                    max_layer = std::max(max_layer, L.stride * ne);
                }
                if (m->has_mtp) max_layer = std::max(max_layer, m->mtp.stride * ne);
                for (const auto& pk : m->packed) packed += pk.bytes;
                const strata::qwen35::OneSessionFit f = strata::qwen35::one_session_fit(
                    {(size_t) ctx, kv_tok, shared_tok, per - kv_tok * (size_t) ctx, fr0, total_main, packed,
                     kAttScoreFloats > ((size_t) 16 << 20) ? (kAttScoreFloats - ((size_t) 16 << 20)) * 6 : 0,
                     strata::qwen35::one_session_staging_counted(use_mmq, n_i8 > 0, use_pf, MMQ::built())
                         ? 2 * (max_layer + kMmqTail) : 0, T * Kp * N * 4 + T * Kp * 4});
                if (f.refuse) {   // the old ending: the bare cudaMalloc line in alloc_session, or the hybrid buffers' text in place_experts
                    std::fprintf(stderr, "strata-q36: %s\n", strata::qwen35::one_session_fit_line(ctx, f).c_str());
                    std::exit(1);
                }
            }
        }
        if (pipeline) {
            size_t kv_total_page = 0;
            for (int stg = 0; stg < n_stages; ++stg) kv_total_page += stage_views[(size_t) stg].kv_page_bytes;
            size_t n_gdn = 0;
            for (const Layer& L : m->layers) if (!L.attn) ++n_gdn;
            const double per_sess_kv = (double) kv_total_page * (double) page_blocks;
            const double per_sess_gdn = (double) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4.0 * n_gdn;
            std::fprintf(stderr, "strata-q36: layer pipeline: %d stages, %d/%d/%d layers on CUDA %d/%d/%d, KV page %zu total bytes, "
                         "%d sessions (%.2f GiB KV + %.2f GiB GDN state)\n", n_stages,
                         m->stage_l1[0] - m->stage_l0[0], n_stages > 1 ? m->stage_l1[1] - m->stage_l0[1] : 0,
                         n_stages > 2 ? m->stage_l1[2] - m->stage_l0[2] : 0,
                         m->stage_devices[0], n_stages > 1 ? m->stage_devices[1] : 0, n_stages > 2 ? m->stage_devices[2] : 0,
                         kv_total_page, n_sess, per_sess_kv * n_sess / (1 << 30), per_sess_gdn * n_sess / (1 << 30));
            (void) per_sess_gdn;
        }
        for (Sess& ss : sess) alloc_session(ss);
        {   // the paged KV pool: every page allocated up front (the same VRAM the per-session caches took), then
            // assigned to sessions on demand; pages move to pinned host memory when offloaded.
            kv_pages.assign((size_t) max_pages, KvPage{});
            kv_free.clear();
            kv_free.reserve((size_t) max_pages);
            if (pipeline) {
                std::vector<std::vector<void*>> ptrs((size_t) n_stages, std::vector<void*>(max_pages, nullptr));
                for (int pid = 0; pid < max_pages; ++pid) {
                    kv_pages[(size_t) pid].dev.assign((size_t) n_stages, nullptr);
                    kv_pages[(size_t) pid].host.assign((size_t) n_stages, nullptr);
                    for (int stg = 0; stg < n_stages; ++stg) {
                        CK(cudaSetDevice(stage_views[(size_t) stg].device));
                        CK(cudaMalloc((void**) &kv_pages[(size_t) pid].dev[(size_t) stg],
                                      stage_views[(size_t) stg].kv_page_bytes));
                        ptrs[(size_t) stg][(size_t) pid] = kv_pages[(size_t) pid].dev[(size_t) stg];
                    }
                    kv_free.push_back(pid);
                }
                std::vector<int32_t> tabs((size_t) n_sess * page_blocks, -1);
                for (int stg = 0; stg < n_stages; ++stg) {
                    StageView& v = stage_views[(size_t) stg];
                    CK(cudaSetDevice(v.device));
                    CK(cudaMalloc((void**) &v.d_kv_ptrs, (size_t) max_pages * sizeof(void*)));
                    CK(cudaMemcpy(v.d_kv_ptrs, ptrs[(size_t) stg].data(), ptrs[(size_t) stg].size() * sizeof(void*),
                                  cudaMemcpyHostToDevice));
                    CK(cudaMalloc((void**) &v.d_page_tabs, tabs.size() * 4));
                    CK(cudaMemcpy(v.d_page_tabs, tabs.data(), tabs.size() * 4, cudaMemcpyHostToDevice));
                    if (stg == 0) { d_kv_ptrs = v.d_kv_ptrs; d_page_tabs = v.d_page_tabs; }
                }
                CK(cudaSetDevice(0));
            } else {
                std::vector<void*> ptrs((size_t) max_pages, nullptr);
                for (int pid = 0; pid < max_pages; ++pid) {
                    kv_pages[(size_t) pid].dev.assign(1, nullptr);
                    kv_pages[(size_t) pid].host.assign(1, nullptr);
                    CK(cudaMalloc((void**) &kv_pages[(size_t) pid].dev[0], kv_page_bytes));
                    ptrs[(size_t) pid] = kv_pages[(size_t) pid].dev[0];
                    kv_free.push_back(pid);
                }
                CK(cudaMalloc((void**) &d_kv_ptrs, (size_t) max_pages * sizeof(void*)));
                CK(cudaMemcpy(d_kv_ptrs, ptrs.data(), ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
                std::vector<int32_t> tabs((size_t) n_sess * page_blocks, -1);
                CK(cudaMalloc((void**) &d_page_tabs, tabs.size() * 4));
                CK(cudaMemcpy(d_page_tabs, tabs.data(), tabs.size() * 4, cudaMemcpyHostToDevice));
                stage_views[0].d_kv_ptrs = d_kv_ptrs;
                stage_views[0].d_page_tabs = d_page_tabs;
            }
        }
        if (n_sess > 1) {   // the batch rows' tables: per state index the session pointers, on the device
            const size_t ns = sess[0].conv.size();
            const int nst = pipeline ? n_stages : 1;
            for (int stg = 0; stg < nst; ++stg) {
                if (pipeline) CK(cudaSetDevice(stage_views[(size_t) stg].device));
                std::vector<float*> hc(ns * (size_t) n_sess, nullptr), hs(hc);
                const int l0 = pipeline ? m->stage_l0[(size_t) stg] : 0;
                const int l1 = pipeline ? m->stage_l1[(size_t) stg] : (int) ns;
                for (int li = l0; li < l1; ++li)
                    for (int s_ = 0; s_ < n_sess; ++s_) {
                        hc[(size_t) li * n_sess + s_] = sess[(size_t) s_].conv[(size_t) li];
                        hs[(size_t) li * n_sess + s_] = sess[(size_t) s_].S[(size_t) li];
                    }
                float** ct = nullptr; float** stt = nullptr;
                CK(cudaMalloc((void**) &ct, hc.size() * sizeof(float*)));
                CK(cudaMemcpy(ct, hc.data(), hc.size() * sizeof(float*), cudaMemcpyHostToDevice));
                CK(cudaMalloc((void**) &stt, hs.size() * sizeof(float*)));
                CK(cudaMemcpy(stt, hs.data(), hs.size() * sizeof(float*), cudaMemcpyHostToDevice));
                if (pipeline) {
                    stage_views[(size_t) stg].d_conv_tab = ct;
                    stage_views[(size_t) stg].d_S_tab = stt;
                    if (stg == 0) { d_conv_tab = ct; d_S_tab = stt; }
                } else {
                    d_conv_tab = ct; d_S_tab = stt;
                    stage_views[0].d_conv_tab = ct; stage_views[0].d_S_tab = stt;
                }
                int32_t* rc = dalloc_t<int32_t>(kVerify);
                int32_t* rs = dalloc_t<int32_t>(kVerify);
                int32_t* rd = dalloc_t<int32_t>(kVerify);
                int32_t* gs_ = dalloc_t<int32_t>(kVerify);
                int32_t* gr = dalloc_t<int32_t>(kVerify);
                int32_t* gc = dalloc_t<int32_t>(kVerify);
                if (pipeline) {
                    StageView& v = stage_views[(size_t) stg];
                    v.d_rcell = rc; v.d_rslot = rs; v.d_rdelta = rd; v.d_gslot = gs_; v.d_grow0 = gr; v.d_gcnt = gc;
                    if (stg == 0) {
                        d_rcell = rc; d_rslot = rs; d_rdelta = rd; d_gslot = gs_; d_grow0 = gr; d_gcnt = gc;
                    }
                } else {
                    d_rcell = rc; d_rslot = rs; d_rdelta = rd; d_gslot = gs_; d_grow0 = gr; d_gcnt = gc;
                    stage_views[0].d_rcell = rc; stage_views[0].d_rslot = rs; stage_views[0].d_rdelta = rd;
                    stage_views[0].d_gslot = gs_; stage_views[0].d_grow0 = gr; stage_views[0].d_gcnt = gc;
                }
            }
            if (pipeline) CK(cudaSetDevice(0));
            CK(cudaHostAlloc((void**) &hrow, (size_t) 8 * kVerify * 2 * sizeof(int32_t), cudaHostAllocDefault));
        }
        if (vision) {
            if (pipeline) {
                for (int stg = 0; stg < n_stages; ++stg) {
                    StageView& v = stage_views[(size_t) stg];
                    CK(cudaSetDevice(v.device));
                    v.d_mtab = dalloc_t<int32_t>((size_t) ctx * 3);
                    if (stg == 0) v.d_map = dalloc_t<int32_t>(T);
                    if (stg == 0) {
                        d_mtab = v.d_mtab; d_map = v.d_map;
                    }
                }
                CK(cudaSetDevice(0));
                CK(cudaHostAlloc((void**) &h_map, T * sizeof(int32_t), cudaHostAllocDefault));
            } else {
                d_mtab = dalloc_t<int32_t>((size_t) ctx * 3);
                d_map = dalloc_t<int32_t>(T);
                CK(cudaHostAlloc((void**) &h_map, T * sizeof(int32_t), cudaHostAllocDefault));
                stage_views[0].d_mtab = d_mtab; stage_views[0].d_map = d_map;
            }
        }
        if (pipeline) {
            for (int stg = 0; stg < n_stages; ++stg) {
                StageView& v = stage_views[(size_t) stg];
                CK(cudaSetDevice(v.device));
                v.d_delta = dalloc_t<int32_t>(1);
                if (stg == 0) d_delta = v.d_delta;
            }
            CK(cudaSetDevice(0));
        } else {
            d_delta = dalloc_t<int32_t>(1);
            stage_views[0].d_delta = d_delta;
        }
        dense_init();
        if (!pipeline) {
            cur = 0;
            load_cur();
        }
        if (pipeline) {
            // stage 0 scratch is already allocated (the code above ran on CUDA0): capture it into view 0,
            // then allocate the remaining stages' scratch and the chunk pipeline rings.
            stage_views[0].device = 0;
            stage_views[0].st = st;
            stage_views[0].gemm = gemm;
            stage_views[0].blas = blas;
            stage_views[0].mctx = mctx;
            int prev_stage = active_stage;
            active_stage = 0;
            capture_view(stage_views[0]);
            stage_views[0].device = 0;
            active_stage = prev_stage;
            for (int stg = 1; stg < n_stages; ++stg) alloc_pipeline_stage(stage_views[(size_t) stg]);
            // pipeline rings / events: one hidden ring per stage boundary, events created on the device that
            // records them (stage s) and waited by the next stage's stream
            if (n_stages > kPipeStages) {
                std::fprintf(stderr, "strata-q36: --layer-pipeline supports at most %d stages\n", kPipeStages);
                std::exit(1);
            }
            const size_t hb = T * N * sizeof(float);
            pipe_hidden_pin.assign((size_t) n_stages * pipe_depth, nullptr);
            pipe_tok_pin.resize((size_t) pipe_depth);
            pipe_map_pin.resize((size_t) pipe_depth);
            pipe_pos_pin.resize((size_t) n_stages * pipe_depth);
            for (int b = 0; b < n_stages; ++b) {
                CK(cudaSetDevice(stage_views[(size_t) b].device));
                for (int k = 0; k < pipe_depth; ++k) {
                    CK(cudaHostAlloc((void**) &pipe_hidden_pin[(size_t) (b * pipe_depth + k)], hb,
                                     cudaHostAllocPortable));
                    CK(cudaEventCreateWithFlags(&pipe_ev_out[b][k], cudaEventDisableTiming));
                }
            }
            for (int k = 0; k < pipe_depth; ++k) {
                CK(cudaHostAlloc((void**) &pipe_tok_pin[(size_t) k], T * sizeof(int32_t), cudaHostAllocPortable));
                CK(cudaHostAlloc((void**) &pipe_map_pin[(size_t) k], T * sizeof(int32_t), cudaHostAllocPortable));
            }
            for (int stg = 0; stg < n_stages; ++stg)
                for (int k = 0; k < pipe_depth; ++k)
                    CK(cudaHostAlloc((void**) &pipe_pos_pin[(size_t) (stg * pipe_depth + k)], T * sizeof(int32_t),
                                     cudaHostAllocPortable));
            CK(cudaSetDevice(stage_views[(size_t) (n_stages - 1)].device));
            for (int k = 0; k < pipe_depth; ++k)
                CK(cudaEventCreateWithFlags(&pipe_ev_done[k], cudaEventDisableTiming));
            pgraph.assign((size_t) n_stages, std::vector<PipeEGraph>((size_t) n_sess));
            for (int stg = 0; stg < n_stages; ++stg) {
                CK(cudaSetDevice(stage_views[(size_t) stg].device));
                CK(cudaDeviceSynchronize());
            }
            CK(cudaSetDevice(0));
            apply_view(stage_views[0]);
            active_stage = 0;
            cur = 0;
            load_cur();
        } else {
            stage_views[0].device = 0;
            stage_views[0].st = st;
            stage_views[0].gemm = gemm;
            stage_views[0].blas = blas;
            stage_views[0].mctx = mctx;
            CK(cudaSetDevice(0));
        }
        CK(cudaDeviceSynchronize());   // every legacy-stream cudaMemset of the buffers above is done
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "strata-q36: context %d cells, prompt chunk %d%s, KV %s paged%s, %.2f GiB of VRAM free\n", ctx, tmax,
                     m->has_mtp ? ", MTP block loaded" : "", kv_q8 ? "INT8" : (kv_fp16 ? "FP16" : "FP32"),
                     offload_idle ? " (offload-idle)" : "", (double) fr / (1 << 30));
        if (pipeline) {
            for (int stg = 0; stg < n_stages; ++stg) {
                CK(cudaSetDevice(stage_views[(size_t) stg].device));
                size_t f2 = 0, t2 = 0;
                CK(cudaMemGetInfo(&f2, &t2));
                std::fprintf(stderr, "strata-q36: layer pipeline stage %d (CUDA%d): %.2f GiB free after scratch + KV pool\n",
                             stg, stage_views[(size_t) stg].device, (double) f2 / (1 << 30));
            }
            CK(cudaSetDevice(0));
        }
    }

    /// The recurrent state and the cache to a fresh sequence.
    void reset() {
        const auto& g = m->g;
        if (pipeline) sync_stages();
        if (cur >= 0 && cur < n_sess) ensure_session_state(cur);
        if (cur >= 0 && cur < n_sess && !sess[(size_t) cur].kv_page.empty()) release_session_pages(cur);
        if (pipeline) {
            sync_stages();
            const int prev = stage_device(active_stage);
            for (size_t l = 0; l < conv.size(); ++l) {
                if (!conv[l] && !S[l]) continue;
                CK(cudaSetDevice(layer_device((int) l)));
                cudaStream_t lstream = stage_views[(size_t) m->stage_of_layer((int) l)].st;
                if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, lstream));
                if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, lstream));
            }
            CK(cudaSetDevice(m->last_device()));
            CK(cudaMemsetAsync(hlast, 0, (size_t) g.n_embd * 4, stage_views[(size_t) (n_stages - 1)].st));
            CK(cudaSetDevice(prev));
            sync_stages();
        } else {
            for (size_t l = 0; l < conv.size(); ++l) {
                if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
                if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
            }
            CK(cudaMemsetAsync(hlast, 0, (size_t) g.n_embd * 4, st));
            CK(cudaStreamSynchronize(st));
        }
        pos = 0;
        sess[(size_t) cur].pos = 0;
        set_delta(0);
    }

    /// Prepare the peers' input image for the next dense matmul group: GPU0's q8_1 (T <= kGemmT) or FP16 (prompt)
    /// image is copied to pinned host memory once per input generation, then each peer copies it on its own stream.
    void dense_prepare(const void* src, int n, int T) {
        if (!dense_mode) return;
        if (dense_pub_gen == dense_gen) return;
        const bool q8 = T <= kGemmT;
        const size_t bytes = q8 ? K::native_q8_1_bytes(n, 1) * (size_t) T : (size_t) n * (size_t) T * 2;
        if (bytes > dense_in_bytes) {
            std::fprintf(stderr, "strata-q36: dense split input %zu bytes exceeds staging %zu\n", bytes, dense_in_bytes);
            std::exit(1);
        }
        CK(cudaMemcpyAsync(dense_in_host, src, bytes, cudaMemcpyDeviceToHost, st));
        CK(cudaEventRecord(dense_ev_in, st));
        dense_pub_bytes = bytes;
        dense_pub_q8 = q8;
        dense_pub_gen = dense_gen;
    }
    void dense_launch_slice(const Mat& w, const MatSlice& sl, const void* inp, float* dst, int T,
                            cudaStream_t stream, strata::prefill::Gemm* g) {
        if (T > kGemmT) {
            g->native((const uint16_t*) inp, w.type, sl.d, dst, T, sl.rows, w.n_in);
            return;
        }
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, sl.d, (const char*) inp + (size_t) c0 * qb,
                           dst + (size_t) c0 * sl.rows, w.n_in, sl.rows, nc, stream);
        }
    }
    void dense_mmq_slice(const Mat& w, const MatSlice& sl, const void* inp, float* out, int T, cudaStream_t stream) {
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, sl.d, (const char*) inp + (size_t) c0 * qb,
                           out + (size_t) c0 * sl.rows, w.n_in, sl.rows, nc, stream);
        }
    }
    /// y [T][n_out] = W x with W's output rows split across dense_devs: each card computes its row slice, the peers'
    /// slices return through pinned host slots and are written into the full GPU0 output with 2D copies.
    void dense_apply(const Mat& w, const void* q, float* out, int T) {
        const bool q8 = T <= kGemmT;
        const void* in0 = q8 ? q : (const void*) x16;
        const MatSlice& s0 = w.slices[0];
        if (dense_peers.empty()) {
            dense_launch_slice(w, s0, in0, out, T, st, gemm);
            return;
        }
        dense_prepare(in0, w.n_in, T);
        dense_launch_slice(w, s0, in0, dense_part0, T, st, gemm);
        CK(cudaMemcpy2DAsync(out + s0.row0, (size_t) w.n_out * 4, dense_part0, (size_t) s0.rows * 4,
                             (size_t) s0.rows * 4, (size_t) T, cudaMemcpyDeviceToDevice, st));
        for (DensePeer& dp : dense_peers) {
            const MatSlice* ps = nullptr;
            for (const MatSlice& sl : w.slices)
                if (sl.device == dp.device) { ps = &sl; break; }
            if (!ps) continue;
            CK(cudaSetDevice(dp.device));
            if (dp.staged_gen != dense_pub_gen) {
                CK(cudaStreamWaitEvent(dp.stream, dense_ev_in, 0));
                void* idst = dense_pub_q8 ? dp.q8_in : (void*) dp.x16_in;
                CK(cudaMemcpyAsync(idst, dense_in_host, dense_pub_bytes, cudaMemcpyHostToDevice, dp.stream));
                dp.staged_gen = dense_pub_gen;
            }
            const void* pinp = dense_pub_q8 ? (const void*) dp.q8_in : (const void*) dp.x16_in;
            DensePeer::Slot& slot = dp.slots[(size_t) (dp.slot_next++ % (int) dp.slots.size())];
            dense_launch_slice(w, *ps, pinp, dp.part, T, dp.stream, dp.gemm.get());
            CK(cudaStreamWaitEvent(dp.stream, slot.free, 0));
            const size_t sb = (size_t) T * (size_t) ps->rows * 4;
            CK(cudaMemcpyAsync(slot.host, dp.part, sb, cudaMemcpyDeviceToHost, dp.stream));
            CK(cudaEventRecord(slot.ready, dp.stream));
            CK(cudaSetDevice(0));
            CK(cudaStreamWaitEvent(st, slot.ready, 0));
            CK(cudaMemcpy2DAsync(out + ps->row0, (size_t) w.n_out * 4, slot.host, (size_t) ps->rows * 4,
                                 (size_t) ps->rows * 4, (size_t) T, cudaMemcpyHostToDevice, st));
            CK(cudaEventRecord(slot.free, st));
        }
        CK(cudaSetDevice(0));
    }
    /// A group of matrices sharing one input (qkv + gate, or q + k + v): one peer input staging, one output D2H
    /// and one ready event per peer for the whole group.
    void dense_apply_group(const Mat* const* ws, float* const* outs, int cnt, const void* q, int T) {
        if (cnt <= 0) return;
        bool ok = dense_mode && !dense_peers.empty();
        for (int i = 0; i < cnt && ok; ++i) {
            if (!ws[i] || !ws[i]->split() || ws[i]->n_in != ws[0]->n_in) ok = false;
        }
        if (ok) {
            for (const DensePeer& dp : dense_peers) {
                for (int i = 0; i < cnt && ok; ++i) {
                    bool found = false;
                    for (const MatSlice& sl : ws[i]->slices)
                        if (sl.device == dp.device) found = true;
                    if (!found) ok = false;
                }
            }
        }
        if (!ok) {
            for (int i = 0; i < cnt; ++i)
                if (ws[i] && ws[i]->split()) dense_apply(*ws[i], q, outs[i], T);
                else if (ws[i]) apply(*ws[i], q, outs[i], T);
            return;
        }
        const bool q8 = T <= kGemmT;
        const void* in0 = q8 ? q : (const void*) x16;
        dense_prepare(in0, ws[0]->n_in, T);
        for (int i = 0; i < cnt; ++i) {
            const MatSlice& s0 = ws[i]->slices[0];
            dense_launch_slice(*ws[i], s0, in0, dense_part0, T, st, gemm);
            CK(cudaMemcpy2DAsync(outs[i] + s0.row0, (size_t) ws[i]->n_out * 4, dense_part0,
                                 (size_t) s0.rows * 4, (size_t) s0.rows * 4, (size_t) T,
                                 cudaMemcpyDeviceToDevice, st));
        }
        for (DensePeer& dp : dense_peers) {
            CK(cudaSetDevice(dp.device));
            if (dp.staged_gen != dense_pub_gen) {
                CK(cudaStreamWaitEvent(dp.stream, dense_ev_in, 0));
                void* idst = dense_pub_q8 ? dp.q8_in : (void*) dp.x16_in;
                CK(cudaMemcpyAsync(idst, dense_in_host, dense_pub_bytes, cudaMemcpyHostToDevice, dp.stream));
                dp.staged_gen = dense_pub_gen;
            }
            const void* pinp = dense_pub_q8 ? (const void*) dp.q8_in : (const void*) dp.x16_in;
            const MatSlice* ps[8] = {};
            size_t off_f[8] = {};
            int idx[8] = {};
            int n = 0;
            size_t total_f = 0;
            for (int i = 0; i < cnt; ++i) {
                for (const MatSlice& sl : ws[i]->slices)
                    if (sl.device == dp.device) {
                        ps[n] = &sl;
                        idx[n] = i;
                        off_f[n] = total_f;
                        total_f += (size_t) T * (size_t) sl.rows;
                        ++n;
                        break;
                    }
            }
            if (n == 0) {
                CK(cudaSetDevice(0));
                continue;
            }
            DensePeer::Slot& slot = dp.slots[(size_t) (dp.slot_next++ % (int) dp.slots.size())];
            for (int j = 0; j < n; ++j)
                dense_launch_slice(*ws[idx[j]], *ps[j], pinp, dp.part + off_f[j], T, dp.stream, dp.gemm.get());
            CK(cudaStreamWaitEvent(dp.stream, slot.free, 0));
            const size_t sb = total_f * 4;
            CK(cudaMemcpyAsync(slot.host, dp.part, sb, cudaMemcpyDeviceToHost, dp.stream));
            CK(cudaEventRecord(slot.ready, dp.stream));
            CK(cudaSetDevice(0));
            CK(cudaStreamWaitEvent(st, slot.ready, 0));
            for (int j = 0; j < n; ++j) {
                const size_t offb = off_f[j] * 4;
                CK(cudaMemcpy2DAsync(outs[idx[j]] + ps[j]->row0, (size_t) ws[idx[j]]->n_out * 4,
                                     (const uint8_t*) slot.host + offb, (size_t) ps[j]->rows * 4,
                                     (size_t) ps[j]->rows * 4, (size_t) T, cudaMemcpyHostToDevice, st));
            }
            CK(cudaEventRecord(slot.free, st));
        }
        CK(cudaSetDevice(0));
    }
    bool dense_shared_active(const Layer& L) const {
        if (!dense_mode || dense_shared_pi < 0 || dense_shared_pi >= (int) dense_peers.size()) return false;
        const int dev = dense_peers[(size_t) dense_shared_pi].device;
        return L.sh_gate.split() && L.sh_gate.slices[0].device == dev && L.sh_up.split() &&
               L.sh_up.slices[0].device == dev && L.sh_down.split() && L.sh_down.slices[0].device == dev;
    }
    void dense_shared_launch(const Layer& L, int T) {
        if (!dense_shared_active(L)) return;
        DensePeer& dp = dense_peers[(size_t) dense_shared_pi];
        const auto& g = m->g;
        const int N = (int) g.n_embd, FS = (int) g.n_ff_shexp;
        const bool q8 = T <= kGemmT;
        const size_t inb = q8 ? K::native_q8_1_bytes(N, 1) * (size_t) T : (size_t) N * (size_t) T * 2;
        if (inb > sh_in_bytes) {
            std::fprintf(stderr, "strata-q36: shared expert input %zu exceeds staging %zu\n", inb, sh_in_bytes);
            std::exit(1);
        }
        CK(cudaMemcpyAsync(sh_in_host, q8 ? (const void*) xq : (const void*) x16, inb,
                           cudaMemcpyDeviceToHost, st));
        CK(cudaEventRecord(sh_ev_in, st));
        CK(cudaSetDevice(dp.device));
        CK(cudaStreamWaitEvent(dp.stream, sh_ev_in, 0));
        if (q8) CK(cudaMemcpyAsync(dp.sh_q8, sh_in_host, inb, cudaMemcpyHostToDevice, dp.stream));
        else CK(cudaMemcpyAsync(dp.sh_x16, sh_in_host, inb, cudaMemcpyHostToDevice, dp.stream));
        const MatSlice& sg = L.sh_gate.slices[0];
        const MatSlice& su = L.sh_up.slices[0];
        const MatSlice& sd = L.sh_down.slices[0];
        if (!q8) {
            dp.gemm->native((const uint16_t*) dp.sh_x16, L.sh_gate.type, sg.d, dp.sh_g, T, FS, N);
            dp.gemm->native((const uint16_t*) dp.sh_x16, L.sh_up.type, su.d, dp.sh_u, T, FS, N);
            k_swiglu<<<grid1((int64_t) T * FS), kThreads, 0, dp.stream>>>(dp.sh_g, dp.sh_u, dp.sh_h,
                                                                          (int64_t) T * FS);
            k_to_f16<<<grid1((int64_t) T * FS), kThreads, 0, dp.stream>>>(dp.sh_h, (__half*) dp.sh_x16,
                                                                          (int64_t) T * FS);
            dp.gemm->native((const uint16_t*) dp.sh_x16, L.sh_down.type, sd.d, dp.sh_sy, T, N, FS);
        } else {
            dense_mmq_slice(L.sh_gate, sg, dp.sh_q8, dp.sh_g, T, dp.stream);
            dense_mmq_slice(L.sh_up, su, dp.sh_q8, dp.sh_u, T, dp.stream);
            K::native_swiglu_quantize_q8_1(dp.sh_g, dp.sh_u, dp.sh_hq, FS, T, dp.stream);
            dense_mmq_slice(L.sh_down, sd, dp.sh_hq, dp.sh_sy, T, dp.stream);
        }
        CK(cudaStreamWaitEvent(dp.stream, sh_out_free, 0));
        CK(cudaMemcpyAsync(sh_out_host, dp.sh_sy, (size_t) T * N * 4, cudaMemcpyDeviceToHost, dp.stream));
        CK(cudaEventRecord(sh_ready, dp.stream));
        CK(cudaSetDevice(0));
    }
    void dense_shared_finish(int T) {
        if (dense_shared_pi < 0) return;
        const int N = (int) m->g.n_embd;
        CK(cudaStreamWaitEvent(st, sh_ready, 0));
        CK(cudaMemcpyAsync(sy, sh_out_host, (size_t) T * N * 4, cudaMemcpyHostToDevice, st));
        CK(cudaEventRecord(sh_out_free, st));
    }
    /// y [T][n_out] = W x [T][n_in] on the native MMVQ, 8 columns per launch.
    void mm(const Mat& w, const float* xin, float* out, int T) {
        prep(xin, w.n_in, T, q8);
        apply(w, q8, out, T);
    }
    /// y [T][n_out] = W [n_out][n_in] (f32) x [T][n_in]: a decode batch on the warp-per-row kernel, a prompt chunk on
    /// cuBLAS's FP32 GEMM (the router and the GDN alpha / beta stay in FP32, as llama.cpp keeps them).
    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
        if (T <= kGemmT) {
            k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            return;
        }
        static const bool blas_f32 = std::getenv("STRATA_Q36_BLAS_F32") != nullptr;   // the hipBLAS / cuBLAS SGEMM (A/B)
        if (!blas_f32 && n_in % 4 == 0) {
            // K split so that about 128 blocks run (the partials summed in a fixed order: deterministic); TM = 4 rows per
            // thread for the 256-wide router, 1 for the narrow ones (alpha / beta 32, the gate 1)
            const int tm = n_out > 64 ? 4 : 1;
            const int gx = (n_out + 63) / 64, gy = (T + 16 * tm - 1) / (16 * tm);
            const int want = std::max(1, std::min(kSplitK, 128 / std::max(1, gx * gy)));
            const int kz = (n_in / want + 15) / 16 * 16;
            const int splits = (n_in + kz - 1) / kz;
            float* dst = splits > 1 ? sk_part : out;
            if (tm == 4) k_sgemm_nt<4><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            else k_sgemm_nt<1><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            if (splits > 1)
                k_sum_splits<<<grid1((int64_t) T * n_out), kThreads, 0, st>>>(sk_part, out, (int64_t) T * n_out, splits);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W, n_in, xin, n_in, &zero, out, n_out) !=
            CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "strata-q36: cublasSgemm failed\n");
            std::exit(1);
        }
    }

    /// A batch above kGemmT tokens (a prompt chunk) runs its projections as GEMMs (prefill::Gemm::native: the GGUF
    /// blocks dequantized to FP16, the activations FP16); a decode batch on the native MMVQ (q8_1 activations).
    static constexpr int kGemmT = 8;
    void prep(const float* xin, int n, int T, void* q) {
        if (T > kGemmT) {
            k_to_f16<<<grid1((int64_t) n * T), kThreads, 0, st>>>(xin, x16, (int64_t) n * T);
            dense_touch();
        } else {
            quant(xin, n, T, q);
        }
    }
    void apply(const Mat& w, const void* q, float* out, int T) {
        if (w.split()) { dense_apply(w, q, out, T); return; }
        if (T > kGemmT) gemm->native((const uint16_t*) x16, w.type, w.d, out, T, w.n_out, w.n_in);
        else mmq(w, q, out, T);
    }
    /// x [T][n] -> its q8_1 image (T contiguous columns: one vector of T * n), for every matrix that reads x.
    void quant(const float* xin, int n, int T, void* q) {
        K::native_quantize_q8_1(xin, q, n * T, 1, st);
        dense_touch();
    }
    // ---- decode kernels of this engine (q36_kernels.cuh), each the old kernel's bits (STRATA_Q36_VERIFY=1 compares)
    bool fast_k = std::getenv("STRATA_Q36_OLD_KERNELS") == nullptr;
    bool verify_k = std::getenv("STRATA_Q36_VERIFY") != nullptr;
    float* vbuf = nullptr;                       // verify scratch
    long long v_calls = 0, v_bad = 0;
    std::map<std::string, long long> v_by;   // mismatches per check
    void verify_cmp(const char* what, const float* a, const float* b, size_t n, const std::string& tag = "") {
        CK(cudaStreamSynchronize(st));
        std::vector<float> ha(n), hb(n);
        CK(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        if (std::memcmp(ha.data(), hb.data(), n * 4) != 0) {
            ++v_bad;
            size_t i = 0;
            while (i < n && std::memcmp(&ha[i], &hb[i], 4) == 0) ++i;
            if (++v_by[what] <= 3)
                std::fprintf(stderr, "strata-q36 VERIFY MISMATCH %s%s: first at %zu of %zu: new %g old %g (bits %08x %08x)\n", what,
                             tag.c_str(), i, n, (double) ha[i], (double) hb[i], *(unsigned*) &ha[i], *(unsigned*) &hb[i]);
        }
    }
    /// A Q8_0 matrix that is not on the packed decode kernel (the shared expert, attention k / v: fewer than 2048
    /// rows) for T <= 8 columns: one warp per row (q36k::k_q8_rows) in place of the 4-warp block of
    /// native_small_mmvq_kernel; the same bits.
    bool q8_small(const Mat& w, const void* q, float* out, int T) {
        if (w.split() || !fast_k || w.type != 8 || T < 1 || T > 8 || w.n_in % 32 != 0) return false;
        if (K::native_q8_0_packed_eligible(w.n_in, w.n_out) && K::native_q8_0_packed_enabled()) return false;
        const int nb = w.n_in / 32;
        if (nb > 64) return false;
        const void* wp = w.d;
        const half* dpl = nullptr;
        const int NJ = nb <= 32 ? 1 : 2;
#define Q36_Q8(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (NJ == 1) q36k::launch_q8_rows<NCV, 1, false>(wp, dpl, q, out, nb, w.n_out, st);                  \
        else q36k::launch_q8_rows<NCV, 2, false>(wp, dpl, q, out, nb, w.n_out, st);                          \
        break;
        switch (T) { Q36_Q8(1) Q36_Q8(2) Q36_Q8(3) Q36_Q8(4) Q36_Q8(5) Q36_Q8(6) Q36_Q8(7) Q36_Q8(8) }
#undef Q36_Q8
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
            for (int c0 = 0; c0 < T; c0 += 8) {
                const int nc = std::min(8, T - c0);
                K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, vbuf + (size_t) c0 * w.n_out, w.n_in, w.n_out,
                               nc, st);
            }
            verify_cmp("q8_small", out, vbuf, (size_t) T * w.n_out,
                       " n_in " + std::to_string(w.n_in) + " n_out " + std::to_string(w.n_out) + " T " + std::to_string(T));
        }
        return true;
    }
    // ---- the q8_1 images produced by the norm kernels themselves (fast_k, T <= kGemmT): xq_ready = the layer's input h is
    // already quantized in xq (k_moe_out_small of the layer before), xq_post = the MoE input h is (k_add_rms_q)
    bool xq_ready = false, xq_post = false;
    void* vq = nullptr;
    void verify_q8(const char* what, const float* hsrc, int T, const std::string& tag) {
        const int N = (int) m->g.n_embd;
        const size_t qb = K::native_q8_1_bytes(N, 1);
        if (!vq) CK(cudaMalloc(&vq, qb * 8));
        K::native_quantize_q8_1(hsrc, vq, N * T, 1, st);
        const long long before = v_bad;
        verify_cmp(what, (const float*) xq, (const float*) vq, qb * (size_t) T / 4, tag);
        if (v_bad != before && std::getenv("STRATA_Q36_VDEBUG") && v_by[what] <= 2) {   // a mismatching block, on the host
            std::vector<uint8_t> a(qb * (size_t) T), b(qb * (size_t) T);
            std::vector<float> hv((size_t) N * T);
            CK(cudaMemcpy(a.data(), xq, a.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), vq, b.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hv.data(), hsrc, hv.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t o = 0; o < a.size(); o += 36)
                if (std::memcmp(&a[o], &b[o], 36) != 0) {
                    const size_t blk = o / 36;
                    float v[32], t[32];
                    for (int l = 0; l < 32; ++l) v[l] = t[l] = hv[blk * 32 + (size_t) l];
                    for (int off = 16; off > 0; off >>= 1) {   // the xor butterfly, lane by lane
                        float u[32];
                        for (int l = 0; l < 32; ++l) u[l] = t[l] + t[l ^ off];
                        std::memcpy(t, u, sizeof(u));
                    }
                    unsigned ds_a, ds_b;
                    const __half t0h = __float2half(t[0]);   // host side: __half_as_ushort is __device__ only
                    unsigned short t0bits;
                    std::memcpy(&t0bits, &t0h, sizeof(t0bits));
                    std::memcpy(&ds_a, &a[o], 4);
                    std::memcpy(&ds_b, &b[o], 4);
                    std::fprintf(stderr, "VDEBUG block %zu: ds new %08x old %08x, qs bytes %s, cpu butterfly sum %.9g (half %04x)\n",
                                 blk, ds_a, ds_b, std::memcmp(&a[o + 4], &b[o + 4], 32) == 0 ? "equal" : "DIFFER", (double) t[0],
                                 (unsigned) t0bits);
                    break;
                }
        }
    }
    void prep_in(int T) {
        if (xq_ready && T <= kGemmT) {
            xq_ready = false;
            return;
        }
        xq_ready = false;
        prep(h, (int) m->g.n_embd, T, xq);
    }
    void add_rms_post(const Layer& L, int T) {
        const int N = (int) m->g.n_embd;
        xq_post = false;
        if (fast_k && T <= kGemmT) {
            if (verify_k) {
                if (!vx_) {
                    CK(cudaMalloc((void**) &vx_, (size_t) 8 * 2048 * 4));
                    CK(cudaMalloc((void**) &vh_, (size_t) 8 * 2048 * 4));
                }
                CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
                k_add_rms<<<T, kThreads, 0, st>>>(vx_, y, L.post_norm, vh_, N, m->eps);
            }
            q36k::k_add_rms_q<<<T, 256, 0, st>>>(x, y, L.post_norm, h, (q36k::QB*) xq, N, m->eps);
            xq_post = true;
            dense_touch();
            if (verify_k) {
                verify_cmp("add_rms x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                verify_cmp("add_rms h", h, vh_, (size_t) T * N, " T " + std::to_string(T));
                verify_q8("add_rms q8", h, T, " T " + std::to_string(T));
            }
            return;
        }
        k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.post_norm, h, N, m->eps);
        dense_touch();
    }
    /// The shared expert's gate + up + SwiGLU + q8_1 image (into q8) for T <= 4 rows in one launch (q36k::k_sh_gu), else false.
    bool shared_gu(const Layer& L, int T) {
        const int FS = (int) m->g.n_ff_shexp;
        const Mat &a = L.sh_gate, &b = L.sh_up;
        if (a.split() || b.split()) return false;
        if (!fast_k || T < 1 || T > 4 || a.type != 8 || b.type != 8 || a.n_in != b.n_in || a.n_out != FS || b.n_out != FS ||
            a.n_in % 32 != 0 || a.n_in / 32 > 64 || a.n_in / 32 <= 32 || FS % 32 != 0 ||
            (K::native_q8_0_packed_eligible(a.n_in, a.n_out) && K::native_q8_0_packed_enabled()))
            return false;
        const int nb = a.n_in / 32;
        const dim3 grid((unsigned) (FS / 32));
        const bool pkd = false;
        const uint8_t* wa = a.d;
        const uint8_t* wb = b.d;
        const half* da = nullptr;
        const half* db = nullptr;
#define Q36_SH(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (pkd)                                                                                             \
            q36k::k_sh_gu<NCV, 2, true><<<grid, 1024, 0, st>>>(wa, da, wb, db, (const q36k::QB*) xq,        \
                                                               (q36k::QB*) q8, nb, FS);                      \
        else                                                                                                 \
            q36k::k_sh_gu<NCV, 2, false><<<grid, 1024, 0, st>>>(wa, nullptr, wb, nullptr, (const q36k::QB*) xq, \
                                                                (q36k::QB*) q8, nb, FS);                     \
        break;
        switch (T) { Q36_SH(1) Q36_SH(2) Q36_SH(3) Q36_SH(4) }
#undef Q36_SH
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            if (!vq) CK(cudaMalloc(&vq, K::native_q8_1_bytes(m->g.n_embd, 1) * 8));
            float* vg = vbuf;
            float* vu = vbuf + (size_t) 8 * FS;
            mmq_ref(a, xq, vg, T);
            mmq_ref(b, xq, vu, T);
            K::native_swiglu_quantize_q8_1(vg, vu, vq, FS, T, st);
            verify_cmp("shared_gu q8", (const float*) q8, (const float*) vq, K::native_q8_1_bytes(FS, 1) * (size_t) T / 4,
                       " T " + std::to_string(T));
        }
        return true;
    }
    /// The old products (native MMVQ), for the checks.
    void mmq_ref(const Mat& w, const void* q, float* out, int T) {
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in, w.n_out, nc, st);
        }
    }
    void group_old(const Layer& L, const int32_t* slot_of, int T, unsigned long long* o_ptr, int32_t* o_start, int32_t* o_ng,
                   int32_t* o_dst, int32_t* o_tok, const uint8_t* wb = nullptr) {
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        const uint8_t* bl = wb ? wb : L.blobs;
        if (slot_of)
            k_group_hy<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, slot_of, bl, L.stride, o_ptr, o_start,
                                               o_ng, o_dst, o_tok);
        else
            k_group<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, bl, L.stride, o_ptr, o_start, o_ng, o_dst,
                                            o_tok);
    }
    /// VERIFY: the old grouping of the current `ids` into scratch, compared with grp_ptr / grp_start / n_groups / ent_dst / ent_tok.
    void group_verify(const Layer& L, const int32_t* slot_of, int T) {
        if (!vgrp) CK(cudaMalloc((void**) &vgrp, 2048));
        unsigned long long* o_ptr = (unsigned long long*) vgrp;
        int32_t* o_start = (int32_t*) (o_ptr + 65);
        int32_t* o_ng = o_start + 66;
        int32_t* o_dst = o_ng + 2;
        int32_t* o_tok = o_dst + 64;
        group_old(L, slot_of, T, o_ptr, o_start, o_ng, o_dst, o_tok);
        CK(cudaStreamSynchronize(st));
        int nn = 0, no = 0;
        CK(cudaMemcpy(&nn, n_groups, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&no, o_ng, 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        bool bad = nn != no;
        if (!bad) {
            std::vector<unsigned long long> a((size_t) nn + 1), b((size_t) nn + 1);
            std::vector<int32_t> sa((size_t) nn + 1), sb((size_t) nn + 1), da(64), db(64), ta(64), tb(64);
            CK(cudaMemcpy(a.data(), grp_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), o_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sa.data(), grp_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sb.data(), o_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            const int tot = sa[(size_t) nn];
            CK(cudaMemcpy(da.data(), ent_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(db.data(), o_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ta.data(), ent_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tb.data(), o_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            bad = std::memcmp(a.data(), b.data(), (size_t) nn * 8) != 0 ||
                  std::memcmp(sa.data(), sb.data(), ((size_t) nn + 1) * 4) != 0 ||
                  std::memcmp(da.data(), db.data(), (size_t) tot * 4) != 0 ||
                  std::memcmp(ta.data(), tb.data(), (size_t) tot * 4) != 0;
        }
        if (bad) {
            ++v_bad;
            if (v_bad <= 20) std::fprintf(stderr, "strata-q36 VERIFY MISMATCH group (T %d, groups %d vs %d)\n", T, nn, no);
        }
    }
    bool grouped_by_route = false;   // route_group already filled the group arrays of this layer
    /// The router's top-k and the grouping of the picks in one launch (T <= 8, 256 experts, 8 picks); the logits are in logits_r.
    /// `slot_of`: the hybrid mode's slot table (null: every expert resident).  Returns false when the old kernels must run.
    bool route_group(const Layer& L, const int32_t* slot_of, int T, int ld) {
        const int Kp = (int) m->top_k;
        grouped_by_route = false;
        if (!fast_k || T > 8 || m->g.n_expert != 256 || Kp != 8) return false;
        if (slot_of)
            q36k::k_route_group<true><<<1, dim3(32, 8), 0, st>>>(logits_r, ids, ewts, T, ld, slot_of, L.blobs, L.stride, grp_ptr,
                                                                 grp_start, n_groups, ent_dst, ent_tok);
        else
            q36k::k_route_group<false><<<1, dim3(32, 8), 0, st>>>(logits_r, ids, ewts, T, ld, nullptr, L.blobs, L.stride, grp_ptr,
                                                                  grp_start, n_groups, ent_dst, ent_tok);
        grouped_by_route = true;
        if (verify_k) {
            // the old top-k into scratch, the ids / weights compared, then the old grouping of the new ids
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            int32_t* vid = (int32_t*) (vbuf + 8 * 8192);
            float* vw = vbuf + 8 * 8192 + 64;
            K::native_router_topk(logits_r, vid, vw, 256, Kp, T, st);
            verify_cmp("route ids", (const float*) ids, (const float*) vid, (size_t) T * Kp, " T " + std::to_string(T));
            verify_cmp("route weights", ewts, vw, (size_t) T * Kp, " T " + std::to_string(T));
            group_verify(L, slot_of, T);
        }
        return true;
    }
    /// The routed entries of T rows grouped per expert (k_group; with slot_of the hybrid mode's k_group_hy).
    void group_entries(const Layer& L, const int32_t* slot_of, int T, const uint8_t* wb = nullptr) {
        if (grouped_by_route) {   // route_group did it
            grouped_by_route = false;
            return;
        }
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (fast_k && n_ent <= 64) {
            if (slot_of)
                q36k::k_group_small<true><<<1, 64, 0, st>>>(ids, n_ent, Kp, slot_of, wb ? wb : L.blobs, L.stride, grp_ptr, grp_start,
                                                            n_groups, ent_dst, ent_tok);
            else
                q36k::k_group_small<false><<<1, 64, 0, st>>>(ids, n_ent, Kp, nullptr, wb ? wb : L.blobs, L.stride, grp_ptr, grp_start,
                                                             n_groups, ent_dst, ent_tok);
            if (verify_k) group_verify(L, slot_of, T);
            return;
        }
        group_old(L, slot_of, T, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, wb);
    }
    void* vgrp = nullptr;
    float *vx_ = nullptr, *vh_ = nullptr;
    /// The MoE block's end (k_moe_out) for T rows.
    void moe_end(int T, const int32_t* prow, const float* shared, const float* sgate, const float* wn, float* hout, int sgs = 1) {
        const int N = (int) m->g.n_embd, Kp = (int) m->top_k;
        const bool small = fast_k && T <= 8 && N <= 2048 && N % 256 == 0 && Kp <= 15;
        if (small && verify_k) {
            if (!vx_) {
                CK(cudaMalloc((void**) &vx_, (size_t) 8 * 2048 * 4));
                CK(cudaMalloc((void**) &vh_, (size_t) 8 * 2048 * 4));
            }
            CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
            k_moe_out<<<T, kThreads, 0, st>>>(vx_, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, vh_, N, m->eps);
        }
        if (small) {
            const bool mkq = wn != nullptr && hout == h;   // the next layer's input, quantized here
            q36k::k_moe_out_small<<<T, 1024, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps,
                                                      mkq ? (q36k::QB*) xq : nullptr);
            xq_ready = mkq;
            if (mkq) dense_touch();
            if (verify_k) {
                if (mkq) verify_q8("moe_out q8", hout, T, " T " + std::to_string(T));
                verify_cmp("moe_out x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                if (wn) verify_cmp("moe_out h", hout, vh_, (size_t) T * N, " T " + std::to_string(T));
            }
            return;
        }
        xq_ready = false;
        k_moe_out<<<T, kThreads, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps);
    }
    /// y [T][n_out] = W x from x's q8_1 image, 8 columns per launch.
    void mmq(const Mat& w, const void* q, float* out, int T) {
        if (w.split()) { dense_apply(w, q, out, T); return; }
        if (q8_small(w, q, out, T)) return;
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in,
                           w.n_out, nc, st);
        }
    }

    /// One layer for T rows: x (the residual) += mixer(h); then MoE; x += moe; `hout` = rms(x) * wn (the next norm).
    /// `li` indexes the layer's state; positions *dpos .. + T - 1 (device), p0 the same on the host (eager grids);
    /// `verify`: a verify window - the GDN state is read, not written (commit() writes it for the kept rows).
    void layer(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify,
               const float* wn, float* hout) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, D = (int) g.ssm_state_size;
        const int C = (int) g.ssm_conv_channels;
        const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
        if (!L.attn) {
            float* qkv_b = verify ? v_qkv[li] : qkv;
            float* hc_b = verify ? v_hc[li] : hc;
            float* al_b = verify ? v_alpha[li] : alpha;
            float* be_b = verify ? v_beta[li] : beta;
            prep_in(T);
            {
                const Mat* gw[2] = {&L.qkv, &L.zg};
                float* go[2] = {qkv_b, z};
                dense_apply_group(gw, go, 2, xq, T);
            }
            if (T <= kGemmT) {
                k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(L.alpha, L.beta, h, L.dt, L.ssm_a, al_b, be_b, N,
                                                                      HV);
            } else {
                f32mm(L.alpha, h, al_b, N, HV, T);
                f32mm(L.beta, h, be_b, N, HV, T);
                k_gdn_gb<<<grid1((int64_t) HV * T), kThreads, 0, st>>>(al_b, L.dt, L.ssm_a, be_b, HV, T);
            }
            if (rows_mode) {   // batch rows: a slot's rows (one, or a verify window's two) in sequence on its own state
                k_conv_seq<<<dim3(C / 128, rows_G), 128, 0, st>>>(nullptr, qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, 1,
                                                                  !verify, d_conv_tab + li * n_sess, d_gslot, d_grow0, d_gcnt);
                k_gdn_seq<<<dim3(HV, rows_G), dim3(128, 4), 0, st>>>(nullptr, hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps,
                                                                     gdn_y, HK, HV, 1, !verify, d_S_tab + li * n_sess,
                                                                     d_gslot, d_grow0, d_gcnt);
            } else {
                // one token, a window or a chunk: the same kernels (every token in one launch each), so a decode step and a
                // verify window compute bitwise the same rows and the MTP's greedy text is the plain greedy text.  (Strata's
                // fused single-token kernels are not used here: fused_gdn_conv_l2's 4-tap sum contracts into FMAs
                // differently from k_conv_seq's, a 1-ulp difference in h that the Q8_1 activation rounding can turn into a
                // flipped near-tie later; with them the KL is the same, 1.05x / 0.81x the floor, but MTP would not be exact.)
                // a prompt chunk: tiles of kConvTile tokens side by side (tile mode); else one block per head walks the tokens
                const int tiles = (fast_k && T > kGemmT && !verify) ? (T + kConvTile - 1) / kConvTile : 1;
                k_conv_seq<<<dim3(C / 128, tiles), 128, 0, st>>>(conv[li], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T, !verify);
                if (T > kGemmT && !verify) {   // a prompt chunk: the column-split delta rule, then the norm
                    k_gdn_seq_cols<<<dim3(HV, kGdnColGroups), dim3(128 / kGdnColGroups, 16), 0, st>>>(S[li], hc_b, C, al_b,
                                                                                                      be_b, gdn_y, HK, HV, T);
                    k_gdn_norm<<<dim3(HV, T), 128, 0, st>>>(gdn_y, z, L.ssm_norm, m->eps, gdn_y, HV);
                } else {   // decode, verify windows and commits: one kernel, so a window's rows are a decode step's rows
                    k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[li], hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps, gdn_y, HK, HV,
                                                           T, !verify);
                }
            }
            mm(L.ssm_out, gdn_y, y, T);
        } else {
            prep_in(T);
            {
                const Mat* aw[3] = {&L.wq, &L.wk, &L.wv};
                float* ao[3] = {qg, kx, vx};
                dense_apply_group(aw, ao, 3, xq, T);
            }
            RowSel rs;
            rs.kv_ptrs = d_kv_ptrs;
            rs.layer_k_off = li < kv_koff.size() ? kv_koff[li] : 0;
            rs.layer_v_off = li < kv_voff.size() ? kv_voff[li] : 0;
            rs.layer_ks_off = li < kv_ksoff.size() ? kv_ksoff[li] : 0;
            rs.layer_vs_off = li < kv_vsoff.size() ? kv_vsoff[li] : 0;
            if (rows_mode) {
                rs.cell = d_rcell;
                rs.slot = d_rslot;
                rs.delta = d_rdelta;
                rs.page_tabs = d_page_tabs;
                rs.page_blocks = page_blocks;
            } else {
                rs.page_tabs = d_page_tabs + (size_t) cur * page_blocks;
            }
            if (kv_q8)
                k_attn_prep<KV_I8><<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate, H, HKV, HD,
                                                                         m->n_rot, dpos, ctx, m->rope_base, m->eps, d_delta,
                                                                         mtab_now, rs);
            else if (kv_fp16)
                k_attn_prep<KV_F16><<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate, H, HKV, HD,
                                                                          m->n_rot, dpos, ctx, m->rope_base, m->eps, d_delta,
                                                                          mtab_now, rs);
            else
                k_attn_prep<KV_F32><<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate, H, HKV, HD,
                                                                          m->n_rot, dpos, ctx, m->rope_base, m->eps, d_delta,
                                                                          mtab_now, rs);
            if (T > kGemmT && !rows_mode) {
                // a prompt chunk: scores = Q K^T and out = P V as FP16 GEMMs (FP32 accumulation, FP32 scores) per KV
                // head (its query heads one strided batch over the shared K / V), the causal softmax in between writing
                // FP16 probabilities; the queries in slices whose scores fit
                const int P = (int) p0 + T;
                const int ldp = (P + 7) / 8 * 8;
                const int tq = (int) std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (kAttScoreFloats / ((size_t) H * ldp))));
                const int G = H / HKV;
                const float one = 1.0f, zero = 0.0f;
                if (kv_q8)
                    k_kv_f16<KV_I8><<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>(d_page_tabs + (size_t) cur * page_blocks,
                        d_kv_ptrs, kv_koff[li], kv_voff[li], kv_ksoff[li], kv_vsoff[li], k16, v16, P, HD, HKV);
                else if (kv_fp16)
                    k_kv_f16<KV_F16><<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>(d_page_tabs + (size_t) cur * page_blocks,
                        d_kv_ptrs, kv_koff[li], kv_voff[li], 0, 0, k16, v16, P, HD, HKV);
                else
                    k_kv_f16<KV_F32><<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>(d_page_tabs + (size_t) cur * page_blocks,
                        d_kv_ptrs, kv_koff[li], kv_voff[li], 0, 0, k16, v16, P, HD, HKV);
                k_to_f16<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(q, q16, (int64_t) T * H * HD);
                for (int t0 = 0; t0 < T; t0 += tq) {
                    const int nt = std::min(tq, T - t0);
                    for (int kvh = 0; kvh < HKV; ++kvh) {
                        const __half* Kh = k16 + (size_t) kvh * P * HD;
                        const __half* Qh = q16 + ((size_t) t0 * H + kvh * G) * HD;
                        float* Sh = att_s + (size_t) kvh * G * nt * ldp;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, P, nt, HD, &one, Kh, CUDA_R_16F, HD,
                                                       0, Qh, CUDA_R_16F, H * HD, HD, &zero, Sh, CUDA_R_32F, ldp,
                                                       (long long) nt * ldp, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                            CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "strata-q36: attention scores GEMM failed\n");
                            std::exit(1);
                        }
                    }
                    k_attn_softmax16<<<dim3(nt, H), kThreads, 0, st>>>(att_s, att_p16, ldp, nt, P, (int) p0 + t0,
                                                                       1.0f / sqrtf((float) HD));
                    for (int kvh = 0; kvh < HKV; ++kvh) {
                        const __half* Vh = v16 + (size_t) kvh * P * HD;
                        const __half* Sh = att_p16 + (size_t) kvh * G * nt * ldp;
                        float* Oh = att + ((size_t) t0 * H + kvh * G) * HD;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, P, &one, Vh, CUDA_R_16F, HD,
                                                       0, Sh, CUDA_R_16F, ldp, (long long) nt * ldp, &zero, Oh, CUDA_R_32F,
                                                       H * HD, HD, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                            CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "strata-q36: attention values GEMM failed\n");
                            std::exit(1);
                        }
                    }
                }
                k_gate_mul<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(att, gate, (int64_t) T * H * HD);
            } else {
                // split-K over 256-cell chunks; the chunk grid covers every cell a row can see (graph mode: the whole
                // context, past-the-end chunks return at once)
                const int rows_per = att_rows / H;
                for (int t0 = 0; t0 < T; t0 += rows_per) {
                    const int nt = std::min(rows_per, T - t0);
                    const int nc = graph_mode ? n_chunk
                                              : (int) std::min<int64_t>(n_chunk, (p0 + t0 + nt + kChunkCells - 1) / kChunkCells);
                    if (kv_q8)
                        k_attn_part<KV_I8><<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, dpos, t0, H, HKV, ctx,
                                                                                  1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs);
                    else if (kv_fp16)
                        k_attn_part<KV_F16><<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, dpos, t0, H, HKV, ctx,
                                                                                   1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs);
                    else
                        k_attn_part<KV_F32><<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, dpos, t0, H, HKV, ctx,
                                                                                   1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs);
                    k_attn_merge<<<nt * H, HD, 0, st>>>(pacc, pm, pl, gate, dpos, t0, H, n_chunk, att, rs);
                }
            }
            mm(L.wo, att, y, T);
        }
        add_rms_post(L, T);
        const bool dense_sh = dense_shared_active(L);
        if (dense_sh) {
            if (T <= kGemmT) {
                if (!xq_post) {
                    quant(h, N, T, xq);
                    xq_post = true;
                }
            } else {
                k_to_f16<<<grid1((int64_t) N * T), kThreads, 0, st>>>(h, x16, (int64_t) N * T);
                dense_touch();
            }
            dense_shared_launch(L, T);
        }
        // routed experts (one token: the router and the shared expert's gate in one product, the gate its last row)
        const bool one = T == 1;
        // a decode batch of up to 8 rows takes the router and the shared expert's gate in one product too (rows of 257) when the fused
        // router follows; the prompt chunks and the checks keep the separate products
        const bool ext = one || (fast_k && std::getenv("STRATA_Q36_NO_EXT") == nullptr && !verify_k && T <= kGemmT && g.n_expert == 256 && Kp == 8);
        if (ext) f32mm(L.router_ext, h, logits_r, N, (int) g.n_expert + 1, T);
        else f32mm(L.router, h, logits_r, N, (int) g.n_expert, T);
        // the hybrid rows path: a batch of up to hybrid_t rows; when only the MTP block is hybrid, its every batch
        // (its prompt pass too: no staging buffers then)
        const bool hy_rows = lhy(li) && (T <= hybrid_t || !main_hybrid);
        const bool mmq_rows = !hy_rows && T > kGemmT && use_pf;
        if (!(!mmq_rows && route_group(L, hy_rows ? hy[li].slot_of_d : nullptr, T, ext ? (int) g.n_expert + 1 : (int) g.n_expert)))
            K::native_router_topk(logits_r, ids, ewts, (int) g.n_expert, Kp, T, st);
        const int64_t n_ent = (int64_t) T * Kp;
        const int32_t* prow = nullptr;
        if (hy_rows) {
            moe_hybrid_gpu(L, li, T);
        } else if (T > kGemmT && use_pf) {
            // a prompt chunk: each expert's weights read once for all its rows, on Strata's fused int8 kernels where they
            // cover the layer (fused_on), else on llama.cpp's MMQ.  In the hybrid mode the layer's experts come streamed
            // (stream_take); the routing counts feed the slots' scores there
            const int ne = (int) g.n_expert;
            const bool fz = fused_on[li] != 0;
            const bool i8l = i8_on[li] != 0;   // our int8 kernels (no sorted-row tables: they collect their own groups)
            const bool mql = !fz && !i8l;       // MMQ
            int64_t maxr = 0;
            if (mql || lhy(li)) {
                CK(cudaMemsetAsync(rcnt, 0, (size_t) ne * 4, st));
                k_route_count<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, rcnt);
            }
            if (mql) {
                // MMQ: the entries sorted by expert on the device, gate+up as one [2 FF] product per expert, SwiGLU, down
                // into rows the combine reads through entry -> sorted row
                k_route_scan<<<1, 32, 0, st>>>(rcnt, ne, rbounds, rcur, rmax);
                k_route_scatter<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, Kp, rcur, ent_dst, ent_tok, rinv);
                CK(cudaMemcpyAsync(hpin + 10, rmax, 4, cudaMemcpyDeviceToHost, st));
            }
            if (lhy(li)) CK(cudaMemcpyAsync(h_cnt + li * g.n_expert, rcnt, (size_t) ne * 4, cudaMemcpyDeviceToHost, st));
            if (mql || lhy(li)) {
                CK(cudaStreamSynchronize(st));
                if (lhy(li))
                    for (int x = 0; x < ne; ++x) hy[li].score[(size_t) x] += h_cnt[li * g.n_expert + x];
                maxr = hpin[10];
            }
            const uint8_t* wbase = lhy(li) ? stream_take((int) li) : L.blobs;
            if (fz) {
                // the layer's input to int8 once per token, the rows of each expert grouped on the device (no host wait),
                // then per batch of experts gate/up + SwiGLU + H to int8 + down into the entries' rows (f_slot)
                FQ::quantize_act_native(h, T, N, f_xq, st);
                PF::group(ids, n_ent, Kp, ne, f_scr, f_slot, f_src, st);
                const FQ::NativeGeom ng{L.L.gu_type, L.L.d_type, L.L.gu_row, L.L.d_row, L.L.up_off, L.L.down_off};
                for (int e = 0; e < ne; e += FQ::kQ36MaxBatch) {
                    FQ::Batch b;
                    b.e0 = e;
                    b.e1 = std::min(ne, e + FQ::kQ36MaxBatch);
                    for (int x = b.e0; x < b.e1; ++x) b.blob[x - b.e0] = wbase + (size_t) x * L.stride;
                    FQ::experts_native_ext(b, ng, ne, n_ent, f_scr, f_xq, f_src, f_ha, eparts, st);
                }
                prow = f_slot;
            } else if (i8l) {
                // our int8 expert kernels: the layer's rows quantized once, the groups per expert (blobs from wbase: the streamed ring in the hybrid mode), gate/up + SwiGLU + H to int8 and
                // the down rows into eparts by entry (prow stays null, as the grouped kernels).  A chunk whose experts average few rows takes the grouped kernels (the few-rows route).
                group_entries(L, nullptr, T, wbase);
                if (K::q36_i8_chunk_takes(n_ent, ne, i8_few)) {
                    K::native_expert_i8_quantize(h, T, N, i8x, st);
                    K::native_expert_i8(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, std::min<int64_t>(n_ent, g.n_expert), n_ent, i8x, escr, eparts, st);
                } else {
                    quant(h, N, T, xq);
                    K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
                }
            } else {
                MMQ::quantize(h, ent_tok, mq_x, L.L.gu_type, N, N, n_ent, st);
                MMQ::Product gu;
                gu.w = wbase; gu.type = L.L.gu_type; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = L.stride;
                gu.n = ne; gu.xq = mq_x; gu.bounds = rbounds; gu.ids = ident; gu.total_rows = n_ent; gu.max_rows = maxr;
                gu.dst = mq_gu; gu.ld_dst = 2 * FF;
                mctx->run(gu, st);
                MMQ::swiglu(mq_gu, mq_h, n_ent, FF, false, st);
                MMQ::quantize(mq_h, nullptr, mq_hq, L.L.d_type, FF, FF, n_ent, st);
                MMQ::Product dn;
                dn.w = wbase + L.L.down_off; dn.type = L.L.d_type; dn.w_rows = N; dn.w_cols = FF;
                dn.expert_bytes = L.stride; dn.n = ne; dn.xq = mq_hq; dn.bounds = rbounds; dn.ids = ident;
                dn.total_rows = n_ent; dn.max_rows = maxr; dn.dst = eparts; dn.ld_dst = N;
                mctx->run(dn, st);
                prow = rinv;
            }
            if (lhy(li)) stream_done();
        } else {
            group_entries(L, nullptr, T);
            if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
            K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                     std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
        }
        // the shared expert, scaled by sigmoid(w . h)
        if (dense_sh) {
            dense_shared_finish(T);
        } else {
            if (T > kGemmT) {
                k_to_f16<<<grid1((int64_t) N * T), kThreads, 0, st>>>(h, x16, (int64_t) N * T);
                dense_touch();
            }
            if (T <= kGemmT) {
                if (!shared_gu(L, T)) {
                    apply(L.sh_gate, xq, sg, T);
                    apply(L.sh_up, xq, su, T);
                    K::native_swiglu_quantize_q8_1(sg, su, q8, FS, T, st);   // SwiGLU and its q8_1 image in one launch
                    dense_touch();
                }
                mmq(L.sh_down, q8, sy, T);
            } else {
                apply(L.sh_gate, xq, sg, T);
                apply(L.sh_up, xq, su, T);
                k_swiglu<<<grid1((int64_t) T * FS), kThreads, 0, st>>>(sg, su, shh, (int64_t) T * FS);
                mm(L.sh_down, shh, sy, T);
            }
        }
        if (!ext) f32mm(L.sh_gate_inp, h, sgate, N, 1, T);
        if (hy_rows) moe_hybrid_cpu(li, T);   // the CPU pool's experts (while the GPU runs the rest), merged
        // the combine, the shared expert's gate, the residual add and the next norm in one launch
        moe_end(T, prow, sy, ext ? logits_r + g.n_expert : sgate, wn, hout, ext ? (int) g.n_expert + 1 : 1);
    }

    /// The main model over T rows (device `tok`, positions p0 .. p0 + T - 1, also at *pos0): hmain gets every row's
    /// final normed hidden; `heads` rows from the end get logits (rows [T - heads, T): logits row r - (T - heads)) and
    /// their greedy picks (`pick`).  `verify`: a verify window (the GDN state left for commit()).
    void forward(int T, int64_t p0, int heads, bool graph_mode, bool verify) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && T > hybrid_t && use_pf) {
            std::vector<int> seq;
            for (size_t l = 0; l < m->layers.size(); ++l)
                if (lhy(l)) seq.push_back((int) l);
            stream_begin(seq);
        }
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, N, x, st);
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(x, d_img, d_map, N);   // a picture's cells take its rows
        k_rms<<<T, kThreads, 0, st>>>(x, m->layers[0].attn_norm, h, N, m->eps);   // later layers: from k_moe_out
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const bool last = l + 1 == m->layers.size();
            layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, last ? m->out_norm : m->layers[l + 1].attn_norm,
                  last ? hmain : h);
        }
        if (heads > 0) head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
    }
    // ---- --layer-pipeline execution: one stage's layers (active view), and the serial multi-stage chain (decode / rows / verify)
    void pipeline_stage_layers(int s, int T, int64_t p0, int heads, bool verify, bool graph_mode) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        const int l0 = m->stage_l0[(size_t) s], l1 = m->stage_l1[(size_t) s];
        if (s == 0) {
            K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, N, x, st);
            if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(x, d_img, d_map, N);
            k_rms<<<T, kThreads, 0, st>>>(x, m->layers[0].attn_norm, h, N, m->eps);
        } else {
            k_rms<<<T, kThreads, 0, st>>>(x, m->layers[(size_t) l0].attn_norm, h, N, m->eps);
        }
        for (int l = l0; l < l1; ++l) {
            const bool last_layer = (l + 1 == l1);
            const bool final_model = (s == n_stages - 1) && last_layer;
            const float* wn = final_model ? m->out_norm
                                         : (last_layer ? nullptr : m->layers[(size_t) (l + 1)].attn_norm);
            float* hout = final_model ? hmain : h;
            layer(m->layers[(size_t) l], (size_t) l, T, p0, pos0, graph_mode, verify, wn, hout);
        }
        if (s == n_stages - 1 && heads > 0)
            head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
    }
    /// A single job (decode token / decode rows window / verify window) chained through the stages with pinned-hidden
    /// handoffs; the caller has staged tokens on stage 0 and the rows metadata on every stage.
    void pipeline_run_serial(int T, int64_t p0, int heads, bool verify, bool map_on0) {
        const int N = (int) m->g.n_embd;
        const size_t hb = (size_t) T * (size_t) N * 4;
        const bool rm = rows_mode;
        const int rg = rows_G;
        for (int s = 0; s < n_stages; ++s) {
            use_stage(s);
            StageView& v = stage_views[(size_t) s];
            if (s > 0) {
                CK(cudaStreamWaitEvent(v.st, pipe_ev_out[s - 1][0], 0));
                CK(cudaMemcpyAsync(v.x, pipe_hidden_pin[(size_t) ((s - 1) * pipe_depth)], hb, cudaMemcpyHostToDevice, v.st));
            }
            int32_t* pin = pipe_pos_pin[(size_t) (s * pipe_depth)];
            pin[0] = (int32_t) p0;
            CK(cudaMemcpyAsync(v.pos0, pin, 4, cudaMemcpyHostToDevice, v.st));
            mtab_now = (!rm && img_active && p0 < img_prompt_cells) ? v.d_mtab : nullptr;
            map_on = (s == 0 && map_on0);
            xq_ready = false; xq_post = false; grouped_by_route = false;
            rows_mode = rm; rows_G = rg;
            const bool graph_ok = use_graph && !verify && !img_active && !(s == 0 && map_on0);
            const bool use_g = graph_ok && (rm || (T == 1 && heads > 0));
            auto stage_body = [&] {
                pipeline_stage_layers(s, T, p0, s == n_stages - 1 ? heads : 0, verify, use_g);
            };
            if (use_g) {
                const int row_key = (verify ? 2000 : 1000) + rg * 10 + (T - rg);
                cudaGraphExec_t& gx = rm ? pgraph[(size_t) s][0].row[row_key] : pgraph[(size_t) s][(size_t) cur].g1;
                pipe_graph_exec(gx, v.st, stage_body);
            } else {
                stage_body();
            }
            if (s + 1 < n_stages) {
                CK(cudaMemcpyAsync(pipe_hidden_pin[(size_t) (s * pipe_depth)], v.x, hb, cudaMemcpyDeviceToHost, v.st));
                CK(cudaEventRecord(pipe_ev_out[s][0], v.st));
            } else {
                CK(cudaMemcpyAsync(hlast, v.hmain + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, v.st));
            }
        }
    }

    bool head_split() const { return m && m->head_parts.size() >= 2; }
    bool ensure_head_split() {
        if (head_inited) return !head_fail;
        head_inited = true;
        if (!m || m->head_parts.size() < 2) { head_fail = true; return false; }
        head_max_rows = std::max(1, kVerify);
        const size_t qb = K::native_q8_1_bytes(m->g.n_embd, 1);
        const size_t qbytes = qb * (size_t) head_max_rows;
        CK(cudaStreamSynchronize(st));
        CK(cudaHostAlloc(&head_q8_host, qbytes, cudaHostAllocDefault));
        head_q8_host_bytes = qbytes;
        CK(cudaHostAlloc((void**) &head_pick_host, (size_t) head_max_rows * 4, cudaHostAllocDefault));
        head_devs.clear();
        for (size_t i = 0; i < m->head_parts.size(); ++i) {
            const Model::HeadPart& hp = m->head_parts[i];
            HeadDev hd;
            hd.device = m->head_devs[i];
            hd.row0 = hp.row0;
            hd.rows = hp.rows;
            hd.w = hp.w;
            CK(cudaSetDevice(hd.device));
            if (i > 0) {
                CK(cudaStreamCreateWithFlags(&hd.stream, cudaStreamNonBlocking));
                CK(cudaMalloc(&hd.q8_dev, qbytes));
            } else {
                hd.stream = st;
            }
            CK(cudaMalloc((void**) &hd.logits, (size_t) hd.rows * head_max_rows * 4));
            CK(cudaMalloc((void**) &hd.max_v, (size_t) head_max_rows * 4));
            CK(cudaMalloc((void**) &hd.max_i, (size_t) head_max_rows * 4));
            CK(cudaHostAlloc((void**) &hd.max_v_h, (size_t) head_max_rows * 4, cudaHostAllocDefault));
            CK(cudaHostAlloc((void**) &hd.max_i_h, (size_t) head_max_rows * 4, cudaHostAllocDefault));
            CK(cudaSetDevice(0));
            head_devs.push_back(hd);
        }
        return true;
    }
    void head_part_mmq(const HeadDev& hd, const void* q, int n) {
        const size_t qb = K::native_q8_1_bytes(hd.w.n_in, 1);
        for (int c0 = 0; c0 < n; c0 += 8) {
            const int nc = std::min(8, n - c0);
            K::native_mmvq(hd.w.type, hd.w.d, (const char*) q + (size_t) c0 * qb,
                           hd.logits + (size_t) c0 * hd.w.n_out, hd.w.n_in, hd.w.n_out, nc, hd.stream);
        }
    }
    void head_rows_split(const float* hn, int n, float* lg, int32_t* pk) {
        (void) lg;
        if (!ensure_head_split()) { head_rows(hn, n, lg, pk); return; }
        if (n > head_max_rows) {
            std::fprintf(stderr, "strata-q36: head split rows %d > %d\n", n, head_max_rows);
            std::exit(1);
        }
        const int N = (int) m->g.n_embd;
        const size_t qb = K::native_q8_1_bytes(N, 1);
        const size_t qbytes = qb * (size_t) n;
        CK(cudaSetDevice(head_devs[0].device));
        quant(hn, N, n, q8);
        CK(cudaMemcpyAsync(head_q8_host, q8, qbytes, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        // part 0 on GPU0's stream
        head_part_mmq(head_devs[0], q8, n);
        k_head_max<<<n, kThreads, 0, st>>>(head_devs[0].logits, head_devs[0].rows, head_devs[0].max_v,
                                           head_devs[0].max_i);
        // peer parts in parallel on their own cards/streams
        for (size_t i = 1; i < head_devs.size(); ++i) {
            HeadDev& hd = head_devs[i];
            CK(cudaSetDevice(hd.device));
            CK(cudaMemcpyAsync(hd.q8_dev, head_q8_host, qbytes, cudaMemcpyHostToDevice, hd.stream));
            head_part_mmq(hd, hd.q8_dev, n);
            k_head_max<<<n, kThreads, 0, hd.stream>>>(hd.logits, hd.rows, hd.max_v, hd.max_i);
            CK(cudaSetDevice(0));
        }
        // gather only the per-slice maxima, combine into the global greedy picks
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(head_devs[0].max_v_h, head_devs[0].max_v, (size_t) n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(head_devs[0].max_i_h, head_devs[0].max_i, (size_t) n * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 1; i < head_devs.size(); ++i) {
            HeadDev& hd = head_devs[i];
            CK(cudaStreamSynchronize(hd.stream));
            CK(cudaMemcpy(hd.max_v_h, hd.max_v, (size_t) n * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hd.max_i_h, hd.max_i, (size_t) n * 4, cudaMemcpyDeviceToHost));
        }
        for (int r = 0; r < n; ++r) {
            float bv = -INFINITY;
            int bi = 0;
            for (size_t i = 0; i < head_devs.size(); ++i) {
                const HeadDev& hd = head_devs[i];
                const float v = hd.max_v_h[r];
                if (v > bv) {
                    bv = v;
                    bi = hd.row0 + hd.max_i_h[r];
                }
            }
            head_pick_host[r] = bi;
        }
        CK(cudaMemcpy(pk, head_pick_host, (size_t) n * 4, cudaMemcpyHostToDevice));
    }

    /// logits [n][V] = W_out hn rows, and each row's greedy pick.
    void head_rows(const float* hn, int n, float* lg, int32_t* pk) {
        if (head_split()) { head_rows_split(hn, n, lg, pk); return; }
        const auto& g = m->g;
        mm(m->head, hn, lg, n);
        k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(lg, (int) g.n_vocab, pk, amv, ami, false);
        k_argmax<<<dim3(1, n), kThreads, 0, st>>>(lg, kArgBlocks, pk, amv, ami, true);
    }

    /// The draft head: the MTP block's pick over the first `draft_n` rows of the output matrix only (the lowest token ids are
    /// the most frequent ones).  A draft only proposes: the verify window decides, so a token outside the subset is a
    /// rejected draft and nothing else - the answer is the plain greedy answer whatever draft_n is.  0 = the whole vocabulary.
    int draft_n = 0;
    void head_draft(const float* hn) {
        if (head_split() || m->head.split()) {
            head_rows(hn, 1, logits_m, pick_m);
            return;
        }
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        const Mat& hd = m->head;
        if (!fast_k || draft_n <= 0 || draft_n >= g.n_vocab || draft_n % 8 != 0 || hd.type != 8 || hd.n_in != N || N / 32 != 64) {
            head_rows(hn, 1, logits_m, pick_m);
            return;
        }
        quant(hn, N, 1, q8);
        const uint8_t* pk = nullptr;
        for (const auto& p : m->packed)
            if (p.d == hd.d) pk = p.pd;
        if (pk) {
            const half* dpl = reinterpret_cast<const half*>(pk + (size_t) hd.n_in * hd.n_out);
            q36k::launch_q8_rows<1, 2, true>(pk, dpl, q8, logits_m, 64, draft_n, st);
        } else {
            q36k::launch_q8_rows<1, 2, false>(hd.d, nullptr, q8, logits_m, 64, draft_n, st);
        }
        k_argmax<<<dim3(kArgBlocks, 1), kThreads, 0, st>>>(logits_m, draft_n, pick_m, amv, ami, false);
        k_argmax<<<dim3(1, 1), kThreads, 0, st>>>(logits_m, kArgBlocks, pick_m, amv, ami, true);
    }

    /// The MTP block over T rows: row t reads token tok_m[t] at position p0 + t (also at *pos0_m) and the seed hidden
    /// seeds[t] (the main model's normed hidden of the position before, or the block's own for a chained draft);
    /// hmtp gets each row's normed output.  `draft`: logits of the last row and its pick (`pick_m`).
    void forward_mtp(int T, int64_t p0, const float* seeds, bool draft, bool graph_mode) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && lhy(m->layers.size()) && T > hybrid_t && use_pf) stream_begin({(int) m->layers.size()});
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(y, d_img, d_map, N);
        k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);              // [e | ...]
        k_rms_ld<<<T, kThreads, 0, st>>>(seeds, N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);      // [... | h]
        mm(m->eh_proj, mtp_cat, x, T);
        k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
        layer(m->mtp, m->layers.size(), T, p0, pos0_m, graph_mode, false, m->mtp_shnorm, hmtp);
        if (draft) head_draft(hmtp + (size_t) (T - 1) * N);
    }

    /// After a verify window of T rows: the GDN state takes the first n_keep rows (conv history and recurrence run
    /// again over the rows' kept inputs).
    void commit(int n_keep) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        if (pipeline) {
            for (int s = 0; s < n_stages; ++s) {
                use_stage(s);
                const int l0 = m->stage_l0[(size_t) s], l1 = m->stage_l1[(size_t) s];
                for (int l = l0; l < l1; ++l) {
                    const Layer& L = m->layers[(size_t) l];
                    if (L.attn) continue;
                    k_conv_seq<<<C / 128, 128, 0, st>>>(conv[(size_t) l], v_qkv[(size_t) l], L.conv, hc, C, 2 * HK, m->eps,
                                                         n_keep, true);
                    k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[(size_t) l], v_hc[(size_t) l], C, v_alpha[(size_t) l],
                                                           v_beta[(size_t) l], z, L.ssm_norm, m->eps, nullptr, HK, HV,
                                                           n_keep, true);
                }
            }
            return;
        }
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const Layer& L = m->layers[l];
            if (L.attn) continue;
            k_conv_seq<<<C / 128, 128, 0, st>>>(conv[l], v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, n_keep, true);
            k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[l], v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm, m->eps,
                                                   nullptr, HK, HV, n_keep, true);
        }
    }

    // ---- the hybrid mode
    const Layer& layer_at(int li) const { return li < (int) m->layers.size() ? m->layers[(size_t) li] : m->mtp; }

    /// A streamed forward over the state indices `seq`: the first two layers' experts start copying now.
    void stream_begin(const std::vector<int>& seq) {
        stream_seq = seq;
        stream_pos = 0;
        for (int i = 0; i < 2 && i < (int) seq.size(); ++i) stream_kick(i);
    }
    void stream_kick(int i) {   // the i-th layer of the sequence into staging buffer i % 2, after its last reader
        const int b = i % 2;
        const Layer& L = layer_at(stream_seq[(size_t) i]);
        CK(cudaStreamWaitEvent(cst, ev_used[b], 0));
        // the experts with a VRAM slot come from it (device to device, at VRAM speed), only the others over PCIe; runs
        // of consecutive experts from the same source in one copy each.  STRATA_Q36_STREAM_ALL=1: the whole layer from
        // host memory (the first version: PCIe-bound)
        static const bool all = std::getenv("STRATA_Q36_STREAM_ALL") != nullptr;
        const int ne = (int) m->g.n_expert;
        const Hy& H = hy[(size_t) stream_seq[(size_t) i]];
        // fewer than half the experts resident (a 12 GB card): the one whole-layer copy is faster than many small ones
        // (RTX 3060, UD-Q4_K_XL at 37 of 256: pp2048 1970 whole vs 1540 in runs)
        if (all || 2 * L.n_slots < ne) {
            CK(cudaMemcpyAsync(stage[b], L.hblobs, L.stride * (size_t) ne, cudaMemcpyHostToDevice, cst));
        } else {
            for (int x = 0; x < ne;) {
                const bool dev = H.slot_of[(size_t) x] >= 0;
                int y = x + 1;
                if (dev)   // consecutive slots holding consecutive experts
                    while (y < ne && H.slot_of[(size_t) y] == H.slot_of[(size_t) y - 1] + 1) ++y;
                else
                    while (y < ne && H.slot_of[(size_t) y] < 0) ++y;
                const size_t n = (size_t) (y - x) * L.stride;
                if (dev)
                    CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.blobs + (size_t) H.slot_of[(size_t) x] * L.stride,
                                       n, cudaMemcpyDeviceToDevice, cst));
                else
                    CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.hblobs + (size_t) x * L.stride, n,
                                       cudaMemcpyHostToDevice, cst));
                x = y;
            }
        }
        CK(cudaEventRecord(ev_copy[b], cst));
    }
    const uint8_t* stream_take(int li) {
        if (stream_pos >= (int) stream_seq.size() || stream_seq[(size_t) stream_pos] != li) {
            std::fprintf(stderr, "strata-q36: the expert stream is out of step (layer %d)\n", li);
            std::exit(1);
        }
        const int b = stream_pos % 2;
        CK(cudaStreamWaitEvent(st, ev_copy[b], 0));
        return stage[b];
    }
    void stream_done() {
        const int b = stream_pos % 2;
        CK(cudaEventRecord(ev_used[b], st));
        if (stream_pos + 2 < (int) stream_seq.size()) stream_kick(stream_pos + 2);
        ++stream_pos;
    }

    /// The GPU half of a hybrid MoE: the routing to the host, the resident experts' entries grouped and run.
    void moe_hybrid_gpu(const Layer& L, size_t li, int T) {
        const auto _pt0 = prof_on ? Clock::now() : Clock::time_point{};
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int64_t n_ent = (int64_t) T * Kp;
        CK(cudaMemcpyAsync(h_ids, ids, (size_t) n_ent * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaEventRecord(ev_route, st));
        const bool need_h_host = !peer_all_covered || (cpu_assist_pct > 0 && T >= cpu_assist_min_rows);
        if (need_h_host) {
            if (h_cpy && ev_h_ready && ev_h_staged) {
                CK(cudaEventRecord(ev_h_ready, st));
                CK(cudaStreamWaitEvent(h_cpy, ev_h_ready, 0));
                CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, h_cpy));
                CK(cudaEventRecord(ev_h_staged, h_cpy));
            } else {
                CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, st));
            }
        }
        group_entries(L, hy[li].slot_of_d, T);
        if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
        const bool peer_rows = !peers.empty() && li < m->layers.size() && T <= hybrid_t;
        if (peer_rows && xq_cpy && xq_stage_shared) {
            // one shared D2H staging copy for every peer tier; overlaps GPU0's expert kernel
            const size_t xb = peers[0].xq_bytes * (size_t) T;
            CK(cudaEventRecord(ev_xq_ready, st));
            CK(cudaStreamWaitEvent(xq_cpy, ev_xq_ready, 0));
            CK(cudaMemcpyAsync(xq_stage_shared, xq, xb, cudaMemcpyDeviceToHost, xq_cpy));
            CK(cudaEventRecord(ev_xq_staged, xq_cpy));
        }
        K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                 std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
        if (prof_on) prof_gpu_func_ms += ms_since(_pt0);
    }
    /// --peer-device: entries whose expert lives on the peer card are computed there with card 0's kernels and
    /// activation image; their rows land in the pinned cpu_out buffer (merged by k_merge_cpu like CPU rows).
    /// Build one peer tier's per-layer dispatch table on the host (no CUDA device switch).
    /// Fills P.tab_h; the caller waits the shared xq staging event once, then calls peer_kernel_launch.
    int peer_build_table(int pidx, size_t li, int T) {
        PeerTier& P = peers[(size_t) pidx];
        if (P.comp == nullptr || li >= m->layers.size() || li >= P.slot_of.size()) return 0;
        if (T > hybrid_t) return 0;
        const int Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        if ((int64_t) n_ent > P.cap_ent) return 0;
        std::vector<int> ent;
        ent.reserve((size_t) n_ent);
        const int8_t want = (int8_t) (2 + pidx);
        for (int e = 0; e < n_ent; ++e)
            if (e < (int) h_kind.size() && h_kind[(size_t) e] == want) ent.push_back(e);
        const int n_peer = (int) ent.size();
        if (n_peer == 0) return 0;
        std::stable_sort(ent.begin(), ent.end(), [&](int a, int b) { return h_ids[a] < h_ids[b]; });
        uint8_t* const tabH = (uint8_t*) P.tab_h;
        int32_t* const gsH = (int32_t*) (tabH + P.off_gs);
        int32_t* const edH = (int32_t*) (tabH + P.off_ed);
        int32_t* const etH = (int32_t*) (tabH + P.off_et);
        unsigned long long* const gpH = (unsigned long long*) (tabH + P.off_gp);
        int ng = 0;
        for (int i = 0; i < n_peer;) {
            const int x = h_ids[ent[(size_t) i]];
            gsH[ng] = i;
            gpH[ng] = (unsigned long long) (uintptr_t) P.slot_ptr((int) li, x);
            ++ng;
            while (i < n_peer && h_ids[ent[(size_t) i]] == x) {
                edH[i] = ent[(size_t) i];
                etH[i] = ent[(size_t) i] / Kp;
                ++i;
            }
        }
        gsH[ng] = n_peer;
        ((int32_t*) tabH)[0] = ng;
        return n_peer;
    }

    /// Launch one already-built peer table. Current CUDA device must be the peer card, and the shared
    /// staging event must already be complete.
    int peer_kernel_launch(int pidx, size_t li, int T, int n_peer) {
        PeerTier& P = peers[(size_t) pidx];
        if (P.comp == nullptr || n_peer <= 0) return 0;
        const auto& g = m->g;
        const int64_t ne = (int64_t) g.n_expert;
        const Layer& L = m->layers[li];
        const uint8_t* tabH = (const uint8_t*) P.tab_h;
        const int ng = *(const int32_t*) tabH;
        CK(cudaMemcpyAsync(P.tab, P.tab_h, P.off_et + 4 * (size_t) n_peer, cudaMemcpyHostToDevice, P.comp));
        CK(cudaMemcpyAsync((uint8_t*) P.tab + P.off_gp, tabH + P.off_gp, 8 * (size_t) ng, cudaMemcpyHostToDevice, P.comp));
        const size_t xb = P.xq_bytes * (size_t) T;
        const void* stage = xq_stage_shared ? xq_stage_shared : P.xq_stage;
        CK(cudaMemcpyAsync(P.xq, stage, xb, cudaMemcpyHostToDevice, P.comp));
        K::native_expert_grouped(L.L, (const unsigned long long*) ((uint8_t*) P.tab + P.off_gp),
                                 (const int32_t*) ((uint8_t*) P.tab + P.off_gs),
                                 (const int32_t*) ((uint8_t*) P.tab + P.off_ng),
                                 (const int32_t*) ((uint8_t*) P.tab + P.off_ed),
                                 (const int32_t*) ((uint8_t*) P.tab + P.off_et), std::min<int64_t>(n_peer, ne),
                                 n_peer, P.xq, P.escr, cpu_out, P.comp);
        CK(cudaEventRecord(P.ev_done, P.comp));
        P.entries += n_peer;
        ++P.launches;
        return n_peer;
    }

    /// Peer launch from a tier's own host thread (STRATA_Q36_PEER_THREADS experiment): build + launch.
    int peer_launch(int pidx, size_t li, int T) {
        const int np = peer_build_table(pidx, li, T);
        if (np <= 0) return 0;
        if (ev_xq_staged) CK(cudaEventSynchronize(ev_xq_staged));
        return peer_kernel_launch(pidx, li, T, np);
    }

    /// Synchronous fallback (used only before runners exist): build, wait the shared stage, switch, launch.
    int peer_share(int pidx, size_t li, int T) {
        const int np = peer_build_table(pidx, li, T);
        if (np <= 0) return 0;
        if (ev_xq_staged) CK(cudaEventSynchronize(ev_xq_staged));
        PeerTier& P = peers[(size_t) pidx];
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
        CK(cudaSetDevice(P.device));
        const int n = peer_kernel_launch(pidx, li, T, np);
        CK(cudaSetDevice(prev));
        return n;
    }

    void start_peer_runners() {
        peer_runners.clear();
        for (int p = 0; p < (int) peers.size(); ++p) {
            if (peers[(size_t) p].comp == nullptr) continue;
            auto R = std::make_unique<PeerRunner>();
            R->E = this;
            R->pidx = p;
            PeerRunner* rp = R.get();
            R->thread = std::thread([rp]() {
                const int dev = rp->E->peers[(size_t) rp->pidx].device;
                if (cudaSetDevice(dev) != cudaSuccess) {
                    std::fprintf(stderr, "strata-q36: peer runner CUDA%d: cudaSetDevice failed\n", dev);
                    return;
                }
                int spins = 0;
                for (;;) {
                    const int st = rp->state.load(std::memory_order_acquire);
                    if (st == 3) break;
                    if (st != 1) {
                        if (++spins > 200000) { spins = 0; std::this_thread::yield(); }
                        continue;
                    }
                    spins = 0;
                    const size_t li = rp->li.load(std::memory_order_relaxed);
                    const int T = rp->T.load(std::memory_order_relaxed);
                    int np = 0;
                    try {
                        np = rp->E->peer_launch(rp->pidx, li, T);
                    } catch (...) {
                        np = 0;
                    }
                    rp->last_n.store(np, std::memory_order_relaxed);
                    rp->state.store(2, std::memory_order_release);
                }
            });
            peer_runners.push_back(std::move(R));
        }
    }

    void submit_peer_job(int pidx, size_t li, int T) {
        for (auto& R : peer_runners) {
            if (R->pidx != pidx) continue;
            R->li.store(li, std::memory_order_relaxed);
            R->T.store(T, std::memory_order_relaxed);
            R->state.store(1, std::memory_order_release);
            return;
        }
    }

    int wait_peer_launched(int pidx) {
        for (auto& R : peer_runners) {
            if (R->pidx != pidx) continue;
            int spins = 0;
            while (R->state.load(std::memory_order_acquire) != 2) {
                if (++spins > 100000) { spins = 0; std::this_thread::yield(); }
            }
            return R->last_n.load(std::memory_order_relaxed);
        }
        return 0;
    }

    /// The CPU half: the entries without a slot on the pool (ggml-cpu's arithmetic for the layer's formats), their
    /// rows uploaded and merged into the entries' rows.
    void moe_hybrid_cpu(size_t li, int T) {
#if defined(STRATA_Q36_CPU_POOL)
        namespace C = strata::kernels::cpu;
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        Hy& H = hy[li];
        const Layer& L = layer_at((int) li);
        const auto tw0 = Clock::now();
        while (cudaEventQuery(ev_route) == cudaErrorNotReady) {
        }
        if (prof_on) { prof_route_wait_ms += ms_since(tw0); ++prof_layers; }
        const auto t0 = Clock::now();
        const bool peer_rows = !peers.empty() && li < m->layers.size() && T <= hybrid_t;
        const auto tp0 = Clock::now();
        h_kind.assign((size_t) n_ent, 0);
        std::vector<int> peer_counts(peers.size(), 0);
        int cpu_entries = 0;
        if (peer_rows) {
            const std::vector<int>& slot0 = H.slot_of;
            const std::vector<int8_t>* own = li < peer_owner.size() ? &peer_owner[li] : nullptr;
            for (int e = 0; e < n_ent; ++e) {
                const int x = h_ids[e];
                int8_t k = slot0[(size_t) x] >= 0 ? 0 : 1;
                if (k == 1 && own != nullptr && x >= 0 && (size_t) x < own->size() && (*own)[(size_t) x] >= 0)
                    k = (int8_t) (2 + (*own)[(size_t) x]);
                // CPU assist (T>=min_rows only, never on T=1 decode): deterministic slice of peer-owned entries goes to
                // the CPU pool, which reads the pinned host copy in parallel with GPU0 and the peer cards.
                if (k >= 2 && cpu_assist_pct > 0 && T >= cpu_assist_min_rows) {
                    const unsigned hsel = ((unsigned) e * 2654435761u + (unsigned) li * 40503u) % 100u;
                    if ((int) hsel < cpu_assist_pct) k = 1;
                }
                h_kind[(size_t) e] = k;
                if (k == 1) ++cpu_entries;
                else if (k >= 2) ++peer_counts[(size_t) (k - 2)];
            }
        }
        const bool use_peer_threads = !peer_runners.empty();
        std::vector<char> peer_launched(peers.size(), 0);
        std::vector<int> peer_n(peers.size(), 0);
        int n_peer = 0;
        if (peer_rows) {
            // Build every peer's dispatch table on the host first: this overlaps the tiny xq D2H copy
            // (which was started before GPU0's expert kernel). Then wait the one shared staging event,
            // and launch the peer kernels back-to-back.
            for (size_t p = 0; p < peers.size(); ++p) {
                if (!peer_counts[p] || peers[p].comp == nullptr) continue;
                if (use_peer_threads) {
                    submit_peer_job((int) p, li, T);
                    peer_n[p] = peer_counts[p];
                } else {
                    peer_n[p] = peer_build_table((int) p, li, T);
                }
            }
            const bool any_launch = use_peer_threads || [&] {
                for (int n : peer_n) if (n > 0) return true;
                return false;
            }();
            if (any_launch && !use_peer_threads && ev_xq_staged) CK(cudaEventSynchronize(ev_xq_staged));
            for (size_t p = 0; p < peers.size(); ++p) {
                if (!peer_counts[p] || peers[p].comp == nullptr) continue;
                if (use_peer_threads) {
                    // job already submitted; count is peer_counts
                } else if (peer_n[p] > 0) {
                    PeerTier& P = peers[p];
                    int prev = 0;
                    if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
                    CK(cudaSetDevice(P.device));
                    peer_kernel_launch((int) p, li, T, peer_n[p]);
                    CK(cudaSetDevice(prev));
                }
                if (peer_n[p] > 0) {
                    peer_launched[p] = 1;
                    n_peer += peer_n[p];
                }
            }
        }
        if (prof_on) prof_peer_build_ms += ms_since(tp0);
        // CPU jobs need h_h: its async copy (P1 prefill prefetch) has overlapped peer table building/kernels
        if (peer_rows && cpu_entries > 0 && ev_h_staged) CK(cudaEventSynchronize(ev_h_staged));
        // the missed entries per expert (up to MAXT tokens per job)
        jobs.clear();
        std::vector<char> quantized((size_t) T, 0);
        int n_cpu = 0;
        std::map<int, size_t> open;   // expert -> its job with room
        const bool defer = rows_deferred && li < m->layers.size();
        if (defer) {
            if (row_ids.size() < m->layers.size()) row_ids.resize(m->layers.size());
            row_ids[li].assign(h_ids, h_ids + n_ent);
        }
        for (int e = 0; e < n_ent; ++e) {
            const int x = h_ids[e];
            if (!defer) H.score[(size_t) x] += 1.0;
            const int8_t k = peer_rows ? h_kind[(size_t) e]
                                       : (int8_t) (H.slot_of[(size_t) x] < 0 ? 1 : 0);
            h_miss[e] = k != 0;
            if (k == 0) continue;
            if (k >= 2) continue;   // a peer card computes this entry's row
            ++n_cpu;
            const int t = e / Kp;
            if (!quantized[(size_t) t]) {
                C::native_quant_act(H.fmt, h_h + (size_t) t * N, acts + (size_t) t * C::kNativeActBytes);
                quantized[(size_t) t] = 1;
            }
            auto it = open.find(x);
            if (it == open.end() || jobs[it->second].nt == C::MAXT) {
                C::ExpertJobMulti j;
                j.blob = L.hblobs + (size_t) x * L.stride;
                jobs.push_back(j);
                it = open.insert_or_assign(x, jobs.size() - 1).first;
            }
            C::ExpertJobMulti& j = jobs[it->second];
            j.nact[j.nt] = acts + (size_t) t * C::kNativeActBytes;
            j.out[j.nt] = cpu_out + (size_t) e * N;
            ++j.nt;
        }
        hy_cpu += n_cpu;
        hy_gpu += n_ent - n_cpu - n_peer;
        if (!jobs.empty()) pool->run_split_multi_native(H.fmt, jobs.data(), (int) jobs.size());
        hy_cpu_ms += ms_since(t0);
        const auto twp = Clock::now();
        for (size_t p = 0; p < peers.size(); ++p) {
            if (!peer_launched[p]) continue;
            if (use_peer_threads) wait_peer_launched((int) p);
            CK(cudaEventSynchronize(peers[p].ev_done));
        }
        if (prof_on) prof_peer_wait_ms += ms_since(twp);
        if (n_cpu == 0 && n_peer == 0) return;
        const auto tm0 = Clock::now();
        CK(cudaMemcpyAsync(ecpu, cpu_out, (size_t) n_ent * N * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_miss, h_miss, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
        k_merge_cpu<<<n_ent, kThreads, 0, st>>>(eparts, ecpu, d_miss, N);
        if (prof_on) prof_merge_ms += ms_since(tm0);
#else
        (void) li;
        (void) T;
#endif
    }

    /// The slots to the experts the routing used most (the counts halved each time): at most max_swaps replacements
    /// over all layers, between forwards (the copies are on the engine's stream).
    void rebalance(int max_swaps) {
        static const bool off = std::getenv("STRATA_Q36_FIXED_SLOTS") != nullptr;   // the slots as placed (tests)
        if (!m->hybrid || off || warming) return;
        const int64_t ne = m->g.n_expert;
        int left = max_swaps;
        for (size_t li = 0; li < hy.size() && left > 0; ++li) {
            Hy& H = hy[li];
            const Layer& L = layer_at((int) li);
            const int S = L.n_slots;
            if (S <= 0 || S >= ne) continue;
            std::vector<int> order((size_t) ne);
            for (int x = 0; x < ne; ++x) order[(size_t) x] = x;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return H.score[(size_t) a] > H.score[(size_t) b]; });
            // residents outside the top S, lowest score first: the slots to give away
            std::vector<int> victims;
            for (int s = 0; s < S; ++s) victims.push_back(s);
            std::sort(victims.begin(), victims.end(), [&](int a, int b) {
                return H.score[(size_t) H.exp_in_slot[(size_t) a]] < H.score[(size_t) H.exp_in_slot[(size_t) b]];
            });
            size_t vi = 0;
            bool changed = false;
            for (int i = 0; i < S && left > 0; ++i) {
                const int x = order[(size_t) i];
                if (H.slot_of[(size_t) x] >= 0) continue;
                if (peer_has((int) li, x)) continue;
                while (vi < victims.size()) {
                    const int s = victims[vi];
                    const int y = H.exp_in_slot[(size_t) s];
                    if (H.score[(size_t) y] >= H.score[(size_t) x]) { vi = victims.size(); break; }
                    // y must not be in the top S itself
                    ++vi;
                    H.slot_of[(size_t) y] = -1;
                    H.slot_of[(size_t) x] = s;
                    H.exp_in_slot[(size_t) s] = x;
                    CK(cudaMemcpyAsync(L.blobs + (size_t) s * L.stride, L.hblobs + (size_t) x * L.stride, L.L.bytes,
                                       cudaMemcpyHostToDevice, st));
                    --left;
                    ++hy_swaps;
                    changed = true;
                    break;
                }
                if (vi >= victims.size()) break;
            }
            if (changed)
                CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, st));
            for (double& v : H.score) v *= 0.5;
        }
        CK(cudaStreamSynchronize(st));   // slot_of's host copy is pageable: the upload is done before it changes
    }

    void shrink_att(size_t floats) {
        CK(cudaDeviceSynchronize());
        CK(cudaFree(att_s));
        CK(cudaFree(att_p16));
        kAttScoreFloats = floats;
        att_s = dalloc(kAttScoreFloats);
        att_p16 = dalloc_t<__half>(kAttScoreFloats);
        CK(cudaDeviceSynchronize());
    }
    void reset_graphs() {
        for (auto& v : pgraph)
            for (PipeEGraph& pg : v) {
                if (pg.g1) { CK(cudaGraphExecDestroy(pg.g1)); pg.g1 = nullptr; }
                for (auto& kv : pg.row)
                    if (kv.second) { CK(cudaGraphExecDestroy(kv.second)); kv.second = nullptr; }
                pg.row.clear();
            }
        for (GSet& gset : gsets) {
            for (cudaGraphExec_t* g : {&gset.g1, &gset.gm1})
                if (*g) { CK(cudaGraphExecDestroy(*g)); *g = nullptr; }
            for (auto& g : gset.gv)
                if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        }
        for (auto& kv : row_graphs)
            if (kv.second) CK(cudaGraphExecDestroy(kv.second));
        row_graphs.clear();
    }

    template <class F> void graph_run(cudaGraphExec_t& gx, F body) {
        if (!use_graph) { body(); return; }
        if (!gx) {
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            body();
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&gx, graph, 0));
            CK(cudaGraphDestroy(graph));
        }
        CK(cudaGraphLaunch(gx, st));
    }

    // ---- pictures (--vision).  A request with pictures hands the engine its rows (the encoder's, in prompt order), the
    // cell -> row map of its <|image_pad|> cells and the M-RoPE table of its prompt cells; the cells below the prompt
    // length take their rotary positions from the table, the text after it continues at cell + delta (what the pictures
    // did not use of their cells: llama.cpp's mtmd advances the text position by max(nx, ny) per picture).
    bool img_active = false;
    void set_images(const std::vector<float>& rows, const std::vector<int32_t>& cell_row, const std::vector<int32_t>& mrope,
                    int64_t n_prompt, int32_t delta) {
        const size_t need = rows.size();
        if (pipeline) {
            sync_stages();
            const int prev = stage_device(active_stage);
            StageView& v0 = stage_views[0];
            CK(cudaSetDevice(v0.device));
            if (need > v0.img_cap) {
                CK(cudaDeviceSynchronize());
                if (v0.d_img) CK(cudaFree(v0.d_img));
                CK(cudaMalloc((void**) &v0.d_img, need * 4));
                v0.img_cap = need;
            }
            if (active_stage == 0) { d_img = v0.d_img; img_cap = v0.img_cap; }
            if (need) CK(cudaMemcpy(v0.d_img, rows.data(), need * 4, cudaMemcpyHostToDevice));
            for (int stg = 0; stg < n_stages; ++stg) {
                StageView& v = stage_views[(size_t) stg];
                if (!v.d_mtab) continue;
                CK(cudaSetDevice(v.device));
                CK(cudaMemcpy(v.d_mtab, mrope.data(), mrope.size() * 4, cudaMemcpyHostToDevice));
            }
            CK(cudaSetDevice(prev));
            img_map = cell_row;
            img_prompt_cells = n_prompt;
            img_active = true;
            set_delta(delta);
            return;
        }
        if (need > img_cap) {
            CK(cudaDeviceSynchronize());
            if (d_img) CK(cudaFree(d_img));
            CK(cudaMalloc((void**) &d_img, need * 4));
            img_cap = need;
        }
        CK(cudaMemcpy(d_img, rows.data(), need * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mtab, mrope.data(), mrope.size() * 4, cudaMemcpyHostToDevice));
        img_map = cell_row;
        img_prompt_cells = n_prompt;
        img_active = true;
        set_delta(delta);
    }
    void clear_images() {
        img_map.clear();
        img_active = false;
        img_prompt_cells = 0;
        if (pipeline) {
            for (StageView& v : stage_views) { v.mtab_now = nullptr; v.map_on = false; }
        }
        mtab_now = nullptr;
        map_on = false;
        set_delta(0);
    }
    /// A forward over the cells [c0, c0 + T): the picture rows of its cells, and the table when it is a prompt's.
    void chunk_pictures(int64_t c0, int T) {
        mtab_now = nullptr;
        map_on = false;
        if (!img_active) return;
        if (c0 < img_prompt_cells) mtab_now = d_mtab;
        bool any = false;
        for (int j = 0; j < T; ++j) {
            const int64_t c = c0 + j;
            const int32_t v = c < (int64_t) img_map.size() ? img_map[(size_t) c] : -1;
            h_map[j] = v;
            any = any || v >= 0;
        }
        if (any) {
            CK(cudaMemcpyAsync(d_map, h_map, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            map_on = true;
        }
    }

    /// --layer-pipeline process(): a decode token through the stages, or a prompt split into chunks run as a
    /// three-stage software pipeline (stage 0 on chunk n+1 while stage 1 runs chunk n and stage 2 chunk n-1), with
    /// pinned hidden rings and per-stage events; only stage boundaries move activations.
    template <class OnChunk>
    int64_t process_pipeline(const int32_t* toks, int64_t n, OnChunk on_chunk) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (n == 1) {
            sync_stages();
            ensure_session_pages(cur, pos + 1);
            kv_upload_page_row(cur, true);
            StageView& v0 = stage_views[0];
            pipe_tok_pin[0][0] = toks[0];
            CK(cudaSetDevice(v0.device));
            CK(cudaMemcpyAsync(v0.tok, pipe_tok_pin[0], 4, cudaMemcpyHostToDevice, v0.st));
            bool map_on0 = false;
            if (img_active) {
                const int32_t mv = pos < (int64_t) img_map.size() ? img_map[(size_t) pos] : -1;
                if (mv >= 0) {
                    pipe_map_pin[0][0] = mv;
                    CK(cudaMemcpyAsync(v0.d_map, pipe_map_pin[0], 4, cudaMemcpyHostToDevice, v0.st));
                    map_on0 = true;
                }
            }
            rows_mode = false;
            pipeline_run_serial(1, pos, 1, false, map_on0);
            pos += 1;
            after_rows(1);
            on_chunk(1);
            return 1;
        }
        sync_stages();
        ensure_session_pages(cur, pos + n);
        kv_upload_page_row(cur, true);
        const int64_t pos_base = pos;
        const int nchunks = (int) ((n + tmax - 1) / tmax);
        const int K = std::min(pipe_depth, std::max(1, nchunks));
        auto chunk_T = [&](int c) -> int { return (int) std::min<int64_t>(tmax, n - (int64_t) c * tmax); };
        auto processed_tokens = [&](int upto) -> int64_t {
            int64_t t = 0;
            for (int c = 0; c < upto; ++c) t += chunk_T(c);
            return t;
        };
        auto launch_chunk = [&](int c) {
            const int64_t off = (int64_t) c * tmax;
            const int T = chunk_T(c);
            const int slot = c % K;
            const int64_t p0 = pos_base + off;
            std::memcpy(pipe_tok_pin[(size_t) slot], toks + off, (size_t) T * sizeof(int32_t));
            bool map_on0 = false;
            const bool mtab_flag = img_active && p0 < img_prompt_cells;
            if (img_active) {
                bool any = false;
                int32_t* mp = pipe_map_pin[(size_t) slot];
                for (int j = 0; j < T; ++j) {
                    const int64_t cell = p0 + j;
                    const int32_t mv = cell < (int64_t) img_map.size() ? img_map[(size_t) cell] : -1;
                    mp[j] = mv;
                    any = any || mv >= 0;
                }
                map_on0 = any;
            }
            const size_t hb = (size_t) T * (size_t) N * 4;
            for (int s = 0; s < n_stages; ++s) {
                use_stage(s);
                StageView& v = stage_views[(size_t) s];
                if (s == 0) {
                    CK(cudaMemcpyAsync(v.tok, pipe_tok_pin[(size_t) slot], (size_t) T * 4, cudaMemcpyHostToDevice, v.st));
                    if (map_on0)
                        CK(cudaMemcpyAsync(v.d_map, pipe_map_pin[(size_t) slot], (size_t) T * 4,
                                           cudaMemcpyHostToDevice, v.st));
                } else {
                    CK(cudaStreamWaitEvent(v.st, pipe_ev_out[s - 1][slot], 0));
                    CK(cudaMemcpyAsync(v.x, pipe_hidden_pin[(size_t) ((s - 1) * pipe_depth + slot)], hb,
                                       cudaMemcpyHostToDevice, v.st));
                }
                int32_t* ppin = pipe_pos_pin[(size_t) (s * pipe_depth + slot)];
                ppin[0] = (int32_t) p0;
                CK(cudaMemcpyAsync(v.pos0, ppin, 4, cudaMemcpyHostToDevice, v.st));
                mtab_now = mtab_flag ? v.d_mtab : nullptr;
                map_on = (s == 0 && map_on0);
                xq_ready = false; xq_post = false; grouped_by_route = false;
                rows_mode = false; rows_G = 0;
                pipeline_stage_layers(s, T, p0, (s == n_stages - 1 && c == nchunks - 1) ? 1 : 0, false, false);
                if (s + 1 < n_stages) {
                    CK(cudaMemcpyAsync(pipe_hidden_pin[(size_t) (s * pipe_depth + slot)], v.x, hb,
                                       cudaMemcpyDeviceToHost, v.st));
                    CK(cudaEventRecord(pipe_ev_out[s][slot], v.st));
                } else {
                    CK(cudaMemcpyAsync(hlast, v.hmain + (size_t) (T - 1) * N, (size_t) N * 4,
                                       cudaMemcpyDeviceToDevice, v.st));
                    CK(cudaEventRecord(pipe_ev_done[slot], v.st));
                }
            }
        };
        int next_launch = 0, next_cb = 0;
        while (next_launch < nchunks && next_launch < K) launch_chunk(next_launch++);
        while (next_cb < nchunks) {
            const int slot = next_cb % K;
            CK(cudaSetDevice(stage_views[(size_t) (n_stages - 1)].device));
            CK(cudaEventSynchronize(pipe_ev_done[slot]));
            const int64_t done = processed_tokens(next_cb + 1);
            pos = pos_base + done;
            const bool cont = on_chunk(done);
            ++next_cb;
            if (cont) {
                if (next_launch < nchunks) launch_chunk(next_launch++);
            } else {
                while (next_cb < next_launch) {
                    const int sl = next_cb % K;
                    CK(cudaEventSynchronize(pipe_ev_done[sl]));
                    ++next_cb;
                }
                sync_stages();
                const int64_t proc = processed_tokens(next_cb);
                pos = pos_base + proc;
                return proc;
            }
        }
        sync_stages();
        const int64_t proc = processed_tokens(nchunks);
        pos = pos_base + proc;
        return proc;
    }

    /// The tokens at the current position: a prompt in chunks (eager), one token from the decode graph.  The last
    /// token's logits stay in `logits` (its greedy pick in `pick`), hlast its normed hidden.  With the MTP block the
    /// prompt also runs through it (its K / V for every position: row q reads h_{q-1} and token q).  on_chunk(done) runs
    /// after every chunk; false ends the read there (a cancelled request): the tokens processed are returned.
    template <class F> int64_t process(const int32_t* toks, int64_t n, F on_chunk_) {
        const int N = (int) m->g.n_embd;
        auto on_chunk = [&](int64_t done) -> bool {   // a callback returning void never cancels
            if constexpr (std::is_void_v<decltype(on_chunk_(done))>) {
                on_chunk_(done);
                return true;
            } else {
                return on_chunk_(done);
            }
        };
        if (pipeline) return process_pipeline(toks, n, on_chunk);
        if (n == 1) {
            CK(cudaStreamSynchronize(st));   // the pinned staging is free again
            ensure_session_pages(cur, pos + 1);
            hpin[0] = toks[0];
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            chunk_pictures(pos, 1);
            rows_deferred = true;
            // a prompt cell of a picture request (its rotary position is in the table, its row a picture's) runs eagerly
            if (mtab_now || map_on) forward(1, pos, 1, false, false);
            else graph_run(gs().g1, [&] { forward(1, pos, 1, use_graph, false); });
            mtab_now = nullptr;
            map_on = false;
            rows_deferred = false;
            CK(cudaMemcpyAsync(hlast, hmain, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            pos += 1;
            after_rows(1);
            on_chunk(1);
            return 1;
        }
        for (int64_t i = 0; i < n; i += tmax) {
            const int T = (int) std::min<int64_t>(tmax, n - i);
            CK(cudaStreamSynchronize(st));
            ensure_session_pages(cur, pos + T);
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            chunk_pictures(pos, T);
            forward(T, pos, i + T == n ? 1 : 0, false, false);
            if (m->has_mtp && mtp_d > 0) {
                // seeds: h_{q-1} for each row q: hlast, then this chunk's rows 0 .. T - 2 (in `y`, free here)
                CK(cudaMemcpyAsync(mtp_seed(), hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                if (T > 1)
                    CK(cudaMemcpyAsync(mtp_seed() + N, hmain, (size_t) (T - 1) * N * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(tok_m, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
                forward_mtp(T, pos, mtp_seed(), false, false);
            }
            CK(cudaMemcpyAsync(hlast, hmain + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            pos += T;
            CK(cudaStreamSynchronize(st));
            mtab_now = nullptr;
            map_on = false;
            if (!on_chunk(i + T)) {
                if (m->hybrid) rebalance(hybrid_swaps_after_prompt);
                return i + T;
            }
        }
        if (m->hybrid) rebalance(hybrid_swaps_after_prompt);
        return n;
    }

    // ---- batch rows: one decode window for the next token of several sessions
    struct Row { int slot; int32_t tok; };
    long long win_count = 0;
    std::map<int, cudaGraphExec_t> row_graphs;   // by (rows, groups, kind): graphs of the batch windows
    /// A slot's rows of one window: `n` consecutive cells from the session's position (1: the next token; 2: also an MTP
    /// proposal the window verifies).
    struct Group { int slot; int n; int32_t tok[2]; };
    int32_t rows_pick[kVerify] = {};
    int rows_G_last = 0;   // groups of the window run last (commit_rows takes their keep counts)

    void run_graph_key(int key, const std::function<void()>& body) {
        if (!use_graph) { body(); return; }
        graph_run(row_graphs[key], body);
    }

    /// One window over the groups' rows.  `verify`: a verify window - the GDN state is read, not written (commit_rows writes
    /// it for the kept rows) and the sessions' positions stay.  The greedy picks end up in rows_pick (one per row), every
    /// row's logits in `logits`.  Without verify the sessions' positions advance by their rows.
    void run_rows(const Group* gr, int G, bool verify) {
        sess[(size_t) cur].pos = pos;
        if (pipeline) {
            sync_stages();
            int64_t pmax = 0;
            int T = 0;
            for (int g = 0; g < G; ++g) {
                const Sess& ss = sess[(size_t) gr[g].slot];
                hrow_gslot()[g] = gr[g].slot;
                hrow_grow0()[g] = T;
                hrow_gcnt()[g] = gr[g].n;
                for (int j = 0; j < gr[g].n; ++j) {
                    hrow_tok()[T] = gr[g].tok[j];
                    hrow_cell()[T] = (int32_t) (ss.pos + j);
                    hrow_slot()[T] = gr[g].slot;
                    hrow_delta()[T] = ss.rdelta;
                    ++T;
                }
                pmax = std::max<int64_t>(pmax, ss.pos + gr[g].n - 1);
            }
            for (int g = 0; g < G; ++g) ensure_session_pages(gr[g].slot, sess[(size_t) gr[g].slot].pos + gr[g].n);
            for (int s = 0; s < n_stages; ++s) {
                use_stage(s);
                if (s == 0) CK(cudaMemcpyAsync(tok, hrow_tok(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(d_rcell, hrow_cell(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(d_rslot, hrow_slot(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(d_rdelta, hrow_delta(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(d_gslot, hrow_gslot(), (size_t) G * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(d_grow0, hrow_grow0(), (size_t) G * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(d_gcnt, hrow_gcnt(), (size_t) G * 4, cudaMemcpyHostToDevice, st));
                for (int g = 0; g < G; ++g) {
                    const int sid = gr[g].slot;
                    CK(cudaMemcpyAsync((uint8_t*) d_page_tabs + (size_t) sid * page_blocks * 4,
                                       sess[(size_t) sid].kv_page.data(), (size_t) page_blocks * 4,
                                       cudaMemcpyHostToDevice, st));
                }
            }
            StageView& vl = stage_views[(size_t) (n_stages - 1)];
            CK(cudaSetDevice(vl.device));
            rows_mode = true;
            rows_G = G;
            rows_deferred = true;
            pipeline_run_serial(T, pmax, T, verify, false);
            rows_deferred = false;
            rows_mode = false;
            CK(cudaMemcpyAsync(hrow_pick(), vl.pick, (size_t) T * 4, cudaMemcpyDeviceToHost, vl.st));
            CK(cudaStreamSynchronize(vl.st));
            for (int r = 0; r < T; ++r) rows_pick[r] = hrow_pick()[r];
            if (!verify)
                for (int g = 0; g < G; ++g) sess[(size_t) gr[g].slot].pos += gr[g].n;
            pos = sess[(size_t) cur].pos;
            rows_G_last = G;
            return;
        }
        CK(cudaStreamSynchronize(st));   // the pinned staging is free again
        int64_t pmax = 0;
        int T = 0;
        for (int g = 0; g < G; ++g) {
            const Sess& ss = sess[(size_t) gr[g].slot];
            hrow_gslot()[g] = gr[g].slot;
            hrow_grow0()[g] = T;
            hrow_gcnt()[g] = gr[g].n;
            for (int j = 0; j < gr[g].n; ++j) {
                hrow_tok()[T] = gr[g].tok[j];
                hrow_cell()[T] = (int32_t) (ss.pos + j);
                hrow_slot()[T] = gr[g].slot;
                hrow_delta()[T] = ss.rdelta;
                ++T;
            }
            pmax = std::max<int64_t>(pmax, ss.pos + gr[g].n - 1);
        }
        CK(cudaMemcpyAsync(tok, hrow_tok(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow_cell(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow_slot(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow_delta(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gslot, hrow_gslot(), (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_grow0, hrow_grow0(), (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gcnt, hrow_gcnt(), (size_t) G * 4, cudaMemcpyHostToDevice, st));
        for (int g = 0; g < G; ++g)
            ensure_session_pages(gr[g].slot, sess[(size_t) gr[g].slot].pos + gr[g].n);
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = G;
        rows_deferred = true;
        run_graph_key((verify ? 1000 : 0) + G * 10 + (T - G), [&] { forward(T, pmax, T, use_graph, verify); });
        rows_deferred = false;
        rows_mode = false;
        CK(cudaMemcpyAsync(hrow_pick(), pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < T; ++r) rows_pick[r] = hrow_pick()[r];
        if (!verify)
            for (int g = 0; g < G; ++g) sess[(size_t) gr[g].slot].pos += gr[g].n;
        pos = sess[(size_t) cur].pos;
        rows_G_last = G;
        if (m->hybrid) {
            count_rows(T);
            if (++win_count % kRebalanceEvery == 0) rebalance(8);
        }
    }
    /// One window for the next token of each of the rows' sessions (no proposals): the greedy picks in rows_pick.
    void step_rows(const Row* rows, int nb) {
        Group gr[kVerify];
        for (int r = 0; r < nb; ++r) gr[r] = {rows[r].slot, 1, {rows[r].tok, 0}};
        run_rows(gr, nb, false);
    }
    /// After run_rows(.., verify = true): the GDN state of group g takes its first keep[g] rows (the conv history and the
    /// recurrence run again over the rows' kept inputs, as commit() does) and the session advances by keep[g].
    void commit_rows(const Group* gr, const int* keep, int G) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        sess[(size_t) cur].pos = pos;
        for (int i = 0; i < G; ++i) hrow_gcnt()[i] = keep[i];   // (hrow's slot / first-row words are the window's, unchanged)
        if (pipeline) {
            sync_stages();
            for (int s = 0; s < n_stages; ++s) {
                use_stage(s);
                CK(cudaMemcpyAsync(d_gcnt, hrow_gcnt(), (size_t) G * 4, cudaMemcpyHostToDevice, st));
                rows_mode = true;
                rows_G = G;
                const int l0 = m->stage_l0[(size_t) s], l1 = m->stage_l1[(size_t) s];
                for (int l = l0; l < l1; ++l) {
                    const Layer& L = m->layers[(size_t) l];
                    if (L.attn) continue;
                    k_conv_seq<<<dim3(C / 128, G), 128, 0, st>>>(nullptr, v_qkv[(size_t) l], L.conv, hc, C, 2 * HK, m->eps, 1,
                                                                 true, d_conv_tab + (size_t) l * n_sess, d_gslot,
                                                                 d_grow0, d_gcnt);
                    k_gdn_seq<<<dim3(HV, G), dim3(128, 4), 0, st>>>(nullptr, v_hc[(size_t) l], C, v_alpha[(size_t) l],
                                                                    v_beta[(size_t) l], z, L.ssm_norm, m->eps, nullptr, HK,
                                                                    HV, 1, true, d_S_tab + (size_t) l * n_sess, d_gslot,
                                                                    d_grow0, d_gcnt);
                }
            }
            sync_stages();
            for (int i = 0; i < G; ++i) sess[(size_t) gr[i].slot].pos += keep[i];
            pos = sess[(size_t) cur].pos;
            return;
        }
        CK(cudaMemcpyAsync(d_gcnt, hrow_gcnt(), (size_t) G * 4, cudaMemcpyHostToDevice, st));
        rows_mode = true;
        rows_G = G;
        run_graph_key(2000 + G, [&] {
            for (size_t l = 0; l < m->layers.size(); ++l) {
                const Layer& L = m->layers[l];
                if (L.attn) continue;
                k_conv_seq<<<dim3(C / 128, G), 128, 0, st>>>(nullptr, v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, 1, true,
                                                             d_conv_tab + l * n_sess, d_gslot, d_grow0, d_gcnt);
                k_gdn_seq<<<dim3(HV, G), dim3(128, 4), 0, st>>>(nullptr, v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm,
                                                                m->eps, nullptr, HK, HV, 1, true, d_S_tab + l * n_sess,
                                                                d_gslot, d_grow0, d_gcnt);
            }
        });
        rows_mode = false;
        CK(cudaStreamSynchronize(st));
        for (int i = 0; i < G; ++i) sess[(size_t) gr[i].slot].pos += keep[i];
        pos = sess[(size_t) cur].pos;
    }

    /// The MTP block over rows of several sessions: row r reads token tok at cell `cell` of session `slot` and the seed
    /// hidden at `seed` (device, n_embd floats); its draft - the block's greedy pick after that row - ends up in
    /// mtp_pick[r], and the block's K / V cells are written.
    struct MtpRow { int slot; int32_t tok; int64_t cell; const float* seed; };
    int32_t mtp_pick[kVerify] = {};
    float* logits_mr = nullptr;
    int32_t* pick_mr = nullptr;
    void mtp_rows(const MtpRow* rows, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (!logits_mr) {
            logits_mr = dalloc((size_t) kVerify * g.n_vocab);
            pick_mr = dalloc_t<int32_t>(kVerify);
        }
        sess[(size_t) cur].pos = pos;
        CK(cudaStreamSynchronize(st));
        int64_t pmax = 0;
        for (int r = 0; r < T; ++r) {
            hrow_tok()[r] = rows[r].tok;
            hrow_cell()[r] = (int32_t) rows[r].cell;
            hrow_slot()[r] = rows[r].slot;
            hrow_delta()[r] = sess[(size_t) rows[r].slot].rdelta;
            pmax = std::max<int64_t>(pmax, rows[r].cell);
            CK(cudaMemcpyAsync(mtp_seed() + (size_t) r * N, rows[r].seed, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        }
        CK(cudaMemcpyAsync(tok_m, hrow_tok(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow_cell(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow_slot(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow_delta(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
        for (int r = 0; r < T; ++r)
            ensure_session_pages(rows[r].slot, rows[r].cell + 1);
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = T;
        rows_deferred = true;
        run_graph_key(3000 + T, [&] {
            K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
            k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);                 // [e | ...]
            k_rms_ld<<<T, kThreads, 0, st>>>(mtp_seed(), N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);   // [... | h]
            mm(m->eh_proj, mtp_cat, x, T);
            k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
            layer(m->mtp, m->layers.size(), T, pmax, pos0_m, use_graph, false, m->mtp_shnorm, hmtp);
            if (head_split()) {
                head_rows(hmtp, T, logits_mr, pick_mr);
            } else {
                mm(m->head, hmtp, logits_mr, T);
                k_argmax<<<dim3(kArgBlocks, T), kThreads, 0, st>>>(logits_mr, (int) g.n_vocab, pick_mr, amv, ami, false);
                k_argmax<<<dim3(1, T), kThreads, 0, st>>>(logits_mr, kArgBlocks, pick_mr, amv, ami, true);
            }
        });
        rows_deferred = false;
        rows_mode = false;
        CK(cudaMemcpyAsync(hrow_pick(), pick_mr, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < T; ++r) mtp_pick[r] = hrow_pick()[r];
    }
    /// Row r's logits of the last step_rows, on the host.
    void host_logits_row(int r, std::vector<float>& out) {
        out.resize((size_t) m->g.n_vocab);
        if (head_split()) {
            if (!head_inited || head_fail) return;
            for (const HeadDev& hd : head_devs) {
                const float* src = hd.logits + (size_t) r * hd.rows;
                CK(cudaMemcpy(out.data() + hd.row0, src, (size_t) hd.rows * 4, cudaMemcpyDeviceToHost));
            }
            return;
        }
        if (pipeline) {
            StageView& v = stage_views[(size_t) (n_stages - 1)];
            CK(cudaSetDevice(v.device));
            CK(cudaMemcpyAsync(out.data(), v.logits + (size_t) r * m->g.n_vocab, out.size() * 4,
                               cudaMemcpyDeviceToHost, v.st));
            CK(cudaStreamSynchronize(v.st));
            return;
        }
        CK(cudaMemcpyAsync(out.data(), logits + (size_t) r * m->g.n_vocab, out.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }

    /// The normed hidden state of the last processed position, on the host (for speech/TTS modality plugins).
    void hidden_host(std::vector<float>& out) {
        const size_t N = (size_t) m->g.n_embd;
        out.resize(N);
        if (pipeline) {
            StageView& v = stage_views[(size_t) (n_stages - 1)];
            CK(cudaSetDevice(v.device));
            CK(cudaMemcpyAsync(out.data(), hlast, N * 4, cudaMemcpyDeviceToHost, v.st));
            CK(cudaStreamSynchronize(v.st));
            return;
        }
        CK(cudaMemcpyAsync(out.data(), hlast, N * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }

    /// Session dst takes session src's state: the recurrent state, the cache's first src.pos cells, the position, the
    /// pictures' offset (for a conversation read in one session that continues in another).
    // ---- session checkpoints: serialize a session (GDN states, hlast, live tokens / pictures, paged KV) to a file
    // so it can be restored later or after an engine restart.  The file carries no absolute device addresses.
    bool save_session(int slot, const std::string& path, std::string& err) {
        if (slot < 0) slot = cur;   // -1: the most recently used session
        if (slot < 0 || slot >= n_sess) { err = "bad slot"; return false; }
        Sess& ss = sess[(size_t) slot];
        if (ss.active) { err = "session busy"; return false; }
        ensure_session_state(slot);
        if (slot == cur) ss.pos = pos;
        if (pipeline) {
            const auto& g = m->g;
            sync_stages();
            const int prev = stage_device(active_stage);
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            if (!f) { err = "cannot open checkpoint for writing: " + path; return false; }
            auto wr = [&](const void* p, size_t n) { if (n) f.write((const char*) p, (std::streamsize) n); };
            size_t pbytes_total = 0;
            for (int stg = 0; stg < n_stages; ++stg) pbytes_total += stage_views[(size_t) stg].kv_page_bytes;
            const uint32_t magic0 = 0x5143364Bu, version = 2;
            const uint32_t elem = (uint32_t) kv_type();
            const uint32_t nstates = (uint32_t) ss.conv.size();
            const uint64_t pbytes = (uint64_t) pbytes_total;
            const int64_t pos64 = ss.pos;
            const uint32_t ctx32 = (uint32_t) ctx, blocks32 = (uint32_t) page_blocks;
            const uint32_t nlive = (uint32_t) ss.live.size(), nimgs = (uint32_t) ss.imgs.size();
            wr(&magic0, 4); wr(&version, 4); wr(&elem, 4); wr(&nstates, 4); wr(&ctx32, 4); wr(&blocks32, 4);
            wr(&pbytes, 8); wr(&pos64, 8); wr(&ss.rdelta, 4); wr(&nlive, 4); wr(&nimgs, 4);
            wr(ss.live.data(), (size_t) nlive * 4);
            for (const ImgKey& k : ss.imgs) { wr(&k.cell, 8); wr(&k.n, 8); wr(&k.hash, 8); }
            std::vector<uint8_t> buf;
            const size_t cbytes = (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4;
            const size_t sbytes = (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4;
            for (size_t l = 0; l < ss.conv.size(); ++l) {
                const uint8_t has = ss.conv[l] ? 1 : 0;
                wr(&has, 1);
                if (!has) continue;
                CK(cudaSetDevice(layer_device((int) l)));
                buf.resize(cbytes);
                CK(cudaMemcpy(buf.data(), ss.conv[l], cbytes, cudaMemcpyDeviceToHost));
                wr(buf.data(), cbytes);
                buf.resize(sbytes);
                CK(cudaMemcpy(buf.data(), ss.S[l], sbytes, cudaMemcpyDeviceToHost));
                wr(buf.data(), sbytes);
            }
            CK(cudaSetDevice(m->last_device()));
            buf.resize((size_t) g.n_embd * 4);
            CK(cudaMemcpy(buf.data(), ss.hlast, buf.size(), cudaMemcpyDeviceToHost));
            wr(buf.data(), buf.size());
            const int nb = (int) std::min<int64_t>((int64_t) page_blocks, (ss.pos + kPageCells - 1) / kPageCells);
            const uint32_t nb32 = (uint32_t) nb;
            wr(&nb32, 4);
            for (int blk = 0; blk < nb; ++blk) {
                const int pid = ss.kv_page[(size_t) blk];
                bool present = false;
                if (pid >= 0) {
                    for (int stg = 0; stg < n_stages; ++stg)
                        if (kv_pages[(size_t) pid].dev[(size_t) stg] || kv_pages[(size_t) pid].host[(size_t) stg])
                            present = true;
                }
                const uint8_t pr = present ? 1 : 0;
                wr(&pr, 1);
                for (int stg = 0; stg < n_stages; ++stg) {
                    const size_t bytes = stage_views[(size_t) stg].kv_page_bytes;
                    if (!present) {
                        buf.assign(bytes, 0);
                        wr(buf.data(), bytes);
                        continue;
                    }
                    KvPage& pg = kv_pages[(size_t) pid];
                    if (pg.dev[(size_t) stg]) {
                        CK(cudaSetDevice(stage_views[(size_t) stg].device));
                        buf.resize(bytes);
                        CK(cudaMemcpy(buf.data(), pg.dev[(size_t) stg], bytes, cudaMemcpyDeviceToHost));
                        wr(buf.data(), bytes);
                    } else if (pg.host[(size_t) stg]) {
                        wr(pg.host[(size_t) stg], bytes);
                    } else {
                        buf.assign(bytes, 0);
                        wr(buf.data(), bytes);
                    }
                }
            }
            CK(cudaSetDevice(prev));
            f.flush();
            if (!f) { err = "checkpoint write failed"; return false; }
            return true;
        }
        CK(cudaStreamSynchronize(st));
        const auto& g = m->g;
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) { err = "cannot open checkpoint for writing: " + path; return false; }
        auto wr = [&](const void* p, size_t n) { if (n) f.write((const char*) p, (std::streamsize) n); };
        const uint32_t magic0 = 0x5143364Bu, version = 2;   // 'Q36K' v2: + kvtype
        const uint32_t elem = (uint32_t) kv_type();
        const uint32_t nstates = (uint32_t) ss.conv.size();
        const uint64_t pbytes = (uint64_t) kv_page_bytes;
        const int64_t pos64 = ss.pos;
        const uint32_t ctx32 = (uint32_t) ctx, blocks32 = (uint32_t) page_blocks;
        const uint32_t nlive = (uint32_t) ss.live.size(), nimgs = (uint32_t) ss.imgs.size();
        wr(&magic0, 4); wr(&version, 4); wr(&elem, 4); wr(&nstates, 4); wr(&ctx32, 4); wr(&blocks32, 4);
        wr(&pbytes, 8); wr(&pos64, 8); wr(&ss.rdelta, 4); wr(&nlive, 4); wr(&nimgs, 4);
        wr(ss.live.data(), (size_t) nlive * 4);
        for (const ImgKey& k : ss.imgs) { wr(&k.cell, 8); wr(&k.n, 8); wr(&k.hash, 8); }
        std::vector<uint8_t> buf;
        for (size_t l = 0; l < ss.conv.size(); ++l) {
            const uint8_t has = ss.conv[l] ? 1 : 0;
            wr(&has, 1);
            if (!has) continue;
            const size_t cbytes = (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4;
            const size_t sbytes = (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4;
            buf.resize(cbytes);
            CK(cudaMemcpy(buf.data(), ss.conv[l], cbytes, cudaMemcpyDeviceToHost));
            wr(buf.data(), cbytes);
            buf.resize(sbytes);
            CK(cudaMemcpy(buf.data(), ss.S[l], sbytes, cudaMemcpyDeviceToHost));
            wr(buf.data(), sbytes);
        }
        buf.resize((size_t) g.n_embd * 4);
        CK(cudaMemcpy(buf.data(), ss.hlast, buf.size(), cudaMemcpyDeviceToHost));
        wr(buf.data(), buf.size());
        const int nb = (int) std::min<int64_t>((int64_t) page_blocks, (ss.pos + kPageCells - 1) / kPageCells);
        const uint32_t nb32 = (uint32_t) nb;
        wr(&nb32, 4);
        std::vector<uint8_t> zeros;
        for (int blk = 0; blk < nb; ++blk) {
            const int pid = ss.kv_page[(size_t) blk];
            const uint8_t present = (pid >= 0 && (kv_pages[(size_t) pid].dev[0] || kv_pages[(size_t) pid].host[0])) ? 1 : 0;
            wr(&present, 1);
            if (!present) {
                zeros.assign(kv_page_bytes, 0);
                wr(zeros.data(), zeros.size());
                continue;
            }
            KvPage& pg = kv_pages[(size_t) pid];
            if (pg.dev[0]) {
                buf.resize(kv_page_bytes);
                CK(cudaMemcpy(buf.data(), pg.dev[0], kv_page_bytes, cudaMemcpyDeviceToHost));
                wr(buf.data(), buf.size());
            } else {
                wr(pg.host[0], kv_page_bytes);
            }
        }
        f.flush();
        if (!f) { err = "checkpoint write failed"; return false; }
        return true;
    }
    bool load_session(const std::string& path, int slot, std::string& err) {
        if (slot < 0) slot = cur;   // -1: the current session
        if (slot < 0 || slot >= n_sess) { err = "bad slot"; return false; }
        Sess& ss = sess[(size_t) slot];
        if (ss.active) { err = "session busy"; return false; }
        ensure_session_state(slot);
        const auto& g = m->g;
        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "cannot open checkpoint: " + path; return false; }
        auto rd = [&](void* p, size_t n) -> bool { if (!n) return true; f.read((char*) p, (std::streamsize) n); return (bool) f; };
        if (pipeline) {
            if (slot < 0) slot = cur;
            if (slot < 0 || slot >= n_sess) { err = "bad slot"; return false; }
            Sess& sp = sess[(size_t) slot];
            if (sp.active) { err = "session busy"; return false; }
            ensure_session_state(slot);
            sync_stages();
            uint32_t magic0 = 0, version = 0, elem = 0, nstates = 0, ctx32 = 0, blocks32 = 0;
            uint64_t pbytes = 0;
            int64_t pos64 = 0;
            int32_t rdelta = 0;
            uint32_t nlive = 0, nimgs = 0;
            if (!rd(&magic0, 4) || !rd(&version, 4) || magic0 != 0x5143364Bu || (version != 1 && version != 2)) {
                err = "not a q36 session checkpoint"; return false;
            }
            if (!rd(&elem, 4) || !rd(&nstates, 4) || !rd(&ctx32, 4) || !rd(&blocks32, 4) || !rd(&pbytes, 8) ||
                !rd(&pos64, 8) || !rd(&rdelta, 4) || !rd(&nlive, 4) || !rd(&nimgs, 4)) {
                err = "truncated checkpoint header"; return false;
            }
            size_t pbytes_total = 0;
            for (int stg = 0; stg < n_stages; ++stg) pbytes_total += stage_views[(size_t) stg].kv_page_bytes;
            const uint32_t want_elem = (uint32_t) (version == 1 ? (kv_fp16 ? 1 : 0) : kv_type());
            const bool elem_ok = version == 1 ? ((kv_type() <= KV_F16) && (elem == (uint32_t) (kv_fp16 ? 2 : 4)))
                                              : (elem == (uint32_t) kv_type());
            if (!elem_ok || ctx32 != (uint32_t) ctx || blocks32 != (uint32_t) page_blocks ||
                pbytes != (uint64_t) pbytes_total || nstates != (uint32_t) sp.conv.size() || pos64 < 0 || pos64 > ctx) {
                err = "checkpoint does not match this engine (kv/ctx/layers)"; return false;
            }
            (void) want_elem;
            if (nlive > (uint32_t) ctx || nimgs > 4096 || (uint64_t) nlive * 4 + (uint64_t) nimgs * 24 + 4096 > 64 * 1024 * 1024) {
                err = "checkpoint metadata out of range"; return false;
            }
            std::vector<int32_t> live(nlive);
            if (!rd(live.data(), live.size() * 4)) { err = "truncated live tokens"; return false; }
            std::vector<ImgKey> imgs(nimgs);
            for (uint32_t i = 0; i < nimgs; ++i)
                if (!rd(&imgs[i].cell, 8) || !rd(&imgs[i].n, 8) || !rd(&imgs[i].hash, 8)) {
                    err = "truncated images"; return false;
                }
            const size_t cbytes = (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4;
            const size_t sbytes = (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4;
            std::vector<std::vector<uint8_t>> conv_idx(nstates), S_idx(nstates);
            for (uint32_t l = 0; l < nstates; ++l) {
                uint8_t has = 0;
                if (!rd(&has, 1)) { err = "truncated state flags"; return false; }
                const bool expect = sp.conv[l] != nullptr;
                if (has && !expect) { err = "checkpoint state layout mismatch"; return false; }
                if (!has) continue;
                conv_idx[l].resize(cbytes);
                S_idx[l].resize(sbytes);
                if (!rd(conv_idx[l].data(), cbytes) || !rd(S_idx[l].data(), sbytes)) {
                    err = "truncated recurrent state"; return false;
                }
            }
            std::vector<uint8_t> hlast_b((size_t) g.n_embd * 4);
            if (!rd(hlast_b.data(), hlast_b.size())) { err = "truncated hlast"; return false; }
            uint32_t nb32 = 0;
            if (!rd(&nb32, 4) || nb32 > (uint32_t) page_blocks) { err = "bad checkpoint page count"; return false; }
            const int nb = (int) nb32;
            sync_stages();
            const int prev = stage_device(active_stage);
            for (int& pid : sp.kv_page) { if (pid >= 0) kv_release_page(pid); pid = -1; }
            std::vector<uint8_t> seg;
            for (int blk = 0; blk < nb; ++blk) {
                uint8_t present = 0;
                if (!rd(&present, 1)) { err = "truncated page flag"; return false; }
                const int pid = kv_take_page();
                if (pid < 0) { err = "paged KV pool exhausted"; return false; }
                for (int stg = 0; stg < n_stages; ++stg) {
                    const size_t bytes = stage_views[(size_t) stg].kv_page_bytes;
                    seg.resize(bytes);
                    if (!rd(seg.data(), bytes)) { err = "truncated page data"; return false; }
                    CK(cudaSetDevice(stage_views[(size_t) stg].device));
                    if (present)
                        CK(cudaMemcpy(kv_pages[(size_t) pid].dev[(size_t) stg], seg.data(), bytes, cudaMemcpyHostToDevice));
                    else
                        CK(cudaMemset(kv_pages[(size_t) pid].dev[(size_t) stg], 0, bytes));
                }
                sp.kv_page[(size_t) blk] = pid;
            }
            for (uint32_t l = 0; l < nstates; ++l) {
                if (!sp.conv[l]) continue;
                CK(cudaSetDevice(layer_device((int) l)));
                if (conv_idx[l].empty()) {
                    CK(cudaMemset(sp.conv[l], 0, cbytes));
                    CK(cudaMemset(sp.S[l], 0, sbytes));
                } else {
                    CK(cudaMemcpy(sp.conv[l], conv_idx[l].data(), cbytes, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(sp.S[l], S_idx[l].data(), sbytes, cudaMemcpyHostToDevice));
                }
            }
            CK(cudaSetDevice(m->last_device()));
            CK(cudaMemcpy(sp.hlast, hlast_b.data(), hlast_b.size(), cudaMemcpyHostToDevice));
            CK(cudaSetDevice(prev));
            kv_upload_page_row(slot, true);
            sp.pos = pos64;
            sp.rdelta = rdelta;
            sp.live = std::move(live);
            sp.imgs = std::move(imgs);
            sp.used = ++use_clock;
            invalidate_pipe_g1(slot);
            if (slot == cur) load_cur();
            sync_stages();
            return true;
        }
        uint32_t magic0 = 0, version = 0, elem = 0, nstates = 0, ctx32 = 0, blocks32 = 0;
        uint64_t pbytes = 0;
        int64_t pos64 = 0;
        int32_t rdelta = 0;
        uint32_t nlive = 0, nimgs = 0;
        if (!rd(&magic0, 4) || !rd(&version, 4) || magic0 != 0x5143364Bu || (version != 1 && version != 2)) {
            err = "not a q36 session checkpoint"; return false;
        }
        if (!rd(&elem, 4) || !rd(&nstates, 4) || !rd(&ctx32, 4) || !rd(&blocks32, 4) || !rd(&pbytes, 8) ||
            !rd(&pos64, 8) || !rd(&rdelta, 4) || !rd(&nlive, 4) || !rd(&nimgs, 4)) {
            err = "truncated checkpoint header"; return false;
        }
        const uint32_t want_elem = (uint32_t) (version == 1 ? (kv_fp16 ? 1 : 0) : kv_type());
        const bool elem_ok = version == 1 ? ((kv_type() <= KV_F16) && (elem == (uint32_t) (kv_fp16 ? 2 : 4)))
                                          : (elem == (uint32_t) kv_type());
        if (!elem_ok || ctx32 != (uint32_t) ctx || blocks32 != (uint32_t) page_blocks ||
            pbytes != (uint64_t) kv_page_bytes || nstates != (uint32_t) ss.conv.size() || pos64 < 0 || pos64 > ctx) {
            err = "checkpoint does not match this engine (kv/ctx/layers)"; return false;
        }
        (void) want_elem;
        if (nlive > (uint32_t) ctx || nimgs > 4096 || (uint64_t) nlive * 4 + (uint64_t) nimgs * 24 + 4096 > 64 * 1024 * 1024) {
            err = "checkpoint metadata out of range"; return false;
        }
        std::vector<int32_t> live(nlive);
        if (!rd(live.data(), live.size() * 4)) { err = "truncated live tokens"; return false; }
        std::vector<ImgKey> imgs(nimgs);
        for (uint32_t i = 0; i < nimgs; ++i)
            if (!rd(&imgs[i].cell, 8) || !rd(&imgs[i].n, 8) || !rd(&imgs[i].hash, 8)) {
                err = "truncated images"; return false;
            }
        const size_t cbytes = (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4;
        const size_t sbytes = (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4;
        std::vector<std::vector<uint8_t>> conv_idx(nstates), S_idx(nstates);
        for (uint32_t l = 0; l < nstates; ++l) {
            uint8_t has = 0;
            if (!rd(&has, 1)) { err = "truncated state flags"; return false; }
            const bool expect = ss.conv[l] != nullptr;
            if (has && !expect) { err = "checkpoint state layout mismatch"; return false; }
            if (!has) continue;
            conv_idx[l].resize(cbytes);
            S_idx[l].resize(sbytes);
            if (!rd(conv_idx[l].data(), cbytes) || !rd(S_idx[l].data(), sbytes)) {
                err = "truncated recurrent state"; return false;
            }
        }
        std::vector<uint8_t> hlast((size_t) g.n_embd * 4);
        if (!rd(hlast.data(), hlast.size())) { err = "truncated hlast"; return false; }
        uint32_t nb32 = 0;
        if (!rd(&nb32, 4) || nb32 > (uint32_t) page_blocks) { err = "bad checkpoint page count"; return false; }
        const int nb = (int) nb32;
        // All reads validated enough to replace the session: release its old pages / state and install the checkpoint.
        CK(cudaStreamSynchronize(st));
        for (int& pid : ss.kv_page) {
            if (pid >= 0) kv_release_page(pid);
            pid = -1;
        }
        kv_upload_page_row(slot, true);
        std::vector<uint8_t> pbuf;
        for (int blk = 0; blk < nb; ++blk) {
            uint8_t present = 0;
            if (!rd(&present, 1)) { err = "truncated page flag"; return false; }
            pbuf.resize(kv_page_bytes);
            if (!rd(pbuf.data(), pbuf.size())) { err = "truncated page data"; return false; }
            const int pid = kv_take_page();
            if (pid < 0) { err = "paged KV pool exhausted"; return false; }
            kv_ensure_dev(pid);
            if (present) {
                CK(cudaMemcpy(kv_pages[(size_t) pid].dev[0], pbuf.data(), kv_page_bytes, cudaMemcpyHostToDevice));
            } else {
                CK(cudaMemset(kv_pages[(size_t) pid].dev[0], 0, kv_page_bytes));
            }
            ss.kv_page[(size_t) blk] = pid;
        }
        for (uint32_t l = 0; l < nstates; ++l) {
            if (!ss.conv[l]) continue;
            if (conv_idx[l].empty()) {
                CK(cudaMemset(ss.conv[l], 0, cbytes));
                CK(cudaMemset(ss.S[l], 0, sbytes));
            } else {
                CK(cudaMemcpy(ss.conv[l], conv_idx[l].data(), cbytes, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(ss.S[l], S_idx[l].data(), sbytes, cudaMemcpyHostToDevice));
            }
        }
        CK(cudaMemcpy(ss.hlast, hlast.data(), hlast.size(), cudaMemcpyHostToDevice));
        kv_upload_page_row(slot, true);
        ss.pos = pos64;
        ss.rdelta = rdelta;
        ss.live = std::move(live);
        ss.imgs = std::move(imgs);
        ss.used = ++use_clock;
        if (slot == cur) load_cur();
        CK(cudaStreamSynchronize(st));
        return true;
    }

    void copy_session(int src, int dst) {
        if (src == dst) return;
        sess[(size_t) cur].pos = pos;
        const auto& g = m->g;
        Sess& a = sess[(size_t) src];
        Sess& b = sess[(size_t) dst];
        const size_t C = (size_t) g.ssm_conv_channels;
        ensure_session_state(src);
        ensure_session_state(dst);
        if (pipeline) {
            sync_stages();
            const int prev = stage_device(active_stage);
            for (int& pid : b.kv_page) {
                if (pid >= 0) kv_release_page(pid);
                pid = -1;
            }
            const int nb = (int) std::min<int64_t>((int64_t) page_blocks, (a.pos + kPageCells - 1) / kPageCells);
            int n_shared = 0, n_copied = 0;
            for (int blk = 0; blk < nb; ++blk) {
                const int pid = a.kv_page[(size_t) blk];
                if (pid < 0) continue;
                kv_ensure_dev(pid);
                if ((int64_t) (blk + 1) * kPageCells <= a.pos) {
                    kv_pages[(size_t) pid].refs++;
                    b.kv_page[(size_t) blk] = pid;
                    ++n_shared;
                } else {
                    const int np = kv_take_page();
                    if (np < 0) {
                        std::fprintf(stderr, "strata-q36: paged KV pool exhausted during SharedKV copy\n");
                        std::exit(1);
                    }
                    for (int stg = 0; stg < n_stages; ++stg) {
                        const int dev = stage_views[(size_t) stg].device;
                        const size_t bytes = stage_views[(size_t) stg].kv_page_bytes;
                        CK(cudaSetDevice(dev));
                        CK(cudaMemcpyAsync(kv_pages[(size_t) np].dev[(size_t) stg], kv_pages[(size_t) pid].dev[(size_t) stg],
                                           bytes, cudaMemcpyDeviceToDevice, stage_views[(size_t) stg].st));
                    }
                    b.kv_page[(size_t) blk] = np;
                    ++n_copied;
                }
            }
            std::fprintf(stderr, "strata-q36: session %d <- %d SharedKV: pos=%lld shared=%d copied=%d\n",
                         dst, src, (long long) a.pos, n_shared, n_copied);
            for (size_t l = 0; l < a.conv.size(); ++l) {
                if (!a.conv[l]) continue;
                const int dev = layer_device((int) l);
                CK(cudaSetDevice(dev));
                cudaStream_t lstream = stage_views[(size_t) m->stage_of_layer((int) l)].st;
                CK(cudaMemcpyAsync(b.conv[l], a.conv[l], C * (g.ssm_d_conv - 1) * 4, cudaMemcpyDeviceToDevice, lstream));
                CK(cudaMemcpyAsync(b.S[l], a.S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4,
                                   cudaMemcpyDeviceToDevice, lstream));
            }
            CK(cudaSetDevice(m->last_device()));
            CK(cudaMemcpyAsync(b.hlast, a.hlast, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice,
                               stage_views[(size_t) (n_stages - 1)].st));
            CK(cudaSetDevice(prev));
            sync_stages();
            kv_upload_page_row(dst, true);
            b.pos = a.pos;
            b.rdelta = a.rdelta;
            b.live = a.live;
            b.imgs = a.imgs;
            if (dst == cur) load_cur();
            return;
        }
        CK(cudaStreamSynchronize(st));
        // SharedKV: full 256-cell prefix blocks are shared by reference; the partial tail block is copied privately
        // (copy-on-write) so the destination can append to it without touching the source.
        for (int& pid : b.kv_page) {
            if (pid >= 0) kv_release_page(pid);
            pid = -1;
        }
        const int nb = (int) std::min<int64_t>((int64_t) page_blocks, (a.pos + kPageCells - 1) / kPageCells);
        int n_shared = 0, n_copied = 0;
        for (int blk = 0; blk < nb; ++blk) {
            const int pid = a.kv_page[(size_t) blk];
            if (pid < 0) continue;
            kv_ensure_dev(pid);
            if ((int64_t) (blk + 1) * kPageCells <= a.pos) {
                kv_pages[(size_t) pid].refs++;
                b.kv_page[(size_t) blk] = pid;
                ++n_shared;
            } else {
                const int np = kv_take_page();
                if (np < 0) {
                    std::fprintf(stderr, "strata-q36: paged KV pool exhausted during SharedKV copy\n");
                    std::exit(1);
                }
                CK(cudaMemcpyAsync(kv_pages[(size_t) np].dev[0], kv_pages[(size_t) pid].dev[0], kv_page_bytes,
                                   cudaMemcpyDeviceToDevice, st));
                b.kv_page[(size_t) blk] = np;
                ++n_copied;
            }
        }
        std::fprintf(stderr, "strata-q36: session %d <- %d SharedKV: pos=%lld shared=%d copied=%d\n",
                     dst, src, (long long) a.pos, n_shared, n_copied);
        for (size_t l = 0; l < a.conv.size(); ++l) {
            if (a.conv[l]) {
                CK(cudaMemcpyAsync(b.conv[l], a.conv[l], C * (g.ssm_d_conv - 1) * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(b.S[l], a.S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4,
                                   cudaMemcpyDeviceToDevice, st));
            }
        }
        CK(cudaMemcpyAsync(b.hlast, a.hlast, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaStreamSynchronize(st));
        kv_upload_page_row(dst, true);
        b.pos = a.pos;
        b.rdelta = a.rdelta;
        b.live = a.live;
        b.imgs = a.imgs;
        if (dst == cur) load_cur();
    }
    int hybrid_swaps_after_prompt = 2048;
    /// the MTP seed rows of a prompt chunk: a buffer the block's own forward does not use (`moe_out`, [tmax][N])
    float* mtp_seed() { return moe_out; }

    /// One speculative step with D MTP drafts (greedy): `x` is the next token (decided, not processed); `fix` the
    /// tokens of the rows the block must redo first (the drafts the last window accepted, seeded by hmain rows
    /// 0 .. fix.size() - 1 of that window).  Drafts d1 .. dD, then the window [x, d1 .. dD] through the main model;
    /// returns the accepted count a and writes the picks of rows 0 .. a (row a's pick is the token after them).
    /// `cancel`: a stop asked for before the state moves keeps only x (the caller then emits no draft), so that a request
    /// stopped mid-answer leaves the state at the tokens it has shown: a conversation that continues from them (the server's
    /// hand-over of a stopped request to a batch slot) reuses it instead of reading them again.
    int spec_step(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts, int32_t* picks,
                  const std::atomic<bool>* cancel = nullptr) {
        const int N = (int) m->g.n_embd;
        ensure_session_pages(cur, pos + D + 2);
        if (main_hybrid) D = std::min<int>(D, (int) (kRebalanceEvery - pos % kRebalanceEvery) - 1);
        const int T0 = (int) fix.size() + 1;   // the redo rows and the row of x
        CK(cudaStreamSynchronize(st));
        // rows of the first MTP call: (hmain row i, fix[i]) at positions pos - fix.size() + i, then (hlast, x) at pos
        for (int i = 0; i < (int) fix.size(); ++i) hpin[16 + i] = fix[(size_t) i];
        hpin[16 + fix.size()] = x_tok;
        hpin[1] = (int32_t) (pos - (int64_t) fix.size());
        CK(cudaMemcpyAsync(tok_m, hpin + 16, (size_t) T0 * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        // seeds: hmain rows 0 .. fix - 1 are the h of the positions before the fixed rows; hlast is that before x
        float* seeds = mtp_seed();
        if (!fix.empty())
            CK(cudaMemcpyAsync(seeds, hmain, fix.size() * (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(seeds + fix.size() * (size_t) N, hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        forward_mtp(T0, pos - (int64_t) fix.size(), seeds, D > 0, false);
        drafts.assign((size_t) D, 0);
        if (D > 0) {
            CK(cudaMemcpyAsync(hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            drafts[0] = hpin[2];
        }
        int last_row = T0 - 1;   // the row of the previous MTP call whose output seeds the next draft
        for (int d = 1; d < D; ++d) {   // chained: (the block's own output, the last draft) at the next position
            hpin[0] = drafts[(size_t) d - 1];
            hpin[1] = (int32_t) (pos + d);
            CK(cudaMemcpyAsync(tok_m, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(seeds, hmtp + (size_t) last_row * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            last_row = 0;
            if (mtp_graph) graph_run(gs().gm1, [&] { forward_mtp(1, pos + d, seeds, true, use_graph); });
            else forward_mtp(1, pos + d, seeds, true, false);
            CK(cudaMemcpyAsync(hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            drafts[(size_t) d] = hpin[2];
        }
        // the verify window
        const int T = D + 1;
        hpin[16] = x_tok;
        for (int d = 0; d < D; ++d) hpin[17 + d] = drafts[(size_t) d];
        hpin[1] = (int32_t) pos;
        CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        rows_deferred = true;
        graph_run(gs().gv[T], [&] { forward(T, pos, T, use_graph, true); });
        rows_deferred = false;
        CK(cudaMemcpyAsync(hpin + 2, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        int a = 0;
        while (a < D && hpin[2 + a] == drafts[(size_t) a]) ++a;
        if (cancel != nullptr && cancel->load()) a = 0;
        for (int i = 0; i <= a; ++i) picks[i] = hpin[2 + i];
        commit(a + 1);
        CK(cudaMemcpyAsync(hlast, hmain + (size_t) a * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        pos += a + 1;
        after_rows(a + 1);
        return a;
    }

    /// The first prompt after load ran at about half speed (pp4096 rep 0: ~1770 tok/s against ~3290): the GPU's code
    /// objects, the BLAS handles' kernels and the decode graph are made on first use.  A throw-away prompt of one
    /// chunk, a decode step and (with drafts) a speculative step at load do that before the first request; then the
    /// state, the cache position and the hybrid counters are as after load.
    bool warming = false;
    void warmup() {
        const auto t0 = Clock::now();
        warming = true;
        const int32_t filler = 198;   // a newline: any token works
        // #4708: the prompt chunk may equal or exceed the context (--context 2048 with a 2048-token chunk): warm only cells that
        // exist, and start the small-prompt, decode and speculative probes in a fresh sequence instead of appending past the cache.
        std::vector<int32_t> toks((size_t) std::max(1, std::min(tmax, ctx)), filler);
        process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
        reset();
        if (tmax > kGemmT + 1 && ctx > kGemmT + 1) process(toks.data(), kGemmT + 1, [](int64_t) {});   // the smallest GEMM chunk too
        process(&filler, 1, [](int64_t) {});
        if (mtp_d > 0) {
            std::vector<int32_t> fix, drafts;
            int32_t picks[16];
            spec_step(filler, fix, mtp_d, drafts, picks);
        }
        CK(cudaStreamSynchronize(st));
        warming = false;
        for (Hy& H : hy) std::fill(H.score.begin(), H.score.end(), 0.0);
        hy_cpu = hy_gpu = hy_swaps = 0;
        hy_cpu_ms = 0;
        reset();
        std::fprintf(stderr, "strata-q36: warmed up in %.1f s (one prompt chunk, a decode step%s)\n",
                     ms_since(t0) / 1000.0, mtp_d > 0 ? ", a speculative step" : "");
    }

    int greedy() {
        if (pipeline) {
            StageView& v = stage_views[(size_t) (n_stages - 1)];
            CK(cudaSetDevice(v.device));
            CK(cudaMemcpyAsync(hpin + 2, v.pick, 4, cudaMemcpyDeviceToHost, v.st));
            CK(cudaStreamSynchronize(v.st));
            return hpin[2];
        }
        CK(cudaMemcpyAsync(hpin + 2, pick, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return hpin[2];
    }
    void host_logits(std::vector<float>& out) {
        out.resize((size_t) m->g.n_vocab);
        if (head_split()) {
            host_logits_row(0, out);
            return;
        }
        if (pipeline) {
            StageView& v = stage_views[(size_t) (n_stages - 1)];
            CK(cudaSetDevice(v.device));
            CK(cudaMemcpyAsync(out.data(), v.logits, out.size() * 4, cudaMemcpyDeviceToHost, v.st));
            CK(cudaStreamSynchronize(v.st));
            return;
        }
        CK(cudaMemcpyAsync(out.data(), logits, out.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
};

// ------------------------------------------------------------------------------------------------ expert placement
/// --layer-pipeline: every stage card holds ALL 256 routed experts of its own layers in one arena per layer (no peer
/// tiers, no CPU pool, no per-layer activation traffic).
static bool place_experts_pipeline(Model& m, Engine& E, double vram_gib, std::string& err) {
    (void) E;
    const auto t0 = Clock::now();
    const auto& g = m.g;
    const int64_t ne = g.n_expert;
    for (int stg = 0; stg < m.n_stages; ++stg) {
        const int dev = m.stage_devices[(size_t) stg];
        CK(cudaSetDevice(dev));
        const int l0 = m.stage_l0[(size_t) stg], l1 = m.stage_l1[(size_t) stg];
        size_t total = 0;
        for (int li = l0; li < l1; ++li) total += m.layers[(size_t) li].stride * (size_t) ne + kMmqTail;
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        const size_t reserve = (size_t) 512 << 20;
        const size_t need = total + reserve;
        const size_t budget = vram_gib >= 0 ? (size_t) (vram_gib * (double) (1ull << 30)) : fr;
        if (need > budget) {
            err = "layer pipeline stage " + std::to_string(stg) + " on CUDA" + std::to_string(dev) + ": experts need " +
                  std::to_string(total >> 20) + " MiB, only " + std::to_string(fr >> 20) + " MiB free (" +
                  std::to_string(reserve >> 20) + " MiB reserved)";
            return false;
        }
        std::vector<uint8_t> blob;
        for (int li = l0; li < l1; ++li) {
            Layer& L = m.layers[(size_t) li];
            const size_t nb = L.stride * (size_t) ne + kMmqTail;
            CK(cudaMalloc(&L.blobs, nb));
            CK(cudaMemset(L.blobs, 0, nb));
            blob.assign(L.L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(L, e, blob.data());
                CK(cudaMemcpy(L.blobs + (size_t) e * L.stride, blob.data(), L.L.bytes, cudaMemcpyHostToDevice));
            }
            L.n_slots = (int) ne;
        }
        size_t f2 = 0, t2 = 0;
        CK(cudaMemGetInfo(&f2, &t2));
        std::fprintf(stderr, "strata-q36: layer pipeline stage %d (CUDA%d): layers %d..%d, all %lld experts per layer "
                     "(%.2f GiB), %.2f GiB free after placement\n", stg, dev, l0, l1 - 1, (long long) ne,
                     (double) total / (double) (1ull << 30), (double) f2 / (double) (1ull << 30));
    }
    CK(cudaSetDevice(0));
    std::fprintf(stderr, "strata-q36: layer pipeline experts placed in %.1f s (all main layers fully resident, hybrid off)\n",
                 ms_since(t0) / 1000.0);
    return true;
}

/// The routed experts after the engine's buffers: all in VRAM when they fit in `vram_gib` (< 0: the free VRAM less a
/// reserve), else the hybrid mode - every expert in host memory, the same number of VRAM slots per layer, a decode
/// batch's other experts on the CPU pool and a prompt chunk's streamed through two staging buffers.
static bool open_peer_tier(Model& m, Engine& E, int pidx, int64_t& first, std::string& err) {
    const int64_t ne = (int64_t) m.g.n_expert;
    const int64_t nl = (int64_t) m.layers.size();
    if (ne <= 0 || nl <= 0) { err = "--peer-device: no routed experts to place"; return false; }
    if (pidx < 0 || pidx >= (int) E.peer_devices.size()) return true;
    const int dev = E.peer_devices[(size_t) pidx];
    if (dev < 0) return true;
    if (dev == 0) { err = "--peer-device: a peer tier cannot be card 0"; return false; }
    first = std::max<int64_t>(0, std::min<int64_t>(first, ne));
    if (first >= ne) return true;   // previous tiers cover every expert
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
    if (cudaSetDevice(dev) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "--peer-device " + std::to_string(dev) + ": no such CUDA device";
        return false;
    }
    size_t per_slot = 0, tails = 0;
    for (const Layer& L : m.layers) { per_slot += L.stride; tails += kMmqTail; }
    if (per_slot == 0) { err = "--peer-device: layers' expert strides are zero"; CK(cudaSetDevice(prev)); return false; }
    size_t fr = 0, tot = 0;
    const bool info_ok = cudaMemGetInfo(&fr, &tot) == cudaSuccess;
    if (!info_ok) (void) cudaGetLastError();
    const size_t reserve = (size_t) std::max(0, E.peer_reserve_mib) << 20;
    const size_t budget = fr > reserve ? fr - reserve : 0;
    int64_t S = budget > tails ? (int64_t) ((budget - tails) / per_slot) : 0;
    if (pidx < (int) E.peer_slots_arg.size() && E.peer_slots_arg[(size_t) pidx] > 0)
        S = std::min<int64_t>(S, E.peer_slots_arg[(size_t) pidx]);
    S = std::min<int64_t>(S, ne - first);
    if (!info_ok) {
        (void) cudaGetLastError();
        CK(cudaSetDevice(prev));
        err = "--peer-device " + std::to_string(dev) + ": cudaMemGetInfo failed";
        return false;
    }
    if (S <= 0) {
        CK(cudaSetDevice(prev));
        err = "--peer-device " + std::to_string(dev) + ": no room for an expert slot (" +
              std::to_string(fr >> 20) + " MiB free, " + std::to_string(E.peer_reserve_mib) + " MiB kept)";
        return false;
    }
    size_t total = tails;
    for (const Layer& L : m.layers) total += L.stride * (size_t) S;
    uint8_t* arena = nullptr;
    if (cudaMalloc(&arena, total) != cudaSuccess) {
        const cudaError_t e2 = cudaGetLastError();
        CK(cudaSetDevice(prev));
        err = "--peer-device " + std::to_string(dev) + ": cudaMalloc of " + std::to_string(total >> 20) +
              " MiB failed: " + cudaGetErrorString(e2);
        return false;
    }
    CK(cudaMemset(arena, 0, total));
    Engine::PeerTier P;
    P.device = dev;
    P.slots = (int) S;
    P.arena = arena;
    P.bytes = total;
    P.off.assign((size_t) nl, 0);
    P.stride.assign((size_t) nl, 0);
    P.slot_of.assign((size_t) nl, {});
    P.exp_in_slot.assign((size_t) nl, {});
    std::vector<uint8_t> blob;
    size_t off = 0;
    int64_t resident = 0;
    for (int64_t li = 0; li < nl; ++li) {
        const Layer& L = m.layers[(size_t) li];
        P.off[(size_t) li] = off;
        P.stride[(size_t) li] = L.stride;
        uint8_t* dst = arena + off;
        off += L.stride * (size_t) S + kMmqTail;
        std::vector<int>& so = P.slot_of[(size_t) li];
        std::vector<int>& es = P.exp_in_slot[(size_t) li];
        so.assign((size_t) ne, -1);
        es.assign((size_t) S, 0);
        blob.assign(L.L.bytes, 0);
        for (int64_t s = 0; s < S && first + s < ne; ++s) {
            const int64_t e = first + s;
            expert_blob(L, e, blob.data());
            CK(cudaMemcpy(dst + (size_t) s * L.stride, blob.data(), L.L.bytes, cudaMemcpyHostToDevice));
            so[(size_t) e] = (int) s;
            es[(size_t) s] = (int) e;
            ++resident;
        }
    }
    {
        const int64_t Kp = (int64_t) m.top_k, Nh = (int64_t) m.g.n_embd, FFh = (int64_t) m.g.n_ff;
        P.cap_ent = std::max<int64_t>(1, (int64_t) E.hybrid_t * Kp);
        P.cap_groups = std::min<int64_t>(P.cap_ent, ne);
        P.xq_bytes = K::native_q8_1_bytes((int) Nh, 1);
        const size_t ent = (size_t) P.cap_ent, grp = (size_t) P.cap_groups;
        P.off_ng = 0;
        P.off_gs = 16;
        P.off_ed = P.off_gs + 4 * (grp + 1);
        P.off_et = P.off_ed + 4 * ent;
        P.off_gp = ((P.off_et + 4 * ent + 15) / 8) * 8;
        P.tab_bytes = P.off_gp + 8 * grp;
        P.escr_bytes = K::native_expert_scratch_bytes(P.cap_ent, FFh);
        bool ok = cudaMalloc(&P.xq, P.xq_bytes * (size_t) std::max(1, E.tmax)) == cudaSuccess;
        ok = ok && cudaMalloc(&P.escr, P.escr_bytes) == cudaSuccess;
        ok = ok && cudaMalloc(&P.tab, P.tab_bytes) == cudaSuccess;
        ok = ok && cudaHostAlloc(&P.tab_h, P.tab_bytes, cudaHostAllocDefault) == cudaSuccess;
        ok = ok && cudaHostAlloc(&P.xq_stage, P.xq_bytes * (size_t) std::max(1, E.tmax),
                                 cudaHostAllocPortable) == cudaSuccess;
        ok = ok && cudaStreamCreateWithFlags(&P.comp, cudaStreamNonBlocking) == cudaSuccess;
        ok = ok && cudaEventCreateWithFlags(&P.ev_done, cudaEventDisableTiming) == cudaSuccess;
        if (ok) ok = cudaMemset(P.tab, 0, P.tab_bytes) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            P.comp = nullptr;
            CK(cudaSetDevice(prev));
            err = "--peer-device " + std::to_string(dev) + ": no room for the peer's expert buffers (" +
                  std::to_string((P.tab_bytes + P.escr_bytes) >> 20) + " MiB)";
            return false;
        }
    }
    CK(cudaDeviceSynchronize());
    CK(cudaSetDevice(prev));
    // ev_xq / cpy are card 0's: create them after switching back to prev
    CK(cudaEventCreateWithFlags(&P.ev_xq, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&P.cpy, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&P.ev_xq_staged, cudaEventDisableTiming));
    // Always stage the tiny activation image through pinned host memory: GeForce cards have no P2P, and the
    // peer dispatch runner threads do not switch CUDA devices per layer (they own their peer device).
    P.xq_peer_copy = false;
    P.resident = resident;
    const int64_t slot_first = first;
    first += S;
    std::fprintf(stderr, "strata-q36: peer[%d] CUDA%d: %lld experts, %.2f GiB on the peer card (%lld of %lld per layer, "
                 "%d MiB kept free, experts %lld..%lld)\n",
                 pidx, dev, (long long) resident, (double) total / (double) (1ull << 30), (long long) S,
                 (long long) ne, E.peer_reserve_mib, (long long) slot_first, (long long) (slot_first + S - 1));
    E.peers.push_back(std::move(P));
    return true;
}

static bool place_experts(Model& m, Engine& E, double vram_gib, int threads, int hybrid_t, int slots,
                          const std::vector<int>& peer_devices, const std::vector<int>& peer_slots,
                          int peer_reserve_mib, std::string& err) {
    E.peer_devices = peer_devices;
    E.peer_slots_arg = peer_slots;
    E.peer_reserve_mib = peer_reserve_mib;
    const auto t0 = Clock::now();
    const auto& g = m.g;
    const int64_t ne = g.n_expert;
    std::vector<Layer*> all;
    for (Layer& L : m.layers) all.push_back(&L);
    if (m.has_mtp) all.push_back(&m.mtp);
    size_t total = 0, per_slot = 0, max_layer = 0;
    for (Layer* L : all) {
        total += L->stride * (size_t) ne + kMmqTail;
        per_slot += L->stride;
        max_layer = std::max(max_layer, L->stride * (size_t) ne);
    }
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const size_t reserve = (size_t) 768 << 20;
    const size_t budget = vram_gib >= 0 ? (size_t) (vram_gib * (double) (1ull << 30))
                                        : (fr > reserve ? fr - reserve : 0);
    // every expert fits once the packed Q8_0 decode copies are given back (a file a few GiB larger than the card's
    // room, UD-Q6_K_XL on 32 GB): drop them - the decode reads the GGUF layout then, bitwise the same outputs, a little
    // slower - rather than run the hybrid mode with its CPU share and streamed prompt layers.  STRATA_Q36_KEEP_PACKED=1
    // keeps them (and the hybrid mode).
    size_t packed_bytes = 0;
    for (const auto& pk : m.packed) packed_bytes += pk.bytes;
    size_t main_need = 0;   // the main layers' experts (the MTP block's can go to the CPU, see below)
    for (Layer& L : m.layers) main_need += L.stride * (size_t) ne + kMmqTail;
    const size_t slack = ((size_t) 512 << 20) + (E.kAttScoreFloats - ((size_t) 16 << 20)) * 6;   // reserve + scores
    const bool mtp_cpu_ok = m.has_mtp && std::getenv("STRATA_Q36_NO_MTP_CPU") == nullptr;
    if (slots <= 0 && vram_gib < 0 && total > budget && packed_bytes > 0 &&
        (total <= budget + packed_bytes || (mtp_cpu_ok && main_need <= budget + packed_bytes + slack)) &&
        std::getenv("STRATA_Q36_KEEP_PACKED") == nullptr) {
        CK(cudaDeviceSynchronize());
        for (const auto& pk : m.packed) {
            K::native_q8_0_packed_unregister(pk.d);
            if (pk.device != 0) CK(cudaSetDevice(pk.device));
            CK(cudaFree(pk.pd));
            if (pk.device != 0) CK(cudaSetDevice(0));
        }
        m.packed.clear();
        E.reset_graphs();
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "strata-q36: the packed Q8_0 decode copies (%.2f GiB) given back so that every routed "
                     "expert fits in VRAM (STRATA_Q36_KEEP_PACKED=1 keeps them and runs the hybrid mode)\n",
                     (double) packed_bytes / (1 << 30));
    }
    size_t budget2 = vram_gib >= 0 ? budget : (fr > reserve ? fr - reserve : 0);
    // the MAIN layers' experts fit, the MTP block's not all (UD-Q6_K_XL on 32 GB): the main layers all in VRAM - the
    // text is the all-in-VRAM text, the decode graph stays - and the MTP block's experts on slots + the CPU pool (its
    // drafts only).  When that needs it: the attention scores buffer at 64 MB instead of 256 MB (more, smaller
    // slices in a long prompt) and the reserve at 256 MiB instead of 768 (said in the log; --expert-vram sets the
    // budget instead).  STRATA_Q36_NO_MTP_CPU=1: the plain hybrid mode for every layer.
    size_t total_main = 0;
    for (Layer& L : m.layers) total_main += L.stride * (size_t) ne + kMmqTail;
    bool mtp_only = false;
    if (slots <= 0 && vram_gib < 0 && m.has_mtp && total > budget2 && std::getenv("STRATA_Q36_NO_MTP_CPU") == nullptr) {
        const size_t att_save = (E.kAttScoreFloats - ((size_t) 16 << 20)) * 6;   // att_s (4 B) + att_p16 (2 B)
        const size_t small_reserve = (size_t) 256 << 20;
        const size_t room = fr + att_save > small_reserve ? fr + att_save - small_reserve : 0;
        if (total_main + ((size_t) 64 << 20) <= budget2) {
            mtp_only = true;
        } else if (total_main + ((size_t) 64 << 20) <= room) {
            E.shrink_att((size_t) 16 << 20);
            CK(cudaMemGetInfo(&fr, &tot));
            budget2 = fr > small_reserve ? fr - small_reserve : 0;
            mtp_only = total_main + ((size_t) 64 << 20) <= budget2;
            std::fprintf(stderr, "strata-q36: the experts nearly fit: the attention scores buffer at 64 MB and the VRAM "
                         "reserve at 256 MiB (instead of 768) so that every main layer's experts fit; a driver or "
                         "another program needing more VRAM later can make it fail - --expert-vram GiB sets the experts' "
                         "budget instead\n");
        }
    }
    if (slots <= 0 && total <= budget2 && total + ((size_t) 256 << 20) <= fr) {
        std::vector<uint8_t> blob;
        for (Layer* L : all) {
            CK(cudaMalloc(&L->blobs, L->stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L->blobs, 0, L->stride * (size_t) ne + kMmqTail));
            blob.assign(L->L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(*L, e, blob.data());
                CK(cudaMemcpy(L->blobs + (size_t) e * L->stride, blob.data(), L->L.bytes, cudaMemcpyHostToDevice));
            }
            L->n_slots = (int) ne;
        }
        std::fprintf(stderr, "strata-q36: every routed expert in VRAM (%.2f GiB) in %.1f s\n", (double) total / (1 << 30),
                     ms_since(t0) / 1000.0);
        return true;
    }
#if !defined(STRATA_Q36_CPU_POOL)
    (void) threads;
    (void) hybrid_t;
    err = "the routed experts (" + std::to_string(total >> 20) + " MiB) do not fit in VRAM, and this build has no CPU "
          "expert pool (STRATA_NATIVE_EXPERTS=OFF)";
    return false;
#else
    namespace C = strata::kernels::cpu;
    m.hybrid = true;
    E.main_hybrid = !mtp_only;
    if (E.main_hybrid) E.use_graph = false;   // the host takes part in every layer
    E.mtp_graph = false;                      // the MTP block's layer is hybrid either way
    E.hybrid_t = std::max(1, std::min(hybrid_t, E.use_mmq ? E.tmax : E.tmax));
    if (!E.use_pf) E.hybrid_t = E.tmax;   // no streamed prompt path: every batch on slots + the pool
    const size_t staging = E.use_pf && E.main_hybrid ? 2 * (max_layer + kMmqTail) : 0;
    size_t slot_bytes = budget2 > staging ? budget2 - staging : 0;
    if (slot_bytes + staging + ((size_t) 256 << 20) > fr) slot_bytes = fr > staging + ((size_t) 512 << 20) ? fr - staging - ((size_t) 512 << 20) : 0;
    // --expert-slots: that many per layer (tests: the same split with and without the MTP block)
    int S = slots > 0 ? (int) std::min<int64_t>(ne, slots) : (int) std::min<size_t>((size_t) ne, slot_bytes / per_slot);
    if (mtp_only) {   // the main layers all, the MTP block what is left
        const size_t left = budget2 > total_main ? budget2 - total_main : 0;
        S = (int) std::min<size_t>((size_t) ne, left / m.mtp.stride);
    }
    {   // what the hybrid mode allocates next (the staging pair, the CPU part's outputs, the slots) against the VRAM the
        // sessions and the context left: said with the numbers instead of a cudaMalloc failure (8 slots on a 12 GB card)
        const size_t Tn = (size_t) E.tmax, Nn = (size_t) g.n_embd, Kn = (size_t) m.top_k;
        size_t need = staging + Tn * Kn * Nn * 4 + Tn * Kn * 4;
        for (Layer* L : all) {
            if (mtp_only && L != &m.mtp) need += L->stride * (size_t) ne + kMmqTail;
            else need += (S > 0 ? (size_t) S * L->stride + kMmqTail : 0);
        }
        if (need > fr) {
            err = "not enough VRAM left for the hybrid experts' buffers and slots (" + std::to_string((need >> 20)) +
                  " MiB needed, " + std::to_string(fr >> 20) + " MiB free after the weights, the context and the sessions): use "
                  "fewer slots (\"parallel\" / --batch), a shorter --max-context" +
                  (slots > 0 ? ", or fewer --expert-slots" : "");
            return false;
        }
    }
    // host memory: every expert, pinned where the driver allows it (the prompt's stream and the slot copies)
    size_t host = 0;
    for (Layer* L : all)
        if (!mtp_only || L == &m.mtp) host += L->stride * (size_t) ne + kMmqTail;
    uint8_t* arena = nullptr;
    bool pinned = cudaHostAlloc((void**) &arena, host, cudaHostAllocDefault) == cudaSuccess;
    if (!pinned) {
        (void) cudaGetLastError();
        arena = (uint8_t*) std::malloc(host);
        if (!arena) {
            err = "no host memory for the experts (" + std::to_string(host >> 20) + " MiB)";
            return false;
        }
    }
    size_t off = 0;
    E.hy.resize(all.size());
    for (size_t li = 0; li < all.size(); ++li) {
        Layer& L = *all[li];
        if (mtp_only && &L != &m.mtp) {   // a main layer: every expert in VRAM, as in the all-in-VRAM placement
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) ne + kMmqTail));
            std::vector<uint8_t> blob(L.L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(L, e, blob.data());
                CK(cudaMemcpy(L.blobs + (size_t) e * L.stride, blob.data(), L.L.bytes, cudaMemcpyHostToDevice));
            }
            L.n_slots = (int) ne;
            continue;
        }
        L.hblobs = arena + off;
        off += L.stride * (size_t) ne + kMmqTail;
        std::memset(L.hblobs, 0, L.stride * (size_t) ne + kMmqTail);
        for (int64_t e = 0; e < ne; ++e) expert_blob(L, e, L.hblobs + (size_t) e * L.stride);
        L.n_slots = S;
        if (S > 0) {
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) S + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) S + kMmqTail));
            CK(cudaMemcpy(L.blobs, L.hblobs, L.stride * (size_t) S, cudaMemcpyHostToDevice));
        }
        Engine::Hy& H = E.hy[li];
        H.slot_of.assign((size_t) ne, -1);
        H.exp_in_slot.assign((size_t) S, 0);
        for (int s = 0; s < S; ++s) {
            H.slot_of[(size_t) s] = s;
            H.exp_in_slot[(size_t) s] = s;
        }
        H.score.assign((size_t) ne, 0.0);
        CK(cudaMalloc(&H.slot_of_d, (size_t) ne * 4));
        CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        if (!C::native_fmt(L.L.gu_type, L.L.d_type, g.n_embd, g.n_ff, H.fmt, err)) return false;
        if (H.fmt.up_off != L.L.up_off || H.fmt.down_off != L.L.down_off || H.fmt.bytes != L.L.bytes) {
            err = "the CPU and GPU expert layouts differ";
            return false;
        }
    }
    {
        int64_t next_first = S;
        for (size_t pidx = 0; pidx < E.peer_devices.size(); ++pidx) {
            const int64_t before = next_first;
            if (!open_peer_tier(m, E, (int) pidx, next_first, err)) return false;
            if (next_first == before) break;   // previous tiers cover every expert
        }
        E.peer_owner.assign(E.hy.size(), {});
        E.peer_all_covered = !E.peers.empty();
        for (size_t li = 0; li < E.hy.size(); ++li) {
            std::vector<int8_t>& own = E.peer_owner[li];
            own.assign((size_t) ne, -1);
            if (li >= m.layers.size()) { E.peer_all_covered = false; continue; }
            for (size_t p = 0; p < E.peers.size(); ++p)
                for (int x = 0; x < (int) ne; ++x)
                    if (E.peers[p].has((int) li, x)) own[(size_t) x] = (int8_t) p;
            if (E.hy[li].slot_of.size() != (size_t) ne) { E.peer_all_covered = false; continue; }
            for (int x = 0; x < (int) ne; ++x)
                if (E.hy[li].slot_of[(size_t) x] < 0 && own[(size_t) x] < 0) E.peer_all_covered = false;
        }
    }
    if (!E.peers.empty()) {
        const size_t xb = E.peers[0].xq_bytes * (size_t) std::max(1, E.tmax);
        CK(cudaHostAlloc(&E.xq_stage_shared, xb, cudaHostAllocPortable));
        CK(cudaStreamCreateWithFlags(&E.xq_cpy, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&E.ev_xq_ready, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&E.ev_xq_staged, cudaEventDisableTiming));
    }
    if (E.main_hybrid) {
        CK(cudaStreamCreateWithFlags(&E.h_cpy, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&E.ev_h_ready, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&E.ev_h_staged, cudaEventDisableTiming));
    }
    const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
    CK(cudaHostAlloc((void**) &E.h_h, T * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.cpu_out, T * Kp * N * 4,
                     !E.peer_devices.empty() ? cudaHostAllocPortable : cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_ids, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_miss, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_cnt, all.size() * (size_t) ne * 4, cudaHostAllocDefault));
    CK(cudaMalloc(&E.ecpu, T * Kp * N * 4));
    CK(cudaMalloc(&E.d_miss, T * Kp * 4));
    E.acts = (uint8_t*) std::malloc(T * C::kNativeActBytes + 64);
    CK(cudaEventCreateWithFlags(&E.ev_route, cudaEventDisableTiming));
    if (staging) {
        CK(cudaStreamCreateWithFlags(&E.cst, cudaStreamNonBlocking));
        for (int b = 0; b < 2; ++b) {
            CK(cudaMalloc(&E.stage[b], max_layer + kMmqTail));
            CK(cudaMemset(E.stage[b], 0, max_layer + kMmqTail));
            CK(cudaEventCreateWithFlags(&E.ev_copy[b], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&E.ev_used[b], cudaEventDisableTiming));
            CK(cudaEventRecord(E.ev_used[b], E.st));
        }
    }
    E.pool = std::make_unique<C::ExpertPool>(threads);
    CK(cudaDeviceSynchronize());
    if (mtp_only)
        std::fprintf(stderr, "strata-q36: every main layer's routed experts in VRAM (%.2f GiB); the MTP block's: %d of "
                     "%lld in VRAM, the rest on the CPU pool (its drafts only)\n", (double) total_main / (1 << 30), S,
                     (long long) ne);
    else
    std::fprintf(stderr, "strata-q36: hybrid experts: %d of %lld per layer in VRAM (%.2f GiB), all %.2f GiB in %s host "
                 "memory, the rest of a batch of <= %d rows on %d CPU threads, bigger prompt chunks streamed (%.2f GiB "
                 "staging); %.1f s\n", S, (long long) ne, (double) S * per_slot / (1 << 30), (double) host / (1 << 30),
                 pinned ? "pinned" : "pageable", E.hybrid_t, E.pool->workers() + (E.pool->host_works() ? 1 : 0),
                 (double) staging / (1 << 30), ms_since(t0) / 1000.0);
    return true;
#endif
}

// ------------------------------------------------------------------------------------------------ sampling
using strata::qwen35::Sampling;

int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    strata::qwen35::apply_penalties(lg, s, hist);
    strata::qwen35::apply_constraints(lg, s);
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
    return v;
}

bool is_eos(int t) { return t == 248044 || t == 248046; }

// ------------------------------------------------------------------------------------------------ pictures
// Generic multimodal prompt planning lives in strata/core/multimodal_prompt.hpp (SVE1/MME1 readers, PromptPlan);
// model-specific marker / canvas-M-RoPE rules live in registered modality plugins (MiniCPM-o 5.5:
// strata/models/minicpmo/plugin.hpp). The engine consumes only the resulting PromptPlan: embedding rows per cell,
// 3 RoPE streams (pair p reads stream p % 3), the post-prompt delta and the media cache spans.
struct ImgReq {
    std::vector<float> rows;
    std::vector<ImgKey> imgs;
    std::vector<int32_t> cell_row;   // per prompt cell: its row in `rows`, or -1 (text / marker)
    std::vector<int32_t> mrope;      // [cell][3] stream positions (engine interleaved M-RoPE order)
    int32_t delta = 0;               // the text after the prompt: rotary position = cell + delta
};

std::string build_images(const strata::GgufFile& meta, const std::string& path, const std::vector<int32_t>& ids,
                         int64_t n_embd, const std::vector<uint64_t>& keys, ImgReq& r) {
    strata::minicpmo::ensure_registered();
    strata::core::PromptPlan plan;
    const std::string err = strata::core::plan_prompt_from_file(meta, path, ids, keys, n_embd, plan);
    if (!err.empty()) return err;
    if (plan.n_streams != 3)
        return "the modality planner produced " + std::to_string(plan.n_streams) +
               " RoPE streams; this engine consumes 3";
    if ((int64_t) plan.cell_row.size() != (int64_t) ids.size() || plan.pos.size() != ids.size() * 3)
        return "the modality planner returned a mismatched cell/position table";
    r = ImgReq{};
    r.rows = std::move(plan.rows);
    r.cell_row = std::move(plan.cell_row);
    r.mrope = std::move(plan.pos);
    r.delta = plan.delta;
    for (const auto& c : plan.chunks) r.imgs.push_back({c.cell, c.n, c.hash});
    return "";
}

// ------------------------------------------------------------------------------------------------ serve
/// A batch slot: a session decoding (its next token is `x`, not yet in the state).
struct Slot {
    bool active = false, stop = false;
    std::unique_ptr<strata::core::HiddenStreamWriter> hw;   // HID1 export for this slot (hidden_out)
    int32_t x = 0;
    int64_t produced = 0, max_new = 0;
    Sampling smp;
    std::mt19937_64 rng;
    std::vector<int32_t> hist;
    Clock::time_point t0;
    int32_t draft = 0;            // --batch-mtp: the MTP block's proposal for the token after `x`
    bool draft_ready = false;
    long long offered = 0, accepted = 0;
    size_t prompt_tokens = 0, reuse = 0;
    long long fresh = 0;
    double prompt_ms = 0;
};

/// The engine protocol (serve/server.py).  One request at a time on the control lines: GEN / GENI (alone: speculative
/// steps with the MTP block), or with --batch N BGEN / BGENI <slot> (the request's prompt is read into that slot's
/// session - the decode windows of the other slots go on between its chunks - then its tokens come as BT lines, one
/// window for every slot decoding, until BDONE).  BSTOP <slot> ends a slot at its next window; STOP the request on the
/// control lines.
struct Serve {
    Engine& E;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop{false};
    std::vector<Slot> slots;
    int n_active = 0;
    std::vector<float> lg;
    // decode windows of the other slots between two chunks of a prompt read: STRATA_Q36_READ_WINDOWS (default 1; a chunk
    // takes ~0.15 s at 512 tokens, a window ~0.012 s: more windows give the decoding slots more of the time a read takes)
    int read_windows = 1;
    int yield_slot = -1;   // a BYIELD <slot> seen while a prompt read is running (taken at the next chunk boundary)

    explicit Serve(Engine& e) : E(e), slots((size_t) e.n_sess) {
        if (const char* v = std::getenv("STRATA_Q36_READ_WINDOWS")) read_windows = std::max(0, std::min(64, std::atoi(v)));
    }

    /// BSTOP / BYIELD lines among the queued ones: applied now (a window is a moment away at most).
    void poll_control() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lines.begin(); it != lines.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(it->c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
                it = lines.erase(it);
            } else if (it->rfind("BYIELD", 0) == 0) {
                char* e = nullptr;
                const long b = std::strtol(it->c_str() + 6, &e, 10);
                if (e != it->c_str() + 6 && b >= 0 && b < (long) slots.size() && yield_slot < 0)
                    yield_slot = (int) b;
                it = lines.erase(it);
            } else {
                ++it;
            }
        }
    }

    /// One decode window with MTP proposals (--batch-mtp): every active slot's next token, and for up to kVerify - S of the
    /// slots (the greedy ones, in turn) also the proposal its MTP block made: the window verifies both at once.  A slot whose
    /// proposal the main model confirms moves two tokens in the window.  The proposals for the next window come right after
    /// it, from the hidden states the window just produced (the first one of a slot from the state its prompt left).
    int mtp_turn = 0;
    void window_mtp() {
        poll_control();
        const int N = (int) E.m->g.n_embd;
        std::vector<int> act;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) act.push_back(b);
        const int S = (int) act.size();
        if (S == 0) return;
        // who verifies a proposal this window: the greedy slots in turn, as many as fit beside one row per slot
        const int room = Engine::kVerify - S;
        std::vector<char> cand((size_t) S, 0);
        int nc = 0;
        for (int k = 0; k < S && nc < room; ++k) {
            const int i = (mtp_turn + k) % S;
            if (!slots[(size_t) act[(size_t) i]].smp.needs_logits()) { cand[(size_t) i] = 1; ++nc; }
        }
        ++mtp_turn;
        // a candidate without a proposal gets its first one from the state its last row left
        std::vector<Engine::MtpRow> first;
        std::vector<int> first_of;
        for (int i = 0; i < S; ++i) {
            Slot& sl = slots[(size_t) act[(size_t) i]];
            if (cand[(size_t) i] && !sl.draft_ready) {
                Engine::Sess& ss = E.sess[(size_t) act[(size_t) i]];
                first.push_back({act[(size_t) i], sl.x, ss.pos, ss.hlast});
                first_of.push_back(i);
            }
        }
        if (!first.empty()) {
            E.mtp_rows(first.data(), (int) first.size());
            for (size_t k = 0; k < first.size(); ++k) {
                Slot& sl = slots[(size_t) act[(size_t) first_of[k]]];
                sl.draft = E.mtp_pick[k];
                sl.draft_ready = true;
            }
        }
        std::vector<Engine::Group> gr((size_t) S);
        std::vector<int> row0((size_t) S);
        int T = 0;
        for (int i = 0; i < S; ++i) {
            const Slot& sl = slots[(size_t) act[(size_t) i]];
            gr[(size_t) i] = {act[(size_t) i], cand[(size_t) i] ? 2 : 1, {sl.x, sl.draft}};
            row0[(size_t) i] = T;
            T += gr[(size_t) i].n;
        }
        E.run_rows(gr.data(), S, true);
        // the picks: emit, decide how many rows each slot keeps
        std::vector<int> keep((size_t) S, 1);
        std::vector<int32_t> last((size_t) S, 0);
        std::vector<char> alive((size_t) S, 0);
        std::vector<int> just_done;
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int n = gr[(size_t) i].n, r0 = row0[(size_t) i];
            int y0 = E.rows_pick[r0];
            if (sl.smp.needs_logits()) {
                E.host_logits_row(r0, lg);
                y0 = sample(lg, sl.smp, sl.hist, sl.rng);
            }
            bool two = n == 2 && y0 == sl.draft && !is_eos(y0) && !sl.stop && sl.produced + 2 <= sl.max_new &&
                       ss.pos + 3 <= E.ctx;   // (ss.pos: the position of the slot's next token: the window did not move it)
            if (n == 2) { ++sl.offered; if (two) ++sl.accepted; }
            const int rows_kept = two ? 2 : 1;
            keep[(size_t) i] = rows_kept;
            const int32_t fed[2] = {sl.x, sl.draft};
            bool done = false;
            int y = y0;
            for (int j = 0; j < rows_kept; ++j) {
                if (j == 1) y = E.rows_pick[r0 + 1];
                ss.live.push_back(fed[j]);
                std::printf("BT %d %d\n", b, y);
                ++sl.produced;
                sl.hist.push_back(y);
                const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                  : ss.pos + j + 2 > E.ctx ? "length" : nullptr;
                if (fin) {
                    const double dm = ms_since(sl.t0);
                    std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, dm);
                    if (sl.prompt_tokens)
                        std::fprintf(stderr, "strata serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), %lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld (%s)\n",
                                     b, sl.prompt_tokens, sl.reuse, sl.fresh, sl.prompt_ms,
                                     sl.prompt_ms > 0 ? 1000.0 * (double) sl.fresh / sl.prompt_ms : 0.0,
                                     (long long) sl.produced, dm, dm > 0 ? 1000.0 * (double) sl.produced / dm : 0.0,
                                     sl.accepted, sl.offered, fin);
                    if (sl.offered > 0)
                        std::fprintf(stderr, "strata batch: slot %d: %lld of %lld MTP proposals accepted\n", b, sl.accepted,
                                     sl.offered);
                    sl.active = false;
                    ss.active = false;
                    --n_active;
                    just_done.push_back(b);
                    done = true;
                    break;
                }
            }
            last[(size_t) i] = y;
            alive[(size_t) i] = !done;
            if (!done) sl.x = y;
        }
        E.commit_rows(gr.data(), keep.data(), S);
        if (E.offload_idle) for (int b : just_done) E.offload_session_pages(b);
        // the hidden state after each slot's last kept row (the seed of a later first proposal), and the next proposals
        std::vector<Engine::MtpRow> nx;
        std::vector<int> nx_of, nx_last;
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int r0 = row0[(size_t) i];
            CK(cudaMemcpyAsync(ss.hlast, E.hmain + (size_t) (r0 + keep[(size_t) i] - 1) * N, (size_t) N * 4,
                               cudaMemcpyDeviceToDevice, E.st));
            Slot& sl = slots[(size_t) b];
            sl.draft_ready = false;
            if (!alive[(size_t) i] || !cand[(size_t) i]) continue;
            const int64_t p_new = ss.pos;   // commit_rows moved it: the cell of the token the next window feeds
            if (keep[(size_t) i] == 2) {
                nx.push_back({b, sl.draft, p_new - 1, E.hmain + (size_t) r0 * N});
                nx.push_back({b, last[(size_t) i], p_new, E.hmain + (size_t) (r0 + 1) * N});
                nx_last.push_back((int) nx.size() - 1);
            } else {
                nx.push_back({b, last[(size_t) i], p_new, E.hmain + (size_t) r0 * N});
                nx_last.push_back((int) nx.size() - 1);
            }
            nx_of.push_back(i);
        }
        std::fflush(stdout);
        if (!nx.empty()) {
            // (more rows than the window holds: the proposals come in two calls)
            for (size_t at = 0, k = 0; at < nx.size();) {
                size_t take = std::min<size_t>(nx.size() - at, Engine::kVerify);
                while (take > 0 && at + take < nx.size() && nx[at + take].slot == nx[at + take - 1].slot) --take;   // a slot's rows together
                E.mtp_rows(nx.data() + at, (int) take);
                for (; k < nx_last.size() && (size_t) nx_last[k] < at + take; ++k) {
                    Slot& sl = slots[(size_t) act[(size_t) nx_of[k]]];
                    sl.draft = E.mtp_pick[(size_t) nx_last[k] - at];
                    sl.draft_ready = true;
                }
                at += take;
            }
        }
    }

    /// One decode window over every active slot: one token each.
    void window() {
        poll_control();
        if (E.bmtp && E.mtp_d > 0) {   // proposals need a row to spare and a slot that decodes greedily
            int act = 0, greedy = 0;
            for (const Slot& sl : slots)
                if (sl.active) { ++act; greedy += !sl.smp.needs_logits(); }
            if (greedy > 0 && Engine::kVerify - act > 0) { window_mtp(); return; }
        }
        window_plain();
    }

    /// One token of every active slot, no proposals.
    void window_plain() {
        std::vector<Engine::Row> rows;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) rows.push_back({b, slots[(size_t) b].x});
        if (rows.empty()) return;
        E.step_rows(rows.data(), (int) rows.size());
        const size_t Nb = (size_t) E.m->g.n_embd * 4;
        {
            std::vector<int> hr;
            for (size_t r = 0; r < rows.size(); ++r)
                if (slots[(size_t) rows[r].slot].active && slots[(size_t) rows[r].slot].hw) hr.push_back((int) r);
            if (!hr.empty()) {
                const int Nw = (int) E.m->g.n_embd;
                std::vector<float> hh(hr.size() * (size_t) Nw);
                for (size_t k = 0; k < hr.size(); ++k)
                    CK(cudaMemcpyAsync(hh.data() + k * (size_t) Nw, E.hmain + (size_t) hr[k] * (size_t) Nw,
                                       (size_t) Nw * 4, cudaMemcpyDeviceToHost, E.st));
                CK(cudaStreamSynchronize(E.st));
                for (size_t k = 0; k < hr.size(); ++k) {
                    const int b = rows[(size_t) hr[k]].slot;
                    if (!slots[(size_t) b].hw) continue;
                    if (!slots[(size_t) b].hw->append(slots[(size_t) b].x, hh.data() + k * (size_t) Nw, (size_t) Nw))
                        std::fprintf(stderr, "strata-q36: hidden stream: %s\n", slots[(size_t) b].hw->error().c_str());
                }
            }
        }
        std::vector<int> just_done;
        for (size_t r = 0; r < rows.size(); ++r) {
            const int b = rows[r].slot;
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            if (E.bmtp)   // (the hidden state a later first proposal starts from)
                CK(cudaMemcpyAsync(ss.hlast, E.hmain + r * (size_t) E.m->g.n_embd, Nb, cudaMemcpyDeviceToDevice, E.st));
            sl.draft_ready = false;
            ss.live.push_back(sl.x);
            int y;
            if (sl.smp.needs_logits()) {
                E.host_logits_row((int) r, lg);
                y = sample(lg, sl.smp, sl.hist, sl.rng);
            } else {
                y = E.rows_pick[r];
            }
            std::printf("BT %d %d\n", b, y);
            ++sl.produced;
            sl.hist.push_back(y);
            const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                              : ss.pos + 1 > E.ctx ? "length" : nullptr;
            if (fin) {
                const double dm = ms_since(sl.t0);
                std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, dm);
                if (sl.prompt_tokens)
                    std::fprintf(stderr, "strata serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), %lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld (%s)\n",
                                 b, sl.prompt_tokens, sl.reuse, sl.fresh, sl.prompt_ms,
                                 sl.prompt_ms > 0 ? 1000.0 * (double) sl.fresh / sl.prompt_ms : 0.0,
                                 (long long) sl.produced, dm, dm > 0 ? 1000.0 * (double) sl.produced / dm : 0.0,
                                 sl.accepted, sl.offered, fin);
                if (sl.hw) sl.hw.reset();
                sl.active = false;
                ss.active = false;
                --n_active;
                just_done.push_back(b);
            } else {
                sl.x = y;
            }
        }
        if (E.offload_idle) for (int b : just_done) E.offload_session_pages(b);
        std::fflush(stdout);
    }

    /// The length of session ss's held tokens when they are a proper start of `ids` with the same pictures, else 0.
    size_t match_len(const Engine::Sess& ss, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        const size_t L = ss.live.size();
        if (L == 0 || L >= ids.size() || !std::equal(ss.live.begin(), ss.live.end(), ids.begin())) return 0;
        std::vector<ImgKey> in_live;
        for (const ImgKey& k : imgs) {
            if (k.cell + k.n <= (int64_t) L) in_live.push_back(k);
            else if (k.cell < (int64_t) L) return 0;   // the held tokens end inside a picture
        }
        return in_live == ss.imgs ? L : 0;
    }

    /// The session a request alone takes: the one holding the longest start of its prompt, else an empty one, else the
    /// least recently used (never a decoding slot).
    int pick_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        int best = -1, free_empty = -1, lru = -1;
        size_t bl = 0;
        for (int i = 0; i < E.n_sess; ++i) {
            const Engine::Sess& ss = E.sess[(size_t) i];
            if (ss.active) continue;
            const size_t l = match_len(ss, ids, imgs);
            if (l > bl) { bl = l; best = i; }
            if (ss.live.empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.used < E.sess[(size_t) lru].used) lru = i;
        }
        return best >= 0 ? best : free_empty >= 0 ? free_empty : lru;
    }

    void request(const std::string& line) {
        const bool adm = line[0] == 'B';
        const bool geni = line.rfind(adm ? "BGENI " : "GENI ", 0) == 0;
        if (!adm && !geni && line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
            std::fflush(stdout);
            return;
        }
        char* p = const_cast<char*>(line.c_str()) + (adm ? (geni ? 6 : 5) : (geni ? 5 : 4));
        int slot = -1;
        if (adm) {
            char* e1 = nullptr;
            const long b = std::strtol(p, &e1, 10);
            p = e1;
            slot = (int) b;
            if (e1 == line.c_str() || b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || E.n_sess < 2) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", E.n_sess < 2 ? 0 : E.n_sess);
                std::fflush(stdout);
                return;
            }
        }
        const long long max_new = std::strtoll(p, &p, 10);
        Sampling smp;
        std::vector<uint64_t> img_keys;
        std::string hidden_out;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t) (p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) { p = const_cast<char*>(st0); break; }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtof(v, nullptr);
            else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);
            else if (key == "top_k") smp.top_k = std::atoi(v);
            else if (key == "min_p") smp.min_p = std::strtof(v, nullptr);
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);
            else if (key == "penalty_repeat") smp.repeat = std::strtof(v, nullptr);
            else if (key == "penalty_freq") smp.freq = std::strtof(v, nullptr);
            else if (key == "penalty_present") smp.present = std::strtof(v, nullptr);
            else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);
            else if (key == "ban_ids") smp.ban_ids = parse_ids(v);
            else if (key == "allow_ids") smp.allow_ids = parse_ids(v);
            else if (key == "hidden_out") hidden_out.assign(v);
            else if (key == "img_keys") {
                const char* q = v;
                img_keys.clear();
                while (*q) {
                    char* qe = nullptr;
                    const unsigned long long x = std::strtoull(q, &qe, 16);
                    if (qe == q) { img_keys.clear(); break; }
                    img_keys.push_back((uint64_t) x);
                    q = *qe == ',' ? qe + 1 : qe;
                    if (*qe != ',' && *qe != '\0') { img_keys.clear(); break; }
                }
            }
        }
        std::string emb;
        if (geni) {
            while (*p == ' ') ++p;
            const char* e = p;
            while (*e && *e != ' ') ++e;
            emb.assign(p, (size_t) (e - p));
            p = const_cast<char*>(e);
        }
        const std::vector<int32_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty() || (geni && emb.empty())) {
            std::printf("ERR bad request: max_new or the ids\n");
            std::fflush(stdout);
            return;
        }
        if (geni && !E.vision) {
            std::printf("ERR this engine was started without --vision\n");
            std::fflush(stdout);
            return;
        }
        if ((int64_t) ids.size() + max_new > E.ctx) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%d)\n", ids.size(), max_new, E.ctx);
            std::fflush(stdout);
            return;
        }
        bool bad = false;
        for (int32_t t : ids) bad |= t < 0 || t >= (int32_t) E.m->g.n_vocab;
        if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); std::fflush(stdout); return; }
        if (!hidden_out.empty() && !adm && n_active > 0) {
            std::printf("ERR hidden_out on a solo GEN alongside active batch slots is not supported\n");
            std::fflush(stdout);
            return;
        }
        if (!hidden_out.empty() && E.bmtp) {
            std::printf("ERR hidden_out with --batch-mtp is not supported\n");
            std::fflush(stdout);
            return;
        }
        ImgReq ir;
        if (geni) {
            const std::string ve = build_images(E.m->file->meta(), emb, ids, E.m->g.n_embd, img_keys, ir);
            if (!ve.empty()) { std::printf("ERR %s\n", ve.c_str()); std::fflush(stdout); return; }
        }
        stop.store(false);
        // ---- the session: the held state continues when the request extends it (the recurrent state cannot step back)
        const int s = adm ? slot : pick_session(ids, ir.imgs);
        Engine::Sess& ss = E.sess[(size_t) s];
        size_t reuse = match_len(ss, ids, ir.imgs);
        if (adm) {   // another session holding more of this prompt (the conversation was read alone): copy its state
            int src = -1;
            size_t best = reuse;
            for (int i = 0; i < E.n_sess; ++i) {
                if (i == s || E.sess[(size_t) i].active) continue;
                const size_t l = match_len(E.sess[(size_t) i], ids, ir.imgs);
                if (l > best) { best = l; src = i; }
            }
            if (src >= 0) {
                E.copy_session(src, s);
                reuse = best;
            }
        }
        E.select(s);
        if (reuse == 0) {
            E.reset();
            ss.live.clear();
            ss.imgs.clear();
        }
        if (geni) E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) ids.size(), ir.delta);
        else E.clear_images();
        const bool want_hidden = !hidden_out.empty();
        strata::core::HiddenStreamWriter hw;
        strata::core::HiddenStreamWriter* hw_ptr = nullptr;
        if (want_hidden) {
            strata::core::HiddenStreamWriter* w = nullptr;
            if (adm) {
                auto slot_w = std::make_unique<strata::core::HiddenStreamWriter>();
                if (!slot_w->open(hidden_out, (int32_t) E.m->g.n_embd)) {
                    std::printf("ERR cannot open hidden_out: %s\n", slot_w->error().c_str());
                    std::fflush(stdout);
                    return;
                }
                slots[(size_t) slot].hw = std::move(slot_w);
                w = slots[(size_t) slot].hw.get();
            } else {
                if (!hw.open(hidden_out, (int32_t) E.m->g.n_embd)) {
                    std::printf("ERR cannot open hidden_out: %s\n", hw.error().c_str());
                    std::fflush(stdout);
                    return;
                }
                w = &hw;
            }
            hw_ptr = w;
        }
        auto record_hidden = [&](int32_t tok) {
            if (!hw_ptr) return;
            std::vector<float> hv;
            E.hidden_host(hv);
            if (!hw_ptr->append(tok, hv))
                std::fprintf(stderr, "strata-q36: hidden stream: %s\n", hw_ptr->error().c_str());
        };
        const auto t0 = Clock::now();
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        bool cancelled = false;
        int64_t yielded_at = -1;
        int yielded_slot = -1;
        yield_slot = -1;
        auto take_yield = [&](int64_t done) -> bool {
            if (yield_slot < 0) return false;
            const int ys = yield_slot;
            yield_slot = -1;
            if (done <= 0 || done >= fresh || want_hidden || !ir.imgs.empty()) return false;
            if (ys < 0 || ys >= (int) slots.size() || slots[(size_t) ys].active) return false;
            if (adm && ys != slot) return false;
            if (fresh - done < (2LL + (E.pipeline ? E.pipe_depth - 1 : 0)) * (int64_t) E.tmax) return false;   // leave at least two chunks for the next read
            yielded_slot = ys;
            yielded_at = done;
            return true;
        };
        const int64_t got = E.process(ids.data() + reuse, fresh, [&](int64_t done) -> bool {
            std::printf("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) fresh, ms_since(t0),
                        (double) done / std::max(1e-9, ms_since(t0) / 1000.0));
            std::fflush(stdout);
            poll_control();
            if (n_active > 0 && done < fresh) {
                if (take_yield(done)) return false;
                // the slots decoding go on between a read's chunks (the last chunk's
                for (int w = 0; w < read_windows && n_active > 0; ++w) window();   // logits must stay for the first token)
            } else if (take_yield(done)) {
                return false;
            }
            if (stop.load() && done < fresh) { cancelled = true; return false; }
            return true;
        });
        if (E.pipeline && yielded_at >= 0) yielded_at = got;   // pipeline drained its in-flight chunks: state holds `got`
        if (want_hidden && got > 0) record_hidden(ids[(size_t) (reuse + got - 1)]);
        ss.live.insert(ss.live.end(), ids.begin() + (long) reuse, ids.begin() + (long) reuse + (long) got);
        ss.imgs.clear();
        bool cut = false;
        for (const ImgKey& k : ir.imgs) {
            if (k.cell + k.n <= (int64_t) ss.live.size()) ss.imgs.push_back(k);
            else if (k.cell < (int64_t) ss.live.size()) cut = true;
        }
        if (cancelled && cut) {   // stopped inside a picture: the state cannot be continued, the next read starts over
            ss.live.clear();
            ss.imgs.clear();
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        const double prompt_ms = ms_since(t0);
        if (yielded_at >= 0) {
            if (!adm) E.copy_session(s, yielded_slot);   // solo GEN: park the partial read in the reserved slot
            if (adm) slots[(size_t) slot].hw.reset();
            std::printf("YIELDED %d %lld\n", yielded_slot, (long long) yielded_at);
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms, reuse,
                        (long long) got);
            if (adm) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            std::fprintf(stderr, "strata batch: prompt read gives way at %lld of %lld tokens; slot %d keeps its state\n",
                         (long long) yielded_at, (long long) fresh, yielded_slot);
            return;
        }
        if (cancelled) {
            if (adm) slots[(size_t) slot].hw.reset();
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms, reuse, (long long) got);
            if (adm) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            return;
        }
        std::mt19937_64 rng(smp.seed);
        // #4590: the penalties count the reply's tokens (and the fed-back last prompt token), not the prompt; STRATA_PENALTY_PROMPT=1
        // restores the old window.  `ids` is the request's full prompt whether or not the session was resumed.
        static const bool pen_prompt = strata::kernels::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"));
        std::vector<int32_t> hist = strata::qwen35::penalty_history_start(ids, pen_prompt);
        const auto d0 = Clock::now();
        long long produced = 0, offered = 0, accepted = 0;
        const char* finish = "length";
        // greedy requests alone with the MTP block: speculative steps of mtp_d drafts (verified, so the text is the greedy
        // text); sampled ones, and requests beside others, one token at a time
        const bool spec = !want_hidden && E.mtp_d > 0 && !smp.needs_logits() && !adm;
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        int nx = smp.needs_logits() ? -1 : E.greedy();
        if (adm) {
            if (smp.needs_logits()) {
                E.host_logits(lg);
                nx = sample(lg, smp, hist, rng);
            }
            std::printf("T %d\n", nx);
            ++produced;
            hist.push_back(nx);
            const char* fin = is_eos(nx) ? "stop" : stop.load() ? "cancel" : max_new <= 1 ? "length"
                              : E.pos + 1 > E.ctx ? "length" : nullptr;
            const bool cont = fin == nullptr;
            const double adm_decode_ms = ms_since(d0);
            std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                        adm_decode_ms, cont ? "length" : fin, reuse, (long long) fresh);
            if (cont) {
                Slot& sl = slots[(size_t) slot];
                auto keep_hw = std::move(slots[(size_t) slot].hw);
                sl = Slot{};
                sl.hw = std::move(keep_hw);
                sl.active = true;
                sl.x = nx;
                sl.produced = 1;
                sl.max_new = max_new;
                sl.prompt_tokens = ids.size();
                sl.reuse = reuse;
                sl.fresh = fresh;
                sl.prompt_ms = prompt_ms;
                sl.smp = smp;
                sl.rng = rng;
                sl.hist = hist;
                sl.t0 = Clock::now();
                ss.active = true;
                ++n_active;
            } else {
                slots[(size_t) slot].hw.reset();
                std::fprintf(stderr, "strata serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), %lld generated in %.0f ms (%.1f tok/s), drafts accepted 0 of 0 (%s)\n",
                             slot, ids.size(), reuse, (long long) fresh, prompt_ms,
                             prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0,
                             produced, adm_decode_ms,
                             adm_decode_ms > 0 ? 1000.0 * (double) produced / adm_decode_ms : 0.0, fin);
            }
            std::printf("BADM %d %d\n", slot, cont ? 1 : 0);
            std::fflush(stdout);
            std::fprintf(stderr, "strata batch: slot %d takes a prompt of %zu tokens = %zu reused + %lld read in %.0f ms (%.1f "
                         "tok/s)%s\n", slot, ids.size(), reuse, (long long) fresh, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, cont ? "" : ", done at once");
            return;
        }
        for (;;) {
            if (smp.needs_logits()) {
                E.host_logits(lg);
                nx = sample(lg, smp, hist, rng);
            }
            auto emit = [&](int t) {   // false: the answer ends here
                std::printf("T %d\n", t);
                std::fflush(stdout);
                ++produced;
                hist.push_back(t);
                if (is_eos(t)) { finish = "stop"; return false; }
                if (produced >= max_new) return false;
                if (stop.load()) { finish = "cancel"; return false; }
                return true;
            };
            if (!emit(nx)) break;
            if (n_active > 0) window();
            if (spec && n_active == 0 && E.pos + E.mtp_d + 1 <= E.ctx) {
                const int a = E.spec_step(nx, fix, E.mtp_d, drafts, picks, &stop);
                offered += E.mtp_d;
                accepted += a;
                // the state now holds x and every accepted draft, whether or not the answer ends inside them (an end of
                // answer, max_new): the held tokens say so, so a later request that continues this conversation matches them
                // (a prompt that has the same tokens next reuses the state, any other reads from the start) and never reads
                // a token twice
                ss.live.push_back(nx);
                for (int i = 0; i < a; ++i) ss.live.push_back(drafts[(size_t) i]);
                fix.assign(drafts.begin(), drafts.begin() + a);
                bool ended = false;
                for (int i = 0; i < a && !ended; ++i)
                    if (!emit(drafts[(size_t) i])) ended = true;
                if (ended) break;
                nx = picks[a];
                continue;
            }
            if (E.pos + 1 > E.ctx) break;
            const int32_t one = nx;
            E.process(&one, 1, [](int64_t) {});
            if (want_hidden) record_hidden(one);
            ss.live.push_back(nx);
            fix.clear();
            if (!smp.needs_logits()) nx = E.greedy();
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        if (want_hidden) hw.close();
        const double decode_ms = ms_since(d0);
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                    decode_ms, finish, accepted, offered, reuse, (long long) fresh);
        std::fflush(stdout);
        if (E.offload_idle && !adm) E.offload_session_pages(E.cur);
        std::fprintf(stderr, "strata serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), "
                     "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld (%s)\n", s, ids.size(), reuse,
                     (long long) fresh, prompt_ms, prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, produced,
                     decode_ms, decode_ms > 0 ? 1000.0 * (double) produced / decode_ms : 0.0, accepted, offered, finish);
    }

    int run() {
        if (E.n_sess > 1 && E.advertise_batch) std::printf("INFO batch_slots=%d slot_cache=1\n", E.n_sess);
        std::printf("READY %d stop\n", E.ctx);
        std::fflush(stdout);
        std::thread reader([&] {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop.store(true); continue; }
                std::lock_guard<std::mutex> lk(mu);
                lines.push_back(l);
                cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        });
        reader.detach();
        for (;;) {
            std::string line;
            bool have = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (n_active == 0) cv.wait(lk, [&] { return eof || !lines.empty(); });
                if (!lines.empty()) {
                    line = lines.front();
                    lines.pop_front();
                    have = true;
                } else if (n_active == 0) {
                    return 0;
                }
            }
            if (!have) { window(); continue; }
            if (line.empty()) continue;
            if (line.rfind("SNAP ", 0) == 0 || line.rfind("REST ", 0) == 0) {
                const bool snap = line.rfind("SNAP ", 0) == 0;
                const char* p = line.c_str() + 5;
                while (*p == ' ') ++p;
                char* e = nullptr;
                const long slot = std::strtol(p, &e, 10);
                if (e == p || *e != ' ') {
                    std::printf("ERR %s needs <slot> <path>\n", snap ? "SNAP" : "REST");
                    std::fflush(stdout);
                    continue;
                }
                while (*e == ' ') ++e;
                const std::string path(e);
                if (path.empty()) {
                    std::printf("ERR %s needs <slot> <path>\n", snap ? "SNAP" : "REST");
                    std::fflush(stdout);
                    continue;
                }
                std::string err;
                if (snap) {
                    const bool ok = E.save_session((int) slot, path, err);
                    if (ok) std::printf("SAVED %ld %s\n", slot, path.c_str());
                    else std::printf("ERR %s\n", err.c_str());
                } else {
                    const bool ok = E.load_session(path, (int) slot, err);
                    if (ok) std::printf("LOADED %ld %s\n", slot, path.c_str());
                    else std::printf("ERR %s\n", err.c_str());
                }
                std::fflush(stdout);
                continue;
            } else if (line.rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(line.c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            } else if (line.rfind("BYIELD", 0) == 0) {
                // (a read that has ended)
            } else if (line.rfind("GEN", 0) == 0 || line.rfind("BGEN", 0) == 0) {
                request(line);
            } else {
                std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
                std::fflush(stdout);
            }
            if (n_active > 0) window();
        }
    }
};

int serve(Engine& E) {
    Serve sv(E);
    return sv.run();
}

}  // namespace

int strata::qwen35::run(int argc, char** argv) {
    std::string model, tokens, force, dump_full, emb_file;
    int ctx = 32768, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, mtp_d = 0, cpu_threads = 0, hybrid_rows = 128;
    int peer_reserve = 600, sessions = 1;
    bool kv_fp16 = false, kv_q8 = false, offload_idle = false;
    int kv_pages_arg = 0;
    bool head_split = false, dense_split = false, layer_pipeline = false;
    std::vector<int> pipe_layers_arg, pipe_devices_arg;
    std::vector<double> dense_weights_arg;
    std::vector<int> peer_devices, peer_slots_vec;
    double expert_vram = -1.0;
    bool warm = true;
    int expert_slots = 0, batch = 0, draft_vocab = -1, cpu_assist_pct = 0, cpu_assist_min_rows = 4;
    bool serve_mode = false, graph = true, vision = false, batch_mtp = false;
    auto csv_doubles = [](const std::string& v) {
        std::vector<double> out;
        const char* q = v.c_str();
        while (*q) {
            char* e = nullptr;
            const double x = std::strtod(q, &e);
            if (e == q) break;
            out.push_back(x);
            q = *e == ',' ? e + 1 : e;
            if (*e != ',' && *e != '\0') break;
        }
        return out;
    };
    auto csv_ints = [](const std::string& v) {
        std::vector<int> out;
        const char* q = v.c_str();
        while (*q) {
            char* e = nullptr;
            const long x = std::strtol(q, &e, 10);
            if (e == q) break;
            out.push_back((int) x);
            q = *e == ',' ? e + 1 : e;
            if (*e != ',' && *e != '\0') break;
        }
        return out;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "strata-q36: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // strata's names where they mean the same thing (the family switch passes strata's command line on)
        if (a == "--model" || a == "--native") model = next();
        else if (a == "--max-new") n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") graph = false;
        else if (a == "--pool-workers") cpu_threads = std::atoi(next().c_str());
        else if (a == "--gpu") (void) next();   // applied by strata before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--greedy") {}            // --tokens decodes greedily here anyway
        else if (a == "--serve") serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--chunk" || a == "--prefill") { const std::string v = next(); chunk = v == "auto" ? 0 : std::atoi(v.c_str()); }
        else if (a == "--tokens") tokens = next();
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--force") force = next();
        else if (a == "--emb") emb_file = next();   // --tokens with pictures: a strata-vision file (the ids carry <|image_pad|> runs)
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--bench-pp") bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") bench_tg = std::atoi(next().c_str());
        else if (a == "--no-graph") graph = false;
        else if (a == "--no-warmup") warm = false;
        else if (a == "--mtp") {
            // a number of drafts; Flash-Next's "--mtp <draft layer dir>" means nothing for this family
            const std::string v = next();
            if (!v.empty() && std::isdigit((unsigned char) v[0])) mtp_d = std::atoi(v.c_str());
            else std::fprintf(stderr, "strata-q36: ignoring --mtp %s (this family's MTP is the GGUF's own block: --mtp N "
                                      "drafts)\n", v.c_str());
        }
        else if (a == "--draft-vocab") draft_vocab = std::atoi(next().c_str());   // the MTP drafts pick among the first N token ids
        else if (a == "--vision") vision = true;                                  // pictures (GENI): the encoder is strata-vision's
        else if (a == "--batch" || a == "--slots") batch = std::atoi(next().c_str());   // sessions decoding together
        else if (a == "--sessions") sessions = std::atoi(next().c_str());   // single-request multi-session KV caches
        else if (a == "--batch-mtp") batch_mtp = true;                                  // ... each verifying an MTP proposal
        else if (a == "--expert-vram") expert_vram = std::atof(next().c_str());   // GiB for the routed experts
        else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
        else if (a == "--expert-slots") expert_slots = std::atoi(next().c_str());
        else if (a == "--hybrid-rows") hybrid_rows = std::atoi(next().c_str());
        else if (a == "--cpu-assist-pct") cpu_assist_pct = std::max(0, std::min(100, std::atoi(next().c_str())));
        else if (a == "--cpu-assist-min-rows") cpu_assist_min_rows = std::max(1, std::atoi(next().c_str()));
        else if (a == "--kv-fp16") kv_fp16 = true;
        else if (a == "--kv-q8" || a == "--kv-int8") kv_q8 = true;
        else if (a == "--offload-idle") offload_idle = true;
        else if (a == "--head-split") head_split = true;
        else if (a == "--dense-split") dense_split = true;
        else if (a == "--layer-pipeline") layer_pipeline = true;
        else if (a == "--layer-pipeline-layers") pipe_layers_arg = csv_ints(next());
        else if (a == "--layer-pipeline-devices") pipe_devices_arg = csv_ints(next());
        else if (a == "--dense-split-weights") dense_weights_arg = csv_doubles(next());
        else if (a == "--kv-pages") kv_pages_arg = std::atoi(next().c_str());
        else if (a == "--peer-device" || a == "--peer-devices") {
            const auto v = csv_ints(next());
            peer_devices.insert(peer_devices.end(), v.begin(), v.end());
        }
        else if (a == "--peer-slots") {
            const auto v = csv_ints(next());
            peer_slots_vec.insert(peer_slots_vec.end(), v.begin(), v.end());
        }
        else if (a == "--peer-reserve-mib" || a == "--peer-reserve") peer_reserve = std::atoi(next().c_str());
        else if (serve_mode && a.rfind("--", 0) == 0) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said and skipped
            // (with its value), not fatal
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "strata-q36: ignoring %s%s%s (not an option of this engine)\n", a.c_str(),
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr,
                         "usage: strata-q36 --model GGUF [--max-context 32768] [--chunk 512] [--no-graph]\n"
                         "       (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N "
                         "--bench-tg N)\n");
            return 2;
        }
    }
    if (model.empty()) { std::fprintf(stderr, "strata-q36: --model is required\n"); return 2; }
#if !defined(_WIN32)
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);   // every kernel loaded with the context, not in the first prompt
    setenv("STRATA_Q8_PACKED", "1", 0);   // the packed Q8_0 decode copy unless STRATA_Q8_PACKED is set otherwise
    setenv("STRATA_MMQ_KQ", "1", 0);      // the K-quant MMQ prompt kernels (every expert of this family is a K-quant)
#else
    if (std::getenv("STRATA_MMQ_KQ") == nullptr) _putenv_s("STRATA_MMQ_KQ", "1");
    if (std::getenv("STRATA_Q8_PACKED") == nullptr) _putenv_s("STRATA_Q8_PACKED", "1");   // as on Linux (it was missing here)
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#endif
    // Strata's fused prompt kernels for this family's formats (moe_fused_iq_q36.cu): the K-quant, Q6_K and Q8_0 gate/up
    // instances are opt-in for Flash-Next's packs; this engine sets them up by default (=0 keeps a format on MMQ)
    for (const char* v : {"STRATA_PF_FUSED_KQ", "STRATA_PF_FUSED_Q6K", "STRATA_PF_FUSED_Q8GU"}) {
#if !defined(_WIN32)
        setenv(v, "1", 0);
#else
        if (std::getenv(v) == nullptr) _putenv_s(v, "1");
#endif
    }
    // (HIP: gfx12 cards take the fused kernels through the same value: fused_tile::q36_takes_gfx12; other cards keep their route)
    // A build without llama.cpp's MMQ (MMQ::built() false: strata_pf_own with mmq_absent.cpp) has no MMQ tile for any layer, so a layer takes the fused kernels or the
    // whole prompt takes the grouped kernels.  `strata` already sets STRATA_PF_FUSED=1 before main in such a build (prefill.cpp, g_own_only_defaults), which makes every
    // sm_80+ card whose kernels cover a layer's pair take them (fused_tile::q36_takes); this standalone engine does not link that code, so it does the same here: the same
    // behaviour on both entry points.  A value you set is kept (=0 keeps every layer on the grouped kernels).  A build with MMQ is unchanged.
    {
        const int pf_now = strata::prefill::fused_tile::pf_env(std::getenv("STRATA_PF_FUSED"));
        if (pf_now < 0 && strata::prefill::fused_tile::q36_start_env(MMQ::built(), pf_now) == 1) {
#if !defined(_WIN32)
            setenv("STRATA_PF_FUSED", "1", 1);
#else
            _putenv_s("STRATA_PF_FUSED", "1");
#endif
        }
    }
    if (mtp_d < 0 || mtp_d > 7) { std::fprintf(stderr, "strata-q36: --mtp takes 0 .. 7 drafts\n"); return 2; }
    if (chunk < 0 || chunk > 4096 || ctx < 256) { std::fprintf(stderr, "strata-q36: bad --chunk / --max-context\n"); return 2; }
    if (kv_fp16 && kv_q8) { std::fprintf(stderr, "strata-q36: --kv-fp16 and --kv-q8 are mutually exclusive\n"); return 2; }
    if (layer_pipeline) {
        if (!peer_devices.empty() || !peer_slots_vec.empty() || expert_slots > 0 || dense_split || head_split ||
            !dense_weights_arg.empty()) {
            std::fprintf(stderr, "strata-q36: --layer-pipeline ignores --peer-devices/--peer-slots/--expert-slots/"
                                 "--dense-split/--head-split\n");
        }
        peer_devices.clear();
        peer_slots_vec.clear();
        expert_slots = 0;
        dense_split = false;
        head_split = false;
        dense_weights_arg.clear();
        if (mtp_d > 0) {
            std::fprintf(stderr, "strata-q36: --layer-pipeline disables MTP (--mtp %d ignored)\n", mtp_d);
            mtp_d = 0;
        }
        int nd = 0;
        if (cudaGetDeviceCount(&nd) != cudaSuccess) { (void) cudaGetLastError(); nd = 0; }
        if (pipe_devices_arg.empty()) {
            if (nd < 2) { std::fprintf(stderr, "strata-q36: --layer-pipeline needs at least two CUDA devices\n"); return 2; }
            pipe_devices_arg.push_back(0);
            pipe_devices_arg.push_back(1);
            if (nd >= 3) pipe_devices_arg.push_back(2);
        }
        for (int d : pipe_devices_arg)
            if (d < 0 || d >= nd) {
                std::fprintf(stderr, "strata-q36: --layer-pipeline device %d not available (%d devices)\n", d, nd);
                return 2;
            }
        for (size_t i = 0; i < pipe_devices_arg.size(); ++i)
            for (size_t j = i + 1; j < pipe_devices_arg.size(); ++j)
                if (pipe_devices_arg[i] == pipe_devices_arg[j]) {
                    std::fprintf(stderr, "strata-q36: --layer-pipeline devices must be unique\n");
                    return 2;
                }
    }
    Model m;
    std::string err;
    std::vector<int> head_devs, dense_devs;
    std::vector<double> dense_weights;
    if (dense_split) {
        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd >= 2) {
            dense_devs.push_back(0);
            for (int d : peer_devices)
                if (d > 0 && d < nd && std::find(dense_devs.begin(), dense_devs.end(), d) == dense_devs.end())
                    dense_devs.push_back(d);
            for (int d = 1; d < nd && (int) dense_devs.size() < 3; ++d)
                if (std::find(dense_devs.begin(), dense_devs.end(), d) == dense_devs.end()) dense_devs.push_back(d);
            if (dense_devs.size() < 2) dense_devs.clear();
        }
        if (dense_devs.empty())
            std::fprintf(stderr, "strata-q36: --dense-split needs at least two GPUs; keeping the dense weights on GPU0\n");
        if (dense_weights_arg.size() == dense_devs.size()) dense_weights = dense_weights_arg;
        else if (!dense_weights_arg.empty())
            std::fprintf(stderr, "strata-q36: --dense-split-weights needs %zu values, got %zu; using equal shares\n",
                         dense_devs.size(), dense_weights_arg.size());
    }
    if (head_split) {
        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd >= 2) {
            head_devs.push_back(0);
            for (int d : peer_devices)
                if (d > 0 && d < nd && std::find(head_devs.begin(), head_devs.end(), d) == head_devs.end())
                    head_devs.push_back(d);
            for (int d = 1; d < nd && head_devs.size() < 3; ++d)
                if (std::find(head_devs.begin(), head_devs.end(), d) == head_devs.end()) head_devs.push_back(d);
            if (head_devs.size() < 2) head_devs.clear();
        }
        if (head_devs.empty())
            std::fprintf(stderr, "strata-q36: --head-split needs at least two GPUs; keeping the full head on GPU0\n");
    }
    try {
        if (!load(model, m, err, mtp_d > 0, head_devs, dense_devs, dense_weights,
                  layer_pipeline ? pipe_devices_arg : std::vector<int>{},
                  layer_pipeline ? pipe_layers_arg : std::vector<int>{})) {
            std::fprintf(stderr, "strata-q36: %s\n", err.c_str());
            return 1;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-q36: %s\n", e.what());
        return 1;
    }
    if (kv_q8 && m.g.head_dim != kThreads) {
        std::fprintf(stderr, "strata-q36: --kv-q8 needs head_dim %d (one token head per 256-thread block)\n", kThreads);
        return 2;
    }
    Engine E;
    E.use_graph = graph && m.head_parts.size() < 2 && !m.dense_split;
    if (m.pipeline && graph)
        std::fprintf(stderr, "strata-q36: layer pipeline: per-stage CUDA graphs enabled for decode / row windows "
                             "(set STRATA_Q36_NO_GRAPH=1 to run eager)\n");
    if (m.head_parts.size() >= 2)
        std::fprintf(stderr, "strata-q36: LM head split across %zu GPUs: %s\n", m.head_parts.size(),
                     [&] {
                         std::string t;
                         for (size_t i = 0; i < m.head_parts.size(); ++i) {
                             if (i) t += ",";
                             t += std::to_string(m.head_devs[i]) + "(" + std::to_string(m.head_parts[i].rows) + " rows)";
                         }
                         return t;
                     }().c_str());
    if (chunk == 0 && m.pipeline) chunk = 512;
    if (chunk == 0) {
        // auto: the largest chunk (4096 .. 1024) that fits beside every expert in VRAM; 2048 when they will not all fit (a prompt chunk streams every layer's
        // experts over PCIe once, so a bigger chunk pays that once for more tokens)
        size_t fr = 0, tot = 0, experts = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        for (const Layer& L : m.layers) experts += L.stride * (size_t) m.g.n_expert;
        const size_t fr_raw = fr;   // before the packed Q8_0 copies count as given back
        // (the MTP block's experts can go to the CPU, the packed Q8_0 copies can be given back: see place_experts)
        size_t packed = 0;
        for (const auto& pk : m.packed) packed += pk.bytes;
        fr += packed;
        // the engine's buffers at 512 (~1.1 GiB on gfx1201 at 8K, less the scores buffer's shrink) + the small reserve
        const double want = (double) experts + 1.1 * (1ull << 30);
        const bool fits = expert_slots <= 0 && (expert_vram < 0 ? want <= (double) fr
                                                               : (double) experts <= expert_vram * (double) (1ull << 30));
        chunk = fits ? 512 : 2048;
        const double GiB = (double) (1ull << 30);
        if (fits && expert_vram < 0) {
            // a bigger prompt chunk feeds the MMQ expert kernels more rows per expert (R9700, UD-Q4_K_XL, pp4096: 512 3390, 1024
            // 4495, 2048 5353, 4096 5750 tok/s): the largest that fits beside the experts.  Its buffers grow by about 0.5 MiB per
            // token (measured 0.47: 1.66 GiB more at 4096 than at 512), the sessions' K / V caches by 50 KB per cell and session.
            // With several slots a long prompt would hold the other slots' windows for a whole chunk: 1024 at most there.
            // (measured on a 32 GB R9700 at 8192 cells, 512 chunk: 1.77 GiB of buffers + K / V; the free room after init must still hold
            // every expert and the 0.77 GiB reserve, or place_experts gives the packed decode copies back - slower decode - or goes hybrid)
            const int ns = std::max(1, batch);
            const double kv_one = 45056.0, kv_shared = 5120.0;   // per cell: a session's K / V, and the fp16 copies the prompt attention keeps
            const double sess_extra = std::max(0.0, (double) ctx * (kv_one * ns + kv_shared) - 8192.0 * (kv_one + kv_shared));
            const int cap = ns > 1 ? 1024 : 4096;
            for (int c : {4096, 2048, 1024})
                if (c <= cap && (double) experts + 2.75 * GiB + (double) (c - 512) * 0.5 * 1048576.0 + sess_extra <= (double) fr_raw) {   // (no give-back of the packed decode copies for a bigger chunk)
                    chunk = c;
                    break;
                }
        } else if (!fits) {
            // the hybrid mode: 2048 (a chunk streams every layer's experts over PCIe once); a small card, where the chunk's buffers
            // would take the slots' room, falls back to less
            const double fr_gib = (double) fr / GiB;
            chunk = fr_gib >= 7.5 ? 2048 : fr_gib >= 5.5 ? 1024 : 512;
        }
        if (const char* cv = std::getenv("STRATA_Q36_CHUNK")) chunk = std::max(256, std::min(4096, std::atoi(cv)));   // force a chunk (512: the old default)
        if (std::getenv("STRATA_Q36_PLACE_DEBUG"))
            std::fprintf(stderr, "strata-q36: chunk rule: free %.2f GiB (raw %.2f, with %.2f packed), main experts %.2f GiB, chunk %d\n",
                         fr / 1073741824.0, fr_raw / 1073741824.0, packed / 1073741824.0, experts / 1073741824.0, chunk);
    }
    E.advertise_batch = batch > 0;
    E.cpu_assist_pct = cpu_assist_pct;
    E.cpu_assist_min_rows = cpu_assist_min_rows;
    E.kv_fp16 = kv_fp16;
    E.kv_q8 = kv_q8;
    E.offload_idle = offload_idle;
    E.kv_pages_arg = kv_pages_arg;
    E.init(m, ctx, chunk, batch > 0 ? batch : sessions, vision);
    if (std::getenv("STRATA_Q36_NO_GRAPH")) E.use_graph = false;
    if (std::getenv("STRATA_Q36_PROFILE")) E.prof_on = true;
    if (m.pipeline) {
        if (!place_experts_pipeline(m, E, expert_vram, err)) {
            std::fprintf(stderr, "strata-q36: %s\n", err.c_str());
            return 1;
        }
    } else if (!place_experts(m, E, expert_vram, cpu_threads, hybrid_rows, expert_slots,
                              peer_devices, peer_slots_vec, peer_reserve, err)) {
        std::fprintf(stderr, "strata-q36: %s\n", err.c_str());
        return 1;
    }
    if (!m.pipeline && std::getenv("STRATA_Q36_PEER_THREADS")) E.start_peer_runners();
    struct Report {
        Engine& E;
        ~Report() {
            if (E.verify_k) std::fprintf(stderr, "strata-q36 VERIFY: %lld comparisons, %lld mismatches\n", E.v_calls, E.v_bad);
            if (E.verify_k)
                for (const auto& kv : E.v_by)
                    std::fprintf(stderr, "strata-q36 VERIFY   %s: %lld mismatches\n", kv.first.c_str(), kv.second);
            if (E.prof_on)
                std::fprintf(stderr, "strata-q36 PROFILE: layers=%lld gpu_func_ms=%.1f route_wait_ms=%.1f peer_build_ms=%.1f peer_wait_ms=%.1f merge_ms=%.1f hy_cpu_ms=%.1f\n",
                             E.prof_layers, E.prof_gpu_func_ms, E.prof_route_wait_ms, E.prof_peer_build_ms,
                             E.prof_peer_wait_ms, E.prof_merge_ms, E.hy_cpu_ms);
            if (!E.m->hybrid) return;
            const long long n = E.hy_cpu + E.hy_gpu;
            std::fprintf(stderr, "strata-q36: hybrid experts: %lld of %lld batch entries on the GPU (%.1f%%), %lld on the "
                         "CPU pool in %.0f ms, %lld slot replacements\n", E.hy_gpu, n, n ? 100.0 * E.hy_gpu / n : 0.0,
                         E.hy_cpu, E.hy_cpu_ms, E.hy_swaps);
            for (const Engine::PeerTier& P : E.peers)
                std::fprintf(stderr, "strata-q36: CUDA%d peer experts: %lld entries in %lld layer launches, %lld experts resident\n",
                             P.device, (long long) P.entries, (long long) P.launches, (long long) P.resident);
        }
    } report{E};
    E.reset();
    E.mtp_d = m.has_mtp ? mtp_d : 0;
    if (draft_vocab < 0 && std::getenv("STRATA_Q36_DRAFT_VOCAB") != nullptr) draft_vocab = std::atoi(std::getenv("STRATA_Q36_DRAFT_VOCAB"));
    E.draft_n = std::max(0, draft_vocab);
    E.bmtp = (batch_mtp || (std::getenv("STRATA_BATCH_MTP") != nullptr && std::string(std::getenv("STRATA_BATCH_MTP")) != "0")) && E.n_sess > 1 && E.mtp_d > 0;
    if (batch_mtp && !E.bmtp) std::fprintf(stderr, "strata-q36: --batch-mtp needs --batch N (2 or more) and --mtp N: ignored\n");
    if (warm) E.warmup();
    if (serve_mode) return serve(E);
    if (bench_pp > 0 || bench_tg > 0) {
        // llama-bench's shapes: a prompt of bench_pp tokens from a fresh state, then bench_tg tokens one at a time
        std::vector<int32_t> toks((size_t) std::max(bench_pp, 1));
        std::mt19937 rng(1234);
        for (auto& t : toks) t = (int32_t) (rng() % 200000u);
        for (int rep = 0; rep < 3; ++rep) {
            E.reset();
            const auto t0 = Clock::now();
            E.process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
            CK(cudaStreamSynchronize(E.st));
            const double pp_ms = ms_since(t0);
            const auto t1 = Clock::now();
            int nx = E.greedy();
            for (int i = 0; i < bench_tg; ++i) {
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                nx = E.greedy();
            }
            const double tg_ms = ms_since(t1);
            std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                        (double) toks.size() / (pp_ms / 1000.0), bench_tg,
                        bench_tg > 0 ? (double) bench_tg / (tg_ms / 1000.0) : 0.0);
            std::fflush(stdout);
        }
        return 0;
    }
    const std::vector<int32_t> prompt = parse_ids(tokens.c_str()), forced = parse_ids(force.c_str());
    if (prompt.empty()) { std::fprintf(stderr, "strata-q36: --tokens, --serve or --bench-pp is required\n"); return 2; }
    if (!forced.empty()) n_gen = (int) forced.size() + 1;
    FILE* ff = dump_full.empty() ? nullptr : std::fopen(dump_full.c_str(), "wb");
    std::vector<float> lg;
    std::vector<int32_t> gen;
    if (!emb_file.empty()) {
        if (!vision) { std::fprintf(stderr, "strata-q36: --emb needs --vision\n"); return 2; }
        ImgReq ir;
        const std::string ve = build_images(m.file->meta(), emb_file, prompt, m.g.n_embd, {}, ir);
        if (!ve.empty()) { std::fprintf(stderr, "strata-q36: %s\n", ve.c_str()); return 2; }
        E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) prompt.size(), ir.delta);
        std::fprintf(stderr, "strata-q36: %zu media chunk(s), %zu rows, text after them at cell + %d\n", ir.imgs.size(),
                     ir.rows.size() / (size_t) m.g.n_embd, (int) ir.delta);
    }
    const auto t0 = Clock::now();
    E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
    const double pp_ms = ms_since(t0);
    const auto t1 = Clock::now();
    if (E.mtp_d > 0 && forced.empty() && !ff) {
        long long offered = 0, accepted = 0;
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        int nx = E.greedy();
        while ((int) gen.size() < n_gen) {
            gen.push_back(nx);
            if ((int) gen.size() >= n_gen) break;
            const int a = E.spec_step(nx, fix, E.mtp_d, drafts, picks);
            offered += E.mtp_d;
            accepted += a;
            fix.assign(drafts.begin(), drafts.begin() + a);
            for (int i = 0; i < a && (int) gen.size() < n_gen; ++i) gen.push_back(drafts[(size_t) i]);
            nx = picks[a];
        }
        gen.resize((size_t) n_gen);
        std::printf("gen:");
        for (int t : gen) std::printf(" %d", t);
        std::printf("\n");
        std::fprintf(stderr, "strata-q36: prompt %zu tokens in %.1f ms, %zu generated in %.1f ms (%.1f tok/s), MTP %d drafts: "
                     "%lld of %lld accepted (%.0f%%)\n", prompt.size(), pp_ms, gen.size(), ms_since(t1),
                     gen.size() / (ms_since(t1) / 1000.0), E.mtp_d, accepted, offered,
                     offered ? 100.0 * accepted / offered : 0.0);
        return 0;
    }
    for (int i = 0; i < n_gen; ++i) {
        const int a = E.greedy();
        gen.push_back(a);
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
        E.process(&nx, 1, [](int64_t) {});
    }
    if (ff) std::fclose(ff);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "strata-q36: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(t1),
                 gen.size() / (ms_since(t1) / 1000.0));
    return 0;
}
