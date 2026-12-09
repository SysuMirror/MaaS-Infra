// src/program/expert_drive/expert_drive.cpp - the CPU expert-pool drive adapters and the external-rows seam.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; behaviour unchanged.
// The structs are in strata/program/expert_drive.hpp; the globals stay file-local behind accessors.
#include "strata/program/expert_drive.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdlib>

namespace strata::program {
using Clock = std::chrono::steady_clock;

// [SSE 2026-12-02] C3b seam: expert rows produced outside the verifier's pool.  Enabled only when
// STRATA_EXTERNAL_POOL is set AND the producer marked them ready for the layer; every other layer (and the
// unset case) falls back to the normal CPU pool, so behaviour without a producer is unchanged.
strata::program::ExternalRows g_external_rows;   // [SSE decouple] exported (was static)
void external_pool_adapter(void* user, const float* x, const int32_t* ids, int64_t n, int64_t k,
                                  float* out, int64_t layer) {
    auto& e = *static_cast<strata::program::ExternalRows*>(user);
    if (strata::program::copy_external_rows(e, n, k, layer, out)) return;
    if (e.fallback != nullptr) e.fallback(e.fallback_user, x, ids, n, k, out, layer);
}


void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k,
                float* out) {
    Drive* t = (Drive*) user;
    const Clock::time_point a = Clock::now();
    strata::core::expert_pool_dispatch(&t->d, x_f, ids, weights, n_embd, k, out);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
    // THE ROUTING TRACE.  Written AFTER the dispatch so the layer index is still this layer's: `d.layers` is
    // advanced by the adapter as it consumes the blob, and reading it after the call is the same value the
    // dispatch used.  Record = int32 layer, int32 k, k int32 ids, k float weights.
    if (t->routing != nullptr) {
        // **`d.layers` HAS ALREADY BEEN ADVANCED BY THE TIME THIS RUNS, AND THE FIRST TRACE WAS OFF BY ONE
        // BECAUSE OF IT.**  The adapter walks the blob by incrementing `d.layers` as it consumes each layer's
        // experts, so after the dispatch it holds the NEXT layer's index.  `tools/make_profile.py` caught it
        // with a bounds check when the trace turned out to span 1..48 instead of 0..47.  The hit-rate CURVE was
        // unaffected - it is a per-layer split, and shifting every layer by one preserves both metrics - but
        // anything keyed on the layer index, which is exactly what a cache profile is, would have been wrong.
        const int32_t layer_idx = (int32_t) (t->d.layers - 1);
        if (layer_idx < 0 || layer_idx >= strata::core::kCompiledGeometry.n_layers) {
            std::fprintf(stderr, "strata generate: the routing trace saw layer %d, outside 0..47\n", layer_idx);
            return;
        }
        const int32_t rec[2] = {layer_idx, (int32_t) k};
        std::fwrite(rec, sizeof rec, 1, t->routing);
        std::fwrite(ids, sizeof(int32_t), (size_t) k, t->routing);
        std::fwrite(weights, sizeof(float), (size_t) k, t->routing);
    }
}

/// Plan v0.3 P6: the pool for a verify window.
void drive_pool_multi_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, strata::kernels::cpu::NativeArithmetic arithmetic) {
    Drive* t = (Drive*) user;
    t->d.layers = layer;
    const Clock::time_point a = Clock::now();
    strata::core::expert_pool_dispatch_multi(t->d, x_f, ids, n_tok, k, out, arithmetic);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
    // the routing trace for the serve path: the same record format drive_pool writes (layer, k, ids, weights),
    // one record per token.  The multi dispatch fuses the router weights into the kernel and does not surface
    // them, so records carry unit weights: tools/make_profile.py ranks pairs by routed frequency, which is the
    // signal that matters; a one-shot --dump-routing run records true weights if a weighted ranking is wanted.
    if (t->routing != nullptr && layer >= 0 && layer < strata::core::kCompiledGeometry.n_layers) {
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            const int32_t rec[2] = {(int32_t) layer, (int32_t) k};
            std::fwrite(rec, sizeof rec, 1, t->routing);
            std::fwrite(ids + tok * k, sizeof(int32_t), (size_t) k, t->routing);
            static const float one[64] = {};   // k <= 64 in a verify window; zeros read as unit weights
            std::fwrite(one, sizeof(float), (size_t) k, t->routing);
        }
    }
}

/// The verify window's pool as every decode has always run it (Default arithmetic), and the same with the window-invariant native
/// arithmetic that a probabilistic (STRATA_SPEC_PROB) decode uses, so a row's target distribution does not depend on the window.
void drive_pool_multi(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_multi_impl(u, x, ids, n, k, out, l, strata::kernels::cpu::NativeArithmetic::Default);
}
void drive_pool_multi_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_multi_impl(u, x, ids, n, k, out, l, strata::kernels::cpu::NativeArithmetic::WindowInvariant);
}

SuperstepDrive g_superstep;   // [SSE decouple] exported (was static); serve loop uses it via a using-declaration

void superstep_pool_adapter(void* user, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out,
                                   int64_t layer) {
    auto& s = *static_cast<SuperstepDrive*>(user);
    auto fallback = [&] {
        if (s.fallback != nullptr) s.fallback(s.fallback_user, x, ids, n, k, out, layer);
    };
    if (s.pf == nullptr || !s.pf->moe_gate_armed() || !s.pf->moe_gate_stepping() || layer < 0) {
        ++s.missed;
        fallback();
        return;
    }
    int64_t got = -1;
    bool can_fuse = false;
    if (!s.pf->moe_gate_wait_paused(&got, &can_fuse)) {   // the read ended before this layer's MoE entrance
        ++s.missed;
        fallback();
        return;
    }
    if (got != layer || !can_fuse) {   // out of step, or a layer the prompt's expert path cannot take
        s.pf->moe_gate_resume();
        ++s.missed;
        fallback();
        return;
    }
    strata::prefill::ExtraRows e;
    e.rows = x;   // the verifier's mapped doorbell staging (host)
    e.ids = ids;
    e.s = n;
    e.k = k;
    e.N = strata::core::kCompiledGeometry.n_embd;
    e.out = out;
    if (!s.pf->moe_gate_offer_extra(e)) {
        s.pf->moe_gate_resume();
        ++s.missed;
        fallback();
        return;
    }
    const auto t0 = Clock::now();
    s.pf->moe_gate_resume();
    const int r = s.pf->moe_gate_wait_extra();
    s.ms_fused += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (r == 1) {   // the prompt wrote every row into out; wait for the gather/scatter before the graph reads it
        if (cudaEventSynchronize((cudaEvent_t) s.pf->moe_gate_extra_event()) == cudaSuccess) {
            ++s.fused;
            return;
        }
        (void) cudaGetLastError();   // the prompt's stream failed: do not release the graph onto partial rows
    }
    ++s.missed;
    fallback();
}

// [SSE 2026-12-03] C3b: superstep needs the chunk-major MoE path (layer-major has no per-layer boundary) and a
// chunk larger than the decode window; --batch 1 tail-loans the fused layout to 0 MMQ rows, which the chunk
// shrink's below-floor remainder cannot hold.  Explicit layer-major is refused here (the sm120 auto-rule does
// not apply to this card); a mismatch elsewhere degrades to per-layer fallback, never a wrong answer.
bool superstep_layer_major_on() {
    const char* v = std::getenv("STRATA_PREFILL_LAYER_MAJOR");
    return v != nullptr && v[0] == '1';
}

void drive_pool_split_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, strata::kernels::cpu::NativeArithmetic arithmetic) {
    SplitDrive* s = (SplitDrive*) user;
    int st = 0;
    while (st + 1 < s->n && layer >= s->end[st]) ++st;
    Drive& d = *s->base;
    d.d.plan = s->plan[st];
    d.d.cache_base = s->cache_base[st];
    d.d.cache_slot_off = s->cache_slot_off[st];
    d.d.pcie_num = s->pcie_num[st];
    drive_pool_multi_impl(s->base, x_f, ids, n_tok, k, out, layer, arithmetic);
}
void drive_pool_split(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_split_impl(u, x, ids, n, k, out, l, strata::kernels::cpu::NativeArithmetic::Default);
}
void drive_pool_split_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_split_impl(u, x, ids, n, k, out, l, strata::kernels::cpu::NativeArithmetic::WindowInvariant);
}


}  // namespace strata::program
