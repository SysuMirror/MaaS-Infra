// include/strata/program/expert_drive.hpp - the CPU expert-pool drive adapters' types (single, verify-window,
// superstep, layer-split).  [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp
// (behaviour unchanged); one folder = one module: src/program/expert_drive/.  The two runtime globals live
// behind accessors (superstep_drive()/external_rows()); the serve loop's uses are renamed mechanically.
#pragma once
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/verify.hpp"   // strata::core::PoolMultiFn (SuperstepDrive::fallback)
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/moe_gate.hpp"
#include "strata/program/external_pool.hpp"
#include <cstdint>
#include <cstdio>

namespace strata::program {

/// The pool's adapter plus the wall-clock it spent, so the report can say how much of the token was the CPU.
struct Drive {
    strata::core::ExpertDispatch d;
    double cpu_ms = 0;
    int64_t calls = 0;
    /// Runtime geometry (set from the loaded model; defaults keep pre-existing callers/tests unchanged).
    int64_t n_layers = strata::core::kCompiledGeometry.n_layers;
    int64_t n_embd = strata::core::kCompiledGeometry.n_embd;
    /// THE ROUTING TRACE, which is P0.S8 and a stated prerequisite of Phase 3.  `drive_pool` is called once
    /// per layer from the main loop - the workers live inside `expert_pool_dispatch` - so a single FILE* here
    /// needs no locking.  `d.layers` is the CURRENT layer on entry (the adapter increments it as it walks the
    /// blob), which is why the layer index comes from there rather than from a counter of our own.
    std::FILE* routing = nullptr;
};
// [SSE 2026-12-02] C3b-3: the superstep's pool.  The prompt read runs in its own thread and its MoE gate is in
// stepping mode: it rests at every layer's MoE entrance.  This callback (batch_serve's per-layer point) finds it
// there, hands it the window's rows through the gate, and returns without computing or publishing a plan -
// batch_serve's "the pool did not publish" path then takes every row from h_ymiss_, which the prompt wrote.
// Any mismatch (the read ended, a layer the prompt's expert path cannot fuse) falls back to the CPU pool for
// that layer, so the window stays correct whatever the prompt does.
struct SuperstepDrive {
    strata::prefill::Prefill* pf = nullptr;
    strata::core::PoolMultiFn fallback = nullptr;
    void* fallback_user = nullptr;
    bool active = false;
    int64_t n_embd = strata::core::kCompiledGeometry.n_embd;
    int64_t fused = 0, missed = 0;
    double ms_fused = 0;
};
/// Layer split: every verify stage shares one Drive (its counters, usage and failure flags); the GPU plan, the expert
/// cache and the PCIe share the pool uses for a layer are those of the stage that runs it.
struct SplitDrive {
    static constexpr int kMax = 8;
    Drive* base = nullptr;
    int n = 0;                                    ///< stages
    int64_t end[kMax] = {};                       ///< stage i runs the layers from end[i - 1] (0) below end[i]
    strata::core::GpuPlanSink* plan[kMax] = {};
    const uint8_t* cache_base[kMax] = {};
    const uint64_t* cache_slot_off[kMax] = {};
    int pcie_num[kMax] = {};
};

void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k, float* out);
void drive_pool_multi_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, strata::kernels::cpu::NativeArithmetic arithmetic);
void drive_pool_multi(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l);
void drive_pool_multi_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l);
void superstep_pool_adapter(void* user, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t layer);
bool superstep_layer_major_on();
void drive_pool_split_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, strata::kernels::cpu::NativeArithmetic arithmetic);
void drive_pool_split(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l);
void drive_pool_split_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l);
void external_pool_adapter(void* user, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t layer);
extern SuperstepDrive g_superstep;            // the superstep runtime state (serve loop reads/writes it)
extern strata::program::ExternalRows g_external_rows;   // the external-rows seam state

}  // namespace strata::program
