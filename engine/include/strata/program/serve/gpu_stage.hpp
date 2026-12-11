// include/strata/program/serve/gpu_stage.hpp - one later stage of a layer split: its device, layer range,
// dense weights, session, expert cache, verifiers and prompt path.  [SSE deep-decouple 2026-12-09] moved
// VERBATIM from generate.cpp so the serve modules can name it; the orchestrator keeps the vector of stages.
#pragma once
#include "strata/core/weights.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/session.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/verify.hpp"
#include "strata/prefill/prefill.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::program::serve {

struct GpuStage {
    int dev = 0;
    int64_t lb = 0, le = 0;
    double pcie_frac = 0.0;
    double link_gbps = 0.0;   ///< this card's probed host->device bandwidth (PcieAuto's per-stage share)
    void* arena = nullptr;                               ///< its dense weights (`wt`)
    uint64_t arena_bytes = 0;
    strata::core::WeightTable wt;
    strata::core::NativeDense dense;
    strata::core::NativeHead head;
    strata::core::SessionState ss;
    cudaStream_t stream = nullptr;
    strata::core::ExpertCache cache;
    std::vector<std::pair<int32_t, int32_t>> profile;   ///< its layers' share of the profile, hottest first
    int32_t* d_res = nullptr;                            ///< the residency table on its device
    strata::core::Verifier ver;
    strata::core::Verifier ver_b;                        ///< --pipeline-windows: the odd windows' verifier
    strata::prefill::Prefill sp;
    cudaStream_t adapt_stream = nullptr;
    cudaEvent_t adapt_ev = nullptr;
    bool adapt_live = false;                             ///< swaps of this request are in flight on it
    int32_t* mrope = nullptr;                            ///< --vision: the image-position table on its device
};

}  // namespace strata::program::serve
