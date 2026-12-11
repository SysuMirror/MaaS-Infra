// include/strata/program/serve/startup/resident_ram.hpp - resident RAM expert complement setup (--resident-experts / --resident-cpu-experts).
// [SSE deep-decouple 2026-12-10] extracted verbatim from src/program/generate.cpp (lines 6794-7075);
// one folder = one module; namespaces mirror folders. Lifetimes of referenced engine resources stay in engine_main.
#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/session.hpp"
#include "strata/prefill/fit_out_rule.hpp"
#include "strata/program/options.hpp"
#include "strata/program/serve/gpu_stage.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::serve::startup {

struct ResidentRamCtx {
    strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    strata::core::SessionState& ss;
    strata::core::ExpertCache& xcache;
    strata::core::FileExpertSource& src;
    std::vector<std::unique_ptr<strata::program::serve::GpuStage>>& stages;
    std::array<strata::core::RemoteExperts, 3>& remote_experts;
    const std::vector<int64_t>& split_at;
    const std::vector<std::pair<int32_t, int32_t>>& profile;
    const std::vector<std::pair<int32_t, int32_t>>& profile_all;
    int32_t*& d_res;
    const bool multi_gpu;
    const bool pf_borrow;
    const bool ram_fallback_resident;
    const int64_t auto_ceiling;
    const int64_t kAutoLendPct;
    const int64_t g_lend_keep;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    int64_t& region_chunk;
    int64_t& region_today;
    int64_t& region_today_k;
    std::function<strata::prefill::fit_out::ScanCase(int64_t, bool)> fit_case;
#endif
    std::string& err;
    std::function<int64_t(int64_t&, int64_t)> plan_lend;
    std::function<int64_t(int64_t)> lend_slots;
    std::function<void()> decide_split_ring;
    std::function<void(const char*)> adapt_async_off;
};

// Returns 0 on success (or non-fatal fallback), non-zero exit code (1) on fatal error.
int SetupResidentRam(ResidentRamCtx& ctx);

}  // namespace strata::program::serve::startup
