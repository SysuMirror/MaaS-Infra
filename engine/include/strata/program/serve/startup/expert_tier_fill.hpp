// include/strata/program/serve/startup/expert_tier_fill.hpp - profile-driven expert cache fill, multi-GPU stage caches, nibble seal & L2 startability probe.
// [SSE deep-decouple 2026-12-10] extracted verbatim from src/program/generate.cpp (lines 5198-5559);
// one folder = one module; namespaces mirror folders. Lifetimes of referenced engine resources stay in engine_main.
#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/session.hpp"
#include "strata/program/nibble_cache.hpp"
#include "strata/program/options.hpp"
#include "strata/program/serve/gpu_stage.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::serve::startup {

struct ExpertTierFillCtx {
    const strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    strata::core::SessionState& ss;
    strata::core::ExpertCache& xcache;
    strata::core::FileExpertSource& src;
    strata::core::ExpertSource*& srcp;
    strata::core::MtpDrafter& mtp;
    std::vector<std::unique_ptr<strata::program::serve::GpuStage>>& stages;
    strata::program::serve::GpuStage* const last_st;
    const std::vector<std::pair<int32_t, int32_t>>& profile;
    const std::vector<int64_t>& split_at;
    int64_t& prefilled;
    strata::program::NibbleCache& nib_x;
    std::vector<strata::program::NibbleCache>& nib_st;
    int64_t& g_lend_keep;
    const int64_t n_vocab;
    const int64_t slot_guard;
    const bool native_pack;
    const bool multi_gpu;
    const bool split_auto;
    const bool pf_borrow;
    const bool use_df2;
    const bool df2_first;
    std::string& err;
    std::function<int64_t(int, bool, bool, bool)> stage_room;
    std::function<int64_t()> df2_head_bytes;
};

// Returns 0 on success, 1 on fatal fill/verification failure.
int FillExpertTiers(ExpertTierFillCtx& ctx);

}  // namespace strata::program::serve::startup
