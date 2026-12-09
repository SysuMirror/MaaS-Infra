// include/strata/program/serve/startup/split_search.hpp - the --layer-split auto placement search.
// [SSE deep-decouple 2026-12-09] extracted from engine_main; one folder = one module.
#pragma once
#include "strata/program/serve/startup/split_sizing.hpp"
#include "strata/program/serve/gpu_stage.hpp"
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::serve::startup {

/// The orchestrator's locals the search reads/writes, by reference (lifetimes stay in engine_main).
struct SearchCtx {
    RoomCtx& room;
    TrimCtx& trim;
    CarveCtx& carve;
    Options& o;   ///< the search tunes o.kv_resident (the KV-resident walk)
    const strata::core::ModelGeometry& g;
    std::vector<std::unique_ptr<strata::program::serve::GpuStage>>& stages;
    std::vector<int64_t>& split_at;          ///< the search writes the chosen placement here
    std::vector<std::pair<int32_t, int32_t>>& profile;
    int64_t K;                               ///< g.n_expert_used at start-up
    bool mtp_first, df2_first;
    bool native_pack;
    int64_t slot_guard;
    int64_t& g_lend_keep;                    ///< the prompt-loan keep (global, read here)
};

/// Returns 0 to continue, or engine_main's exit code (the inline block's `return 1/2`).
int SearchSplitPlacement(SearchCtx& ctx);

}  // namespace strata::program::serve::startup
