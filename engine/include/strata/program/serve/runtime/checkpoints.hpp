// include/strata/program/serve/runtime/checkpoints.hpp - serve conversation checkpoint capture module.
//
// [DEC-3 2026-12-16] Extracted verbatim from engine_main's checkpoint_at lambda (state capture,
// layer-split stage parts, async pool reuse and LRU eviction).  The engine keeps one thin wrapper
// and enters through this context; behavior and log lines are unchanged.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/program/conv_checkpoint.hpp"
#include "strata/program/options.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {
struct SessionState;
}
namespace strata::program::serve {
struct GpuStage;
}

namespace strata::program::serve::runtime {

/// Per-request trace counters shared with the serve admission log line.
struct RequestTiming {
    int ckpts = 0;
    double sync_ms = 0.0, save_ms = 0.0, evict_ms = 0.0, read_ms = 0.0, windows_ms = 0.0;
};

struct CheckpointCtx {
    const strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    std::vector<std::unique_ptr<strata::program::serve::GpuStage>>& stages;
    strata::core::SessionState*& request_state;   ///< main session of stage 0
    std::vector<strata::program::ConvCheckpoint>& checks;
    std::vector<int64_t>& cur;
    std::vector<strata::program::ImgKey>& req_imgs;
    strata::program::CheckpointPool& ckpt_pool;
    uint64_t& check_clock;
    int64_t& tail_ckpt_len;
    strata::program::ConvCheckpoint::PromptPlan& seg_plan;
    size_t& ck_fresh;
    size_t& ck_from_pool;
    std::string& ckpt_why;
    RequestTiming& req_times;
    strata::program::StageThreads& ckpt_threads;
    const bool ckpt_trace;
    std::function<void()> pool_topup;
    std::function<std::vector<strata::program::ImgKey>(const std::vector<strata::program::ImgKey>&, int64_t)> imgs_below;
    std::function<bool()> gpu_sync_ok;
};

/// Capture a checkpoint of `cur[0, L)`.  `parts` supplies layer-split stage states saved at L.
/// Returns false only when the copy/sync itself failed (reason in ctx.ckpt_why).
bool CheckpointAt(CheckpointCtx& ctx, int64_t L, std::vector<strata::program::ConvCheckpoint>* parts = nullptr,
                  bool as_tail = false);

}  // namespace strata::program::serve::runtime
