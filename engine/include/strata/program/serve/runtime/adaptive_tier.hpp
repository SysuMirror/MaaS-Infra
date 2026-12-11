// include/strata/program/serve/runtime/adaptive_tier.hpp - serve path's asynchronous adaptive expert tier.
// [SSE deep-decouple 2026-12-10] extracted verbatim from src/program/generate.cpp (lines 10985-11364);
// one folder = one module; namespaces mirror folders. Lifetimes of referenced engine resources stay in engine_main;
// AdaptiveTier owns its own async state + JobThread with identical RAII destruction order.
#pragma once

#include "strata/core/adapt_async_default.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/program/adaptive_range.hpp"
#include "strata/program/expert_drive.hpp"
#include "strata/program/job_thread.hpp"
#include "strata/program/options.hpp"
#include "strata/program/serve/gpu_stage.hpp"
#include "strata/program/serve_env.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <functional>
#include <memory>
#include <vector>

namespace strata::program::serve::runtime {

using strata::program::Clock;

struct ASwap {
    int32_t layer, in, out, slot;
    int home;
    int64_t j;
    bool exchange;
    const uint8_t* from;
};

struct AHome {
    strata::core::ExpertCache* cache;
    cudaStream_t stream;
    cudaEvent_t ev;
    int dev;
    bool used;
};

enum class AState { Idle, Pick, CopyBack, SwapIn, RamFence, Commit };

struct AdaptiveCtx {
    const strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    strata::core::FileExpertSource& src;
    strata::core::ArenaExpertSource& arena_src;
    strata::core::ExpertSource* srcp;
    strata::program::Drive& drive;
    std::vector<int32_t>& host_res;
    std::vector<double>& heat;
    strata::core::ExpertCache& xcache;
    cudaStream_t adapt_stream;
    cudaEvent_t adapt_ev;
    std::vector<std::unique_ptr<strata::program::serve::GpuStage>>& stages;
    bool multi_gpu;
    std::function<bool(int64_t, int32_t)> helper_holds;
    std::function<int(int64_t)> stage_of;
    std::function<void()> res_upload;
    std::function<void(bool)> apply_pending;
};

class AdaptiveTier {
public:
    explicit AdaptiveTier(AdaptiveCtx ctx);
    ~AdaptiveTier() = default;
    AdaptiveTier(const AdaptiveTier&) = delete;
    AdaptiveTier& operator=(const AdaptiveTier&) = delete;

    void gap(int st);
    bool tick(bool drain, bool count = true);
    void quiesce();
    void pl_settle();

    // State members exposed for byte-identical call sites in engine_main
    // (declared before ajob so ajob joins before any vector/flag is destroyed).
    AState astate = AState::Idle;
    std::vector<ASwap> aswaps;
    std::vector<float> a_usage;
    std::vector<int32_t> a_res;
    int64_t a_win = 0, a_last = 0, a_rounds = 0, a_swapped = 0;
    double a_ms = 0;
    Clock::time_point a_t0{};
    std::atomic<bool> a_err{false};
    double a_pick_ms = 0;
    strata::program::AdaptiveCopyRange a_rng;
    std::vector<AHome> ahomes;
    const bool a_arena;
    const int64_t a_cap;
    const bool a_inline;
    const bool a_wait;
    const size_t a_batch;
    const bool a_self;
    strata::core::AdaptAsyncSelf asw;
    std::function<bool(int)> a_pl_idle;
    std::vector<uint8_t> a_back_due, a_in_due, a_ram_due;
    std::vector<uint64_t> a_gap_seq, a_ram_mark;
    bool a_res_dirty = false;
    std::unique_ptr<strata::program::JobThread> ajob;

private:
    void mark(AHome& h);
    void pick();
    void back(int hi);
    const uint8_t* from(const ASwap& w);
    void in_one(const ASwap& w, const uint8_t* b);
    void choose();
    void copy_in();
    void post_batch();
    void stage_in();
    void in(int hi);
    bool ready(bool wait);
    void picked();

    AdaptiveCtx ctx_;
};

}  // namespace strata::program::serve::runtime
