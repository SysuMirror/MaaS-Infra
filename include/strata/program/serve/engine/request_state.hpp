// include/strata/program/serve/engine/request_state.hpp - per-request / conversation state of the serve path.
//
// [DEC-1 2026-12-15] Consolidated out of engine_main into the ServeEngine state.  Member declaration order
// mirrors the original local declaration order exactly, and the owning ServeEngine is constructed at the same
// point in engine_main, so construction/destruction (RAII) order of every CUDA-bearing member is unchanged.
#pragma once

#include "strata/program/conv_checkpoint.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/prefill/kva_floor.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {
struct SessionState;
class MtpDrafter;
}  // namespace strata::core

namespace strata::program::serve::engine {

/// Per-serve request lifecycle state: the live session token prefix, its image keys, the checkpoint chain
/// and the checkpoint storage pool.  Aliased back to the historical local names in engine_main.
struct RequestState {
    strata::core::SessionState* request_state = nullptr;   ///< physical owner of the prompt workspace
    strata::core::MtpDrafter* request_draft = nullptr;     ///< physical owner of the draft workspace
    std::vector<int64_t> cur;                              ///< current request's token ids
    std::vector<int32_t> live;                             ///< tokens the live session holds right now
    std::vector<ImgKey> live_imgs, req_imgs;
    bool live_ok = false;
    bool nan_flush = false;                                ///< next request drops cached state and reads from token 0
    bool nf_prompt_windows = false, short_read_off_once = false;
    std::vector<ConvCheckpoint> checks;                    ///< saved points (all prefixes of `live`)
    strata::prefill::KvaFloorRegistry kva_floors;
    CheckpointPool ckpt_pool;
    uint64_t check_clock = 0;                              ///< checkpoint LRU clock
    int64_t tail_ckpt_len = -1;                            ///< --prompt-cache-tail length of the one tail checkpoint
    ConvCheckpoint::PromptPlan seg_plan;                   ///< --prefill-pipe plan of the segment being read
    bool cvec_cached = true;                               ///< control-vector state the live session was read with

    RequestState(strata::core::SessionState* ss, strata::core::MtpDrafter* mtp, bool ckpt_pool_on,
                 size_t ckpt_pool_cap)
        : request_state(ss), request_draft(mtp), ckpt_pool(ckpt_pool_on, ckpt_pool_cap) {}
};

}  // namespace strata::program::serve::engine
