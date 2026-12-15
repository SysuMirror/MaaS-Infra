// include/strata/program/serve/runtime/parking.hpp - serve parking helpers (idle-slot release).
// [DEC-3 2026-12-15] First module of serve/runtime/parking: FreeIdleSlot extracted verbatim from engine_main.
#pragma once

#include "strata/core/session.hpp"
#include "strata/program/serve/gpu_stage.hpp"
#include "strata/program/serve/runtime/slot_state.hpp"

#include <functional>
#include <memory>
#include <vector>

namespace strata::program::serve::runtime {

struct FreeIdleSlotCtx {
    std::vector<BSlot>& bs;
    const std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>>& bslot_ss;
    const std::vector<std::unique_ptr<strata::program::serve::GpuStage>>& stages;
    const bool kv_paged_host;
    std::function<void(int)> park_slot;
};

/// STRATA_KV_FREE_IDLE=1: park an idle slot's conversation and return its paged pool blocks (opt-in).
void FreeIdleSlot(FreeIdleSlotCtx& ctx, int b);

}  // namespace strata::program::serve::runtime
