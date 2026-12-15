// include/strata/program/serve/engine/serve_engine.hpp - ServeEngine: owner of the serve path's persistent state.
//
// [DEC-1 2026-12-15] Container class for the serve path state (EngineState / RequestState) with lifecycle
// helpers.  Constructed at the original declaration point inside engine_main so RAII ordering is preserved;
// engine_main keeps reference aliases to the historical local names while the remaining code is migrated into
// methods in staged commits.
#pragma once

#include "strata/program/serve/engine/engine_state.hpp"

#include <cstdint>

namespace strata::program::serve::engine {

class ServeEngine {
public:
    EngineState state;

    ServeEngine(strata::core::SessionState* ss, strata::core::MtpDrafter* mtp, bool ckpt_pool_on,
                size_t ckpt_pool_cap)
        : state(ss, mtp, ckpt_pool_on, ckpt_pool_cap) {}

    RequestState& request() { return state.request; }
    const RequestState& request() const { return state.request; }

    /// True when the live session holds a complete token prefix that can be saved / continued from.
    bool has_live_session() const { return state.request.live_ok && !state.request.live.empty(); }

    /// Advances the checkpoint LRU clock and returns the new value.
    uint64_t advance_checkpoint_clock() { return ++state.request.check_clock; }
};

}  // namespace strata::program::serve::engine
