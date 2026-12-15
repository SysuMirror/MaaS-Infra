// include/strata/program/serve/engine/engine_state.hpp - persistent serve-path state.
//
// [DEC-1 2026-12-15] The ServeEngine-owned persistent state struct.  The first consolidated cluster is
// RequestState (conversation/checkpoint state); further clusters from engine_main move here in staged steps
// once their RAII construction points are verified, keeping the original declaration order per cluster.
#pragma once

#include "strata/program/serve/engine/request_state.hpp"

#include <cstddef>

namespace strata::program::serve::engine {

struct EngineState {
    RequestState request;

    EngineState(strata::core::SessionState* ss, strata::core::MtpDrafter* mtp, bool ckpt_pool_on,
                size_t ckpt_pool_cap)
        : request(ss, mtp, ckpt_pool_on, ckpt_pool_cap) {}
};

}  // namespace strata::program::serve::engine
