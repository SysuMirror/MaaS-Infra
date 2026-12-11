// include/strata/program/serve/engine/scheduler.hpp - ServeEngine Scheduler policy helpers.
// Pure, unit-testable scheduling primitives for batch groups, window width, and admission slot selection.
// [SSE Stage 4 2026-12-10]
#pragma once

#include "strata/program/batch_groups.hpp"

#include <cstdint>
#include <vector>

namespace strata::program::serve::engine {

struct BatchWindowSpec {
    int spec = 1;
    int batch = 0;
    int batch_groups = 1;
    int pm_drafts = 0;
    int verify_max_t = 8;
    int verify_narrow_t = 8;
    bool batch_mtp = false;
    bool piped_mtp = false;
};

struct SlotSchedView {
    bool active = false;
    bool cached = false;
    int64_t prefix_match = 0;
    uint64_t last_used = 0;
};

/// Compute required verifier window width `max_t` for batch/piped/MTP configuration.
int compute_batch_max_t(const BatchWindowSpec& cfg);

/// Select best idle slot for admission: prefers exact/longest cached prefix match, then empty slot, then LRU idle slot.
/// Returns -1 if all slots are active.
int select_admission_slot(const std::vector<SlotSchedView>& slots);

}  // namespace strata::program::serve::engine
