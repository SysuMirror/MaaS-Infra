// src/program/serve/engine/scheduler.cpp - ServeEngine Scheduler implementation.
// [SSE Stage 4 2026-12-10]
#include "strata/program/serve/engine/scheduler.hpp"

#include <algorithm>
#include <limits>

namespace strata::program::serve::engine {

int compute_batch_max_t(const BatchWindowSpec& cfg) {
    if (cfg.batch_mtp && !cfg.piped_mtp) return cfg.verify_narrow_t;
    const int plain = std::max(cfg.spec, std::min(cfg.batch, cfg.verify_max_t));
    const int group_rows = (cfg.piped_mtp && cfg.batch_groups > 1 && cfg.batch > 0)
        ? std::min(cfg.verify_narrow_t, (cfg.batch / cfg.batch_groups) * (1 + cfg.pm_drafts))
        : 0;
    return std::max(plain, group_rows);
}

int select_admission_slot(const std::vector<SlotSchedView>& slots) {
    int best_prefix_slot = -1;
    int64_t best_prefix = 0;
    int first_empty = -1;
    int lru_idle = -1;
    uint64_t oldest_use = std::numeric_limits<uint64_t>::max();

    for (int i = 0; i < (int) slots.size(); ++i) {
        const auto& s = slots[(size_t) i];
        if (s.active) continue;
        if (s.cached && s.prefix_match > best_prefix) {
            best_prefix = s.prefix_match;
            best_prefix_slot = i;
        }
        if (!s.cached && first_empty < 0) first_empty = i;
        if (s.last_used < oldest_use) {
            oldest_use = s.last_used;
            lru_idle = i;
        }
    }
    if (best_prefix_slot >= 0) return best_prefix_slot;
    if (first_empty >= 0) return first_empty;
    return lru_idle;
}

}  // namespace strata::program::serve::engine
