// src/program/serve/runtime/parking.cpp - serve parking helpers extracted verbatim from generate.cpp.
#include "strata/program/serve/runtime/parking.hpp"

#include "strata/core/kv_host_pool.hpp"
#include "strata/core/on_device.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::program::serve::runtime {

// [DEC-3 2026-12-15] verbatim from engine_main's free_idle_slot lambda; static locals keep their
// process-lifetime one-time initialisation semantics.
void FreeIdleSlot(FreeIdleSlotCtx& ctx, int b) {
    auto& bs = ctx.bs;
    auto& bslot_ss = ctx.bslot_ss;
    auto& stages = ctx.stages;
    static const bool free_idle_env = [] { const char* v = std::getenv("STRATA_KV_FREE_IDLE"); return v && v[0] == '1'; }();
    static const size_t free_idle_min_tok = [] {
        const char* v = std::getenv("STRATA_KV_FREE_IDLE_MIN_TOKENS");
        return v && v[0] != '\0' ? (size_t) std::max(0LL, std::atoll(v)) : (size_t) 16384;
    }();
    if (!free_idle_env || !ctx.kv_paged_host) return;
    BSlot& sl = bs[(size_t) b];
    if (sl.active || sl.ids.empty() || sl.ids.size() < free_idle_min_tok) return;
    ctx.park_slot(b);   // preserve the conversation in the cache before dropping its blocks
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        strata::core::SessionState& s0 = *bslot_ss[k][(size_t) b];
        const strata::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < s0.qsa_alloc; ++j)
            strata::core::qsa_kv_paged_free(s0.qsa_states[s0.qsa_ord0 + j]);
    }
    sl.cached = false;   // no longer a live KV source; the next turn restores from the parked cache image
}

}  // namespace strata::program::serve::runtime
