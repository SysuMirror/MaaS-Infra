// include/strata/core/kv_host_pool.hpp - the paged host block pool, its ensure/free, and the prefix-share index.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/core/layer.cpp (behaviour unchanged) so the paged
// host backing is one cohesive unit: layer.cpp keeps the layer math, the SharedKV byte-delta sharing and the
// gather/scatter/dump snapshot helpers (which call this unit's ensure).  The prefix-share S2 helpers live here
// next to the pool they borrow from; S3 wires them at the prefill entry (see docs/plans/
// PREFIX-CACHE-IMPLEMENTATION-PLAN-2026-12-08.md §7 for the interface contract this unit preserves).
#pragma once

#include <cstdint>
#include <mutex>
#include <vector>

namespace strata::kernels { struct QsaShapes; }

namespace strata::core {

struct QsaState;
struct ModelGeometry;

// ---- [SSE PagedAttention] true paged host backing: a shared per-device block pool, on-demand allocation ----
// The legacy host copy is one contiguous max_cells buffer per session (9 sessions x 1M = ~93 GiB pinned even when
// every conversation is short).  Paged host keeps ONE pool of fixed blocks per device; a session's host_block table
// maps logical block -> pool block, allocated on demand (qsa_kv_paged_ensure) before the graph runs and freed on
// reset.  RAM tracks actual usage, so far more concurrent long-context sessions fit.  Opt-in STRATA_KV_PAGED_HOST=1.
struct HostBlockPool {
    // per-run device-mapped bases + per-block bytes (int8 layout: k_q,v_q codes; k_scale,v_scale)
    uint8_t* base[4] = {nullptr, nullptr, nullptr, nullptr};   // device alias (== host under UVA)
    uint8_t* host[4] = {nullptr, nullptr, nullptr, nullptr};   // host mmap base (lazy mode)
    int64_t bb[4] = {0, 0, 0, 0};
    int64_t nblocks = 0;
    // [SSE lazy pool 2026-12-08] physical pages track usage: a reserved contiguous virtual range per run, committed
    // in chunks on allocation and released (unregister + MADV_DONTNEED + PROT_NONE) when a chunk empties.  The base
    // address never moves, so captured graphs stay valid; idle RAM drops to ~0 instead of a fixed preallocated pool.
    bool lazy = false;
    bool release_on = false;   // physical release (unregister+MADV_DONTNEED) — opt-in; sub-range unregister can poison the CUDA context
    int64_t chunk_blocks = 1024;
    int64_t nchunks = 0;
    std::vector<int32_t> chunk_used;     // allocated blocks per chunk
    std::vector<char> chunk_on;          // chunk committed (registered + resident)
    int64_t committed_chunks = 0;        // chunks currently resident (physical pool usage)
    std::vector<int32_t> free_list;
    std::vector<int32_t> ref;            // per pool block refcount (1 = owned by one session; sharing later)
    std::mutex mu;
    bool ready = false;
};

/// The single device-pair pool (portable pinned; per-dev lazy init).  Block-level refcount semantics:
/// ref==1 owned by one session, free decrements and returns to free_list at 0 (unchanged by the extraction).
HostBlockPool& kv_host_pool();

/// Opt-in STRATA_KV_PAGED_HOST=1 (latched once).
bool kv_paged_enabled();

/// Allocate/commit the pool for these shapes (idempotent; called from qsa_state_init).
void host_pool_init(const strata::kernels::QsaShapes& s);

/// [SSE PagedAttention] allocate host pool blocks for positions [pos_lo,pos_hi] before the graph runs (opt-in).
bool qsa_kv_paged_on();
bool qsa_kv_paged_ensure(const QsaState& st, const ModelGeometry& g, int64_t pos_lo, int64_t pos_hi, void* stream);
/// [SSE PagedAttention] return this state's host pool blocks (on reset).
void qsa_kv_paged_free(const QsaState& st);

// ---- [SSE prefix-share 2026-12-08] content-addressed prefix-block sharing (S2 core, opt-in STRATA_PREFIX_SHARE).
// vLLM-APC shape over the paged host pool: a per-stage index maps a chained block key -> pool block.  The prefill
// entry, at pos0==0, calls qsa_kv_prefix_borrow to map the longest cached token-prefix onto the donors' pool
// blocks (host_block[] = donor, ref++, frontier) so only the suffix is read; qsa_kv_prefix_register records the
// blocks written.  qsa_kv_paged_free already --ref per mapped block, so a shared block returns to the pool only
// after the last borrower releases; qsa_kv_prefix_release drops the index entry for a block whose ref hit 0.
// NOT wired to the prefill path yet (S3) — compiling and unit-triggerable, no behaviour change while off.
bool qsa_kv_prefix_share_on();
int64_t qsa_kv_prefix_borrow(const QsaState& st, const ModelGeometry& g, const int64_t* tokens, int64_t n_tokens,
                             int stage);
void qsa_kv_prefix_register(const QsaState& st, const ModelGeometry& g, const int64_t* tokens, int64_t n_tokens,
                            int stage);
void qsa_kv_prefix_release(const QsaState& st, const ModelGeometry& g, const int64_t* tokens, int64_t n_tokens,
                           int stage);

}  // namespace strata::core
