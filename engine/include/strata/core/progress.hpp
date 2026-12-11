// include/strata/core/progress.hpp - issue #29: whether a request is still moving, and where it is.
//
// The engine's host loop and the GPU wait on each other through flags; a protocol bug there does not crash, it
// spins forever (the GPU "100%", one CPU core busy, no tokens).  `--serve` runs a watchdog thread over this: a
// request whose heartbeat stops for `STRATA_WATCHDOG_S` seconds (default 60; 0 = off) ends the engine with the
// stage it was stuck in, and the server starts it again instead of hanging.  Tokens, prompt chunks and verify
// windows beat; the stage is two relaxed stores per layer, which the token path does not notice.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>

namespace strata::core {

struct Progress {
    std::atomic<uint64_t> beats{0};
    std::atomic<bool> busy{false};
    std::atomic<const char*> where{"idle"};
    std::atomic<int64_t> detail{-1};
    std::atomic<int64_t> chunk{-1};      ///< #251: the prompt chunk (its first position) a batched-read stage is in
    std::atomic<int64_t> since_ms{0};    ///< when `where` was set (steady clock): how long a stage has lasted
    std::atomic<uint64_t> ticks{0};      ///< layers served: a window that still moves, slowly, against one that stopped
    /// a step that blocks in one call (a file flush, a host->device transfer of a whole session) is given until this
    /// time (steady ms; 0 = none) instead of the watchdog's limit - an explicit, bounded allowance, not a beat
    std::atomic<int64_t> allow_until_ms{0};
    // ---- [SSE 2026-12-02] per-request progress: a stuck slot or prompt read must not hide behind the global beats
    // of the other slots (the 2026-11-30 outage: both lanes' prompts sat at layer 1 while healthy slots kept beating).
    static constexpr int kSlots = 64;
    std::atomic<uint64_t> prompt_beats{0};   ///< a prompt read's layer/chunk advances
    std::atomic<int64_t> prompt_ms{0};       ///< steady ms of the last prompt advance
    std::atomic<bool> prompt_busy{false};    ///< a prompt read is in progress
    std::atomic<uint64_t> slot_beats[kSlots]{};   ///< a decoding slot's token advances
    std::atomic<int64_t> slot_ms[kSlots]{};       ///< steady ms of each slot's last token
    std::atomic<int64_t> slot_produced[kSlots]{}; ///< what slot_beats was counted against
    std::atomic<uint8_t> slot_state[kSlots]{};    ///< 0 off, 1 admitted/prefill, 2 decoding
};

inline int64_t progress_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// What the watchdog prints about a part of the engine when it fires (the expert pool, the verify window).
using DiagFn = void (*)(std::FILE*);
inline std::atomic<DiagFn>& diag_pool_fn() { static std::atomic<DiagFn> f{nullptr}; return f; }
inline std::atomic<DiagFn>& diag_verify_fn() { static std::atomic<DiagFn> f{nullptr}; return f; }
/// #267: what a path that ends the engine runs first - it releases the GPU's spin waits on host flags (the verify
/// window's), so no kernel stays resident while the process goes away (on Windows that left the GPU "lost").
inline std::atomic<DiagFn>& release_gpu_fn() { static std::atomic<DiagFn> f{nullptr}; return f; }
inline void release_gpu_waits(std::FILE* f) {
    if (auto fn = release_gpu_fn().load()) fn(f);
}
/// The same release with one bound for all live verifiers, silent; true when their streams finished within `ms` (kfd_quiet.hpp,
/// EXIT).  True when no verifier is live.
using ReleaseWithinFn = bool (*)(int);
inline std::atomic<ReleaseWithinFn>& release_gpu_within_fn() { static std::atomic<ReleaseWithinFn> f{nullptr}; return f; }
inline bool release_gpu_waits_within(int ms) {
    if (auto fn = release_gpu_within_fn().load()) return fn(ms);
    return true;
}
/// --pipeline-windows: the pipelined loop's windows and the drafter's chain (set while that loop runs)
inline std::atomic<DiagFn>& diag_pipeline_fn() { static std::atomic<DiagFn> f{nullptr}; return f; }

inline Progress& progress() {
    static Progress p;
    return p;
}

inline void progress_at(const char* where, int64_t detail = -1, int64_t chunk = -1) {
    Progress& p = progress();
    p.where.store(where, std::memory_order_relaxed);
    p.detail.store(detail, std::memory_order_relaxed);
    p.chunk.store(chunk, std::memory_order_relaxed);
    p.since_ms.store(progress_now_ms(), std::memory_order_relaxed);
}

inline void progress_beat() { progress().beats.fetch_add(1, std::memory_order_relaxed); }
inline void progress_tick() { progress().ticks.fetch_add(1, std::memory_order_relaxed); }

/// [SSE 2026-12-02] a prompt read starts/ends/takes a layer or chunk: the watchdog checks this on its own,
/// so a stuck read is seen while the other slots' windows keep the global beats moving.
inline void progress_prompt_begin() {
    Progress& p = progress();
    p.prompt_ms.store(progress_now_ms(), std::memory_order_relaxed);
    p.prompt_busy.store(true, std::memory_order_relaxed);
}
inline void progress_prompt_end() { progress().prompt_busy.store(false, std::memory_order_relaxed); }
inline void progress_prompt_advance() {
    Progress& p = progress();
    p.prompt_ms.store(progress_now_ms(), std::memory_order_relaxed);
    p.prompt_beats.fetch_add(1, std::memory_order_relaxed);
}
/// [SSE 2026-12-02] one batch slot's state this window: `produced` is its generated-token count.
inline void progress_slot(int slot, bool active, int64_t produced) {
    Progress& p = progress();
    if (slot < 0 || slot >= Progress::kSlots) return;
    if (!active) {
        p.slot_state[slot].store(0, std::memory_order_relaxed);
        return;
    }
    if (produced != p.slot_produced[slot].load(std::memory_order_relaxed)) {
        p.slot_produced[slot].store(produced, std::memory_order_relaxed);
        p.slot_beats[slot].fetch_add(1, std::memory_order_relaxed);
        p.slot_ms[slot].store(progress_now_ms(), std::memory_order_relaxed);
    }
    p.slot_state[slot].store(produced > 0 ? 2 : 1, std::memory_order_relaxed);
}
/// A beat that also sets (seconds > 0) or clears (0) the allowance of a blocking step: the watchdog does not fire
/// before the allowance ends, and fires at its end if nothing beat since.
inline void progress_allow(int64_t seconds) {
    progress().allow_until_ms.store(seconds > 0 ? progress_now_ms() + seconds * 1000 : 0, std::memory_order_relaxed);
    progress_beat();
}

}  // namespace strata::core
