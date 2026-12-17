// src/program/serve/runtime/parking.cpp - serve parking helpers extracted verbatim from generate.cpp.
#include "strata/program/serve/runtime/parking.hpp"

#include "strata/core/kv_host_pool.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/on_device.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <future>
#include <new>
#include <string>
#include <utility>
#include <vector>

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

// [DEC-3 2026-12-16] verbatim from engine_main's park_source lambda; state and callbacks enter through
// ParkConversationCtx (moved ParkSource struct to this module too).  Behavior and log lines unchanged.
bool ParkConversation(ParkConversationCtx& ctx, const ParkSource& src, size_t held) {
    const strata::program::Options& o = ctx.o;
    const strata::core::ModelGeometry& g = ctx.g;
    auto& conversations = ctx.conversations;
    auto* segpool = ctx.segpool;
    auto& ckpt_pool = ctx.ckpt_pool;
    auto& pools_budget = ctx.pools_budget;
    const auto& stages = ctx.stages;
    const auto& park_drops = ctx.park_drops;
    auto& ck_from_pool = ctx.ck_from_pool;
    std::string& err = ctx.err;
    auto pool_topup = [&] { ctx.pool_topup(); };
    auto segpool_kick = [&] { ctx.segpool_kick(); };
    auto ram_note = [&](const auto& m) { return ctx.ram_note(m); };
    using Clock = std::chrono::steady_clock;
    // #2049: parking copies the outgoing conversation's running checkpoints and K/V into host memory, which
    // is a silent stretch of the "request" stage; when the OS has paged that memory out it takes minutes.
    // Named, so a stall report says "parking"; its copies beat (conversation_copy.hpp), so the watchdog
    // sees a park that moves and ends one that does not.
    struct ParkStage {
        ParkStage() { strata::core::progress_at("request: parking the previous conversation"); }
        ~ParkStage() { strata::core::progress_at("request"); strata::core::progress_beat(); }
    } park_stage;
    // --conversation-cache-min-tokens: a short conversation is not worth one of the slots.  Parking is a
    // switch-time decision, so a client's small side requests would otherwise park themselves and, once the
    // cache is full, evict the long conversation they were interleaved with (oldest first) - the reuse it
    // wanted.  Returning true is the same non-error skip the byte-budget and RAM-floor paths below take.
    if (!conversations.wants((int64_t) src.ids.size())) {
        std::fprintf(stderr, "strata serve: conversation cache: skip parking (%zu tokens, below the %lld "
                             "minimum; parked=%zu)\n",
                     src.ids.size(), (long long) o.conversation_cache_min_tokens, conversations.size());
        return true;
    }
    // With a park pool, no pool memory is given back (shrink, eviction) while device work could still be pending: the GPU is
    // idle at a park, so this costs nothing
    if (segpool != nullptr || ckpt_pool.on()) (void) cudaDeviceSynchronize();
    // #342: before make_room evicts oldest-first, the copies of this conversation a turn back go (they hold
    // nothing the outgoing chain does not, apart from the tail this conversation rewrote)
    if (const size_t dropped = conversations.drop_superseded(src.ids, src.imgs, src.checks, src.cvec))
        std::fprintf(stderr, "strata serve: conversation cache: dropped %zu superseded cop%s of this "
                     "conversation; parked=%zu\n", dropped, dropped == 1 ? "y" : "ies", conversations.size());
    // A layer split parks one image per stage: the first stage's (with the draft layer's K/V) and one per
    // later stage (without it - the draft ring is saved once).  The checkpoints are MOVED apart into their
    // stage parts for the capture and put back together whichever way this ends (no running state copied).
    const size_t n_st = stages.size();
    // the draft layer's K/V lives on the last stage's GPU (the drafter is loaded there): with a split it is
    // saved with that stage's image, under its device; stage 0's image holds none
    const strata::core::QsaState* draft0 = src.draft0;   // no --mtp: no draft K/V (snapshots accept null)
    auto draft_of = [&](size_t k) -> const strata::core::QsaState* { return k + 1 == n_st ? src.draft_last : nullptr; };
    std::vector<ConvCheckpoint>& checks = src.checks;
    strata::core::ConversationCheckpointSplit cs;
    if (n_st > 0) cs = strata::core::conversation_checkpoints_split(std::move(checks), n_st);   // #752: two-phase; a bad_alloc leaves `checks` whole
    struct MergeBack {
        strata::core::ConversationCheckpointSplit& cs; std::vector<ConvCheckpoint>& checks; bool on;
        ~MergeBack() { if (on && !strata::core::conversation_checkpoints_merge(std::move(cs), checks)) checks.clear(); }
    } merge_back{cs, checks, n_st > 0};
    const strata::core::ConversationView view{src.ids, src.imgs, n_st > 0 ? cs.stage0 : checks, src.cvec};
    const int64_t retained_n = src.with_reuse ? conversations.retained_tokens() : 0;
    // a batch slot's image carries no retained K/V (it describes the main session's conversation), and the
    // main session's stays retained for its own park
    auto reuse = src.with_reuse ? conversations.take_reuse_for(src.ids)   // never another conversation's K/V
                                : strata::core::ConversationKvReuse{};
    if (retained_n > 0 && reuse.unchanged_tokens < retained_n)
        std::fprintf(stderr, "strata serve: conversation cache: retained K/V reused for %lld of its %lld tokens "
                             "(the rest is not this conversation's)\n", (long long) reuse.unchanged_tokens,
                     (long long) retained_n);
    std::vector<strata::core::ConversationKvReuse> stage_reuse = std::move(reuse.stages);
    stage_reuse.resize(n_st);
    reuse.stages.clear();
    // the later stages' estimates, each with its own retained K/V when it still fits
    size_t stage_estimate = 0, stage_retained = 0;
    for (size_t k = 0; k < n_st; ++k) {
        auto& st = stages[k];
        const strata::core::OnDevice on(st->dev);
        const strata::core::ConversationView view_k{src.ids, src.imgs, cs.parts[k], src.cvec};
        size_t b = 0;
        if (!strata::core::conversation_snapshot_bytes(view_k, *src.stage_sessions[k], g, draft_of(k), b, err)) {
            std::fprintf(stderr, "strata serve: conversation cache: skip parking (stage CUDA%d: %s)\n",
                         st->dev, err.c_str());
            err.clear();
            return true;
        }
        if (!stage_reuse[k].kv.empty()) {
            size_t r = 0;
            if (strata::core::conversation_snapshot_capture_bytes(stage_reuse[k], view_k, *src.stage_sessions[k], g,
                                                                  draft_of(k), r, err)) {
                b = r;
                stage_retained += stage_reuse[k].bytes();
            } else {
                stage_reuse[k] = {};
                err.clear();
            }
        }
        stage_estimate += b;
    }
    size_t estimate = 0;
    if (!strata::core::conversation_snapshot_bytes(view, src.session, g, draft0, estimate, err)) {
        std::fprintf(stderr, "strata serve: conversation cache: skip parking (%s)\n", err.c_str());
        err.clear(); // A recoverable miss must not poison the batched draft prefill's error channel.
        return true;
    }
    const size_t fresh_estimate = estimate;
    if (!reuse.kv.empty() && !strata::core::conversation_snapshot_capture_bytes(
            reuse, view, src.session, g, draft0, estimate, err)) {
        reuse = {};
        estimate = fresh_estimate;
        err.clear();
    }
    estimate += stage_estimate;
    // A park carrying its own retained K/V replaces memory the cache
    // already held, so capacity is make_room's call - it runs next either
    // way, and put()'s accounting still bounds the budget. The with-reuse
    // estimate must stay uncapped: it counts the retained buffers'
    // capacity and directories, and put() charges that same true size -
    // a capped figure would under-evict and overfill the budget.
    if (!conversations.make_room(estimate, held)) {
        std::fprintf(stderr, "strata serve: conversation cache: skip parking (snapshot %zu MiB exceeds available budget)\n",
                     estimate >> 20);
        return true;
    }
    const auto t0 = Clock::now();
    try {
        const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib * 1024 * 1024;
        const size_t retained = reuse.bytes() + stage_retained;
        const size_t additional = estimate > retained ? estimate - retained : 0;
        // The physical-RAM gate: the incoming snapshot has to fit beside the floor.  make_room()
        // above only balanced the cache's own budget, so a full cache leaves this one short even
        // though every parked conversation could give its RAM back - and refusing here throws
        // away the whole prompt read that produced this snapshot (measured: 270k tokens, 96 s).
        // Evict the least recently active parked conversations until it fits, or until none are
        // left.  #5697: freed memory can stay in the C library's heap, which MemAvailable does not
        // count (make_room's evictions above, dropped checkpoints): a failed check hands it back first
        // (release_free_heap), and evict_oldest() hands back each entry it drops, so the next check
        // reads it from /proc/meminfo.  slots() bounds the loop, and the two lines
        // below say what it did either way.  The reading is the guard's (MemAvailable, the cgroup
        // limits above the engine, --memory-limit-mib); `mem` keeps the last one for the refusal line.
        size_t evicted = 0;
        std::optional<strata::core::HostMemoryReading> mem;
        auto admit = [&] {
            mem = strata::core::sample_host_memory();
            return strata::core::conversation_memory_admit(
                mem ? std::optional<uint64_t>(mem->available) : std::nullopt, additional, floor);
        };
        // STRATA_PARK_SEGPOOL_MIB: the pool's idle bytes are the first RAM to go back (before the heap and before any
        // parked conversation), so the pool never makes this check fail where it would pass without it
        bool fits = admit();
        if (!fits && pools_budget.idle_bytes() > 0) { pools_budget.shrink((size_t) -1); fits = admit(); }
        fits = fits || (strata::core::release_free_heap() && admit());
        while (!fits && conversations.size() > 0 && evicted < conversations.slots() &&
               conversations.evict_oldest()) {
            ++evicted;
            fits = admit();
        }
        if (!fits) {
            std::fprintf(stderr, "strata serve: conversation cache: skip parking (physical RAM admission; need %zu MiB plus %lld MiB floor, %s; evicted %zu, %zu still parked)\n",
                         additional >> 20, (long long) o.conversation_cache_min_free_mib, ram_note(mem).c_str(),
                         evicted, conversations.size());
            return true;
        }
        if (evicted)
            std::fprintf(stderr, "strata serve: conversation cache: evicted %zu parked conversation%s to admit this snapshot (%zu MiB plus %lld MiB floor)\n",
                         evicted, evicted == 1 ? "" : "s", additional >> 20,
                         (long long) o.conversation_cache_min_free_mib);
        strata::core::SavedConversation image;
        size_t reused_bytes = 0;
        // [SSE opt 2026-12-14] Zero-copy checkpoint move + pooled storage for BOTH single-GPU and layer-split (n_st > 0).
        std::vector<ConvCheckpoint> moved;   // STRATA_PARK_ASYNC: dropped checkpoints move in 0ms instead of 70ms/ckpt copy
        std::vector<std::vector<ConvCheckpoint>> stage_moved(n_st);
        if (park_drops && src.with_reuse) {   // (the main session's checkpoints only, not an idle slot's)
            if (n_st == 0) {
                size_t w = 0;
                for (size_t i = 0; i < checks.size(); ++i) {
                    if (park_drops(static_cast<const ConvCheckpoint&>(checks[i]))) { moved.push_back(std::move(checks[i])); continue; }
                    if (w != i) checks[w] = std::move(checks[i]);
                    ++w;
                }
                checks.erase(checks.begin() + (std::ptrdiff_t) w, checks.end());
            } else {
                size_t w = 0;
                const size_t cnt = cs.stage0.size();
                std::vector<bool> kept_complete;
                kept_complete.reserve(cnt);
                for (size_t i = 0; i < cnt; ++i) {
                    if (park_drops(static_cast<const ConvCheckpoint&>(cs.stage0[i]))) {
                        moved.push_back(std::move(cs.stage0[i]));
                        for (size_t k = 0; k < n_st; ++k) stage_moved[k].push_back(std::move(cs.parts[k][i]));
                        kept_complete.push_back(false);
                        continue;
                    }
                    if (w != i) {
                        cs.stage0[w] = std::move(cs.stage0[i]);
                        for (size_t k = 0; k < n_st; ++k) cs.parts[k][w] = std::move(cs.parts[k][i]);
                    }
                    kept_complete.push_back(true);
                    ++w;
                }
                cs.stage0.erase(cs.stage0.begin() + (std::ptrdiff_t) w, cs.stage0.end());
                for (size_t k = 0; k < n_st; ++k)
                    cs.parts[k].erase(cs.parts[k].begin() + (std::ptrdiff_t) w, cs.parts[k].end());
                // MergeBack rebuilds the chain from cs.complete: dropped complete checkpoints must leave
                // those flags too, or merge reports a count mismatch and clears the whole live chain
                // (shared root/turn checkpoints were lost on every layer-split park that moved one out).
                if (!cs.complete.empty()) {
                    std::vector<bool> compact;
                    compact.reserve(cs.complete.size());
                    size_t ci = 0;
                    for (bool comp : cs.complete) {
                        if (!comp) { compact.push_back(false); continue; }
                        const bool kept = ci < kept_complete.size() && kept_complete[ci];
                        ++ci;
                        if (kept) compact.push_back(true);
                    }
                    if (ci == kept_complete.size()) {
                        cs.complete.swap(compact);
                    } else {
                        std::fprintf(stderr, "strata: warning: parked checkpoint complete flags (%zu set) do not match "
                                             "stage0 checkpoints (%zu); leaving the complete chain unchanged\n",
                                     ci, kept_complete.size());
                    }
                }
            }
        }
        // STRATA_CKPT_POOL: reuse dropped checkpoints' pre-faulted vectors for live state + any unmoved checkpoints
        std::vector<ConvCheckpoint> storage;
        std::vector<std::vector<ConvCheckpoint>> stage_storage(n_st);
        if (ckpt_pool.on()) {
            const size_t need_st = 1 + (n_st == 0 ? checks.size() : cs.stage0.size());
            for (size_t k = 0; k < need_st; ++k) {
                ConvCheckpoint c = ckpt_pool.take();
                if (c.gdn.empty()) break;
                if (n_st == 0) {
                    ++ck_from_pool;
                    storage.push_back(std::move(c));
                } else if (c.stage_parts.size() == n_st) {
                    ++ck_from_pool;
                    for (size_t j = 0; j < n_st; ++j) stage_storage[j].push_back(std::move(c.stage_parts[j]));
                    c.stage_parts.clear();
                    storage.push_back(std::move(c));
                } else {
                    ckpt_pool.give(std::move(c));
                    break;
                }
            }
        }
        const bool par_stages = n_st > 0 && strata::core::qsa_kv_paged_on();
        if (par_stages) {
            std::vector<strata::core::SavedConversation> parts(n_st);
            std::vector<size_t> part_reused(n_st, 0);
            std::vector<std::string> part_err(n_st);
            std::vector<std::future<bool>> futs;
            futs.reserve(n_st);
            for (size_t k = 0; k < n_st; ++k) {
                futs.push_back(std::async(std::launch::async, [&, k]() -> bool {
                    auto& st = stages[k];
                    const strata::core::OnDevice on(st->dev);
                    if (cudaDeviceSynchronize() != cudaSuccess) { part_err[k] = "stage sync failed"; return false; }
                    const strata::core::ConversationView view_k{src.ids, src.imgs, cs.parts[k], src.cvec};
                    return strata::core::conversation_snapshot_save(parts[k], view_k, *src.stage_sessions[k], g, draft_of(k), part_err[k],
                            std::move(stage_reuse[k]), &part_reused[k],
                            stage_storage[k].empty() ? nullptr : &stage_storage[k],
                            stage_moved[k].empty() ? nullptr : &stage_moved[k]);
                }));
            }
            const bool saved0 = strata::core::conversation_snapshot_save(image, view, src.session, g, draft0, err,
                    std::move(reuse), &reused_bytes, storage.empty() ? nullptr : &storage,
                    moved.empty() ? nullptr : &moved);
            bool all_ok = saved0;
            for (size_t k = 0; k < n_st; ++k) {
                const bool ok_k = futs[k].get();
                reused_bytes += part_reused[k];
                if (!ok_k && all_ok) { err = part_err[k]; all_ok = false; }
            }
            if (all_ok) {
                for (size_t k = 0; k < n_st; ++k) image.stage_images.push_back(std::move(parts[k]));
            }
            // Return any unused pooled checkpoints (re-merged across stages)
            while (!storage.empty()) {
                bool ok_ret = true;
                for (size_t k = 0; k < n_st; ++k) if (stage_storage[k].empty()) ok_ret = false;
                if (!ok_ret) break;
                ConvCheckpoint c = std::move(storage.back()); storage.pop_back();
                c.stage_parts.reserve(n_st);
                for (size_t k = 0; k < n_st; ++k) { c.stage_parts.push_back(std::move(stage_storage[k].back())); stage_storage[k].pop_back(); }
                ckpt_pool.give(std::move(c));
            }
            if (!all_ok) return false;
            pool_topup();
        } else {
            const bool saved = strata::core::conversation_snapshot_save(image, view, src.session, g, draft0, err,
                    std::move(reuse), &reused_bytes, storage.empty() ? nullptr : &storage,
                    moved.empty() ? nullptr : &moved);
            if (n_st == 0) for (ConvCheckpoint& c : storage) ckpt_pool.give(std::move(c));
            if (!saved) return false;
            pool_topup();   // what the park took (and what moved out) is allocated again, in the background
            for (size_t k = 0; k < n_st; ++k) {   // the later stages (the last one with the draft layer's K/V)
                auto& st = stages[k];
                const strata::core::OnDevice on(st->dev);
                if (cudaDeviceSynchronize() != cudaSuccess) { err = "stage sync failed"; return false; }
                const strata::core::ConversationView view_k{src.ids, src.imgs, cs.parts[k], src.cvec};
                strata::core::SavedConversation part;
                if (!strata::core::conversation_snapshot_save(part, view_k, *src.stage_sessions[k], g, draft_of(k), err,
                        std::move(stage_reuse[k]), &reused_bytes,
                        stage_storage[k].empty() ? nullptr : &stage_storage[k],
                        stage_moved[k].empty() ? nullptr : &stage_moved[k]))
                    return false;
                image.stage_images.push_back(std::move(part));
            }
            if (n_st > 0) {
                while (!storage.empty()) {
                    bool ok_ret = true;
                    for (size_t k = 0; k < n_st; ++k) if (stage_storage[k].empty()) ok_ret = false;
                    if (!ok_ret) break;
                    ConvCheckpoint c = std::move(storage.back()); storage.pop_back();
                    c.stage_parts.reserve(n_st);
                    for (size_t k = 0; k < n_st; ++k) { c.stage_parts.push_back(std::move(stage_storage[k].back())); stage_storage[k].pop_back(); }
                    ckpt_pool.give(std::move(c));
                }
            }
        }
        auto mem_after = strata::core::sample_host_memory();
        // (the park pools' idle memory is the first RAM to go back here too: a park the check refuses with the pools held would pass without them)
        if (!strata::core::conversation_memory_admit(
                mem_after ? std::optional<uint64_t>(mem_after->available) : std::nullopt, 0, floor) && pools_budget.idle_bytes() > 0) {
            pools_budget.shrink((size_t) -1);
            mem_after = strata::core::sample_host_memory();
        }
        if (!strata::core::conversation_memory_admit(
                mem_after ? std::optional<uint64_t>(mem_after->available) : std::nullopt, 0, floor)) {
            std::fprintf(stderr, "strata serve: conversation cache: skip parking (RAM floor after capture: %lld MiB needed, %s)\n",
                         (long long) o.conversation_cache_min_free_mib, ram_note(mem_after).c_str());
            return true;
        }
        const size_t snapshot_bytes = image.bytes();
        const bool stored = conversations.put(std::move(image), held);
        std::fprintf(stderr, "strata serve: conversation cache: %s %zu tokens%s in %.1f ms; parked=%zu bytes=%zu evictions=%zu snapshot_bytes=%zu reused_kv_bytes=%zu\n",
                     stored ? "parked" : "skipped", src.ids.size(), src.what.c_str(),
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                     conversations.size(), conversations.bytes(), conversations.evictions(), snapshot_bytes, reused_bytes);
        if (segpool != nullptr) {
            segpool_kick();   // what this park freed or the pool gave back is topped up again in the background
            if (std::getenv("STRATA_PARK_TRACE"))
                std::fprintf(stderr, "strata parktrace: segpool resident %zu MiB, live %zu MiB, idle %zu MiB, hits %llu, misses %llu; cache images %zu MiB\n",
                             segpool->resident_bytes() >> 20, segpool->live_requested() >> 20, segpool->idle_bytes() >> 20,
                             (unsigned long long) segpool->hits(), (unsigned long long) segpool->misses(), conversations.bytes() >> 20);
        }
    } catch (const std::bad_alloc&) {
        // The active state has not been touched. Continue with normal
        // prompt processing rather than killing a serving process.
        std::fprintf(stderr, "strata serve: conversation cache: allocation failed; skip parking\n");
    }
    return true;
}

// [DEC-3 2026-12-16] park_slot extracted verbatim from engine_main; state and callbacks enter through ParkSlotCtx.
void ParkSlot(ParkSlotCtx& ctx, int b) {
    auto& bs = ctx.bs;
    const auto& bslot_ss = ctx.bslot_ss;
    auto& conversations = ctx.conversations;
    const auto& live = ctx.live;
    const bool live_ok = ctx.live_ok;
    const bool cvec_cached = ctx.cvec_cached;
    const auto& live_imgs = ctx.live_imgs;
    const auto& stages = ctx.stages;
    const auto& slot_mtp = ctx.slot_mtp;
    const bool use_mtp = ctx.use_mtp;
    const bool slot_drafts = ctx.slot_drafts;
    const bool mtp_first = ctx.mtp_first;
    const bool batch_df2 = ctx.batch_df2;
    const bool fixed_df2 = ctx.fixed_df2;
    const bool piped_df2 = ctx.piped_df2;
    auto park_source = [&](const ParkSource& src, size_t held) { return ctx.park_source(src, held); };
    auto imgs_below = [&](const std::vector<strata::program::ImgKey>& all, int64_t L) { return ctx.imgs_below(all, L); };
    std::string& err = ctx.err;
BSlot& sl = bs[(size_t) b];
if (!conversations.enabled() || sl.active || !sl.cached || sl.img || sl.ids.empty()) return;
// [SSE SharedKV hang fix] this slot is about to be overwritten. Release any SharedKV borrow it holds
// NOW, before the park early-returns below can skip the park (which normally releases via the snapshot's
// materialize_self). A leaked borrower entry keeps the donor donor-locked, and admission (is_donated)
// then refuses every slot forever -> engine hang after a large parked conversation. materialize_self is
// a no-op when the state holds no borrow.
for (size_t k = 0; k < bslot_ss.size(); ++k) {
    strata::core::SessionState& s0 = *bslot_ss[k][(size_t) b];
    for (int64_t j = 0; j < s0.qsa_alloc; ++j)
        strata::core::qsa_kv_release_borrow(s0.qsa_states[s0.qsa_ord0 + j]);
}
auto prefix_of = [&](const std::vector<int32_t>& whole) {
    return whole.size() >= sl.ids.size() && std::equal(sl.ids.begin(), sl.ids.end(), whole.begin());
};
const bool in_main = live_ok && cvec_cached == sl.cvec && prefix_of(live) &&
                     imgs_below(live_imgs, (int64_t) sl.ids.size()).empty();
if (in_main || conversations.holds(sl.ids, {}, sl.cvec)) return;
if (conversations.supersedes_richer(sl.ids, {}, sl.checks, sl.cvec)) {
    // its park would drop (as superseded) the main session's copy of this conversation, and with it the checkpoints the slot
    // does not hold - an agent's system-prompt root that the next requests borrow (#4420, as 0.2.6 did: the slot is overwritten)
    std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked before its overwrite (a parked copy of its "
                         "conversation holds checkpoints the slot does not; it stays)\n", b);
    return;
}
if (use_mtp && !slot_drafts) {   // no draft K/V of its own: an image without it would not restore beside the drafter
    std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked before its overwrite (its %zu tokens "
                         "have no per-slot draft K/V without --batch-mtp)\n", b, sl.ids.size());
    return;
}
if (cudaDeviceSynchronize() != cudaSuccess) {
    std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked before its overwrite (device sync "
                         "failed)\n", b);
    return;
}
std::string why;
if (slot_drafts && !batch_df2 && !fixed_df2 && !piped_df2 && !slot_mtp[(size_t) b]->idle(why)) {
    std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked before its overwrite (%s)\n",
                 b, why.c_str());
    return;
}
const size_t n_st = stages.size();
static const std::vector<ImgKey> no_imgs;
ParkSource src{sl.ids, no_imgs, sl.checks, sl.cvec, *bslot_ss[0][(size_t) b], {},
               (n_st > 0 && !mtp_first) || !slot_drafts || batch_df2 || fixed_df2 || piped_df2 ? nullptr : &slot_mtp[(size_t) b]->kv_state(),
               slot_drafts && !batch_df2 && !fixed_df2 && !piped_df2 && !mtp_first && n_st > 0 ? &slot_mtp[(size_t) b]->kv_state() : nullptr, false,
               " from slot " + std::to_string(b)};
for (size_t k = 1; k < bslot_ss.size(); ++k) src.stage_sessions.push_back(bslot_ss[k][(size_t) b].get());
try {
    if (park_source(src, 0)) return;
    // the snapshot failed (the copy's own memory, as in #3350): the slot is not touched, so go on without
    // the image; a non-sticky allocation error is cleared, a sticky one comes back from the next call
    std::fprintf(stderr, "strata serve: conversation cache: slot %d not parked before its overwrite (%s)\n",
                 b, err.empty() ? "the snapshot failed" : err.c_str());
    err.clear();
    (void) checkpoint_failure_is_survivable();
} catch (const std::bad_alloc&) {
    std::fprintf(stderr, "strata serve: conversation cache: allocation failed; skip parking slot %d\n", b);
}
}

}  // namespace strata::program::serve::runtime
