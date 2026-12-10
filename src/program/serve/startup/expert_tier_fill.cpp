// src/program/serve/startup/expert_tier_fill.cpp - profile-driven expert cache fill, multi-GPU stage caches, nibble seal & L2 probe.
// [SSE deep-decouple 2026-12-10] extracted verbatim from src/program/generate.cpp (lines 5198-5559).

#include "strata/program/serve/startup/expert_tier_fill.hpp"

#include "strata/core/defaults_026.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/pinned.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/program/serve_env.hpp"
#include "strata/program/serve_telemetry.hpp"
#include "strata/program/split_walk.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <future>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::program::serve::startup {

namespace nib = strata::core::nibble;

int FillExpertTiers(ExpertTierFillCtx& ctx) {
    using strata::program::NibbleCache;
    using strata::program::mem_mark;
    using strata::program::nibble_max_slot_bytes;
    using strata::program::spill_discrete_gpu;
    using strata::program::serve::GpuStage;

    const auto& o = ctx.o;
    const auto& g = ctx.g;
    auto& ss = ctx.ss;
    auto& xcache = ctx.xcache;
    auto& src = ctx.src;
    auto& srcp = ctx.srcp;
    auto& mtp = ctx.mtp;
    auto& stages = ctx.stages;
    GpuStage* const last_st = ctx.last_st;
    const auto& profile = ctx.profile;
    const auto& split_at = ctx.split_at;
    auto& prefilled = ctx.prefilled;
    auto& nib_x = ctx.nib_x;
    auto& nib_st = ctx.nib_st;
    auto& g_lend_keep = ctx.g_lend_keep;
    const int64_t n_vocab = ctx.n_vocab;
    const int64_t slot_guard = ctx.slot_guard;
    const bool native_pack = ctx.native_pack;
    const bool multi_gpu = ctx.multi_gpu;
    const bool split_auto = ctx.split_auto;
    const bool pf_borrow = ctx.pf_borrow;
    const bool use_df2 = ctx.use_df2;
    const bool df2_first = ctx.df2_first;
    auto& err = ctx.err;
    auto stage_room = [&](int dev, bool later, bool drafter, bool search = false) -> int64_t {
        return ctx.stage_room(dev, later, drafter, search);
    };
    auto& df2_head_bytes = ctx.df2_head_bytes;

    if (!profile.empty() && srcp != nullptr) {
        // #369 (dag08): per layer, a full layer skips only its own pairs - each layer takes its hottest experts until
        // its range is full (one full layer used to end the whole fill, leaving most layers empty)
        const bool per_layer = xcache.per_layer_admission();
        const int64_t want = per_layer ? (int64_t) profile.size()
                                       : std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        // #286: an unbuffered file tier reads the pairs in batches of 64, the next batch while this one is copied
        std::future<void> ahead;
        auto read_batch = [&](int64_t at) { src.prefetch_pairs(profile.data() + at, std::min<int64_t>(64, want - at)); };
        // mapped reads: advise the next `fill_ahead` pairs so their reads overlap; STRATA_FILL_AHEAD=0 turns it off
        int64_t fill_ahead = 0;
        if (!per_layer && srcp == &src && !src.unbuffered()) {
            const char* v = std::getenv("STRATA_FILL_AHEAD");
            fill_ahead = v == nullptr ? 256 : std::max(0, std::atoi(v));
            if (fill_ahead > 0 && !src.advise_pairs(profile.data(), std::min<int64_t>(fill_ahead, want))) fill_ahead = 0;
            std::fprintf(stderr, "strata generate: the profile fill asks for %lld pairs ahead (STRATA_FILL_AHEAD)\n",
                         (long long) fill_ahead);
        }
        const auto fill_t0 = std::chrono::steady_clock::now();
        uint64_t fill_bytes = 0;
        if (nib::any_on()) {   // STRATA_EXPERT_NIBBLE: the converted layers' pairs go through the 4-bit fill instead
            int64_t conv = 0;
            for (int64_t i = 0; i < want; ++i) conv += nib::layer(profile[(size_t) i].first).on ? 1 : 0;
            if (conv > 0 && !nib_x.begin(xcache, conv, err)) {
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: %s\n", err.c_str());
                return 1;
            }
        }
        for (int64_t i = 0; i < want; ++i) {
            if (!per_layer && srcp == &src && src.unbuffered() && i % 64 == 0) {
                if (ahead.valid()) ahead.get();
                else read_batch(i);
                if (i + 64 < want) ahead = std::async(std::launch::async, [&read_batch](int64_t b) { strata::aux_cpus::pin_current_thread(); read_batch(b); }, i + 64);
            }
            if (fill_ahead > 0 && i + fill_ahead < want) (void) src.advise_pairs(profile.data() + i + fill_ahead, 1);
            const int32_t slot = xcache.admit(profile[(size_t) i].first, profile[(size_t) i].second);
            if (slot == strata::core::kNotResident) {
                if (per_layer) continue;
                break;
            }
            const uint8_t* b = srcp->blob_stable(profile[(size_t) i].first, profile[(size_t) i].second);
            const bool nib_pair = nib_x.active() && nib::layer(profile[(size_t) i].first).on;   // STRATA_EXPERT_NIBBLE
            if (b == nullptr || !(nib_pair ? nib_x.add(profile[(size_t) i].first, profile[(size_t) i].second, slot, b, err)
                                           : xcache.fill_slot_blocking(slot, b, err,
                    (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first)))) {
                std::fprintf(stderr, "strata generate: the profile fill failed at pair %lld: %s\n",
                             (long long) i, err.c_str());
                return 1;
            }
            fill_bytes += strata::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first);
            ++prefilled;
        }
        if (nib_x.active() && !nib_x.finish(err)) {
            std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA0: %s\n", err.c_str());
            return 1;
        }
        const double fill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fill_t0).count();
        // **AND ONE SLOT IS READ BACK AND COMPARED.**  A residency table that is right about indices and wrong
        // about bytes produces a plausible token, which is this project's most expensive failure mode; the
        // cache's own `verify_slot` is the check and it costs one 1.38 MB D2H at startup.
        // (STRATA_EXPERT_NIBBLE: a converted slot holds 4-bit codes, not the blob's bytes - the 4-bit check below is its check)
        if (prefilled > 0 && !nib::layer(profile[0].first).on &&
            !xcache.verify_slot(xcache.slot_of(profile[0].first, profile[0].second),
                                srcp->blob_stable(profile[0].first, profile[0].second), err,
                                (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(profile[0].first))) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        if (nib_x.active() && nib_x.n > 0) {
            // STRATA_EXPERT_NIBBLE: the hottest converted pair read back (its hash, its down rows); every item and every
            // rebuilt GGUF block of every converted slot was already checked on the device
            size_t c = 0;
            while (c < (size_t) want && !nib::layer(profile[c].first).on) ++c;
            if (!nib_x.check(profile[c].first, profile[c].second, srcp->blob_stable(profile[c].first, profile[c].second),
                             err)) {
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA0: %s\n", err.c_str());
                return 1;
            }
            std::set<int32_t> ls;
            for (const auto& pr : nib_x.pairs) ls.insert(pr.first);
            std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA0: %lld slots of %zu layers transcoded to 4-bit "
                                 "codes (%.2f s; every item round-tripped, every slot's GGUF blocks rebuilt and compared, "
                                 "slot hashes recorded); layer %d expert %d read back\n", (long long) nib_x.n, ls.size(),
                         nib_x.seconds, (int) profile[c].first, (int) profile[c].second);
        }
        mem_mark("the profile fill");
        std::fprintf(stderr, "strata generate: pre-filled %lld of %lld slots from the profile in %.1f s (%.0f MB/s); "
                             "slot 0 verified\n",
                     (long long) prefilled, (long long) (per_layer ? xcache.slots() : want), fill_s,
                     fill_s > 0 ? (double) fill_bytes / 1e6 / fill_s : 0.0);
        if (std::getenv("STRATA_VERIFY_COMPLEMENT") != nullptr) {
            // tests: the filled slots' checksum (each slot's blob read back and hashed, then the hashes in slot order)
            std::vector<std::pair<int32_t, int64_t>> sl;   // (slot, blob bytes)
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (const int32_t s = xcache.slot_of(l, e); s >= 0)
                        sl.emplace_back(s, (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(l));
            std::sort(sl.begin(), sl.end());
            std::vector<uint64_t> sh(sl.size(), 0);
            std::atomic<size_t> next_slot{0};
            std::atomic<bool> copy_ok{true};
            auto hash_work = [&] {
                std::vector<uint8_t> hb;
                for (size_t i; (i = next_slot.fetch_add(1)) < sl.size();) {
                    hb.resize((size_t) sl[i].second);
                    if (cudaMemcpy(hb.data(), xcache.device_slot(sl[i].first), hb.size(), cudaMemcpyDeviceToHost) !=
                        cudaSuccess) copy_ok = false;
                    sh[i] = strata::core::fnv1a64(hb.data(), (uint64_t) hb.size());
                }
            };
            std::vector<std::thread> hth;
            for (int t = 1; t < 8; ++t) hth.emplace_back(hash_work);
            hash_work();
            for (auto& t : hth) t.join();
            uint64_t h = strata::core::fnv1a64(nullptr, 0);
            for (size_t i = 0; i < sl.size(); ++i) {   // field by field: a pair's padding is not part of it
                const int64_t v[2] = {(int64_t) sl[i].first, sl[i].second};
                h = strata::core::fnv1a64((const uint8_t*) v, sizeof v, h);
                h = strata::core::fnv1a64((const uint8_t*) &sh[i], sizeof sh[i], h);
            }
            std::fprintf(stderr, "strata generate: expert cache checksum %016llx (%zu slots%s)\n", (unsigned long long) h,
                         sl.size(), copy_ok ? "" : ", A READ-BACK FAILED");
        }
    }

    for (auto& stp : stages) {
        GpuStage& st = *stp;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // the drafter and the head are already allocated by now (they load above, before this), so what is left
        // to hold back is the windows - and `free_b` has already lost the drafter.  Not the draft head and its
        // logits: the drafter allocates them when it binds, after this, as on one GPU (#199), so on the last stage
        // they come out of the cache here.  Out of the reserve instead, a later card without a display (300 MiB)
        // had no room left for them: "mtp: the draft head does not fit" on two 16 GB cards.  (Strata-DualGPU)
        const int64_t draft_head = (&st == last_st && !o.mtp.empty() && st.head.loaded())
                                       ? (int64_t) mtp.bind_bytes(st.head.row_bytes(), n_vocab) : 0;
        int64_t room = stage_room(st.dev, true, false) - draft_head;
        const strata::core::OnDevice on(st.dev);
#if defined(STRATA_HAVE_DFLASH2)
        // DFlash2's own draft head and logits (and, in serve, the prompt staging) are bound on its card AFTER the caches, as the single card prices them (mtp_bind above): without
        // this term the last stage ended its load with 130-400 MiB less than the plan kept (the serve check's LOW at 8 and 12 GB).  Not under STRATA_DEFAULTS=026.
        if (use_df2 && &st == last_st && !df2_first && !strata::qwen_defaults_026()) {
            const int64_t df2_after = df2_head_bytes() + (48 << 20) + (o.serve ? (112 << 20) : 0);
            room = std::max<int64_t>(room - df2_after, 0);
        }
#endif
        // THE LAYER SPLIT'S SPILL WALK, STEP 5: THE OUTPUT HEAD ON THE HOST, LAST.  The card that holds the head (the last stage) has no room for a working cache beside it: the head
        // (0.41 GiB) moves to mapped pinned host memory and every logits row reads it over PCIe (decode is slower, the start works).  Only a card that would otherwise refuse.
        if (&st == last_st && st.head.loaded() && !st.head.on_host() && !o.vram_reserve_given && std::getenv("STRATA_HEAD_HOST_OFF") == nullptr &&
            std::getenv("STRATA_SPILL_OFF") == nullptr && spill_discrete_gpu() &&
            room < strata::program::split_walk::kWorkingCacheSlots * (int64_t) lay.max_blob) {
            std::string herr;
            const uint64_t head_mib = st.head.weight_bytes() >> 20;
            if (st.head.to_host(herr)) {
                room = stage_room(st.dev, true, false);
                std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d: the cache would have no room, so the output head (%llu MiB) moves to pinned host memory and is read over "
                                     "PCIe for every logits row: decode is slower; the room for experts is now %.2f GiB\n",
                             st.dev, (unsigned long long) head_mib, (double) room / 1073741824.0);
            } else {
                std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d: the output head stays in VRAM (%s)\n", st.dev,
                             herr.empty() ? "type or build not movable" : herr.c_str());
            }
        }
        {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "strata generate: layer split, CUDA%d: %.2f GiB free of %.2f, room for experts %.2f GiB\n",
                         st.dev, (double) fb / 1073741824.0, (double) tb / 1073741824.0, (double) room / 1073741824.0);
        }
        std::vector<int64_t> sized;
        int64_t used = 0;
        for (const auto& pr : st.profile) {
            const int64_t b = native_pack ? strata::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(pr.first), slot_guard)
                                          : (int64_t) lay.max_blob;
            if (used + b > room) break;
            used += b;
            sized.push_back((int64_t) nib::slot_bytes(pr.first));
        }
        // #841: a stage's cache can fail to open with the VRAM free (the card's allocation is also charged to the
        // Windows commit, or the free figure ran high): it is tried again with 90% of the slots, up to 3 times, each
        // try said.  Nothing changes when the first open works.
        bool stage_open = false;
        st.cache.set_slot_guard(slot_guard);   // STRATA_MMQ_DIRECT: the stages' prompt MMQ reads their own slots
        for (int attempt = 0; !sized.empty(); ++attempt) {
            stage_open = native_pack ? st.cache.open_sized(sized, g.n_layers, g.n_expert, err)
                                     : st.cache.open((int64_t) sized.size(), g.n_layers, g.n_expert, (int64_t) lay.max_blob, err);
            if (stage_open || attempt >= 3) break;
            (void) cudaGetLastError();
            const size_t keep = sized.size() * 9 / 10;
            std::fprintf(stderr, "strata generate: layer split, CUDA%d expert cache: %s; trying %zu of %zu slots "
                                 "(try %d of 3)\n", st.dev, err.c_str(), keep, sized.size(), attempt + 1);
            if (keep == 0) break;
            st.cache.close();
            sized.resize(keep);
        }
        if (!stage_open) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                         sized.empty() ? "no room" : err.c_str());
            return 1;
        }
        int64_t filled = 0;
        NibbleCache& nib_c = nib_st.emplace_back();   // STRATA_EXPERT_NIBBLE: this stage's converted slots
        if (nib::any_on()) {
            int64_t conv = 0;
            for (const auto& pr : st.profile) conv += nib::layer(pr.first).on ? 1 : 0;
            if (conv > 0 && !nib_c.begin(st.cache, conv, err)) {
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA%d: %s\n", st.dev, err.c_str());
                return 1;
            }
        }
        for (const auto& pr : st.profile) {
            if (filled >= st.cache.slots()) break;
            const int32_t slot = st.cache.admit(pr.first, pr.second);
            if (slot == strata::core::kNotResident) break;
            const uint8_t* b = srcp->blob_stable(pr.first, pr.second);
            const bool nib_pair = nib_c.active() && nib::layer(pr.first).on;   // STRATA_EXPERT_NIBBLE
            if (b == nullptr || !(nib_pair ? nib_c.add(pr.first, pr.second, slot, b, err)
                                           : st.cache.fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(pr.first)))) {
                std::fprintf(stderr, "strata generate: layer split, CUDA%d profile fill failed at pair %lld: %s\n",
                             st.dev, (long long) filled, err.c_str());
                return 1;
            }
            ++filled;
        }
        if (nib_c.active() && !nib_c.finish(err)) {
            std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA%d: %s\n", st.dev, err.c_str());
            return 1;
        }
        // (STRATA_EXPERT_NIBBLE: a converted slot holds 4-bit codes, not the blob's bytes - the 4-bit check below is its check)
        if (filled == 0 || (!nib::layer(st.profile[0].first).on &&
                            !st.cache.verify_slot(st.cache.slot_of(st.profile[0].first, st.profile[0].second),
                                                  srcp->blob_stable(st.profile[0].first, st.profile[0].second), err,
                                                  (int64_t) lay.blob_bytes(st.profile[0].first)))) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                         filled == 0 ? "nothing filled" : err.c_str());
            return 1;
        }
        if (nib_c.active() && nib_c.n > 0) {   // STRATA_EXPERT_NIBBLE: as CUDA0's above
            size_t c = 0;
            while (c < st.profile.size() && !nib::layer(st.profile[c].first).on) ++c;
            const auto& pc = st.profile[c];
            if (!nib_c.check(pc.first, pc.second, srcp->blob_stable(pc.first, pc.second), err)) {
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA%d: %s\n", st.dev, err.c_str());
                return 1;
            }
            std::set<int32_t> ls;
            for (const auto& pr : nib_c.pairs) ls.insert(pr.first);
            std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA%d: %lld slots of %zu layers transcoded to 4-bit "
                                 "codes (%.2f s; every item round-tripped, every slot's GGUF blocks rebuilt and compared, "
                                 "slot hashes recorded); layer %d expert %d read back\n", st.dev, (long long) nib_c.n,
                         ls.size(), nib_c.seconds, (int) pc.first, (int) pc.second);
        }
        std::fprintf(stderr, "strata generate: layer split: CUDA%d runs layers %lld-%lld, expert cache %lld slots "
                             "(%.2f GiB), %lld of its %zu profiled pairs; slot 0 verified\n",
                     st.dev, (long long) st.lb, (long long) (st.le - 1), (long long) st.cache.slots(), st.cache.gib(),
                     (long long) filled, st.profile.size());
    }
    if (multi_gpu)
        std::fprintf(stderr, "strata generate: layer split: CUDA0 runs layers 0-%lld\n", (long long) (split_at[0] - 1));
    // THE LAYER SPLIT'S SPILL WALK, STEP 4: THE LOAN KEEPS 16.  A stage whose cache is too small to lend the prompt path a 256-token chunk and keep 128 slots behind makes the path
    // allocate its own buffers on top (more than the reserve): the same short card as the single card's, which keeps 16 slots instead (the cache is smaller, prompts are read in
    // smaller chunks, the start works).  Never on a card with room: it only fires when a cache is below the usual loan.
    if (multi_gpu && !stages.empty() && g_lend_keep == 128 && o.prefill_chunk > 0 && pf_borrow && o.prefill_auto && !o.vram_reserve_given &&
        std::getenv("STRATA_SPILL_OFF") == nullptr && spill_discrete_gpu()) {
        for (const auto& stp : stages) {
            const int64_t blob_s = (int64_t) nibble_max_slot_bytes();
            const int64_t need_s = ((int64_t) strata::prefill::Prefill::bytes_needed(g, stp->ss, 256) + blob_s - 1) / blob_s + g_lend_keep;
            if ((int64_t) stp->cache.slots() < need_s) {
                std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d: the cache (%lld slots) is too small to lend the prompt path 256-token buffers and keep %lld more: "
                                     "the loan keeps 16, prompts are read in smaller chunks, expect them to be slower\n",
                             stp->dev, (long long) stp->cache.slots(), (long long) g_lend_keep);
                g_lend_keep = 16;
                break;
            }
        }
    }
    if (nib::any_on()) {
        // STRATA_EXPERT_NIBBLE: every expert of every layer must be in VRAM, in the cache of the card that runs the layer.
        // A converted layer's miss would be computed from the GGUF blob by the CPU or over PCIe, and a non-converted
        // layer's residency would differ from the switch-off run's (its smaller slots leave room for more), so the
        // replies' bits would too.  Then no slot is written again.
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const strata::core::ExpertCache* owner = &xcache;
            int owner_dev = 0;
            if (multi_gpu && !split_at.empty() && l >= split_at[0]) {
                owner = nullptr;
                for (const auto& stp : stages)
                    if (l >= stp->lb && l < stp->le) { owner = &stp->cache; owner_dev = stp->dev; }
            }
            int64_t missing = 0, first = -1;
            for (int64_t e = 0; e < g.n_expert; ++e)
                if (owner == nullptr || owner->slot_of(l, e) == strata::core::kNotResident) {
                    if (first < 0) first = e;
                    ++missing;
                }
            if (missing > 0) {
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE refuses the start: layer %lld has %lld of its %lld "
                                     "experts out of CUDA%d's VRAM (expert %lld the first) - every expert must be resident "
                                     "(a profile that ranks every pair and room on the card; STRATA_EXPERT_NIBBLE_SKIP="
                                     "<layers> keeps some layers' smaller GGUF slots)\n", (long long) l, (long long) missing,
                             (long long) g.n_expert, owner_dev, (long long) first);
                return 1;
            }
        }
        xcache.seal();
        for (auto& stp : stages) stp->cache.seal();
        std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: all %lld experts of all %lld layers are VRAM-resident; "
                             "the expert caches are sealed (nothing writes a slot from here on)\n",
                     (long long) g.n_expert, (long long) g.n_layers);
    }

    // ---- LAYER 2: exact startability probe on the live free figures.  Every session, cache and batch slot is
    // carved by now, so `cudaMemGetInfo` reads what serve's own_fits (5855-5869) will read.  Run serve's own
    // predicates on the chosen split: every participant must lend a 512-token chunk, or afford its own buffers
    // with the 512 MiB headroom.  Serve's live checks stay as the guard; this is the pre-flight confirmation.
    // STRATA_LAYER_SPLIT_PROBE=0 skips it.
    static const bool split_probe = [] {
        const char* v = std::getenv("STRATA_LAYER_SPLIT_PROBE");
        return v == nullptr || v[0] != '0';
    }();
    if (multi_gpu && split_auto && split_probe && !split_at.empty()) {
        const int ns = (int) stages.size() + 1;
        const int64_t kPct = [&] {
            const char* v = std::getenv("STRATA_PREFILL_LEND_PCT");
            return v ? (int64_t) std::atoi(v)
                     : g_lend_keep != 128 ? (int64_t) 100   // a card too short for the usual loan (see the cache sizing) lends what it must: the cap is for cards with room
                     : (int64_t) (strata::prefill::Prefill::pinned_share() >= 0.9 ? 90 : 85);
        }();
        const int64_t c = 512;
        bool probe_ok = true;
        int probe_dev = 0;
        int64_t probe_need = 0, probe_fb = 0, probe_slots = 0, probe_est = 0;
        for (int i = 0; i < ns; ++i) {
            const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
            const strata::core::OnDevice on(dev);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            const strata::core::ExpertCache& xc = i == 0 ? xcache : stages[(size_t) i - 1]->cache;
            const uint64_t cn = strata::prefill::Prefill::bytes_needed(g, i == 0 ? ss : stages[(size_t) i - 1]->ss, c);
            const int64_t slots = xc.slots();
            const uint64_t avg = slots > 0 ? xc.bytes() / (uint64_t) slots
                                           : (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
            const int64_t slots_est = (int64_t) (((cn + 255) / 256 * 256 + avg - 1) / avg);
            const bool lends = slots > 0 && slots_est > 0 && slots_est + g_lend_keep <= slots && slots_est * 100 <= kPct * slots;
            if (lends) continue;
            if ((int64_t) cn + (512ll << 20) > (int64_t) fb) {
                probe_ok = false; probe_dev = dev; probe_need = (int64_t) cn; probe_fb = (int64_t) fb;
                probe_slots = slots; probe_est = slots_est;
                break;
            }
        }
        if (probe_ok) {
            std::fprintf(stderr, "strata generate: layer split auto: L2 probe: the split is startable on the live free figures\n");
        } else {
            std::fprintf(stderr, "strata generate: layer split auto: L2 probe: CUDA%d cannot start the prompt path: "
                                 "a 512-token chunk needs %lld MiB of its own buffers (+512 MiB headroom) with %lld MiB "
                                 "free, and its %lld-slot cache cannot lend it (needs %lld slots)\n",
                         probe_dev, (long long) (probe_need >> 20), (long long) (probe_fb >> 20),
                         (long long) probe_slots, (long long) probe_est);
            std::fprintf(stderr, "strata generate: to make room: a smaller --max-context, --prefill 512, a smaller "
                                 "--vram-reserve-mib, an explicit --layer-split, or close other programs using the GPU\n");
        }
    }
    return 0;
}

}  // namespace strata::program::serve::startup
