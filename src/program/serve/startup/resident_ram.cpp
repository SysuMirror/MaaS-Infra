// src/program/serve/startup/resident_ram.cpp - resident RAM expert complement setup.
// [SSE deep-decouple 2026-12-10] extracted verbatim from src/program/generate.cpp (lines 6794-7075).

#include "strata/program/serve/startup/resident_ram.hpp"

#include "strata/core/conversation_memory.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/uma_cache.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/program/serve_telemetry.hpp"
#include "strata/program/split_rules.hpp"
#include "strata/program/split_ring.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::serve::startup {

int SetupResidentRam(ResidentRamCtx& ctx) {
    using strata::program::g_uma_pinned_complement;
    auto& o = ctx.o;
    const auto& g = ctx.g;
    auto& ss = ctx.ss;
    auto& xcache = ctx.xcache;
    auto& src = ctx.src;
    auto& stages = ctx.stages;
    auto& remote_experts = ctx.remote_experts;
    const auto& split_at = ctx.split_at;
    const auto& profile = ctx.profile;
    const auto& profile_all = ctx.profile_all;
    auto& d_res = ctx.d_res;
    const bool multi_gpu = ctx.multi_gpu;
    const bool pf_borrow = ctx.pf_borrow;
    const bool ram_fallback_resident = ctx.ram_fallback_resident;
    const int64_t auto_ceiling = ctx.auto_ceiling;
    const int64_t kAutoLendPct = ctx.kAutoLendPct;
    const int64_t g_lend_keep = ctx.g_lend_keep;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    auto& region_chunk = ctx.region_chunk;
    auto& region_today = ctx.region_today;
    auto& region_today_k = ctx.region_today_k;
    auto& fit_case = ctx.fit_case;
#endif
    auto& err = ctx.err;
    auto plan_lend = [&](int64_t& chunk, int64_t tail = -1) -> int64_t { return ctx.plan_lend(chunk, tail); };
    auto& lend_slots = ctx.lend_slots;
    auto& decide_split_ring = ctx.decide_split_ring;
    auto& adapt_async_off = ctx.adapt_async_off;

        int64_t lend_from = -1;
        if (o.prefill_chunk > 0 && !o.no_prefill_borrow && d_res != nullptr && xcache.slots() > 0) {
            int64_t chunk = o.prefill_chunk;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
            int64_t k = plan_lend(chunk);
            region_chunk = region_today = chunk;
            region_today_k = k;
            // the serve scan may take the tail-0 chunk: the region holds its start-up loan (today's tail, the largest loan any
            // request takes at that chunk), so the scan's hard guard can take it when the RAM keeps it.  The small-card path is
            // decided later; its chunk is at most today's, which the region holds either way.
            if (k > 0 && o.serve && strata::prefill::fit_out::scan_tail(fit_case(chunk, false)) == 0) {
                int64_t c0 = o.prefill_chunk;
                int64_t k0 = plan_lend(c0, 0) > 0 && c0 > chunk ? lend_slots(c0) : 0;
                if (!strata::prefill::fit_out::loan_fits(k0, xcache.slots(), g_lend_keep, kAutoLendPct, false)) k0 = 0;   // the scan's start-up test
                const int64_t kr = strata::prefill::fit_out::region_slots(k, k0, 0);
                if (kr != k) { k = kr; region_chunk = c0; }
                int64_t c1 = o.prefill_chunk;
                (void) plan_lend(c1);   // the ring state as today's scan left it
            }
#else
            const int64_t k = plan_lend(chunk);
#endif
            if (k > 0) lend_from = xcache.slots() - k;
        }
        // a layer split: the experts every later stage's cache holds are left out of the RAM copy, as CUDA0's are
        // (with them the copy keeps no lend region: pin_cache_complement turns the loan off)
        // (true of the single lend region only: the stage_lend_regions block below hands every part's
        // borrowed tail to the copy as well, so under a split the copy keeps a lend region per part again)
        std::vector<std::pair<int32_t, int32_t>> stage_pairs;
        for (auto& st : stages)
            for (int64_t l = st->lb; l < st->le; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (st->cache.slot_of(l, e) >= 0) stage_pairs.emplace_back((int32_t) l, (int32_t) e);
        // A helper GPU's experts are left out of the RAM copy as a stage's are - the RAM
        // that duplication would take goes to colder experts instead.
        for (int r = 0; r < 3; ++r) {
            if (o.expert_cache_remote[(size_t) r] <= 0) continue;
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (remote_experts[(size_t) r].holds(l, (int32_t) e)) stage_pairs.emplace_back((int32_t) l, (int32_t) e);
        }
        // The split's lend regions.  The serve scan lends the tail slots of EVERY part's cache - CUDA0's own
        // part first, then every stage (the `pf_parts` loop below) - and `lend_from` above is switched off in
        // pin_cache_complement the moment `additional_gpu_pairs` is non-empty, so until now none of those experts
        // were in the RAM copy: during a prompt they came back through page faults from the mapped files.
        // Measured 2026-10-06 on an RTX 2000 Ada + 5060 Ti rig (17/48 split, IQ3_S mapped from the GGUF,
        // --prefill auto, one 73K-token prompt): 3.7 GiB read from the NVMe for the one prompt (the arena
        // mode reads 1.1 GiB), and one 8192-token chunk spent 1.5 s of its 3.9 s on host staging (arena:
        // 0.37 s).  Size each part's region at the largest chunk the scan can ever pick - auto's ceiling, or an
        // explicit --prefill, which the scan only walks down - take its tail slots with the scan's own
        // arithmetic, and list the pairs from the highest slot down, as the borrowing takes them.  #340 is
        // honoured the same way (the same free-VRAM test, at this startup moment): a part whose card can
        // fund the bound chunk's buffers outright lends nothing at any pick, so it gets no region and no RAM
        // is spent on it.  The single-GPU loan is untouched: without a split the lend region stays in
        // pin_cache_complement's own path, and no regions are set.
        std::vector<std::vector<std::pair<int32_t, int32_t>>> stage_lends;
        decide_split_ring();   // the ring the prompt path really uses, BEFORE bytes_needed sizes the regions below
        if (pf_borrow && d_res != nullptr && o.prefill_chunk > 0 && multi_gpu && !stages.empty()) {
            const int64_t bound = o.prefill_auto ? auto_ceiling : o.prefill_chunk;
            static const bool own_ok = [] {
                const char* v = std::getenv("STRATA_SPLIT_OWN_BUFFERS");
                return v == nullptr || v[0] != '0';
            }();
            for (size_t i = 0; i <= stages.size(); ++i) {   // the scan's part order: CUDA0, then every stage
                strata::core::ExpertCache& xc = i == 0 ? xcache : stages[i - 1]->cache;
                const strata::core::SessionState& ses = i == 0 ? ss : stages[i - 1]->ss;
                const int64_t dev = i == 0 ? -1 : stages[i - 1]->dev;
                const int64_t lb = i == 0 ? 0 : stages[i - 1]->lb;
                const int64_t le = i == 0 ? split_at[0] : stages[i - 1]->le;
                if (xc.slots() <= 0 || le <= lb) continue;
                const uint64_t need = strata::prefill::Prefill::bytes_needed(g, ses, bound);
                if (own_ok) {   // the card funds its buffers at any chunk the scan can pick: nothing is lent
                    const strata::core::OnDevice on(dev);
                    size_t fb = 0, tb = 0;
                    if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                        if ((uint64_t) fb >= need + (3ull << 29)) continue;
                    } else (void) cudaGetLastError();
                }
                // its tail slots, as the scan's `cache_slots_for` counts them
                int64_t k = strata::program::split_lend_slots(
                    xc.slots(), xc.bytes(), xc.slot_offsets(),
                    (uint64_t) strata::kernels::cpu::expert_layout().max_blob, need);
                k = std::min(k, xc.slots() - g_lend_keep);                       // the scan's 128-slot floor
                if (o.prefill_auto) k = std::min(k, kAutoLendPct * xc.slots() / 100);   // the auto cap
                if (k <= 0) continue;
                std::vector<std::pair<int32_t, int32_t>> region;
                for (int64_t l = lb; l < le; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e)
                        if (xc.slot_of(l, e) >= xc.slots() - k) region.emplace_back((int32_t) l, (int32_t) e);
                std::sort(region.begin(), region.end(),
                          [&](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
                              return xc.slot_of(a.first, a.second) > xc.slot_of(b.first, b.second);
                          });
                if (!region.empty()) stage_lends.push_back(std::move(region));
            }
            src.stage_lend_regions(std::move(stage_lends));
        }
        {   // the pack's and the MTP head's files: read at start, their cache is given back by the complement's drop
            std::vector<std::string> drop;
            for (const std::string& d : {o.pack, o.mtp}) {
                std::error_code ec;
                if (d.empty()) continue;
                if (std::filesystem::is_regular_file(d, ec)) { drop.push_back(d); continue; }
                for (const auto& f : std::filesystem::directory_iterator(d, ec))
                    if (f.is_regular_file(ec)) drop.push_back(f.path().string());
            }
            src.set_extra_drop_files(std::move(drop));
        }
#if defined(STRATA_USE_HIP) && defined(_WIN32)
        // BATCH SLOTS ON THE STRIX HALO: every session (the main one and each slot) pins its streamed K/V for the whole context, and with the RAM copy of experts
        // that is the page-locked memory of the start.  4 slots at 131,072 tokens with the usual 38 GiB budget (20.33 GiB of complement) stopped inside the prompt
        // path, and with 18 GiB the OS ran out of page-locked memory; 15 GiB started and served.  So here the RAM copy is cut to what leaves complement + pinned K/V
        // at the level of the largest start that worked (include/strata/core/uma_cache.hpp, with the job ids); the experts left out are read from the SSD.  Context,
        // slot count and prompt chunk are untouched.  Only with --batch 2 or more, so a single request is as before.  STRATA_UMA_PIN_CAP=0: the RAM budget stays as set (the way back).
        // The line below is printed after the pin, and only when the cap really left experts out (the RAM copy filled up to it): with 2 slots (12.47 GiB of complement) and
        // 3 slots (16.40 GiB) the whole complement is under the cap, nothing is cut and the start is as before (strix-20261112-1952-001f printed the line there).
        // The cap has no floor that turns into a refusal (owner, 11-12: "we should allow people to start, even if its read by ssd"): with so many slots that their K/V alone is over
        // the level the cap is 0 and the RAM copy is empty (budget 1 byte: 0 would mean "no limit"); every expert the GPU cache does not hold is read from the SSD, and the start goes on.
        bool uma_cap_applied = false;
        uint64_t uma_cap = 0;
        const char* const uma_pin_cap = std::getenv("STRATA_UMA_PIN_CAP");
        if (o.batch >= 2 && o.prefill_own_keep_chunk && o.resident_budget > 0 && !(uma_pin_cap != nullptr && uma_pin_cap[0] == '0')) {
            const uint64_t kv = strata::core::qsa_kv_host_bytes();
            uma_cap = strata::core::uma_pinned_complement_cap_bytes(kv);
            const uint64_t budget = strata::core::uma_pinned_complement_budget_bytes(kv);
            if (o.resident_budget > budget) {
                uma_cap_applied = true;
                o.resident_budget = budget;
            }
        }
#endif
        const std::vector<std::pair<int32_t, int32_t>>& rank_all = profile_all.empty() ? profile : profile_all;
        src.budget_is_automatic(ram_fallback_resident);   // its clamp line then names no flag
        bool resident_ok = src.pin_cache_complement(xcache, err, o.resident_pin, stage_pairs, lend_from,
                                                    o.resident_headroom, o.resident_budget, &rank_all);
#if defined(STRATA_USE_HIP) && defined(_WIN32)
        // cut = the RAM copy reached the cap (within 16 MiB: the ranked experts are taken while they fit, the last gap is under one expert's blob, about 4 MiB)
        if (uma_cap_applied && resident_ok && src.resident_bytes() + (16ull << 20) >= uma_cap) {
            if (uma_cap == 0)
                std::fprintf(stderr, "strata: %d requests at once: the experts are read from the SSD when needed so that everything fits in this PC's memory (STRATA_UMA_PIN_CAP=0 keeps the RAM budget as set)\n", o.batch);
            else
                std::fprintf(stderr, "strata: %d requests at once: %.1f GiB of experts are kept in RAM so that everything fits in this PC's memory; the rest are read from the SSD when needed (STRATA_UMA_PIN_CAP=0 keeps the RAM budget as set)\n",
                             o.batch, (double) uma_cap / 1073741824.0);
        }
#endif
        std::string whole_err;
        if (!resident_ok && o.resident_soft) {
            // #467: the whole complement does not fit - keep what does, the hottest by the profile, through the #403
            // budget path (sized by available memory) instead of none: the misses outside it read the same file bytes
            // the mmap fallback reads, so the answers are unchanged.  Nothing pinned: the old fallback below.
            whole_err = err;
            resident_ok = src.pin_cache_complement(xcache, err, o.resident_pin, stage_pairs, -1, o.resident_headroom,
                                                   strata::core::FileExpertSource::kResidentWhatFits, &rank_all);
            if (resident_ok)
                std::fprintf(stderr, "strata generate: WARNING: the whole resident RAM mode does not fit (%s); %.2f "
                                     "GiB of the experts the GPU does not hold, the hottest by the expert profile, are "
                                     "kept in RAM and the rest are read from the model folder through the OS file "
                                     "cache\n",
                             whole_err.c_str(), (double) src.resident_bytes() / 1073741824.0);
            else
                err = whole_err + "; " + err;
        }
        // the startup reads are done: the view of experts.bin back, the file tier as chosen above
        bool startup_kept = false;
        if (src.startup_unbuffered()) {
            std::string why;
            const auto end_t0 = std::chrono::steady_clock::now();
            startup_kept = !src.end_startup_unbuffered(why);
            if (startup_kept) std::fprintf(stderr, "strata generate: WARNING: %s\n", why.c_str());
            else
                std::fprintf(stderr, "strata generate: the startup reads are done: experts.bin mapped again (%.0f ms)\n",
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - end_t0).count());
        }
        // #669 / #765: a big chunk lends many cache slots to the prompt path, and each lent slot's expert is read back
        // from the SSD whenever the RAM could not keep its copy (31 GB: auto:32768 read prompts ~3x slower than auto).
        // Said, never capped: --prefill is the user's, and with the RAM for them it is the faster one (+21-35%).
        // #1683: with a RAM budget the lend region is kept after the ranked experts, as far as the budget reaches, so
        // the advice there is a larger budget, not a smaller chunk (the budget used to keep none of it whatever the chunk)
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
        // the loan the prompt path will really take: the region's chunk, or today's when the RAM keeps less than the region
        // of a tail-0 chunk (the serve scan's guard then keeps today's chunk; fit_out_rule.hpp region_holds)
        int64_t warn_chunk = region_chunk, warn_k = xcache.slots() - lend_from;
        if (region_chunk != region_today && src.resident_lent_slots() < warn_k) { warn_chunk = region_today; warn_k = region_today_k; }
#else
        const int64_t warn_chunk = o.prefill_chunk, warn_k = xcache.slots() - lend_from;
#endif
        if (resident_ok && lend_from >= 0 && (o.prefill_chunk > 8192 || o.resident_budget > 0) && warn_k > 0 &&
            src.resident_lent_slots() < warn_k)
            std::fprintf(stderr, "strata generate: WARNING: a prompt chunk of %lld tokens lends %lld cache slots to the "
                                 "prompt path, but only %lld of their experts fit in RAM: the others are read from the "
                                 "SSD on every chunk, and prompts can read ~3x slower than with --prefill auto (#669). "
                                 "%s keeps them all in RAM\n",
                         (long long) warn_chunk, (long long) warn_k,
                         (long long) src.resident_lent_slots(),
                         o.resident_budget > 0
                             ? (ram_fallback_resident
                                    ? "A larger automatic RAM copy (the lend region comes after the ranked experts), or a smaller --prefill,"
                                    : "A larger --resident-budget-gib (the lend region comes after the ranked experts), or a smaller --prefill,")
                             : "A smaller --prefill, or auto,");
        if (resident_ok) {
            // --adapt-async: twice the exchange buffers - the second half bounces the copies in whose source is not
            // page-locked (an asynchronous copy instead of the driver's staged, synchronous one)
            if (o.adapt_async && !src.reserve_exchanges(2 * std::min<int64_t>(o.adapt_swaps, 96), err,
                                                        std::min<int64_t>(o.adapt_swaps, 96)))
                adapt_async_off(err.c_str());
            // pageable buffers would make every copy of a round synchronous (the driver stages them): that is the
            // blocking tier's cost, so the asynchronous tier is not worth running - said, and the blocking tier stays
            if (o.adapt_async && !src.exchange_pinned())
                adapt_async_off("the exchange buffers could not be page-locked");
            if (o.adapt_every > 0 && o.adapt_swaps > 0 &&
                !src.reserve_exchanges(std::min<int64_t>(o.adapt_swaps, 96), err)) {
                std::fprintf(stderr, "strata generate: CPU expert residency: %s\n", err.c_str());
                return 1;
            }
            {
                cudaDeviceProp ucp{};
                int ucd = 0;
                if (src.complement_pinned() && cudaGetDevice(&ucd) == cudaSuccess && cudaGetDeviceProperties(&ucp, ucd) == cudaSuccess && ucp.integrated)
                    g_uma_pinned_complement.store(true);
            }
            std::fprintf(stderr, "strata generate: resident RAM mode: %.2f GiB of experts in RAM (%s), %lld in the GPU "
                                 "cache; adaptive swaps %s\n",
                         (double) src.resident_bytes() / 1073741824.0,
                         src.complement_pinned() ? "page-locked" : src.locked_bytes() > 0 ? "locked" : "pageable",
                         (long long) xcache.resident(),
                         o.adapt_every > 0 && o.adapt_swaps > 0 ? "exchange them with the GPU cache (no file reads)"
                                                                : "off");
        } else if (o.resident_soft) {
            std::fprintf(stderr, "strata generate: WARNING: the resident RAM mode does not fit (%s); the experts the "
                                 "GPU does not hold are read from the model folder through the OS file cache "
                                 "(--mmap-experts), which is slower when the RAM cannot keep them\n", err.c_str());
        } else if (o.resident_budget > 0) {
            // #403: a RAM budget that cannot be kept is not a reason to stop - the experts it would have held are
            // read from the files like the ones outside it (pin_cache_complement leaves nothing half-built)
            std::fprintf(stderr, "strata generate: WARNING: the RAM budget (%s) cannot be kept (%s); "
                                 "every expert the GPU does not hold is read from the model files %s "
                                 "(--mmap-experts), which is slower\n",
                         ram_fallback_resident ? "the automatic RAM copy" : "--resident-budget-gib", err.c_str(),
                         src.unbuffered() ? "with unbuffered I/O" : "through the OS file cache");
        } else {
            std::fprintf(stderr, "strata generate: CPU expert residency: %s\n", err.c_str());
            return 1;
        }
        // #577: the unbuffered choice above was made before the RAM copy existed, from the budget asked for; now the
        // copy is built, decide again from the RAM it really holds and the expert bytes outside it (on a 96 GB PC
        // the file cache keeps those, and every refill after a prompt read the drive instead).  Windows and Linux: the
        // unbuffered reads exist there
#if defined(_WIN32) || defined(__linux__)
        if (o.mmap_experts && o.resident_budget > 0 && !startup_kept) {
            std::string why;
            const bool was = src.unbuffered();
            const bool ub = src.recheck_unbuffered(why);
            std::fprintf(stderr, "strata generate: the file tier reads %s%s (%s)\n",
                         ub ? "unbuffered" : "through the file cache", ub == was ? "" : " (changed)", why.c_str());
            if (ub != was) {
                // the plain line (owner 11-06): printed once, when the mode changes to the file cache; the RAM figures are the ones the rule
                // used (the group's own limit and room, no operator cap).  STRATA_TRACE keeps the long technical line.
                constexpr double GiB = 1073741824.0;
                if (const auto mem = strata::core::sample_host_memory(strata::core::MemoryProbePaths{}, 0)) {
                    if (!ub)
                        std::fprintf(stderr, "strata: expert reads now go through the file cache (%.1f GiB of RAM free for them, %.1f GiB limit)\n",
                                     (double) mem->available / GiB, (double) mem->limit / GiB);
                    if (std::getenv("STRATA_TRACE") != nullptr)
                        std::fprintf(stderr, "strata trace: the file tier changed: RAM at the re-check: limit %.1f GiB (source: %s), current %.1f GiB, "
                                             "reclaimable cache credited %.1f GiB; available %.1f GiB (MemAvailable %.1f GiB)\n",
                                     (double) mem->limit / GiB, strata::core::memory_source_name(mem->source), (double) mem->current / GiB,
                                     (double) mem->credit / GiB, (double) mem->available / GiB, (double) mem->mem_available / GiB);
                }
            }
            // MODEL-UPDATE round 2 (opt-in STRATA_PROMPT_DIRECT=1): the prompt path's batched reads unbuffered while
            // decode keeps the file cache (z440, UD-Q4_K_XL, 39 GiB budget: all-unbuffered doubled the 6K prompt but
            // cost decode 9-13%).  The same bytes either way.
            if (!ub && [] { const char* v = std::getenv("STRATA_PROMPT_DIRECT"); return v != nullptr && v[0] == '1'; }()) {
                std::string pw;
                const bool pd = src.open_prompt_direct(pw);
                std::fprintf(stderr, "strata generate: the prompt path's expert reads %s\n",
                             pd ? "go unbuffered (STRATA_PROMPT_DIRECT=1)" : ("stay buffered: " + pw).c_str());
            }
        }
#endif
    return 0;
}

}  // namespace strata::program::serve::startup
