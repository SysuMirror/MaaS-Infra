// src/program/serve/runtime/vram_elastic.cpp - serve path's --vram-elastic VRAM <reserve_mib> command & relend.
// [SSE deep-decouple 2026-12-10] extracted verbatim from src/program/generate.cpp (lines 10153-10270).

#include "strata/program/serve/runtime/vram_elastic.hpp"

#include "strata/core/residency_trim.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/program/serve_env.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::serve::runtime {

void RelendPromptLoan(VramElasticCtx& ctx) {
    auto& o = ctx.o;
    auto& xcache = ctx.xcache;
    const int64_t chunk_full = ctx.chunk_full;
    const int64_t g_lend_keep = ctx.g_lend_keep;
    const int64_t kAutoLendPct = ctx.kAutoLendPct;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    auto& pf_fit_tail = ctx.pf_fit_tail;
#endif
            if (!ctx.has_p0_loan()) return;
                        const int64_t live = xcache.slots();
            auto fits = [&](int64_t c) {
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
                // the cap with the auto scan's tail (fit_out_rule.hpp), the floor with today's (the start-up layout)
                const int64_t k = ctx.p0_part_slots(c, o.prefill_auto ? pf_fit_tail : -1);
                const int64_t k_floor = ctx.p0_part_slots(c, -1);
                return k > 0 && k_floor > 0 && k_floor + g_lend_keep <= live && !(o.prefill_auto && k * 100 > kAutoLendPct * live);
#else
                const int64_t k = ctx.p0_part_slots(c, -1);
                return k > 0 && k + g_lend_keep <= live && !(o.prefill_auto && k * 100 > kAutoLendPct * live);
#endif
            };
            int64_t c = chunk_full;
            while (c > 256 && !fits(c)) c = std::max<int64_t>(256, c / 2 / 256 * 256);
            o.prefill_chunk = c;
            ctx.set_p0_first( (int32_t) std::max<int64_t>(0, live - ctx.p0_part_slots(c, -1)));
            ctx.reset_p0_first_now();   // laid out again at the next loan
}

bool HandleVramCommand(VramElasticCtx& ctx, const std::string& cmd, std::string& e) {
    using strata::program::Clock;
    auto& o = ctx.o;
    const auto& g = ctx.g;
    auto& xcache = ctx.xcache;
    auto& src = ctx.src;
    auto& srcp = ctx.srcp;
    auto& peer = ctx.peer;
    auto& ver = ctx.ver;
    auto& drive = ctx.drive;
    auto& host_res = ctx.host_res;
    auto& vram_evicted = ctx.vram_evicted;
    const int64_t g_lend_keep = ctx.g_lend_keep;
    auto& adapt_quiesce = ctx.adapt_quiesce;
    auto& res_upload = ctx.res_upload;
    auto relend = [&]() { RelendPromptLoan(ctx); };
            // `VRAM` alone: the reserve the engine started with (--vram-reserve-mib)
            char* end = nullptr;
            const bool bare = cmd.find_first_not_of(' ', 4) == std::string::npos;
            const long long reserve = bare ? (long long) o.vram_reserve_mib : std::strtoll(cmd.c_str() + 4, &end, 10);
            if (!bare && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
            if (!xcache.segmented()) {
                e = "VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)";
                return false;
            }
            if (src.complement_ready()) {
                e = "VRAM: not with the resident low-RAM mode (the cache holds experts RAM does not)";
                return false;
            }
            if (peer.valid()) { e = "VRAM: not with --peer-device"; return false; }
            if (ctx.any_loan_out()) { e = "VRAM: a prompt's loan is still out"; return false; }
            if (!ver.wait_commit(e)) return false;
            adapt_quiesce();                         // the adaptive tier's swaps in flight land first (async too)
            if (cudaDeviceSynchronize() != cudaSuccess) {
                e = std::string("VRAM: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const auto t0 = Clock::now();
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const int64_t want_free = (int64_t) reserve << 20, mapped = xcache.mapped_bytes();
            const int64_t before = xcache.slots();
            // what stays at least: the prompt path's smallest loan (256 tokens) and the 128 slots it must leave
            const int64_t floor_slots = std::min<int64_t>(xcache.full_slots(),
                g_lend_keep + (!ctx.has_p0_loan() ? 0 : ctx.p0_part_slots(256, -1)));
            std::string note;
            if ((int64_t) free_b < want_free) {
                const int64_t floor_b = xcache.bytes_of(floor_slots);
                int64_t keep = mapped - (want_free - (int64_t) free_b);
                if (keep < floor_b) {
                    keep = floor_b;
                    note = " (the cache keeps its smallest size: the prompt path's buffers)";
                }
                // a shrink the driver refused part way has given segments back too: the slots past what stays mapped
                // hold nothing either way, so the tables and the loan follow what is left before the error goes out
                const bool shrunk = xcache.shrink(keep, e);
                strata::core::evict_slots_past(host_res, xcache.slots(), vram_evicted);
                res_upload();
                if (!shrunk) {
                    relend();
                    return false;
                }
            } else if (mapped < xcache.full_bytes()) {
                std::string gerr;
                if (!xcache.grow(mapped + ((int64_t) free_b - want_free), gerr)) note = " (" + gerr + ")";
                const int64_t live = xcache.slots();
                std::string ferr;
                std::vector<std::pair<int32_t, int32_t>> keep_out;
                for (const auto& [i, slot] : vram_evicted) {
                    if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
                    const int64_t layer = i / g.n_expert;
                    int64_t pick = i;
                    if (host_res[(size_t) i] >= 0) {   // back already (the adaptive tier): the layer's most-routed miss
                        pick = -1;
                        float best = -1.0f;
                        for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                            const size_t j = (size_t) (layer * g.n_expert + ex);
                            if (host_res[j] >= 0) continue;
                            const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[j];
                            if (u > best) { best = u; pick = (int64_t) j; }
                        }
                    }
                    if (pick < 0) continue;
                    const uint8_t* b = srcp->blob_stable(layer, pick % g.n_expert);
                    if (b == nullptr || !xcache.fill_slot_queued(slot, b, ferr,
                            (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(layer))) {
                        e = "VRAM: refilling the cache failed: " + ferr;
                        return false;
                    }
                    srcp->note_async_read(b, nullptr);   // #1237: the queued copy reads a stage buffer; it is not recycled under it
                    host_res[(size_t) pick] = slot;
                }
                vram_evicted.swap(keep_out);
                if (!xcache.sync_queued(ferr)) { e = "VRAM: " + ferr; return false; }
                res_upload();
            }
            relend();
            cudaMemGetInfo(&free_b, &total_b);
            std::fprintf(stderr, "strata serve: VRAM %lld MiB kept free: the expert cache %lld -> %lld of %lld slots "
                                 "(%.2f of %.2f GiB), %lld MiB free now, prompt chunk %lld, in %.0f ms%s\n",
                         reserve, (long long) before, (long long) xcache.slots(), (long long) xcache.full_slots(),
                         (double) xcache.mapped_bytes() / 1073741824.0, (double) xcache.full_bytes() / 1073741824.0,
                         (long long) (free_b >> 20), (long long) o.prefill_chunk,
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), note.c_str());
            std::printf("VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld expert_cache_mib=%lld "
                        "expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld\n", reserve,
                        (long long) xcache.slots(), (long long) xcache.full_slots(),
                        (long long) (xcache.mapped_bytes() >> 20), (long long) (xcache.full_bytes() >> 20),
                        (long long) (free_b >> 20), (long long) o.prefill_chunk);
            return true;
}

}  // namespace strata::program::serve::runtime
