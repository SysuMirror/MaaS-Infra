// src/program/serve/runtime/elastic_kv.cpp - elastic K/V (--kv-grow) VMM swap with the expert cache.
// [SSE deep-decouple 2026-12-10] extracted verbatim from src/program/generate.cpp (lines 6902-7121).

#include "strata/program/serve/runtime/elastic_kv.hpp"

#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/kv_grow_rules.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/cpu/expert.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace strata::program::serve::runtime {

namespace nib = strata::core::nibble;

void KvGrowStart(ElasticKvCtx& ctx, int64_t top) {
    auto& kvg = ctx.kvg;
    const auto& o = ctx.o;
    auto& xcache = ctx.xcache;
    auto& d_res = ctx.d_res;
    auto& host_res = ctx.host_res;
    auto& srcp = ctx.srcp;
        const strata::core::KvGrowStart s = strata::core::kv_grow_start(
            strata::core::qsa_kv_elastic(), xcache.vmm_range() != nullptr, d_res != nullptr && !host_res.empty(),
            srcp != nullptr, top, kvg.floor);
        kvg.on = s.on;
        kvg.from_cache = s.from_cache;
        if (!kvg.on) return;
        kvg.top = kvg.lo = top;
        kvg.cells = strata::core::qsa_kv_elastic_cells();
        if (const char* v = std::getenv("STRATA_KV_GROW_STEP"); v != nullptr && std::atoll(v) > 0) kvg.step = std::atoll(v);
        if (!kvg.from_cache) return;
        // tests: the cache keeps this many slots (its size: the K/V grows into new VRAM only)
        if (const char* v = std::getenv("STRATA_KV_GROW_FLOOR"); v != nullptr && std::atoll(v) > 0) kvg.floor = std::atoll(v);
        std::fprintf(stderr, "strata generate: elastic K/V: %lld of %lld cells in VRAM (%.2f of %.2f GiB); the expert "
                             "cache (%lld slots) gives the K/V room below slot %lld as the context grows\n",
                     (long long) kvg.cells, (long long) o.max_context,
                     (double) strata::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                     (double) strata::core::qsa_kv_elastic_full_bytes() / 1073741824.0, (long long) xcache.slots(),
                     (long long) top);
}

bool KvGrowEnsure(ElasticKvCtx& ctx, int64_t cells, const std::function<void()>& quiesce) {
    auto& kvg = ctx.kvg;
    const auto& o = ctx.o;
    const auto& g = ctx.g;
    auto& xcache = ctx.xcache;
    auto& d_res = ctx.d_res;
    auto& host_res = ctx.host_res;
    auto& drive = ctx.drive;
    const auto& profile = ctx.profile;
        if (!kvg.on || cells <= kvg.cells) return true;
        const int64_t target = strata::core::kv_grow_target(cells, kvg.step, o.max_context);
        const int64_t need = strata::core::qsa_kv_elastic_need(target);
        if (need == 0) { kvg.cells = strata::core::qsa_kv_elastic_cells(); return true; }
        quiesce();
        int64_t gave = 0, moved = 0;
        // the expert cache gives the K/V slots only when kvg_start found it able to (kvg.from_cache); otherwise the
        // K/V grows from new VRAM alone (grow_take below), as it does when the cache is at its floor
        if (kvg.from_cache) {
            strata::core::VmmRange& r = *xcache.vmm_range();
            const uint64_t G = strata::core::vmm_granularity();
            std::vector<int32_t> owner;   // slot -> residency index
            // The slots given up are the ones just below the prompt path's loan, and the loan is most of the cache: they
            // hold experts of middling heat.  So an expert there that is hotter than the coldest one in the loan region
            // moves into that one's slot (a device copy), and the coldest is given up instead - the cache then holds what
            // a smaller cache would.  Heat: the adaptive tier's routing counts, then the profile's rank.
            std::vector<int32_t> rank;
            std::vector<std::pair<float, int32_t>> cold;   // the loan region's residents, hottest first
            auto heat = [&](int32_t i) -> float {
                const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) i];
                return u * 1048576.0f - (float) rank[(size_t) i];
            };
            const auto& lay = strata::kernels::cpu::expert_layout();
            auto freeable = [&]() -> int64_t {   // mapped chunks wholly inside [lo, top): a chunk a live slot shares stays
                const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.lo) + G - 1) / G);
                const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
                int64_t k = 0;
                for (int64_t c = c0; c < c1; ++c) k += r.mapped(c) ? 1 : 0;
                return k;
            };
            while ((int64_t) kvg.spare.size() + freeable() < need && kvg.lo > kvg.floor) {
                if (owner.empty()) {
                    owner.assign((size_t) xcache.slots(), -1);
                    for (size_t i = 0; i < host_res.size(); ++i)
                        if (host_res[i] >= 0 && host_res[i] < xcache.slots()) owner[(size_t) host_res[i]] = (int32_t) i;
                    rank.assign(host_res.size(), (int32_t) profile.size());
                    for (size_t r = 0; r < profile.size(); ++r)
                        rank[(size_t) profile[r].first * (size_t) g.n_expert + (size_t) profile[r].second] = (int32_t) r;
                    for (size_t i = 0; i < host_res.size(); ++i)
                        if (host_res[i] >= kvg.top) cold.emplace_back(heat((int32_t) i), (int32_t) i);
                    std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                --kvg.lo;
                ++gave;
                if (const int32_t oi = owner[(size_t) kvg.lo]; oi >= 0) {
                    const int64_t layer = oi / g.n_expert;
                    int32_t vi = -1;
                    if (!cold.empty() && cold.back().first < heat(oi)) {
                        vi = cold.back().second;
                        const int32_t vs = host_res[(size_t) vi];
                        nib::guard_raw(layer, "the elastic K/V's slot move (kvg_ensure)");
                        if (xcache.slot_offset(vs + 1) - xcache.slot_offset(vs) < lay.blob_bytes(layer) ||
                            cudaMemcpy(xcache.device_slot(vs), xcache.device_slot((int32_t) kvg.lo),
                                       (size_t) lay.blob_bytes(layer), cudaMemcpyDeviceToDevice) != cudaSuccess)
                            vi = -1;
                        else {
                            cold.pop_back();
                            host_res[(size_t) oi] = vs;
                            host_res[(size_t) vi] = strata::core::kNotResident;
                            ++moved;
                        }
                    }
                    if (vi < 0) host_res[(size_t) oi] = strata::core::kNotResident;
                    ++kvg.evicted;
                }
            }
            // a device-to-device cudaMemcpy does not wait for the copy: the moves still read the slots given up, and a
            // chunk unmapped under a copy faults it (the error then sticks to whatever runs next)
            if (gave > 0 && cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "strata: moving experts for the K/V failed: %s\n", cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            {
                const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.lo) + G - 1) / G);
                const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
                for (int64_t c = c0; c < c1; ++c)
                    if (r.mapped(c))
                        if (const strata::core::VmmChunk h = r.unmap(c)) kvg.spare.push_back(h);
            }
            if (gave > 0 &&
                cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fprintf(stderr, "strata: the residency table upload failed: %s\n", cudaGetErrorString(cudaGetLastError()));
                return false;
            }
        }
        int64_t fresh = 0;
        auto grow_take = [&]() -> strata::core::VmmChunk {
            if (kvg.spare.empty()) { ++fresh; return 0; }   // the cache is at its floor: new memory
            const strata::core::VmmChunk h = kvg.spare.back();
            kvg.spare.pop_back();
            return h;
        };
        bool ok = strata::core::qsa_kv_elastic_grow(target, grow_take);
        // STRATA_PARK_VRAM_MIB: the parked conversations' VRAM copies of their K/V give way to the K/V itself
        if (!ok && strata::core::conversation_park_vram_release_all() > 0) {
            (void) cudaGetLastError();
            ok = strata::core::qsa_kv_elastic_grow(target, grow_take);
        }
        kvg.fresh += fresh;
        kvg.cells = strata::core::qsa_kv_elastic_cells();
        ++kvg.grows;
        std::fprintf(stderr, "strata: K/V grown to %lld cells (%.2f GiB); the expert cache gave %lld slots for it, "
                             "%lld hotter experts moved to colder ones' slots (%lld of %lld slots hold experts)%s\n",
                     (long long) kvg.cells, (double) strata::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                     (long long) gave, (long long) moved, (long long) (kvg.lo + (xcache.slots() - kvg.top)),
                     (long long) xcache.slots(),
                     fresh > 0 ? " - and new VRAM, the cache being at its floor" : "");
        if (!ok)
            std::fprintf(stderr, "strata: the K/V could not grow to %lld cells (%s)\n", (long long) target,
                         cudaGetErrorString(cudaGetLastError()));
        return ok;
}

bool KvGrowTrim(ElasticKvCtx& ctx, int64_t cells, int64_t hold) {
    auto& kvg = ctx.kvg;
    const auto& g = ctx.g;
    auto& xcache = ctx.xcache;
    auto& d_res = ctx.d_res;
    auto& host_res = ctx.host_res;
    auto& srcp = ctx.srcp;
    const auto& profile = ctx.profile;
    auto& res_put = ctx.res_put;
        if (!kvg.on || !kvg.from_cache) return true;   // new VRAM only: nothing to hand back to the cache
        // #1128: a parked conversation comes back through kvg_ensure's grow, so a K/V that fell to a short request's
        // size is grown again (its experts shuffled again) after every short request in between: the K/V keeps the
        // longest parked conversation's cells while it is parked
        const int64_t want = std::max<int64_t>(cells, hold);
        const int64_t target = std::max<int64_t>(kvg.step, (want + kvg.step - 1) / kvg.step * kvg.step);
        if (kvg.cells < target + 2 * kvg.step || kvg.lo >= kvg.top) return true;
        strata::core::qsa_kv_elastic_shrink(target, [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); });
        kvg.cells = strata::core::qsa_kv_elastic_cells();
        strata::core::VmmRange& r = *xcache.vmm_range();
        const uint64_t G = strata::core::vmm_granularity();
        const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
        {   // one run from the lowest unmapped chunk, as long as the chunks handed back last (one access call)
            const int64_t c0 = (int64_t) (xcache.slot_offset(kvg.lo) / G);
            int64_t cend = c0, need = (int64_t) kvg.spare.size();
            while (cend < c1 && need > 0) need -= r.mapped(cend++) ? 0 : 1;
            if (!r.map_range(c0, cend, [&]() -> strata::core::VmmChunk {
                    if (kvg.spare.empty()) return 0;
                    const strata::core::VmmChunk h = kvg.spare.back();
                    kvg.spare.pop_back();
                    return h;
                }))
                std::fprintf(stderr, "strata: the expert cache could not take its VRAM back from the K/V\n");
        }
        const int64_t lo0 = kvg.lo;
        while (kvg.lo < kvg.top) {   // a slot whose chunks are all mapped again holds an expert again
            const int64_t a = (int64_t) (xcache.slot_offset(kvg.lo) / G);
            const int64_t b = (int64_t) ((xcache.slot_offset(kvg.lo + 1) + G - 1) / G);
            bool all = true;
            for (int64_t c = a; c < b && all; ++c) all = r.mapped(c);
            if (!all) break;
            ++kvg.lo;
        }
        // the refills on one stream and one sync (a blocking copy each was a driver round trip per expert)
        const auto& lay = strata::kernels::cpu::expert_layout();
        std::vector<std::pair<size_t, int32_t>> filled;   // (residency index, slot), resident once the copies landed
        size_t pi = 0;
        for (int64_t s = lo0; s < kvg.lo; ++s) {
            const uint64_t room = xcache.slot_offset(s + 1) - xcache.slot_offset(s);
            for (; pi < profile.size(); ++pi) {
                const int32_t l = profile[pi].first, e = profile[pi].second;
                const size_t i = (size_t) l * (size_t) g.n_expert + (size_t) e;
                if (host_res[i] >= 0 || lay.blob_bytes(l) > room) continue;
                const uint8_t* b = srcp->blob_stable(l, e);
                if (b == nullptr) continue;
                nib::guard_raw(l, "the elastic K/V's refill (kvg_trim)");
                cudaMemcpyAsync(xcache.device_slot((int32_t) s), b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice,
                                nullptr);
                filled.emplace_back(i, (int32_t) s);
                ++pi;
                break;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "strata: refilling the expert cache failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        for (const auto& [i, s] : filled) host_res[i] = s;
        kvg.refilled += (int64_t) filled.size();
        // res_put waits for its copy: the next reader can be a verify window (a non-blocking stream) right away
        if (res_put(d_res) != cudaSuccess) return false;
        for (const strata::core::VmmChunk h : kvg.spare) strata::core::vmm_chunk_free(h);   // new ones, if any
        kvg.spare.clear();
        ++kvg.trims;
        std::fprintf(stderr, "strata: K/V trimmed to %lld cells; %lld slots back to the expert cache, refilled from "
                             "the profile\n", (long long) kvg.cells, (long long) (kvg.lo - lo0));
        return true;
}

}  // namespace strata::program::serve::runtime
