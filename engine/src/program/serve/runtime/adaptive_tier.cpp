// src/program/serve/runtime/adaptive_tier.cpp - serve path's asynchronous adaptive expert tier.
// [SSE deep-decouple 2026-12-10] bodies moved VERBATIM from engine_main's a_* lambdas (zero semantic change).
#include "strata/program/serve/runtime/adaptive_tier.hpp"
#include "strata/program/serve/runtime/pure_helpers.hpp"
#include "strata/core/device.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <utility>

namespace strata::program::serve::runtime {

namespace nib = strata::core::nibble;

AdaptiveTier::AdaptiveTier(AdaptiveCtx ctx)
    : a_arena(ctx.srcp == &ctx.arena_src),
      a_cap(a_arena ? ctx.o.adapt_swaps : std::min<int64_t>(ctx.o.adapt_swaps, 96)),
      a_inline(a_arena && a_env("STRATA_ADAPT_PICK_INLINE", 1) != 0),
      a_wait(a_arena && a_env("STRATA_ADAPT_ASYNC_WAIT", 1) != 0),
      a_batch(a_arena ? (size_t) std::max(0, a_env("STRATA_ADAPT_ASYNC_BATCH", 0)) : 0),
      a_self(ctx.o.adapt_async_self && !ctx.o.adapt_async && a_arena && !ctx.drive.d.usage.empty()),
      ctx_(std::move(ctx)) {
    if ((ctx_.o.adapt_async || a_self) && !ctx_.drive.d.usage.empty() &&
        ((ctx_.src.complement_ready() && ctx_.src.exchange_capacity() >= 2 * a_cap) || a_arena)) {
        ahomes.push_back({&ctx_.xcache, ctx_.adapt_stream, ctx_.adapt_ev, 0, false});
        for (auto& st : ctx_.stages) ahomes.push_back({&st->cache, st->adapt_stream, st->adapt_ev, st->dev, false});
        if (ctx_.o.adapt_async) {
            ajob = std::make_unique<strata::program::JobThread>();
            std::fprintf(stderr, "strata serve: adaptive tier asynchronous (--adapt-async 1): up to %lld swaps per round, "
                                 "a round every %d windows%s\n", (long long) a_cap, ctx_.o.adapt_every,
                         a_arena ? " (arena: copy-in only)" : "");
        } else {
            std::fprintf(stderr, "strata serve: adaptive tier: blocking, and the asynchronous tier is tried once the session "
                                 "shows the swaps hold the windows up (--adapt-async 0 or STRATA_ADAPT_ASYNC=0: never)\n");
        }
    }
    if (a_self && !ahomes.empty()) asw.arm();
    a_back_due.assign(ahomes.size(), 0);
    a_in_due.assign(ahomes.size(), 0);
    a_ram_due.assign(ahomes.size(), 0);
    a_gap_seq.assign(ahomes.size(), 0);
    a_ram_mark.assign(ahomes.size(), 0);
}

void AdaptiveTier::mark(AHome& h) {
    const strata::core::OnDevice on(h.dev);
    if (cudaEventRecord(h.ev, h.stream) != cudaSuccess) a_err = true;
    (void) cudaStreamQuery(h.stream);
    h.used = true;
}

void AdaptiveTier::pick() {
    struct C { float gain; int32_t layer, in, out; };
    std::vector<C> all;
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < ctx_.g.n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = a_usage.data() + l * ctx_.g.n_expert;
        const int32_t* r = a_res.data() + l * ctx_.g.n_expert;
        for (int32_t e = 0; e < (int32_t) ctx_.g.n_expert; ++e) {
            if (r[e] < 0) { if (u[e] >= 2.0f && !ctx_.helper_holds(l, e)) cand.emplace_back(u[e], e); }
            else vict.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + ctx_.o.adapt_min_gain) break;
            all.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    std::sort(all.begin(), all.end(), [](const C& a, const C& b) { return a.gain > b.gain; });
    aswaps.clear();
    for (const C& c : all) {
        if ((int64_t) aswaps.size() >= a_cap) break;
        const int32_t slot = a_res[(size_t) c.layer * ctx_.g.n_expert + c.out];
        if (slot < 0) continue;
        const bool x = !a_arena && ctx_.src.has_resident(c.layer, c.in) && !ctx_.src.has_resident(c.layer, c.out);
        aswaps.push_back({c.layer, c.in, c.out, slot, ctx_.multi_gpu ? ctx_.stage_of(c.layer) : 0, (int64_t) aswaps.size(), x,
                          nullptr});
    }
}

void AdaptiveTier::back(int hi) {
    AHome& h = ahomes[(size_t) hi];
    bool any = false;
    {
        const strata::core::OnDevice on(h.dev);
        for (const ASwap& w : aswaps) {
            if (w.home != hi || !w.exchange) continue;
            nib::guard_raw(w.layer, "the async adaptive tier's copy back (a_back)");
            if (const cudaError_t e = cudaMemcpyAsync(ctx_.src.exchange_buffer(w.j, w.layer), h.cache->device_slot(w.slot),
                                                      (size_t) strata::kernels::cpu::expert_layout().blob_bytes(w.layer),
                                                      cudaMemcpyDeviceToHost, h.stream); e != cudaSuccess) {
                std::fprintf(stderr, "strata serve: adaptive tier: copy back of layer %d slot %d (CUDA%d) failed: %s\n",
                             (int) w.layer, (int) w.slot, h.dev, cudaGetErrorString(e));
                a_err = true;
            }
            any = true;
        }
    }
    if (any) mark(h);
}

const uint8_t* AdaptiveTier::from(const ASwap& w) {
    if (a_arena) {
        const uint8_t* b = ctx_.arena_src.blob_at(w.layer, w.in);
        if (b == nullptr) {
            std::fprintf(stderr, "strata serve: adaptive tier: layer %d expert %d is not in the arena\n",
                         (int) w.layer, (int) w.in);
            a_err = true;
        }
        return b;
    }
    if (ctx_.src.pinned(w.layer, w.in))
        if (const uint8_t* b = ctx_.src.resident_blob(w.layer, w.in)) return b;
    uint8_t* bb = ctx_.src.exchange_buffer(a_cap + w.j);
    if (bb == nullptr || !ctx_.src.copy_blob(w.layer, w.in, bb)) {
        std::fprintf(stderr, "strata serve: adaptive tier: layer %d expert %d could not be read\n", (int) w.layer,
                     (int) w.in);
        a_err = true;
        return nullptr;
    }
    return bb;
}

void AdaptiveTier::in_one(const ASwap& w, const uint8_t* b) {
    AHome& h = ahomes[(size_t) w.home];
    const strata::core::OnDevice on(h.dev);
    nib::guard_raw(w.layer, "the async adaptive tier's copy in (a_in_one)");
    if (const cudaError_t e = cudaMemcpyAsync(h.cache->device_slot(w.slot), b,
                                              (size_t) strata::kernels::cpu::expert_layout().blob_bytes(w.layer),
                                              cudaMemcpyHostToDevice, h.stream); e != cudaSuccess) {
        std::fprintf(stderr, "strata serve: adaptive tier: copy of layer %d into slot %d (CUDA%d) failed: %s\n",
                     (int) w.layer, (int) w.slot, h.dev, cudaGetErrorString(e));
        a_err = true;
    }
}

void AdaptiveTier::choose() {
    pick();
    for (AHome& h : ahomes) h.used = false;
    for (size_t hi = 0; hi < ahomes.size(); ++hi) back((int) hi);
}

void AdaptiveTier::copy_in() {
    std::vector<uint8_t> used(ahomes.size(), 0);
    for (size_t i = a_rng.lo; i < a_rng.hi; ++i) {
        const ASwap& w = aswaps[i];
        if (const uint8_t* b = from(w)) {
            in_one(w, b);
            used[(size_t) w.home] = 1;
        }
    }
    for (size_t hi = 0; hi < ahomes.size(); ++hi)
        if (used[hi]) mark(ahomes[hi]);
}

void AdaptiveTier::post_batch() {
    a_rng.next_batch(aswaps.size(), a_batch);
    ajob->post([this] { copy_in(); });
}

void AdaptiveTier::stage_in() {
    for (ASwap& w : aswaps) w.from = from(w);
}

void AdaptiveTier::in(int hi) {
    bool any = false;
    for (const ASwap& w : aswaps)
        if (w.home == hi && w.from != nullptr) {
            in_one(w, w.from);
            any = true;
        }
    if (any) mark(ahomes[(size_t) hi]);
}

bool AdaptiveTier::ready(bool wait) {
    if (wait) ajob->wait();
    else if (!ajob->idle()) return false;
    for (AHome& h : ahomes)
        if (h.used) {
            const strata::core::OnDevice on(h.dev);
            if (wait) { if (cudaEventSynchronize(h.ev) != cudaSuccess) a_err = true; }
            else if (const cudaError_t q = cudaEventQuery(h.ev); q == cudaErrorNotReady) return false;
            else if (q != cudaSuccess) a_err = true;
        }
    return true;
}

void AdaptiveTier::gap(int st) {
    if (!a_pl_idle || st < 0 || st >= (int) ahomes.size() || !a_pl_idle(st)) return;
    ++a_gap_seq[(size_t) st];
    if (a_back_due[(size_t) st]) {
        a_back_due[(size_t) st] = 0;
        back(st);
    }
    if (a_in_due[(size_t) st] && ajob->idle()) {
        a_in_due[(size_t) st] = 0;
        in(st);
    }
}

void AdaptiveTier::picked() {
    for (AHome& h : ahomes) h.used = false;
    for (const ASwap& w : aswaps)
        if (w.exchange) a_back_due[(size_t) w.home] = 1;
    astate = AState::CopyBack;
    for (int st = 0; st < (int) ahomes.size(); ++st) gap(st);
}

bool AdaptiveTier::tick(bool drain, bool count) {
    if (!ajob) return true;
    if (!drain && count) ++a_win;
    const bool pl = (bool) a_pl_idle;
    if (pl)
        for (int st = 0; st < (int) ahomes.size(); ++st) gap(st);
    for (;;) {
        if (a_err.load()) return false;
        switch (astate) {
        case AState::Idle:
            if (drain || a_win - a_last < (int64_t) ctx_.o.adapt_every) return true;
            a_last = a_win;
            ++a_rounds;
            a_t0 = Clock::now();
            a_usage = ctx_.drive.d.usage;
            a_res = ctx_.host_res;
            for (size_t i = 0; i < ctx_.heat.size(); ++i) ctx_.heat[i] += (double) ctx_.drive.d.usage[i];
            for (float& v : ctx_.drive.d.usage) v *= ctx_.o.adapt_decay;
            if (a_inline) {
                const Clock::time_point tp0 = Clock::now();
                pick();
                a_pick_ms += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                for (AHome& h : ahomes) h.used = false;
                astate = AState::CopyBack;
                continue;
            }
            if (pl) {
                ajob->post([this] { pick(); });
                astate = AState::Pick;
            } else {
                ajob->post([this] { choose(); });
                astate = AState::CopyBack;
            }
            return true;
        case AState::Pick:
            if (!ajob->idle()) {
                if (!drain) return true;
                ajob->wait();
            }
            picked();
            continue;
        case AState::CopyBack: {
            if (a_due(a_back_due)) return true;
            if (!ready(drain)) return true;
            if (a_err.load()) return false;
            size_t k = 0;
            for (size_t i = 0; i < aswaps.size(); ++i) {
                const ASwap w = aswaps[i];
                const size_t out = (size_t) w.layer * ctx_.g.n_expert + w.out;
                if (ctx_.host_res[out] != w.slot) continue;
                if (w.exchange && !ctx_.src.stage_exchange(w.layer, w.in, w.out, w.j)) {
                    std::fprintf(stderr, "strata serve: adaptive tier: stage_exchange refused layer %d in %d out %d\n",
                                 (int) w.layer, (int) w.in, (int) w.out);
                    return false;
                }
                ctx_.host_res[out] = strata::core::kNotResident;
                ctx_.srcp->prefetch(w.layer, w.out);
                aswaps[k++] = w;
            }
            aswaps.resize(k);
            if (aswaps.empty()) {
                a_ms += std::chrono::duration<double, std::milli>(Clock::now() - a_t0).count();
                astate = AState::Idle;
                continue;
            }
            for (AHome& h : ahomes) h.used = false;
            if (pl) {
                a_res_dirty = true;
                for (const ASwap& w : aswaps) a_in_due[(size_t) w.home] = 1;
                a_rng.whole_round(aswaps.size());
                ajob->post([this] { stage_in(); });
            } else {
                ctx_.res_upload();
                a_rng.clear();
                post_batch();
            }
            astate = AState::SwapIn;
            if (!drain) return true;
            continue;
        }
        case AState::SwapIn:
            if (a_due(a_in_due)) return true;
            if (!ready(drain || a_wait)) return true;
            if (a_err.load()) return false;
            for (size_t i = a_rng.landed_begin(pl); i < a_rng.landed_end(pl, aswaps.size()); ++i) {
                const ASwap& w = aswaps[i];
                ctx_.host_res[(size_t) w.layer * ctx_.g.n_expert + w.in] = w.slot;
                ctx_.srcp->release(w.layer, w.in);
            }
            if (pl) a_res_dirty = true;
            else ctx_.res_upload();
            a_swapped += (int64_t) (a_rng.landed_end(pl, aswaps.size()) - a_rng.landed_begin(pl));
            if (!pl && a_rng.more(aswaps.size())) {
                for (AHome& h : ahomes) h.used = false;
                post_batch();
                if (!drain) return true;
                continue;
            }
            if (pl)
                for (const ASwap& w : aswaps)
                    if (w.exchange) {
                        a_ram_due[(size_t) w.home] = 1;
                        a_ram_mark[(size_t) w.home] = a_gap_seq[(size_t) w.home];
                    }
            astate = AState::RamFence;
            continue;
        case AState::RamFence:
            if (a_arena) {
                astate = AState::Commit;
                continue;
            }
            if (pl)
                for (size_t hi = 0; hi < ahomes.size(); ++hi)
                    if (a_ram_due[hi] && a_gap_seq[hi] <= a_ram_mark[hi]) return true;
            std::fill(a_ram_due.begin(), a_ram_due.end(), (uint8_t) 0);
            astate = AState::Commit;
            if (ctx_.src.exchange_rotation()) continue;
            ajob->post([this] { ctx_.src.commit_copies(); });
            if (!drain) return true;
            continue;
        case AState::Commit:
            if (!ready(drain)) return true;
            if (a_err.load()) return false;
            if (!a_arena) ctx_.src.commit_flip();
            a_ms += std::chrono::duration<double, std::milli>(Clock::now() - a_t0).count();
            aswaps.clear();
            astate = AState::Idle;
            continue;
        }
    }
}

void AdaptiveTier::quiesce() {
    cudaDeviceSynchronize();
    ctx_.apply_pending(true);
    if (!tick(true)) {
        a_err = true;
        if (ajob) ajob->wait();
        cudaDeviceSynchronize();
    }
}

void AdaptiveTier::pl_settle() {
    if (!ajob || !a_pl_idle) return;
    ajob->wait();
    bool idle = true;
    for (int st = 0; st < (int) ahomes.size(); ++st) idle = idle && a_pl_idle(st);
    if (idle) {
        if (astate == AState::Pick) picked();
        for (int st = 0; st < (int) ahomes.size(); ++st) gap(st);
        if (a_res_dirty) ctx_.res_upload();
    } else {
        std::fprintf(stderr, "strata serve: adaptive tier: a window is still in flight after the pipelined loop\n");
        a_err = true;
    }
    a_pl_idle = nullptr;
    a_res_dirty = false;
}

}  // namespace strata::program::serve::runtime
