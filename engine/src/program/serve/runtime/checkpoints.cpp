// src/program/serve/runtime/checkpoints.cpp - serve conversation checkpoint capture.
//
// [DEC-3 2026-12-16] Extracted verbatim from engine_main's checkpoint_at lambda; all state and
// callbacks enter through CheckpointCtx so the module compiles and is testable independently.
#include "strata/program/serve/runtime/checkpoints.hpp"

#include "strata/core/conversation_cache.hpp"
#include "strata/core/session.hpp"
#include "strata/program/conv_cache.hpp"
#include "strata/program/serve/gpu_stage.hpp"
#include "strata/program/serve_env.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::serve::runtime {

bool CheckpointAt(CheckpointCtx& ctx, int64_t L, std::vector<strata::program::ConvCheckpoint>* parts, bool as_tail) {
    const strata::program::Options& o = ctx.o;
    const strata::core::ModelGeometry& g = ctx.g;
    auto& stages = ctx.stages;
    auto& request_state = ctx.request_state;
    auto& checks = ctx.checks;
    auto& cur = ctx.cur;
    auto& req_imgs = ctx.req_imgs;
    auto& ckpt_pool = ctx.ckpt_pool;
    auto& check_clock = ctx.check_clock;
    auto& tail_ckpt_len = ctx.tail_ckpt_len;
    auto& seg_plan = ctx.seg_plan;
    auto& ck_fresh = ctx.ck_fresh;
    auto& ck_from_pool = ctx.ck_from_pool;
    auto& ckpt_why = ctx.ckpt_why;
    auto& req_times = ctx.req_times;
    auto& ckpt_threads = ctx.ckpt_threads;
    const bool ckpt_trace = ctx.ckpt_trace;
    auto pool_topup = ctx.pool_topup;
    auto imgs_below = ctx.imgs_below;
    auto gpu_sync_ok = ctx.gpu_sync_ok;
    using strata::program::CheckpointPool;
    using strata::program::ConvCheckpoint;
    using strata::program::ImgKey;
    using strata::program::ckpt_threads_env;
    (void) g; (void) request_state; (void) parts; (void) pool_topup; (void) imgs_below; (void) gpu_sync_ok;
            ckpt_why.clear();
            if (o.prompt_cache <= 0 || L < 1) return true;
            for (ConvCheckpoint& c : checks)
                if ((int64_t) c.ids.size() == L) {
                    c.used = ++check_clock;
                    if (!as_tail && L == tail_ckpt_len) tail_ckpt_len = -1;   // a periodic one lands here: a normal item now
                    return true;
                }
            ConvCheckpoint c = parts == nullptr ? ckpt_pool.take() : ConvCheckpoint{};   // (STRATA_CKPT_POOL)
            if (parts == nullptr && ckpt_pool.on()) (c.gdn.empty() ? ck_fresh : ck_from_pool)++;
            if (parts == nullptr) pool_topup();   // the next save finds one ready (between requests only)
            c.ids.assign(cur.begin(), cur.begin() + L);
            c.imgs = imgs_below(req_imgs, L);
            if (parts != nullptr) {
                if (parts->size() != stages.size() + 1) return false;
                c.gdn = std::move((*parts)[0].gdn);
                c.dev_tag = (*parts)[0].dev_tag;
                c.ple = std::move((*parts)[0].ple);
                c.tails = std::move((*parts)[0].tails);
                c.dead = std::move((*parts)[0].dead);
                c.block_pos = std::move((*parts)[0].block_pos);
                for (size_t i = 1; i < parts->size(); ++i) c.stage_parts.push_back(std::move((*parts)[i]));
            } else if (ckpt_pool.on() || ckpt_threads_env()) {
                // STRATA_CKPT_POOL / STRATA_CKPT_THREADS: the parts go into the vectors a pooled checkpoint already has
                // (none resized), with the threads all at once; part k is stage k's session, synchronized first
                const size_t n = stages.size() + 1;
                const bool reused = !c.gdn.empty();   // (a pooled one)
                c.stage_parts.resize(stages.size());
                for (ConvCheckpoint& part : c.stage_parts) part.ids = c.ids;
                std::vector<char> synced(n, 0), saved(n, 0);
                std::vector<std::string> why(n);
                std::vector<double> sync_part(n, 0.0), part_ms(n, 0.0);
                std::vector<std::exception_ptr> thrown(n);   // (a failed allocation: thrown here, as without the threads)
                const std::function<void(size_t)> save_part = [&](size_t k) {
                    try {
                        const std::chrono::steady_clock::time_point p0 = std::chrono::steady_clock::now();
                        const strata::core::OnDevice on(k == 0 ? -1 : stages[k - 1]->dev);
                        const cudaError_t e = cudaDeviceSynchronize();
                        if (e != cudaSuccess) {
                            why[k] = std::string(": the GPU stopped responding before it (") + cudaGetErrorString(e) +
                                     ") - a GPU hang; on Windows the driver is then reset";
                            return;
                        }
                        synced[k] = 1;
                        const std::chrono::steady_clock::time_point p1 = std::chrono::steady_clock::now();
                        saved[k] = checkpoint_save(k == 0 ? c : c.stage_parts[k - 1], k == 0 ? *request_state : stages[k - 1]->ss, g);
                        sync_part[k] = std::chrono::duration<double, std::milli>(p1 - p0).count();
                        part_ms[k] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
                    } catch (...) {
                        thrown[k] = std::current_exception();
                    }
                };
                const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
                if (ckpt_threads_env()) {
                    ckpt_threads.run(n, save_part);
                } else {
                    for (size_t k = 0; k < n; ++k) {
                        save_part(k);
                        if (!synced[k] || !saved[k]) break;
                    }
                }
                for (size_t k = 0; k < n; ++k)
                    if (thrown[k]) std::rethrow_exception(thrown[k]);
                for (size_t k = 0; k < n; ++k) {
                    if (!synced[k]) { ckpt_why = why[k]; return false; }
                    if (!saved[k]) return false;
                }
                if (ckpt_trace) {   // sync: the first stage's (the others' are in their parts' times)
                    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    std::string each;
                    for (size_t k = 0; k < n; ++k) {
                        char b[32];
                        std::snprintf(b, sizeof b, " %.1f", part_ms[k]);
                        each += b;
                    }
                    ++req_times.ckpts;
                    req_times.sync_ms += sync_part[0];
                    req_times.save_ms += wall - sync_part[0];
                    std::fprintf(stderr, "strata trace: checkpoint at %lld: sync %.1f ms, save %.1f ms (%zu stage(s)%s, "
                                         "each%s ms, %s)\n", (long long) L, sync_part[0], wall - sync_part[0], n,
                                 ckpt_threads_env() ? " at once" : "", each.c_str(),
                                 reused ? "into a dropped checkpoint's vectors" : "new vectors");
                }
            } else {
                std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
                auto lap = [&](double& acc) {   // (STRATA_TRACE only)
                    if (!ckpt_trace) return;
                    const std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
                    acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    t0 = t1;
                };
                double sync_ms = 0.0, save_ms = 0.0;
                if (!gpu_sync_ok()) return false;
                lap(sync_ms);
                if (!checkpoint_save(c, *request_state, g)) return false;
                lap(save_ms);
                for (auto& st : stages) {   // a layer split's later stages: their sessions' part
                    const strata::core::OnDevice on(st->dev);
                    ConvCheckpoint part;
                    part.ids = c.ids;
                    if (!gpu_sync_ok()) return false;
                    lap(sync_ms);
                    if (!checkpoint_save(part, st->ss, g)) return false;
                    c.stage_parts.push_back(std::move(part));
                    lap(save_ms);
                }
                if (ckpt_trace) {
                    ++req_times.ckpts;
                    req_times.sync_ms += sync_ms;
                    req_times.save_ms += save_ms;
                    std::fprintf(stderr, "strata trace: checkpoint at %lld: sync %.1f ms, save %.1f ms (%zu stage(s))\n",
                                 (long long) L, sync_ms, save_ms, stages.size() + 1);
                }
            }
            c.used = ++check_clock;
            if (seg_plan.chunk > 0 && L > seg_plan.from && L < seg_plan.to) c.plan = seg_plan;   // inside a planned segment
            if (as_tail) {   // only one tail checkpoint stays alive: the previous request's goes
                const int64_t old_tail = tail_ckpt_len;
                auto old = [&](const ConvCheckpoint& k) { return old_tail >= 0 && (int64_t) k.ids.size() == old_tail; };
                if (ckpt_pool.on())
                    ckpt_pool.erase_if(checks, old);
                else
                    checks.erase(std::remove_if(checks.begin(), checks.end(), old), checks.end());
                tail_ckpt_len = L;
            } else if (L == tail_ckpt_len) {
                tail_ckpt_len = -1;   // the flagged tail was dropped and a normal checkpoint takes its length
            }
            checks.push_back(std::move(c));
            const std::chrono::steady_clock::time_point te0 = std::chrono::steady_clock::now();
            const size_t before_evict = checks.size();
            while ((int) checks.size() > o.prompt_cache) {
                std::vector<uint64_t> stamps;
                std::vector<char> is_tail;
                stamps.reserve(checks.size());
                for (const ConvCheckpoint& k : checks) {
                    stamps.push_back(k.used);
                    is_tail.push_back(tail_ckpt_len >= 0 && (int64_t) k.ids.size() == tail_ckpt_len);
                }
                // the tail checkpoint serves only a branch of the last request: it leaves before a periodic one
                std::unique_ptr<bool[]> tail_flags(new bool[is_tail.size()]);
                for (size_t i = 0; i < is_tail.size(); ++i) tail_flags[i] = is_tail[i] != 0;
                // the pin=N prefix is never the victim (flags only when one is pinned: nothing changes without)
                std::unique_ptr<bool[]> pin_flags;
                for (const ConvCheckpoint& k : checks)
                    if (k.pinned) {
                        pin_flags.reset(new bool[checks.size()]);
                        for (size_t i = 0; i < checks.size(); ++i) pin_flags[i] = checks[i].pinned;
                        break;
                    }
                std::vector<int64_t> lens;
                for (const ConvCheckpoint& k : checks) lens.push_back((int64_t) k.ids.size());
                const size_t victim = o.prompt_cache_spread
                    ? strata::program::conv_cache::spread_victim(lens.data(), stamps.data(), stamps.size(),
                                                                 o.prompt_cache, tail_flags.get(), pin_flags.get())
                    : strata::program::conv_cache::eviction_victim(stamps.data(), stamps.size(), o.prompt_cache,
                                                                   tail_flags.get(), pin_flags.get());
                ckpt_pool.give(std::move(checks[victim]));   // (STRATA_CKPT_POOL; else nothing)
                checks.erase(checks.begin() + (std::ptrdiff_t) victim);
            }
            if (ckpt_trace && checks.size() < before_evict) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
                req_times.evict_ms += ms;
                std::fprintf(stderr, "strata trace: checkpoint at %lld: %zu evicted in %.1f ms\n", (long long) L,
                             before_evict - checks.size(), ms);
            }
            return true;
}

}  // namespace strata::program::serve::runtime
