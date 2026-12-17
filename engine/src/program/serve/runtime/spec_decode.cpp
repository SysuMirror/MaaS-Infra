// src/program/serve/runtime/spec_decode.cpp - pipelined MTP/DFlash2 verdict step (extracted from generate.cpp).
#include "strata/program/serve/runtime/spec_decode.hpp"

#include "strata/core/dflash2.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/on_device.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

namespace strata::program::serve::runtime {

bool PmtpVerdict(PmtpVerdictCtx& ctx, PGroup& G, strata::core::Verifier& vk, const int32_t* outb) {
    const strata::program::Options& o = ctx.o;
    const strata::core::ModelGeometry& g = ctx.g;
    auto& bs = ctx.bs;
    auto& slot_mtp = ctx.slot_mtp;
    auto& slot_df2 = ctx.slot_df2;
    auto& pdf2_sfx = ctx.pdf2_sfx;
    auto& pm_drafting = ctx.pm_drafting;
    auto& pm_copied = ctx.pm_copied;
    auto& bt_accepted = ctx.bt_accepted;
    auto& bt_tokens = ctx.bt_tokens;
    auto& bt_rows = ctx.bt_rows;
    auto& pipe_rows = ctx.pipe_rows;
    auto& nan_flush = ctx.nan_flush;
    auto& err = ctx.err;
    auto& ver = ctx.ver;
    const int n_pipe = ctx.n_pipe;
    const bool pdf2 = ctx.pdf2;
    const bool pdf2_sfx_on = ctx.pdf2_sfx_on;
    const int pdf2_rpg = ctx.pdf2_rpg;
    const int GS = ctx.GS;
    const int pm_drafts = ctx.pm_drafts;
    (void) n_pipe; (void) pdf2; (void) pdf2_sfx_on; (void) pdf2_rpg; (void) GS; (void) pm_drafts;
                auto is_eos = [&](int32_t y) {
                    return std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
                };
                // each slot of the group owns a contiguous block of the window's rows: its token, then its own proposals
                struct Blk { int b = 0, f = 0, n = 0, keep = 1; };
                std::vector<Blk> blks;
                std::vector<int> keep(bs.size(), 1);
                for (int t = 0; t < G.S;) {
                    const int b = G.rows[t];
                    const int f = t;
                    while (t < G.S && G.rows[t] == b) ++t;
                    BSlot& sl = bs[(size_t) b];
                    // proposal j stands when the target picked it after the row before it (and every earlier one stood); the
                    // group was started only with proposals there is room to emit
                    Blk blk;
                    blk.b = b;
                    blk.f = f;
                    blk.n = t - f;
                    while (blk.keep < blk.n && !sl.stop && outb[f + blk.keep - 1] == G.tok[f + blk.keep] &&
                           !is_eos(outb[f + blk.keep - 1]))
                        ++blk.keep;
                    keep[(size_t) b] = blk.keep;
                    bt_accepted += blk.keep - 1;
                    bt_tokens += blk.n - 1;   // (proposals checked)
                    sl.mtp_kept += blk.keep - 1;   // [SSE 2026-12-02] per-slot MTP observability
                    sl.mtp_checked += blk.n - 1;
                    blks.push_back(blk);
                }
                for (int k = 0; k < n_pipe; ++k)
                    if (!ctx.stage_verifier(k).batch_commit_rows(G.rows, G.S, G.hbase, keep.data(), G.tok, G.pos, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        return false;
                    }
                // #879: a row with non-finite logits: the slot that owns it ends, nothing of it is emitted
                for (int t = 0; t < G.S; ++t)
                    if (vk.nonfinite_in(t)) {
                        const int b = G.rows[t];
                        BSlot& sl = bs[(size_t) b];
                        std::fprintf(stderr, "strata batch: non-finite logits (#879) in slot %d at position %lld: it ends (BDONE "
                                             "nonfinite) and the next request reads its prompt from token 0\n", b, (long long) sl.p);
                        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                        std::printf("BDONE %d %lld nonfinite %.1f\n", b, (long long) sl.produced, ms);
                        sl.active = false;
                        sl.cached = false;
                        sl.draft_ready = false;
                        sl.checks.clear();
                        nan_flush = true;
                    }
                for (const Blk& blk : blks) {
                    BSlot& sl = bs[(size_t) blk.b];
                    if (!sl.active) continue;   // it ended above (non-finite logits) or before this window
                    for (int j = 0; j < blk.keep; ++j) {
                        const int32_t y = outb[blk.f + j];
                        std::printf("BT %d %d\n", blk.b, (int) y);
                        ++sl.produced;
                        ++bt_rows;
                        ++pipe_rows;
                        strata::core::slot_hold_emitted(sl.hold, (int64_t) y);
                        const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                        : strata::core::slot_hold_reached(sl.hold, sl.produced, sl.max_new) ? "hold"
                                        : sl.p + 2 > o.max_context ? "length" : nullptr;
                        sl.ids.push_back(G.tok[blk.f + j]);
                        if (fin != nullptr) {
                            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                            std::printf("BDONE %d %lld %s %.1f\n", blk.b, (long long) sl.produced, fin, ms);
                            sl.active = false;
                            sl.draft_ready = false;
                            // a cache again (#857), as on the pipelined path without drafts: final once its commits have run
                            // (pmtp_settle, before anything reads the slot's sessions)
                            sl.cached = o.prompt_cache > 0 && !sl.img && !sl.tainted;
                            ctx.free_idle_slot(blk.b);   // [SSE idle-release] opt-in: park + return pool blocks
                            break;
                        }
                        sl.x = y;
                        sl.p += 1;
                    }
                }
                // the next proposal: each slot's drafter catches up on ITS OWN rows of this window and drafts from the last
                // kept one, as a chain on its own stream (pmtp_poll_draft collects it before the group's next window).  The
                // rows - the last stage's final residuals - are copied on THAT stage's stream, so its next window, which
                // rewrites them, runs after the copy; the chain waits for the copy.
                const size_t stride = (size_t) g.hc * (size_t) g.n_embd;
    #if defined(STRATA_HAVE_DFLASH2)
                if (pdf2) {
                    for (const Blk& blk : blks) {
                        BSlot& sl = bs[(size_t) blk.b];
                        auto& d = *slot_df2[(size_t) blk.b];
                        d.note_rows(G.tok + blk.f, blk.keep, G.pos[blk.f]);
                        sl.draft_ready = false;
                        if (!sl.active) {
                            if (!d.catch_up(G.pos[blk.f], err) ||
                                !ver.gather_taps(d.landing(), d.device(), blk.f, blk.keep, 0, d.stream(), err) ||
                                !d.context(d.landing(), blk.keep, G.pos[blk.f], err)) {
                                std::printf("ERR piped DFlash2 finish slot %d: %s\n", blk.b, err.c_str());
                                return false;
                            }
                            d.clear_deferred();
                        } else {
                            if (d.has_deferred() && !d.catch_up(G.pos[blk.f], err)) {
                                std::printf("ERR piped DFlash2 catch_up slot %d: %s\n", blk.b, err.c_str());
                                return false;
                            }
                            d.clear_deferred();
                            bool used_sfx = false;
                            if (pdf2_sfx_on && (size_t) blk.b < pdf2_sfx.size()) {
                                auto& sfx = *pdf2_sfx[(size_t) blk.b];
                                const size_t n_id = sl.ids.size();
                                if (sfx.size() > n_id || (sfx.size() >= 3 && sfx.history()[sfx.size() - 1] != sl.ids[sfx.size() - 1]))
                                    sfx.reset();
                                if (sfx.size() < n_id)
                                    sfx.append(sl.ids.data() + sfx.size(), n_id - sfx.size());
                                int32_t sfx_tok[strata::core::Dflash2Drafter::kDrafts];
                                const int32_t last_tok = outb[blk.f + blk.keep - 1];
                                const int n_sfx = sfx.propose_after(&last_tok, 1, (int) strata::core::Dflash2Drafter::kDrafts, sfx_tok);
                                const int fixed_want = std::min<int>((int) strata::core::Dflash2Drafter::kDrafts,
                                                                     std::max(1, pdf2_rpg / std::max(1, GS) - 1));
                                if (n_sfx >= fixed_want && n_sfx >= 3 && sfx.last_match() >= 4) {
                                    if (!ver.gather_taps(d.landing(), d.device(), blk.f, blk.keep, 0, d.stream(), err) ||
                                        !d.context_async(d.landing(), blk.keep, G.pos[blk.f], err)) {
                                        std::printf("ERR piped DFlash2 suffix context slot %d: %s\n", blk.b, err.c_str());
                                        return false;
                                    }
                                    sl.n_drafts = (int) std::min<size_t>((size_t) n_sfx, sl.draft.size());
                                    for (int j = 0; j < sl.n_drafts; ++j) { sl.draft[(size_t) j] = sfx_tok[j]; sl.dprob[(size_t) j] = 1.0f; }
                                    sl.draft_ready = true;
                                    used_sfx = true;
                                }
                            }
                            if (!used_sfx) {
                                if (!ver.gather_taps(d.landing(), d.device(), blk.f, blk.keep, 0, d.stream(), err) ||
                                    !d.draft_launch(d.landing(), blk.keep, G.pos[blk.f], outb[blk.f + blk.keep - 1], err)) {
                                    std::printf("ERR piped DFlash2 launch slot %d: %s\n", blk.b, err.c_str());
                                    return false;
                                }
                                pm_drafting[(size_t) blk.b] = 1;
                            }
                        }
                    }
                    return true;
                }
    #endif
                for (const Blk& blk : blks) {
                    BSlot& sl = bs[(size_t) blk.b];
                    if (!sl.active) continue;   // it ended: no more drafts for it
                    const strata::core::OnDevice on_slot_mtp(slot_mtp[(size_t) blk.b]->device());
                    sl.draft_ready = false;
                    const float* src = vk.final_R_all() + (size_t) blk.f * stride;
                    if (cudaMemcpyAsync(ctx.slot_mtp_row(blk.b), src, (size_t) blk.n * stride * sizeof(float),
                                        cudaMemcpyDeviceToDevice, vk.stream()) != cudaSuccess ||
                        cudaEventRecord(pm_copied[(size_t) blk.b], vk.stream()) != cudaSuccess ||
                        cudaStreamWaitEvent(slot_mtp[(size_t) blk.b]->stream(), pm_copied[(size_t) blk.b], 0) != cudaSuccess ||
                        !slot_mtp[(size_t) blk.b]->chain_launch(blk.n, outb + blk.f, G.pos[blk.f], blk.keep - 1, nullptr, 0,
                                                                pm_drafts, 0, err)) {
                        std::printf("ERR batch MTP slot %d: %s\n", blk.b,
                                    err.empty() ? "the proposal's chain did not start" : err.c_str());
                        return false;
                    }
                    pm_drafting[(size_t) blk.b] = 1;
                }
                return true;
}


int PmtpPollDraft(PmtpPollDraftCtx& ctx, int b, bool wait) {
    const strata::program::Options& o = ctx.o;
    auto& bs = ctx.bs;
    auto& slot_mtp = ctx.slot_mtp;
    auto& slot_df2 = ctx.slot_df2;
    auto& pm_drafting = ctx.pm_drafting;
    auto& err = ctx.err;
    const bool pdf2 = ctx.pdf2;
    const int pm_drafts = ctx.pm_drafts;
                if (!pm_drafting[(size_t) b]) return 1;
    #if defined(STRATA_HAVE_DFLASH2)
                if (pdf2) {
                    auto& d = *slot_df2[(size_t) b];
                    if (!wait) {
                        const strata::core::OnDevice on_d(d.device());
                        const cudaError_t q = cudaStreamQuery(d.stream());
                        if (q == cudaErrorNotReady) return 0;
                    }
                    int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                    float pp[strata::core::Dflash2Drafter::kDrafts];
                    if (!d.draft_finish(dd, pp, err)) {
                        std::printf("ERR piped DFlash2 slot %d: %s\n", b, err.c_str());
                        return -1;
                    }
                    pm_drafting[(size_t) b] = 0;
                    BSlot& sl = bs[(size_t) b];
                    sl.n_drafts = (int) std::min<size_t>((size_t) strata::core::Dflash2Drafter::kDrafts, sl.draft.size());
                    for (int j = 0; j < sl.n_drafts; ++j) { sl.draft[(size_t) j] = dd[j]; sl.dprob[(size_t) j] = pp[j]; }
                    sl.draft_ready = true;
                    return 1;
                }
    #endif
                for (;;) {
                    const int r = slot_mtp[(size_t) b]->chain_poll(err);
                    if (r < 0) { std::printf("ERR batch MTP slot %d: %s\n", b, err.c_str()); return -1; }
                    if (r == 1) break;
                    if (!wait) return 0;
                }
                pm_drafting[(size_t) b] = 0;
                // the first proposal always; another while the draft layer was at least --spec-min-p sure of the one before
                // (the solo path's rule, MtpDrafter::draft)
                BSlot& sl = bs[(size_t) b];
                const int32_t* tok = slot_mtp[(size_t) b]->chain_tok();
                const float* prob = slot_mtp[(size_t) b]->chain_prob();
                sl.n_drafts = 1;
                sl.draft[0] = tok[0];
                while (sl.n_drafts < pm_drafts && prob[sl.n_drafts - 1] >= (float) o.spec_min_p) {
                    sl.draft[(size_t) sl.n_drafts] = tok[sl.n_drafts];
                    ++sl.n_drafts;
                }
                sl.draft_ready = true;
                return 1;
}

bool PmtpSettle(PmtpSettleCtx& ctx) {
    auto& bs = ctx.bs;
    const int n_pipe = ctx.n_pipe;
    const bool pspec = ctx.pspec;
                if (!pspec) return true;
                for (int b = 0; b < (int) bs.size(); ++b)   // (a chain in flight would refuse the drafter's next use)
                    if (ctx.poll_draft(b, true) < 0) return false;
                for (int k = 0; k < n_pipe; ++k) {
                    strata::core::Verifier& vk = ctx.stage_verifier(k);
                    const strata::core::OnDevice on_k(vk.device());
                    if (cudaStreamSynchronize(vk.stream()) != cudaSuccess) {
                        std::printf("ERR a pipelined commit failed on stage %d\n", k + 1);
                        return false;
                    }
                }
                return true;
}

}  // namespace strata::program::serve::runtime
