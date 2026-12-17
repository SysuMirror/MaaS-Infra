// src/program/serve/runtime/prefill_windows.cpp - prompt verify-window reader module.
//
// [DEC-3 2026-12-16] Extracted verbatim from engine_main's read_windows_pl / read_windows lambdas;
// all state enters through PrefillWindowsCtx and log lines are unchanged.
#include "strata/program/serve/runtime/prefill_windows.hpp"

#include "strata/core/on_device.hpp"
#include "strata/core/progress.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace strata::program::serve::runtime {

bool ReadWindowsPipelined(PrefillWindowsCtx& ctx, int64_t a, int64_t b, std::string& e) {
    const strata::program::Options& o = ctx.o;
    const strata::core::ModelGeometry& g = ctx.g;
    const std::vector<int64_t>& cur = ctx.cur;
    strata::core::Verifier& ver = ctx.ver;
    auto PV = ctx.PV;
    auto PSD = ctx.PSD;
    bool* pl_mtp_live = ctx.pl_mtp_live;
    cudaEvent_t* pl_mtp_ev = ctx.pl_mtp_ev;
    const strata::core::PoolMultiFn win_pool_fn = ctx.win_pool_fn;
    void* const win_pool_user = ctx.win_pool_user;
    strata::program::Drive& drive = ctx.drive;
    strata::core::MtpDrafter& mtp = ctx.mtp;
    const bool pipe = ctx.pipe;
    const int64_t n_stages = ctx.n_stages;
    const int pl_pw = ctx.pl_pw;
    const int S = ctx.S;
    const bool use_mtp = ctx.use_mtp;
    const bool use_df2 = ctx.use_df2;
    const bool unified_slots = ctx.unified_slots;
    const bool mtp_first = ctx.mtp_first;
    int64_t& pp_total = ctx.pp_total;
    int64_t& pp_from = ctx.pp_from;
    int64_t& pp_reached = ctx.pp_reached;
    bool& pp_exact = ctx.pp_exact;
    auto& pp_t0 = ctx.pp_t0;
    std::atomic<bool>& stop_req = ctx.stop_req;
    auto pl_prepare = [&](std::string& ce) -> bool { return ctx.pl_prepare(ce); };
    auto pl_drain = [&] { ctx.pl_drain(); };
    auto nonfinite_hit = [&](const strata::core::Verifier& v, const char* what) { return ctx.nonfinite_hit(v, what); };
    using Clock = std::chrono::steady_clock;
    strata::core::progress_at("reading the prompt (pipelined verify windows), from token", a);
    if (!pl_prepare(e)) return false;
    for (int par = 0; par < 2; ++par) PV[0][par]->set_head_sampling(false);   // reaches stage 1 (set_next)
    struct Restore {
        strata::core::Verifier* v[2];
        ~Restore() { v[0]->set_head_sampling(true); v[1]->set_head_sampling(true); }
    } restore{{PV[0][0], PV[0][1]}};
    struct Win { int T; int64_t q; };
    std::vector<Win> wins;
    for (int64_t q = a; q < b;) {
        const int T = (int) std::min<int64_t>(S, b - q);
        wins.push_back({T, q});
        q += T;
    }
    const size_t N = wins.size();
    std::vector<int32_t> w0((size_t) S), w1((size_t) S), nx((size_t) S);
    size_t l0 = 0, f0 = 0, l1 = 0, f1 = 0;   // stage 0 launched / finished, stage 1 launched / finished
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    auto fail = [&](std::string why) -> bool {
        pl_drain();
        e = why.empty() ? std::string("a pipelined prompt window failed") : why;
        return false;
    };
    // The drafter's prefill blocks this thread until its stream is idle (on HIP, MtpDrafter::prefill syncs
    // once per group whatever its `sync` says: prefill_per_group_sync, src/core/mtp.cpp).  With the drafter
    // on the first card (mtp_first) a stage-0 window still in flight spins on that GPU for doorbells only
    // this thread serves, so a prefill called beside it never returns: the prompt read stopped for good at
    // its first window (0.1.56, gfx1201 + gfx1030, --pipeline-windows 2, issue #5147).  Serve stage 0 to its
    // end first; the rest of the read keeps both stages overlapped.  The tokens are unchanged: the same
    // windows, in the same order, only served a little earlier.
    auto serve_stage0_to_end = [&]() -> bool {
        while (f0 < l0) {
            strata::core::Verifier& v0 = *PV[0][f0 & 1];
            if (v0.service(win_pool_fn, PSD[f0 & 1], e) < 0) return false;
            if (v0.done(e)) {
                if (!v0.pl_finish(nullptr, e)) return false;
                ++f0;
            } else if (!e.empty()) return false;
        }
        return true;
    };
    while (f1 < N) {
        if (stop_req.load()) return fail("cancelled");
        // stage 0: up to two windows queued; window K+2 (K's parity) only once stage 1 has finished window
        // K, whose hand-off K+2 overwrites
        while (l0 < N && l0 < f0 + 2 && l0 < f1 + 2) {
            const Win& w = wins[l0];
            for (int t = 0; t < w.T; ++t) w0[(size_t) t] = (int32_t) cur[(size_t) (w.q + t)];
            strata::core::Verifier& v = *PV[0][l0 & 1];
            if (!v.pl_launch(w.T, w0.data(), w.q, e) || !v.pl_commit_async(w.T, e)) return fail(e);
            ++l0;
        }
        if (f0 < l0) {
            strata::core::Verifier& v = *PV[0][f0 & 1];
            if (v.service(win_pool_fn, PSD[f0 & 1], e) < 0) return fail(e);
            if (v.done(e)) {
                if (!v.pl_finish(nullptr, e)) return fail(e);
                ++f0;
            } else if (!e.empty()) return fail(e);
        }
        if (l1 < f0 && l1 == f1) {   // stage 1: the next window, its stage 0 done
            const Win& w = wins[l1];
            for (int t = 0; t < w.T; ++t) w1[(size_t) t] = (int32_t) cur[(size_t) (w.q + t)];
            strata::core::Verifier& v = *PV[1][l1 & 1];
            if (pl_mtp_live[l1 & 1]) {   // the drafter has read this parity's previous rows first
                const strata::core::OnDevice on(mtp.device());
                cudaStreamWaitEvent(v.stream(), pl_mtp_ev[l1 & 1], 0);
            }
            if (!v.pl_launch(w.T, w1.data(), w.q, e) || !v.pl_commit_async(w.T, e)) return fail(e);
            ++l1;
        }
        if (f1 < l1) {
            strata::core::Verifier& v = *PV[1][f1 & 1];
            if (v.service(win_pool_fn, PSD[f1 & 1], e) < 0) return fail(e);
            if (v.done(e)) {
                if (!v.pl_finish(nullptr, e)) return fail(e);
                if (nonfinite_hit(v, "prompt")) return fail("non-finite logits (#879)");
                const Win& w = wins[f1];
                for (int t = 0; t < w.T; ++t) nx[(size_t) t] = (int32_t) cur[(size_t) (w.q + t + 1)];
                // the drafter shares stage 0's card: no stage-0 window may still be in flight when its
                // prefill waits on the host (see serve_stage0_to_end)
                if (mtp_first && !serve_stage0_to_end()) return fail(e);
                if (!mtp.prefill(v.final_R(0), nx.data(), w.T, w.q, e, false)) return fail(e);
                {
                    const strata::core::OnDevice on(mtp.device());
                    cudaEventRecord(pl_mtp_ev[f1 & 1], mtp.stream());
                }
                pl_mtp_live[f1 & 1] = true;
                pp_reached = w.q + w.T;   // #471
                ++f1;
            } else if (!e.empty()) return fail(e);
        }
        if (drive.d.failed) return fail(drive.d.fail ? drive.d.fail : "the expert pool failed");
    }
    pl_drain();   // nothing in flight: both stages' commits and the drafter's rows have landed
    pl_mtp_live[0] = pl_mtp_live[1] = false;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
    std::printf("PP %lld %lld %.0f %.1f\n", (long long) b, (long long) pp_total, ms,
                ms > 0.0 ? 1000.0 * (double) (b - pp_from) / ms : 0.0);
    strata::core::progress_beat();
    std::fflush(stdout);
    return true;
    return true;
}

bool ReadWindows(PrefillWindowsCtx& ctx, int64_t a, int64_t b, std::string& e) {
    const strata::program::Options& o = ctx.o;
    const strata::core::ModelGeometry& g = ctx.g;
    const std::vector<int64_t>& cur = ctx.cur;
    strata::core::Verifier& ver = ctx.ver;
    const strata::core::PoolMultiFn win_pool_fn = ctx.win_pool_fn;
    void* const win_pool_user = ctx.win_pool_user;
    strata::program::Drive& drive = ctx.drive;
    strata::core::MtpDrafter& mtp = ctx.mtp;
    strata::core::Dflash2Drafter* request_df2 = ctx.request_df2;
    const strata::spec::DraftPolicy& policy = ctx.policy;
    std::atomic<bool>& stop_req = ctx.stop_req;
    const bool pipe = ctx.pipe;
    const int64_t n_stages = ctx.n_stages;
    const int pl_pw = ctx.pl_pw;
    const int S = ctx.S;
    const bool use_mtp = ctx.use_mtp;
    const bool use_df2 = ctx.use_df2;
    const bool unified_slots = ctx.unified_slots;
    std::string& err = ctx.err;
    int64_t& pp_total = ctx.pp_total;
    int64_t& pp_from = ctx.pp_from;
    int64_t& pp_reached = ctx.pp_reached;
    bool& pp_exact = ctx.pp_exact;
    auto& pp_t0 = ctx.pp_t0;
    auto graph_fits = [&](int t) -> int { return ctx.graph_fits(t); };
    auto nonfinite_hit = [&](const strata::core::Verifier& v, const char* what) { return ctx.nonfinite_hit(v, what); };
    using Clock = std::chrono::steady_clock;
    // (STRATA_LOGPOS reads every window's logits: the serial loop)
    // the pipelined prompt read stays two-stage (three or more stages read serially; only the decode overlaps)
    if (pipe && n_stages == 2 && pl_pw >= 1 && std::getenv("STRATA_LOGPOS") == nullptr) return ReadWindowsPipelined(ctx, a, b, e);
    strata::core::progress_at("reading the prompt (verify windows), from token", a);   // #217: not "batched"
    // every token is committed and the picks are discarded: no head sampling (see set_head_sampling)
    struct NoHeadSampling {
        strata::core::Verifier& v;
        explicit NoHeadSampling(strata::core::Verifier& x) : v(x) { v.set_head_sampling(false); }
        ~NoHeadSampling() { v.set_head_sampling(true); }
    } no_head_sampling(ver);
    const int rw_cap = [&]() -> int {
        const char* ev = std::getenv("STRATA_SHORT_READ_W16");
        if (ev && ev[0] == '0') return S;
        return std::max(S, std::min<int>(ver.max_t(), (int) strata::kernels::kVerifyMaxT));
    }();
    std::vector<int32_t> win((size_t) rw_cap), outw((size_t) rw_cap), nxt((size_t) rw_cap);
    pp_exact = true;   // between windows the session is exactly at `a`
    for (int64_t q = a; q < b;) {
        if (stop_req.load()) { e = "cancelled"; return false; }
        pp_exact = false;   // until this window and the drafter's rows are in
        int T = (int) std::min<int64_t>(rw_cap, b - q);
        // --lookup-max-t: the prompt's windows take the allowed sizes too (each size is a graph of its own);
        // one whose graph finds no VRAM is dropped as in decode
        if (o.lookup_max_t > 0) {
            T = graph_fits(policy.fit(T));
            if (T < 0) { e = err; return false; }
        }
        for (int t = 0; t < T; ++t) {
            win[(size_t) t] = (int32_t) cur[(size_t) (q + t)];
            nxt[(size_t) t] = (int32_t) cur[(size_t) (q + t + 1)];
        }
        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
        if (!ver.run(T, win.data(), q, win_pool_fn, win_pool_user, outw.data(), e) || drive.d.failed) {
            if (drive.d.failed && drive.d.fail) e = drive.d.fail;
            return false;
        }
        if (nonfinite_hit(ver, "prompt")) {   // (its commit is not needed: the next request reads from 0)
            e = "non-finite logits (#879)";
            return false;
        }
        // STRATA_LOGPOS=<path>: the teacher-forced log-probability of every token read here (every
        // token is committed and nxt[t] is the prompt's own next token), appended to <path>; the last
        // column is the log-probability of STRATA_LOGPOS_EXTRA (default 248046, <|im_end|>), so the
        // end-of-turn mass a chat model puts on raw text can be taken out of the measurement
        static std::FILE* logpos = [] {
            const char* p = std::getenv("STRATA_LOGPOS");
            return p != nullptr ? std::fopen(p, "ab") : nullptr;
        }();
        static const int32_t logpos_extra = [] {
            const char* p = std::getenv("STRATA_LOGPOS_EXTRA");
            return p != nullptr ? (int32_t) std::atoi(p) : (int32_t) 248046;
        }();
        if (logpos != nullptr && !ver.window_logprobs(nxt.data(), T, q, logpos_extra, logpos, e))
            return false;
        if (!ver.commit(T, e) || (use_mtp && !mtp.prefill(ver.final_R_all(), nxt.data(), T, q, e))) return false;
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2) {
            auto& d = *request_df2;
            for (int r0 = 0; r0 < T; r0 += strata::core::Dflash2Drafter::kRows) {
                const int chunk = std::min<int>(strata::core::Dflash2Drafter::kRows, T - r0);
                const float* tp = nullptr;
                if (n_stages <= 1 && !unified_slots) {
                    tp = ver.tap_dev() + (size_t) r0 * (size_t) d.n_taps() * (size_t) g.n_embd;
                } else {
                    if (!ver.gather_taps(d.landing(), d.device(), r0, chunk, 0, d.stream(), e)) return false;
                    tp = d.landing();
                }
                if (!d.context_async(tp, chunk, q + r0, e)) return false;
            }
            d.note_rows(win.data(), T, q);
        }
#endif
        q += T;
        pp_reached = q;   // #471
        pp_exact = true;
    }
    // the batched prompt path (other streams), checkpoints and snapshots may follow: the last commit first
    if (!ver.wait_commit(e)) return false;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
    std::printf("PP %lld %lld %.0f %.1f\n", (long long) b, (long long) pp_total, ms,
                ms > 0.0 ? 1000.0 * (double) (b - pp_from) / ms : 0.0);
    strata::core::progress_beat();
    std::fflush(stdout);
    return true;
    return true;
}

}  // namespace strata::program::serve::runtime
