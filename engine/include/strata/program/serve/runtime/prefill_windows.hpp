// include/strata/program/serve/runtime/prefill_windows.hpp - prompt verify-window reader module.
//
// [DEC-3 2026-12-16] Extracted verbatim from engine_main's read_windows_pl / read_windows lambdas
// (pipelined two-stage and serial verify-window prompt reads, plus DFlash2 prompt context).
#pragma once

#include "strata/core/dflash2.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/verify.hpp"
#include "strata/program/expert_drive.hpp"
#include "strata/program/options.hpp"
#include "strata/spec/draft_policy.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::program::serve::runtime {

struct PrefillWindowsCtx {
    const strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    const std::vector<int64_t>& cur;
    strata::core::Verifier& ver;
    strata::core::Verifier* (*PV)[2];
    strata::program::SplitDrive** PSD;
    bool* pl_mtp_live;
    cudaEvent_t* pl_mtp_ev;
    strata::core::PoolMultiFn win_pool_fn;
    void* win_pool_user;
    strata::program::Drive& drive;
    strata::core::MtpDrafter& mtp;
    strata::core::Dflash2Drafter* request_df2;
    const strata::spec::DraftPolicy& policy;
    std::atomic<bool>& stop_req;
    bool pipe;
    int64_t n_stages;
    int pl_pw;
    int S;
    bool use_mtp;
    bool use_df2;
    bool unified_slots;
    bool mtp_first;
    int64_t& pp_total;
    int64_t& pp_from;
    int64_t& pp_reached;
    bool& pp_exact;
    std::chrono::steady_clock::time_point& pp_t0;
    std::function<bool(std::string&)> pl_prepare;
    std::function<void()> pl_drain;
    std::function<int(int)> graph_fits;
    std::function<bool(const strata::core::Verifier&, const char*)> nonfinite_hit;
    std::string& err;
};

bool ReadWindowsPipelined(PrefillWindowsCtx& ctx, int64_t a, int64_t b, std::string& e);
bool ReadWindows(PrefillWindowsCtx& ctx, int64_t a, int64_t b, std::string& e);

}  // namespace strata::program::serve::runtime
