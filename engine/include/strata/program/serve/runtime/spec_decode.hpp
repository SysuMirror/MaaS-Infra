// include/strata/program/serve/runtime/spec_decode.hpp - pipelined MTP/DFlash2 verdict step.
// [DEC-3 2026-12-15] Extracted verbatim from engine_main's pmtp_verdict lambda; state enters through the
// reference context (declared in declaration order at the original lambda point).
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/verify.hpp"
#include "strata/program/options.hpp"
#include "strata/program/serve/runtime/slot_state.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {
class Dflash2Drafter;
class MtpDrafter;
}  // namespace strata::core
namespace strata::spec {
class SuffixDrafter;
}  // namespace strata::spec

namespace strata::program::serve::runtime {

struct PmtpVerdictCtx {
    const strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    std::vector<BSlot>& bs;
    std::vector<std::unique_ptr<strata::core::MtpDrafter>>& slot_mtp;
    std::vector<std::unique_ptr<strata::core::Dflash2Drafter>>& slot_df2;
    std::vector<std::unique_ptr<strata::spec::SuffixDrafter>>& pdf2_sfx;
    std::vector<char>& pm_drafting;
    std::vector<cudaEvent_t>& pm_copied;
    std::function<float*(int)> slot_mtp_row;
    std::function<void(int)> free_idle_slot;
    std::function<strata::core::Verifier&(int)> stage_verifier;
    const int n_pipe;
    const bool pdf2;
    const bool pdf2_sfx_on;
    const int pdf2_rpg;
    const int GS;
    const int pm_drafts;
    int64_t& bt_accepted;
    int64_t& bt_tokens;
    int64_t& bt_rows;
    int64_t& pipe_rows;
    bool& nan_flush;
    std::string& err;
    strata::core::Verifier& ver;
};

/// The last stage has picked for group G's window: judge proposals, queue commits, emit, start drafts.
bool PmtpVerdict(PmtpVerdictCtx& ctx, PGroup& G, strata::core::Verifier& vk, const int32_t* outb);

struct PmtpPollDraftCtx {
    const strata::program::Options& o;
    std::vector<BSlot>& bs;
    std::vector<std::unique_ptr<strata::core::MtpDrafter>>& slot_mtp;
    std::vector<std::unique_ptr<strata::core::Dflash2Drafter>>& slot_df2;
    std::vector<char>& pm_drafting;
    const bool pdf2;
    const int pm_drafts;
    std::string& err;
};

/// Poll / finish the in-flight drafter chain of slot b: 1 landed, 0 still drafting, -1 error.
int PmtpPollDraft(PmtpPollDraftCtx& ctx, int b, bool wait);

struct PmtpSettleCtx {
    std::vector<BSlot>& bs;
    const int n_pipe;
    const bool pspec;
    std::function<int(int, bool)> poll_draft;
    std::function<strata::core::Verifier&(int)> stage_verifier;
};

/// Drain any in-flight draft chains and wait for the queued pipelined commits on every stage.
bool PmtpSettle(PmtpSettleCtx& ctx);

}  // namespace strata::program::serve::runtime
