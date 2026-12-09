// include/strata/program/preflight.hpp - pre-launch checks and priming: the PLE direct-io probe, HIP queue
// priming, the gated-proposal (STRATA_SPEC_PROB) window guards and the fatal-GPU-error exit.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; one folder = one module.
#pragma once
#include "strata/core/mtp.hpp"
#include "strata/core/gated_proposal.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/kernels/ple.hpp"
#include <cstdint>
#include <string>

namespace strata::program {

double ple_direct_rows_per_s(strata::kernels::PleTable& t);
void prime_hw_queues();
bool gated_proposal_usable(bool serial_single_device, int lookup_chain, int adapt_swaps, bool pcie_share, bool own_window_rule,
                           int window, double min_p);
bool prepare_gated_window(strata::core::gated::Packet& packet,
                          const strata::core::MtpDrafter::DraftResult& generation,
                          strata::spec::SuffixDrafter& suffix, const strata::spec::DraftPolicy& policy,
                          bool suffix_enabled, bool initial, int room, int configured_mtp,
                          int vocab, float threshold, const int32_t* q, const int32_t* drafts,
                          const float* scores, int32_t* suffix_tokens, int& match, std::string& err);
[[noreturn]] void exit_gpu_fatal(const std::string& what);
void exit_if_gpu_fatal(const std::string& err);

// A draft at MTP cell c is sampled at counter c+1. The next target starts
// there and needs one final cell for its bonus. Cap BEFORE any proposal draw;
// a zero budget therefore means no attempt, never a discarded failed NULL.
class GatedDraftLimit {
public:
    GatedDraftLimit(strata::core::MtpDrafter& mtp, bool active, int configured_mtp,
                    int64_t next_target_pos, int64_t context_end)
        : mtp_(mtp), active_(active), configured_(configured_mtp - 1) {
        if (active_) {
            const int64_t room = std::max<int64_t>(0, context_end - next_target_pos);
            mtp_.set_max_drafts((int) std::min<int64_t>(configured_, std::max<int64_t>(0, room - 1)));
        }
    }
    ~GatedDraftLimit() { if (active_) mtp_.set_max_drafts(configured_); }
    GatedDraftLimit(const GatedDraftLimit&) = delete;
    GatedDraftLimit& operator=(const GatedDraftLimit&) = delete;
private:
    strata::core::MtpDrafter& mtp_;
    bool active_;
    int configured_;
};


}  // namespace strata::program
