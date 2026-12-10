// include/strata/program/serve/runtime/vram_elastic.hpp - serve path's --vram-elastic VRAM <reserve_mib> command & relend.
// [SSE deep-decouple 2026-12-10] extracted verbatim from src/program/generate.cpp (lines 10153-10270);
// one folder = one module; namespaces mirror folders. Lifetimes of referenced engine resources stay in engine_main.
#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/verify.hpp"
#include "strata/program/expert_drive.hpp"
#include "strata/program/options.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::serve::runtime {

struct VramElasticCtx {
    strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    strata::core::ExpertCache& xcache;
    strata::core::FileExpertSource& src;
    strata::core::ExpertSource*& srcp;
    strata::core::PeerExperts& peer;
    strata::core::Verifier& ver;
    strata::program::Drive& drive;
    std::vector<int32_t>& host_res;
    std::vector<std::pair<int32_t, int32_t>>& vram_evicted;
    const int64_t chunk_full;
    const int64_t g_lend_keep;
    const int64_t kAutoLendPct;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    int64_t& pf_fit_tail;
#endif
    std::function<bool()> has_p0_loan;
    std::function<bool()> any_loan_out;
    std::function<int64_t(int64_t, int64_t)> p0_part_slots;
    std::function<void(int32_t)> set_p0_first;
    std::function<void()> reset_p0_first_now;
    std::function<void()> adapt_quiesce;
    std::function<cudaError_t()> res_upload;
};

void RelendPromptLoan(VramElasticCtx& ctx);
bool HandleVramCommand(VramElasticCtx& ctx, const std::string& cmd, std::string& e);

}  // namespace strata::program::serve::runtime
