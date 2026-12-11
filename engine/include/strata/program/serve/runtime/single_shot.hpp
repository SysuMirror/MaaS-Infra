// include/strata/program/serve/runtime/single_shot.hpp - non-serve single-shot generation path (P5 prefill + token loop + P6 spec).
// [SSE deep-decouple 2026-12-10] extracted verbatim from src/program/generate.cpp (lines 17837-19358);
// one folder = one module; namespaces mirror folders. All persistent engine resources stay in engine_main
// with identical RAII destruction order; single-shot locals destroy when RunSingleShot returns (before final frees).
#pragma once

#include "strata/core/dflash2.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/prefill/equal_cut_rule.hpp"
#include "strata/program/expert_drive.hpp"
#include "strata/program/options.hpp"
#include "strata/program/serve/runtime/elastic_kv.hpp"
#include "strata/program/serve_env.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <functional>
#include <string>
#include <vector>

namespace strata::program::serve::runtime {

struct SingleShotCtx {
    strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    strata::core::WeightTable& wt;
    strata::core::SessionState& ss;
    strata::core::Doorbell& db;
    strata::core::SessionGraphs& gr;
    strata::core::TokenGraph& tgraph;
    strata::core::TokenHits& thits;
    strata::core::SessionLoopScratch& loop_scratch;
    strata::core::NativeHead& native_head;
    strata::core::MtpDrafter& mtp;
#if defined(STRATA_HAVE_DFLASH2)
    strata::core::Dflash2Drafter& df2;
#endif
    bool& use_df2;
    bool& df2_solo;
    strata::core::ExpertCache& xcache;
    strata::core::FileExpertSource& src;
    strata::core::ExpertSource*& srcp;
    strata::core::PeerExperts& peer;
    std::array<strata::core::RemoteExperts, 3>& remote_experts;
    strata::kernels::cpu::ExpertPool& pool;
    strata::program::Drive& drive;
    strata::kernels::PleTable& ple_table;
    strata::kernels::SamplerParams& sp;
    KvGrow& kvg;

    bool& multi_gpu;
    const bool native_pack;
    const int64_t n_prompt;
    const int64_t n_vocab;
    const int64_t kAutoLendPct;
    const int64_t g_lend_keep;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    const strata::prefill::equal_cut::Cut equal_cut_one;
#endif

    int64_t& tok;
    std::vector<int64_t>& produced;
    std::vector<float>& logits;
    std::vector<int32_t>& host_res;
    int32_t*& d_res;
    float*& d_logits;
    float*& d_parts;
    int*& d_next;
    void* const main_cs;
    void*& token_stream;
    strata::core::PoolFn& pool_fn;
    strata::core::HitFn& hit_fn;
    void*& pool_user;

    std::FILE*& dump;
    int32_t (&hdr)[2];
    bool& hdr_written;
    const int64_t dump_positions;
    std::FILE*& layer_dump;
    float*& layer_stage;
    const size_t layer_floats;
    std::FILE*& half_dump;
    float*& half_stage;
    const uint64_t half_stride;
    std::FILE*& routing;

    double& total_ms;
    double& prefill_ms;
    const strata::program::Clock::time_point t_start;
    double& ttft_ms;
    double& ms_ple;
    double& ms_embed;
    double& ms_layers;
    double& ms_head;
    double& ms_readback;
    double& ms_sample;
    int64_t& phase_tokens;
    std::string& err;

    std::function<int64_t(int64_t&, int64_t)> plan_lend;
    std::function<int64_t(int64_t)> lend_slots;
    std::function<uint64_t(int64_t)> bytes_from_slots;
    std::function<int64_t(int64_t, int64_t)> loan_chunk;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    std::function<int64_t(int64_t, int64_t, bool)> equal_chunk;
    std::function<int64_t(int64_t, int64_t, int64_t, bool)> planned_chunk;
#else
    std::function<int64_t(int64_t, int64_t)> equal_chunk;
    std::function<int64_t(int64_t, int64_t, int64_t)> planned_chunk;
#endif
    std::function<int64_t(int64_t, uint64_t, int64_t,
                          const std::function<bool(int64_t)>&,
                          const std::function<void(int64_t, uint64_t&, int64_t&)>&,
                          const std::function<int64_t(int64_t)>&,
                          const std::function<void()>&, int64_t)> host_plan_chunk;
    std::function<void(int64_t)> kvg_start;
    std::function<bool(int64_t, const std::function<void()>&)> kvg_ensure;
    std::function<bool(int64_t, int64_t)> put_input;
    std::function<bool(void*)> run_head;
    std::function<cudaError_t(int32_t*)> res_put;
    std::function<bool()> share_default_ok;
    std::function<bool(int64_t, int32_t)> helper_holds;
    std::function<bool()> pcie_balance;
    std::function<void()> df2_offer_head;
    std::function<std::string()> df2_vocab_path;
};

int RunSingleShot(SingleShotCtx& ctx);

}  // namespace strata::program::serve::runtime
