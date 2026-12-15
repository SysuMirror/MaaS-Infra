// include/strata/program/serve/startup/ple.hpp - PLE table/buffer construction moved out of engine_main.
// [DEC-2 2026-12-15] Extracted verbatim from src/program/generate.cpp (the PLE wire + setup block); the
// persistent PLE state lives in PleState, constructed at the original declaration point (RAII order unchanged).
#pragma once

#include "strata/kernels/ngram.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::core {
struct ModelGeometry;
struct SessionState;
class WeightTable;
}  // namespace strata::core

namespace strata::program {
struct Options;
}  // namespace strata::program

namespace strata::program::serve::startup {

/// Persistent PLE state (declaration order = the former engine_main locals).
struct PleState {
    strata::kernels::PleTable table;
    bool lock_by_policy = false;   // locked in RAM by the residency policy (not by --ple-io ram)
    std::vector<float> emb_host;
    float* emb_dev = nullptr;
    float* scratch = nullptr;

    PleState() : emb_host((size_t) strata::kernels::NG_N_EMBD) {}
};

struct PleCtx {
    const strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    strata::core::SessionState& ss;
    const strata::core::WeightTable& wt;
    const strata::kernels::PleConsts& ple_consts;
    PleState& ple;
    std::string& err;
    std::function<bool()> under_wddm;
};

/// Wires the six layer-1 PLE weights from `t` into `ss.ple.w`.
bool WirePle(strata::core::SessionState& ss, const strata::program::Options& o,
             const strata::core::WeightTable& t);

/// Opens the PLE table, sizes its buffers and wires `ss.ple`. Returns 0, or 1 on a fatal error.
int SetupPle(PleCtx& ctx);

}  // namespace strata::program::serve::startup
