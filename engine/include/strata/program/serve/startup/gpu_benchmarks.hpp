// include/strata/program/serve/startup/gpu_benchmarks.hpp - pure-GPU timing flags (--gpu-stages, --graph-only, --gpu-only-full).
// [SSE deep-decouple 2026-12-10] extracted verbatim from src/program/generate.cpp (lines 6124-6352);
// one folder = one module; namespaces mirror folders. Lifetimes of referenced engine resources stay in engine_main.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/session.hpp"
#include "strata/program/options.hpp"

#include <functional>
#include <string>

namespace strata::program::serve::startup {

struct GpuBenchCtx {
    const strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    strata::core::SessionState& ss;
    strata::core::Doorbell& db;
    strata::core::SessionGraphs& gr;
    void* const main_cs;
    int*& d_next;
    const bool native_pack;
    std::string& err;
    std::function<bool(void*)> run_head;
};

// Returns -1 if no pure-GPU benchmark flag was set; otherwise returns process exit code (0 or 1).
int RunGpuBenchmarks(GpuBenchCtx& ctx);

}  // namespace strata::program::serve::startup
