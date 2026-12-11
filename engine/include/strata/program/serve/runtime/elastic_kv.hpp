// include/strata/program/serve/runtime/elastic_kv.hpp - elastic K/V (--kv-grow) VMM swap with the expert cache.
// [SSE deep-decouple 2026-12-10] extracted verbatim from src/program/generate.cpp (lines 6902-7121);
// one folder = one module; namespaces mirror folders. Lifetimes of referenced engine resources stay in engine_main.
#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/vmm.hpp"
#include "strata/program/expert_drive.hpp"
#include "strata/program/options.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <functional>
#include <utility>
#include <vector>

namespace strata::program::serve::runtime {

struct KvGrow {
    bool on = false;                  // the pools are elastic: every request's cells are mapped before it runs
    bool from_cache = false;          // ... and the expert cache gives them its slots (else new VRAM only)
    int64_t top = 0, lo = 0;          // slots [lo, top) hold no expert; their whole chunks may be with the K/V
    int64_t floor = 128;              // the cache keeps at least these slots
    int64_t step = 8192;              // the K/V grows in whole steps of cells
    int64_t cells = 0;                // what every K/V pool holds now
    std::vector<strata::core::VmmChunk> spare;   // out of the cache, not (yet) in the K/V
    int64_t grows = 0, trims = 0, fresh = 0, evicted = 0, refilled = 0;
};

struct ElasticKvCtx {
    KvGrow& kvg;
    const strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    strata::core::ExpertCache& xcache;
    int32_t*& d_res;
    std::vector<int32_t>& host_res;
    strata::core::ExpertSource*& srcp;
    strata::program::Drive& drive;
    const std::vector<std::pair<int32_t, int32_t>>& profile;
    std::function<cudaError_t(int32_t*)> res_put;
};

void KvGrowStart(ElasticKvCtx& ctx, int64_t top);
bool KvGrowEnsure(ElasticKvCtx& ctx, int64_t cells, const std::function<void()>& quiesce);
bool KvGrowTrim(ElasticKvCtx& ctx, int64_t cells, int64_t hold);

}  // namespace strata::program::serve::runtime
