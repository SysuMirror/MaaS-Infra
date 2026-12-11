// src/program/serve/startup/split_sizing.cpp - layer-split sizing helpers: which rows a stage's trim
// leaves foreign, the GDN snapshot size, the carve price of late weights, a stage's free room, the trim credit.
// [SSE deep-decouple 2026-12-09] bodies moved VERBATIM from engine_main's lambdas; the alias prologue rebinds
// the orchestrator's locals through a context of references (lifetimes and destruction order stay in engine_main).
#include "strata/program/serve/startup/split_sizing.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <map>
#include <vector>
#include "strata/core/weights.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/program/split_walk.hpp"
#include "strata/program/stage_reserve.hpp"
#include <string>

namespace strata::program::serve::startup {

void AddForeign(const Options& o, int64_t lb, int64_t le, std::set<std::string>& out, bool keep_routers) {
        std::FILE* f = std::fopen((o.pack + "/index.txt").c_str(), "rb");
        if (!f) return;
        char line[1024], name[256];
        while (std::fgets(line, sizeof line, f)) {
            if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
            const std::string n = name;
            if (n.rfind("blk.", 0) != 0 || n.find("ple") != std::string::npos) continue;
            if (keep_routers && n.ends_with(".ffn_gate_inp.weight")) continue;
            const int64_t l = std::atoll(name + 4);
            if (l < lb || l >= le) out.insert(n);
        }
        std::fclose(f);
}

size_t GdnSnapshotBytes(const strata::core::ModelGeometry& g, const strata::core::SessionState& s0) {
        return (size_t) s0.gdn_alloc * ((size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                        (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1)) * sizeof(float);
}


uint64_t CarveBytes(CarveCtx& ctx, int64_t lb, int64_t le) {
    auto& o = ctx.o;
    auto& late_weights = ctx.late_weights;
    auto& carve_ok = ctx.carve_ok;
    auto& carve_memo = ctx.carve_memo;
    auto& carve_dense_memo = ctx.carve_dense_memo;
    auto& skip_base = ctx.skip_base;
    auto& wt = ctx.wt;
    auto& err = ctx.err;
    auto add_foreign = [&](int64_t lb2, int64_t le2, std::set<std::string>& out, bool keep_routers) { AddForeign(o, lb2, le2, out, keep_routers); };
        if (!late_weights) return 0;
        const std::pair<int64_t, int64_t> key(lb, le);
        if (const auto it = carve_memo.find(key); it != carve_memo.end()) return it->second;
        std::set<std::string> sk = skip_base;
        add_foreign(lb, le, sk, false);
        uint64_t total = 0;
        if (!strata::core::WeightTable::pool_bytes(o.pack, total, err, sk.empty() ? nullptr : &sk)) {
            carve_ok = false;
            return 0;
        }
        if (!o.native_dense_gguf.empty()) {
            uint64_t dense = 0;
            if (!strata::core::NativeDense::weight_bytes_for(o.native_dense_gguf, wt, o.native_ple_key, lb, le, dense, err)) {
                carve_ok = false;
                return 0;
            }
            total += dense;
            carve_dense_memo.emplace(key, dense);
        }
        carve_memo.emplace(key, total);
        return total;
}

int64_t StageRoom(RoomCtx& ctx, int dev, bool later, bool drafter, bool search) {
    auto& o = ctx.o;
    auto& split_own_auto = ctx.split_own_auto;
    auto& split_pf_mib = ctx.split_pf_mib;
    auto& kPipeWindowMib = ctx.kPipeWindowMib;
    auto& kPipeSnapMib = ctx.kPipeSnapMib;
    static const bool place_with_reserve = [] {
        const char* v = std::getenv("STRATA_SPLIT_OWN_PLACE");
        return v != nullptr && std::string(v) == "reserve";
    }();
        const strata::core::OnDevice on(dev);
        size_t fb = 0, tb = 0;
        if (const cudaError_t e = cudaMemGetInfo(&fb, &tb); e != cudaSuccess)
            std::fprintf(stderr, "strata generate: layer split: CUDA%d free memory: %s\n", dev < 0 ? 0 : dev,
                         cudaGetErrorString(e));
        const int64_t pf = search && split_own_auto && !place_with_reserve ? 0 : split_pf_mib;
        // what a later stage allocates after its cache and nothing prices (cuBLAS, the modules and the MMQ pool the prompt path warms up, ~250 MiB measured): the single card prices
        // it (kLateAllocMib, #4474); a stage did not, and two 16 GB cards ended a start with 131 MiB free and ran out of memory in the first long prompt.  Not under STRATA_DEFAULTS=026.
        const int64_t late_alloc = later && !strata::qwen_defaults_026() ? strata::program::split_walk::kStageLateAllocMib : 0;
        const int64_t base_reserve =
            (later && o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib) + late_alloc;
        strata::program::stage_reserve::Inputs rin;
        rin.base_reserve_mib = base_reserve;
        rin.prompt_buffers_mib = pf;
        rin.later = later;
        rin.drafter = drafter;
        rin.pipe_window_mib = kPipeWindowMib;
        rin.pipe_snap_mib = kPipeSnapMib;
        return strata::program::stage_reserve::room_bytes((int64_t) fb, rin);
}

int64_t TrimFrees(TrimCtx& ctx, int64_t lb, int64_t le) {
    auto& trim = ctx.trim;
    auto& trim_prefix = ctx.trim_prefix;
    auto& g = ctx.g;
    return trim ? trim_prefix[(size_t) g.n_layers] - (trim_prefix[(size_t) le] - trim_prefix[(size_t) lb]) : 0;
}

}  // namespace strata::program::serve::startup
