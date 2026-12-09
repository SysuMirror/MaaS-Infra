// include/strata/program/serve/startup/split_sizing.hpp - layer-split sizing helpers (see the .cpp).
// [SSE deep-decouple 2026-12-09] extracted from engine_main; one folder = one module, namespaces mirror folders.
#pragma once
#include "strata/program/options.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/session.hpp"
#include <cstdint>
#include <set>
#include <map>
#include <vector>
#include "strata/core/weights.hpp"
#include <string>

namespace strata::program::serve::startup {

/// The arena rows of layers OUTSIDE [lb, le) (the trim leaves them foreign to this stage); PLE rows stay.
void AddForeign(const Options& o, int64_t lb, int64_t le, std::set<std::string>& out, bool keep_routers);

/// The bytes of one pipeline-window GDN snapshot of session s0 (two copies with --pipeline-windows >= 2).
size_t GdnSnapshotBytes(const strata::core::ModelGeometry& g, const strata::core::SessionState& s0);

/// The carve price of a later stage's trimmed weights [lb, le), memoized; sets carve_ok=false on a price failure.
struct CarveCtx {
    const Options& o;
    bool late_weights;
    bool& carve_ok;
    std::map<std::pair<int64_t, int64_t>, uint64_t>& carve_memo;
    std::map<std::pair<int64_t, int64_t>, uint64_t>& carve_dense_memo;
    const std::set<std::string>& skip_base;
    strata::core::WeightTable& wt;
    std::string& err;
};
uint64_t CarveBytes(CarveCtx& ctx, int64_t lb, int64_t le);

/// A stage's free VRAM room for its expert cache (the stage_reserve arithmetic, net of reserves).
struct RoomCtx {
    const Options& o;
    bool split_own_auto;
    int64_t split_pf_mib;
    int64_t kPipeWindowMib;
    int64_t kPipeSnapMib;
};
int64_t StageRoom(RoomCtx& ctx, int dev, bool later, bool drafter, bool search = false);

/// What a stage running [lb, le) frees by trimming its foreign layers (0 without the trim).
struct TrimCtx {
    bool trim;
    const std::vector<int64_t>& trim_prefix;
    const strata::core::ModelGeometry& g;
};
int64_t TrimFrees(TrimCtx& ctx, int64_t lb, int64_t le);

}  // namespace strata::program::serve::startup
