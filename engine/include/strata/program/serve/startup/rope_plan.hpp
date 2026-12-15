// include/strata/program/serve/startup/rope_plan.hpp - model geometry + rope configuration planning.
// [DEC-2 2026-12-15] Extracted from engine_main's geometry/rope resolution block.  The native model's
// geometry is read through the active Model Plugin's WeightLoaderHooks when installed (DEC-4), falling
// back to the shared family_layout helpers with identical results.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/program/options.hpp"

#include <cstdint>

namespace strata::program::serve::startup {

struct GeometryRopeCtx {
    const strata::program::Options& o;
    strata::core::ModelGeometry& g;
    int64_t& top_k;                                   ///< experts per token (read with the geometry)
    strata::kernels::PleConsts& ple_consts;           ///< updated when the model file carries PLE constants
    strata::kernels::RopeScaling& rope_cfg;           ///< resolved rope scaling configuration
};

/// Resolves geometry (from the model file when --native is given), PLE constants and rope scaling.
/// Returns 0 on success, or a process exit code (1/2) on a fatal validation error.
int LoadGeometryAndPlanRope(GeometryRopeCtx& ctx);

}  // namespace strata::program::serve::startup
