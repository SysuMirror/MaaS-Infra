// include/strata/program/external_pool.hpp - [SSE 2026-12-02] C3b: expert rows produced outside the verifier's pool.
//
// The verifier's PoolMultiFn contract: out[(token*k + j)] = the routed expert j's output row for that token
// (n*k rows of N floats).  A C3b superstep lets the PREPILL produce those rows (it already streams the same
// experts) and publishes an empty plan, so the verifier's post(l) copies all rows from m_ymiss_ and combines
// them with the router weights.  This header is the data contract only: the producer fills `rows`, the pool
// adapter copies them for its layer, and anything not ready falls back to the normal CPU pool.
#pragma once

#include <cstdint>
#include <cstring>

namespace strata::program {

struct ExternalRows {
    const float* rows = nullptr;   ///< host: n*k rows of N floats, row = token*k + routed-expert index (hit rows zeroed)
    int64_t n = 0;                 ///< tokens in the window (decode rows)
    int64_t k = 0;                 ///< experts per token (the router's top-k)
    int64_t N = 0;                 ///< n_embd
    int64_t layer = -1;            ///< the layer the rows belong to
    bool ready = false;            ///< the producer has filled rows for `layer`
    /// The normal pool, used whenever this source is not ready for the layer (a C3b step that is not covered).
    void (*fallback)(void*, const float*, const int32_t*, int64_t, int64_t, float*, int64_t) = nullptr;
    void* fallback_user = nullptr;
};

/// Copy the producer's rows for `layer` into the verifier's out (n*k rows of N floats).  False when the
/// source is not ready for this shape/layer - the caller must fall back, never serve stale rows.
inline bool copy_external_rows(const ExternalRows& e, int64_t n, int64_t k, int64_t layer, float* out) {
    if (!e.ready || e.rows == nullptr || out == nullptr) return false;
    if (e.N <= 0 || e.layer != layer || e.n != n || e.k != k) return false;
    std::memcpy(out, e.rows, (std::size_t) n * (std::size_t) k * (std::size_t) e.N * sizeof(float));
    return true;
}

}  // namespace strata::program