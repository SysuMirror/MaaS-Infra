// include/strata/prefill/mixed_rows.hpp - [SSE 2026-12-02] C3a: the row table of a fused prefill/decode MoE step.
//
// One superstep runs the MoE once over [prefill rows T | decode rows S], K routed experts each.  The id array is
// the prefill's ids followed by the decode rows' ids; the experts' output rows are scattered back to the two
// owners.  Pure arithmetic (header-only), so the layout is pinned by a unit test before the engine uses it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::prefill {

/// The row table of one fused MoE step: [prefill rows T | decode rows S], K experts per row.
struct MixedRowTable {
    int64_t t = 0;   ///< prefill rows in this step (a prompt chunk's tokens)
    int64_t s = 0;   ///< decode rows in this step (the active slots' tokens)
    int64_t k = 0;   ///< experts per row (the router's top-k)

    bool valid() const { return t >= 0 && s >= 0 && k > 0; }
    int64_t total_rows() const { return t + s; }
    int64_t total_ids() const { return (t + s) * k; }
    int64_t decode_ids_begin() const { return t * k; }          ///< where the decode ids start in the fused id array
    bool row_is_decode(int64_t row) const { return row >= t && row < t + s; }
    int64_t decode_row_of(int64_t row) const { return row - t; } ///< the verifier row of a fused decode row
};

/// Copy the decode rows (the last `s` rows) of a row-major MoE output (n floats per row) into `dst`.
/// Returns the number of rows copied; 0 when there is nothing to copy (s == 0, n <= 0, null).
inline int64_t scatter_decode_rows(const float* moe_out, int64_t n, const MixedRowTable& rt, float* dst) {
    if (!rt.valid() || rt.s <= 0 || n <= 0 || moe_out == nullptr || dst == nullptr) return 0;
    const float* src = moe_out + (std::size_t) rt.t * (std::size_t) n;
    const std::size_t count = (std::size_t) rt.s * (std::size_t) n;
    std::copy(src, src + count, dst);
    return rt.s;
}

}  // namespace strata::prefill