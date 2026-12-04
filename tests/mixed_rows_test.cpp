// [SSE 2026-12-02] C3a: the fused row table and the decode-row scatter.  Header-only, no GPU.
// Build: g++ -std=c++20 -Iinclude tests/mixed_rows_test.cpp
#include "strata/prefill/mixed_rows.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace strata::prefill;

int main() {
    MixedRowTable rt;
    rt.t = 8; rt.s = 2; rt.k = 10;

    assert(rt.valid());
    assert(rt.total_rows() == 10);
    assert(rt.total_ids() == 100);
    assert(rt.decode_ids_begin() == 80);
    assert(!rt.row_is_decode(7));
    assert(rt.row_is_decode(8) && rt.row_is_decode(9));
    assert(!rt.row_is_decode(10));
    assert(rt.decode_row_of(8) == 0 && rt.decode_row_of(9) == 1);

    // 10 rows x 4 floats, each row filled with its row index
    const int64_t n = 4;
    std::vector<float> moe(10 * n);
    for (int64_t r = 0; r < 10; ++r)
        for (int64_t c = 0; c < n; ++c) moe[(std::size_t) (r * n + c)] = (float) r;
    std::vector<float> dst(2 * n, -1.0f);
    assert(scatter_decode_rows(moe.data(), n, rt, dst.data()) == 2);
    for (int64_t i = 0; i < n; ++i) {
        assert(dst[(std::size_t) i] == 8.0f);
        assert(dst[(std::size_t) (n + i)] == 9.0f);
    }

    // nothing to scatter
    rt.s = 0;
    assert(scatter_decode_rows(moe.data(), n, rt, dst.data()) == 0);
    rt.s = 2; rt.k = 0;
    assert(!rt.valid());
    assert(scatter_decode_rows(moe.data(), n, rt, dst.data()) == 0);
    rt.k = 10;
    assert(scatter_decode_rows(nullptr, n, rt, dst.data()) == 0);
    assert(scatter_decode_rows(moe.data(), 0, rt, dst.data()) == 0);

    std::printf("mixed_rows_test: OK\n");
    return 0;
}