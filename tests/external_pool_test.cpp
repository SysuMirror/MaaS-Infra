// [SSE 2026-12-02] C3b: the external expert-row contract (header-only; no GPU).
// Build: g++ -std=c++20 -Iinclude tests/external_pool_test.cpp
#include "strata/program/external_pool.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace strata::program;

int main() {
    const int64_t n = 2, k = 3, N = 4;
    std::vector<float> rows((std::size_t) (n * k * N));
    for (int64_t r = 0; r < n * k; ++r)
        for (int64_t c = 0; c < N; ++c) rows[(std::size_t) (r * N + c)] = (float) (r * 10 + c);
    ExternalRows e;
    e.rows = rows.data(); e.n = n; e.k = k; e.N = N; e.layer = 7; e.ready = true;

    std::vector<float> out((std::size_t) (n * k * N), -1.0f);
    assert(copy_external_rows(e, n, k, 7, out.data()));
    for (std::size_t i = 0; i < out.size(); ++i) assert(out[i] == rows[i]);

    // wrong layer / shape / ready: no copy (the caller falls back)
    out.assign(out.size(), -1.0f);
    assert(!copy_external_rows(e, n, k, 8, out.data()));
    assert(!copy_external_rows(e, n + 1, k, 7, out.data()));
    assert(!copy_external_rows(e, n, k + 1, 7, out.data()));
    for (float v : out) assert(v == -1.0f);
    e.ready = false;
    assert(!copy_external_rows(e, n, k, 7, out.data()));

    std::printf("external_pool_test: OK\n");
    return 0;
}