// include/strata/program/residency_check.hpp - STRATA_ADAPT_CHECKRES residency read-back and the startup
// GPU memory report.  [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp.
#pragma once
#include <cstdint>
#include <vector>

namespace strata::program {
int64_t res_check(const int32_t* d_res, const std::vector<int32_t>& host_res, std::vector<int32_t>& back,
                  int64_t n_expert, int64_t window);
void print_startup_gpu_report(const std::vector<int>& devices);
int32_t* res_pairs_alloc(size_t cap, const std::vector<int>& devs);
int64_t res_patch_pairs(const std::vector<int32_t>& idx, const std::vector<int32_t>& host_res, int32_t* pairs, size_t cap);
}  // namespace strata::program
