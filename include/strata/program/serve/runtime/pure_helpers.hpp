// include/strata/program/serve/runtime/pure_helpers.hpp - pure serve helpers (see the .cpp).
// [SSE deep-decouple 2026-12-09] one folder = one module; namespaces mirror folders.
#pragma once
#include "strata/program/serve_env.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace strata::program::serve::runtime {
using strata::program::Clock;

int64_t request_chunk(int64_t tokens, int64_t max_chunk);
int a_env(const char* name, int def);
bool a_due(const std::vector<uint8_t>& v);
bool env_on(const char* k);
bool read_ids(const std::string& path, std::vector<int64_t>& ids);
double msd(Clock::time_point a0, Clock::time_point b0);
double span(Clock::time_point a, Clock::time_point b);

}  // namespace strata::program::serve::runtime
