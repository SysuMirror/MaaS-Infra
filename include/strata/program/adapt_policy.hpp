// include/strata/program/adapt_policy.hpp - the adaptive tier's env switches and the draft-costs cache key.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; one folder = one module.
#pragma once
#include <string>

namespace strata::program {
bool adapt_nowait();
int adapt_lag();
bool adapt_overlap();
std::string draft_costs_key(int argc, char** argv, const std::string& extra, bool spec_cost);
int adapt_fetch();
bool adapt_evict_sync();
}  // namespace strata::program
