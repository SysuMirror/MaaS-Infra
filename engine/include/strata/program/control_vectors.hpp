// include/strata/program/control_vectors.hpp - --control-vector-scaled loading (llama.cpp's cvec path).
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; one folder = one module.
#pragma once
#include <cstdint>
#include <string>

namespace strata::core { struct ModelGeometry; }

namespace strata::program {
struct Options;
bool load_control_vectors(const Options& o, const strata::core::ModelGeometry& g, std::string& summary,
                          uint64_t& digest, std::string& err);
}  // namespace strata::program
