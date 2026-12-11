// src/program/serve/runtime/pure_helpers.cpp - the serve path's pure (no-capture) helpers: prompt chunk
// rounding, env readers, due-window scan, id-file read, timing spans.  [SSE deep-decouple 2026-12-09]
// bodies moved VERBATIM from engine_main's [] lambdas (they capture nothing -> plain free functions).
// Names kept snake_case so every call site is byte-identical (via using-declarations).
#include "strata/program/serve/runtime/pure_helpers.hpp"
#include "strata/program/options.hpp"
#include <algorithm>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>

namespace strata::program::serve::runtime {
using strata::program::Clock;

int64_t request_chunk(int64_t tokens, int64_t max_chunk) {
        if (tokens <= 0 || max_chunk <= 0) return 0;
        const int64_t rounded = tokens > std::numeric_limits<int64_t>::max() - 255
                                    ? tokens
                                    : ((tokens + 255) / 256) * 256;
        return std::min(max_chunk, rounded);
    }

int a_env(const char* name, int def) {
            const char* v = std::getenv(name);
            return v != nullptr && *v != 0 ? std::atoi(v) : def;
        }

bool a_due(const std::vector<uint8_t>& v) {
            return std::any_of(v.begin(), v.end(), [](uint8_t b) { return b != 0; });
        }

bool env_on(const char* k) {
                        const char* x = std::getenv(k);
                        return x != nullptr && std::atoi(x) != 0;
                    }

bool read_ids(const std::string& path, std::vector<int64_t>& ids) {
            std::ifstream in(path);
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            std::string e;
            return (bool) in && parse_i64_list(text.c_str(), ids, e);
        }

double msd(Clock::time_point a0, Clock::time_point b0) { return std::chrono::duration<double, std::milli>(b0 - a0).count(); }

double span(Clock::time_point a, Clock::time_point b) {
                            return std::chrono::duration<double, std::milli>(b - a).count();
                        }

}  // namespace strata::program::serve::runtime
