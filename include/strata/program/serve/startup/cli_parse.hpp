// include/strata/program/serve/startup/cli_parse.hpp - CLI argument parser & model-plugin capability validation.
// [SSE deep-decouple 2026-12-10] extracted verbatim from src/program/generate.cpp (lines 725-1160);
// one folder = one module; namespaces mirror folders. Pure C++ (zero CUDA dependency).
#pragma once

#include "strata/core/model_plugin.hpp"
#include "strata/program/options.hpp"

#include <string>

namespace strata::program::serve::startup {

struct CliParseResult {
    int exit_code = -1;       // -1 = continue, 0 = --help, 2 = argument error
    bool have_tokens = false;
};

// Parses CLI flags into `o` (verbatim from engine_main).
CliParseResult ParseCliOptions(int argc, char** argv, strata::program::Options& o);

// Validates model-family-gated CLI flags (--ple-gguf, --vision, --mtp / --draft mtp, --draft dflash2)
// through the active ModelPlugin (ModelOpsHooks::validate_options when installed, else the generic
// capability checks). Returns true if valid; on false writes a diagnostic to `err`.
// For Qwen4 (qwen4-35b-a3b), all four capabilities are registered, so existing invocations are 100% unchanged.
bool ValidateOptionsForPlugin(const strata::program::Options& o,
                              const strata::core::ModelPlugin& plugin,
                              std::string& err);

}  // namespace strata::program::serve::startup
