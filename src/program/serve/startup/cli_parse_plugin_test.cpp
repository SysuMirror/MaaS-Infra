// src/program/serve/startup/cli_parse_plugin_test.cpp - unit test for CLI parsing & plugin capability validation.
#include "strata/core/builtin_plugins.hpp"
#include "strata/core/model_plugin.hpp"
#include "strata/program/serve/startup/cli_parse.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

namespace {

std::vector<char*> make_argv(std::vector<std::string>& storage) {
    std::vector<char*> argv;
    argv.reserve(storage.size());
    for (auto& s : storage) argv.push_back(s.data());
    return argv;
}

}  // namespace

int main() {
    using namespace strata::core;
    using namespace strata::program;
    using namespace strata::program::serve::startup;

    register_builtin_plugins_and_kernels();

    // 1. Standard serve invocation with SSE flags (--mtp-varlen mapping, --slots, --conversation-cache-mib, --ram-keep-gib)
    {
        std::vector<std::string> args = {
            "strata", "--serve", "--native", "/tmp/model.gguf",
            "--max-context", "32768", "--slots", "4",
            "--mtp-varlen", "--mtp-chain-floor", "3",
            "--conversation-cache-mib", "4096", "--ram-keep-gib", "8",
            "--ple-gguf", "/tmp/ple.gguf", "--vision", "--draft", "dflash2"
        };
        auto argv = make_argv(args);
        Options o;
        const auto res = ParseCliOptions((int) argv.size(), argv.data(), o);
        CHECK(res.exit_code == -1);
        CHECK(!res.have_tokens);
        CHECK(o.serve);
        CHECK(o.native_preset == "/tmp/model.gguf");
        CHECK(o.max_context == 32768);
        CHECK(o.batch == 4);
        CHECK(o.mtp_varlen && o.batch_mtp_multistep);
        CHECK(o.mtp_chain_floor == 3);
        CHECK(o.conversation_cache_mib == 4096);
        CHECK(o.ram_keep == (8ull << 30));
        CHECK(o.ple_gguf == "/tmp/ple.gguf");
        CHECK(o.vision);
        CHECK(o.draft == "dflash2");
        // Qwen4 default EOS IDs preserved intact
        CHECK(o.eos_ids.size() == 2 && o.eos_ids[0] == 248044 && o.eos_ids[1] == 248046);

        // Plugin capability validation: Qwen4 accepts all 4 flags
        const auto* q4 = ModelPluginRegistry::instance().find("qwen4-35b-a3b");
        CHECK(q4 != nullptr);
        std::string err;
        CHECK(ValidateOptionsForPlugin(o, *q4, err));
        CHECK(err.empty());

        // DeepSeek-V4 rejects --ple-gguf (missing kCapPle)
        const auto* ds = ModelPluginRegistry::instance().find("deepseek-v4");
        CHECK(ds != nullptr);
        CHECK(!ValidateOptionsForPlugin(o, *ds, err));
        CHECK(err.find("kCapPle") != std::string::npos);

        // DeepSeek-V4 without PLE still rejects --vision (missing kCapVision)
        Options o_ds;
        o_ds.vision = true;
        err.clear();
        CHECK(!ValidateOptionsForPlugin(o_ds, *ds, err));
        CHECK(err.find("kCapVision") != std::string::npos);

        // DeepSeek-V4 accepts --draft mtp (has kCapMtp) and rejects --draft dflash2 (missing kCapDFlash2)
        Options o_ds_mtp;
        o_ds_mtp.draft = "mtp";
        err.clear();
        CHECK(ValidateOptionsForPlugin(o_ds_mtp, *ds, err));
        o_ds_mtp.draft = "dflash2";
        CHECK(!ValidateOptionsForPlugin(o_ds_mtp, *ds, err));
        CHECK(err.find("kCapDFlash2") != std::string::npos);

        // Hy4-Flash accepts --vision (has kCapVision) and rejects --mtp (missing kCapMtp)
        const auto* hy4 = ModelPluginRegistry::instance().find("hy4-flash");
        CHECK(hy4 != nullptr);
        Options o_hy4;
        o_hy4.vision = true;
        err.clear();
        CHECK(ValidateOptionsForPlugin(o_hy4, *hy4, err));
        o_hy4.mtp = "/tmp/mtp.gguf";
        CHECK(!ValidateOptionsForPlugin(o_hy4, *hy4, err));
        CHECK(err.find("kCapMtp") != std::string::npos);
    }

    // 2. Token list parsing + duplicate token rejection
    {
        std::vector<std::string> args = {"strata", "--tokens", "10,20,30", "--max-new", "64", "--greedy"};
        auto argv = make_argv(args);
        Options o;
        const auto res = ParseCliOptions((int) argv.size(), argv.data(), o);
        CHECK(res.exit_code == -1);
        CHECK(res.have_tokens);
        CHECK(o.tokens.size() == 3 && o.tokens[0] == 10 && o.tokens[2] == 30);
        CHECK(o.max_new == 64 && o.greedy);
    }
    {
        std::vector<std::string> args = {"strata", "--tokens", "1,2", "--tokens", "3,4"};
        auto argv = make_argv(args);
        Options o;
        CHECK(ParseCliOptions((int) argv.size(), argv.data(), o).exit_code == 2);
    }

    // 3. Error handling: unknown flag, missing argument value, bad --draft, --help
    {
        std::vector<std::string> args = {"strata", "--definitely-unknown-flag"};
        auto argv = make_argv(args);
        Options o;
        CHECK(ParseCliOptions((int) argv.size(), argv.data(), o).exit_code == 2);
    }
    {
        std::vector<std::string> args = {"strata", "--max-context"};
        auto argv = make_argv(args);
        Options o;
        CHECK(ParseCliOptions((int) argv.size(), argv.data(), o).exit_code == 2);
    }
    {
        std::vector<std::string> args = {"strata", "--draft", "invalid_drafter"};
        auto argv = make_argv(args);
        Options o;
        CHECK(ParseCliOptions((int) argv.size(), argv.data(), o).exit_code == 2);
    }
    {
        std::vector<std::string> args = {"strata", "--help"};
        auto argv = make_argv(args);
        Options o;
        CHECK(ParseCliOptions((int) argv.size(), argv.data(), o).exit_code == 0);
    }

    std::printf("cli_parse_plugin_test: ALL PASS\n");
    return 0;
}
