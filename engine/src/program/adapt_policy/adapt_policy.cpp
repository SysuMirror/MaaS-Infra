// src/program/adapt_policy/adapt_policy.cpp - adaptive-tier env switches + draft-costs key.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; behaviour unchanged.
#include "strata/program/adapt_policy.hpp"
#include <cuda_runtime.h>
#include <cstdlib>
#include <filesystem>
#include <system_error>

namespace strata::program {

/// #463's A/B: STRATA_ADAPT_NOWAIT=1 lets a verify window start before the adaptive tier's copies have landed (0.1.37)
bool adapt_nowait() {
    static const bool v = [] { const char* e = std::getenv("STRATA_ADAPT_NOWAIT"); return e && e[0] == '1'; }();
    return v;
}

/// #463 without the stall: a verify window takes the adaptive tier's previous swaps only once they are this many windows
/// old, and then waits for their copies (which have landed by then).  The window that first computes a swapped-in expert on
/// the GPU depends only on the window count, as with #463's wait, so the answers are as reproducible.  Default 1 = #463 and
/// 0.1.39 (the very next window waits for the copies: ~4.6 ms per window on an RTX 2060 SUPER over PCIe 3.0 x8); lag 2 is
/// opt-in (STRATA_ADAPT_LAG=2).  The batch paths, --pipeline-windows and the peer tier are not lagged.  (#764)
int adapt_lag() {
    static const int v = [] { const char* e = std::getenv("STRATA_ADAPT_LAG"); return e ? std::max(1, std::atoi(e)) : 1; }();
    return v;
}

/// STRATA_ADAPT_OVERLAP=1: the adaptive tier's copies land while the next decode window already runs.  The window
/// sees the swapped-in experts as resident from its first layer, exactly as after #463's wait (so the tokens are the same
/// ones); what changes is only when the bytes arrive: the copies go in layer order and the verify window holds a layer's
/// plan back until that layer's copies have landed (AdaptGate in strata/core/verify.hpp).  The ~10 ms a 96-swap round
/// took at the next window's start (PCIe 3.0 x16, Q2_0) is then hidden behind the window.  Opt-in on every backend
/// (=1 turns it on); the startup log names the state, and why when it cannot run.
bool adapt_overlap() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_ADAPT_OVERLAP");
        // Opt-in on every backend (#2010).  Windows CUDA since 0.1.43: an RTX 5070 decoded Q2_0 2.6% slower with it
        // (story decode, -2.1% code), IQ3_XXS no faster.  Linux CUDA was on by default from 0.1.43 (same tokens, +5.5..8.3%
        // decode on an A4000, +4.4% on a P100) until an RTX 5090 Laptop (WSL2, Core Ultra 9 275HX, native IQ3_XXS pack,
        // --expert-cache-per-layer) decoded 21% slower with it: 84.6 vs 106.6 tok/s medians of 5 generations of 256
        // tokens from one build, the slowest of the fast run above the fastest of the slow one.
        return e && e[0] == '1';
    }();
    return v;
}

/// --draft-costs: what a learned draft cost table is valid for.  The engine version and backend, every visible card (name, compute
/// capability, memory), the driver and runtime versions, the adaptive tier's timing switches and the cost-aware window, and the
/// engine's own command line (a file argument by its name and size, so a moved install keeps its table and another model file does
/// not), without the table's own flags.  Any change re-learns the table once; nothing in it changes from start to start.
std::string draft_costs_key(int argc, char** argv, const std::string& extra, bool spec_cost) {
    std::string k = "engine " STRATA_VERSION;
#if defined(STRATA_GPU_METAL)
    k += "|metal";
#elif defined(STRATA_USE_HIP)
    k += "|hip";
#else
    k += "|cuda";
#endif
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { n = 0; (void) cudaGetLastError(); }
    k += "|cards " + std::to_string(n);
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) { (void) cudaGetLastError(); continue; }
        k += std::string("|") + prop.name + " cc " + std::to_string(prop.major) + "." + std::to_string(prop.minor) + " " +
             std::to_string((unsigned long long) (prop.totalGlobalMem >> 20)) + " MiB";
    }
#if !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    int drv = 0, rt = 0;
    if (cudaDriverGetVersion(&drv) != cudaSuccess) { drv = 0; (void) cudaGetLastError(); }
    if (cudaRuntimeGetVersion(&rt) != cudaSuccess) { rt = 0; (void) cudaGetLastError(); }
    k += "|driver " + std::to_string(drv) + " runtime " + std::to_string(rt);
#endif
    k += std::string("|nowait ") + (adapt_nowait() ? "1" : "0") + " lag " + std::to_string(adapt_lag()) + " spec_cost " + (spec_cost ? "1" : "0");
    k += "|args";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--draft-costs" || a == "--draft-costs-key") { ++i; continue; }
        std::error_code ec;
        const std::filesystem::path p(std::u8string(a.begin(), a.end()));
        const size_t cut = a.find_last_of("/\\");
        std::string base = cut == std::string::npos ? a : a.substr(cut + 1);
        if (base.empty() && cut != std::string::npos) base = a;   // a path ending in a separator: keep it whole
        if (a.size() > 1 && a[0] != '-' && std::filesystem::is_regular_file(p, ec)) {
            const auto sz = std::filesystem::file_size(p, ec);
            k += " " + base + ":" + std::to_string(ec ? 0ull : (unsigned long long) sz);
        } else if (a.size() > 1 && a[0] != '-' && std::filesystem::is_directory(p, ec)) {
            k += " " + base + "/";
        } else {
            k += " " + a;
        }
    }
    if (!extra.empty()) k += "|server " + extra;
    return k;
}

/// STRATA_ADAPT_FETCH (opt-in): 1 = the PCIe share also admits into the VRAM tier (ExpertDispatch::fetch_admit), beside
/// the tier's own copies from RAM; 2 = instead of them (the tier's counts still decay).  STRATA_ADAPT_FETCH_MIN and
/// STRATA_ADAPT_FETCH_MARGIN: the admission's thresholds (default 1 and 0.5).
int adapt_fetch() {
    static const int v = [] { const char* e = std::getenv("STRATA_ADAPT_FETCH"); return e ? std::max(0, std::min(2, std::atoi(e))) : 0; }();
    return v;
}

/// ExpertDispatch::evict_sync where the tier does not wait for its copies; STRATA_ADAPT_EVICT_SYNC=0 turns it off.
bool adapt_evict_sync() {
    static const bool v = [] { const char* e = std::getenv("STRATA_ADAPT_EVICT_SYNC"); return e == nullptr || std::atoi(e) != 0; }();
    return v;
}


}  // namespace strata::program
