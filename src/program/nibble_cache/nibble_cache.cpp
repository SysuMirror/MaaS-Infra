// src/program/nibble_cache/nibble_cache.cpp - nibble slot sizing + the switch's refusal text.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; behaviour unchanged.
#include "strata/program/nibble_cache.hpp"
#include "strata/program/options.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::program {
namespace nib = strata::core::nibble;

/// The largest slot an expert cache can hold for this pack: the GGUF `max_blob`, or a converted layer's 4-bit slot when
/// that is larger (the sizings that count slots of the largest blob would otherwise come out short of a full cache and
/// leave converted experts out of VRAM, which the switch refuses).  `max_blob` exactly with the switch off.
uint64_t nibble_max_slot_bytes() {
    const auto& lay = strata::kernels::cpu::expert_layout();
    uint64_t m = lay.max_blob;
    if (nib::any_on())
        for (int64_t l = 0; l < lay.n_layers; ++l) m = std::max<uint64_t>(m, nib::slot_bytes(l));
    return m;
}


/// With STRATA_EXPERT_NIBBLE=1, why this start cannot have 4-bit slots (empty: nothing here stops it): what the build,
/// the GPUs, the environment and the options decide, before anything is allocated.  The full residency, the loans and
/// the prompt chunk are checked where they are known.
std::string nibble_refusal(const Options& o) {
    const nib::Config& c = nib::config();
    if (!c.error.empty()) return c.error;
#if !STRATA_EXPERT_NIBBLE_BUILT || !defined(STRATA_NATIVE_EXPERTS)
    (void) o;
    return "the 4-bit slots and their kernels are in the CUDA build with STRATA_EXPERIMENTAL_SM60 and native experts only";
#else
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void) cudaGetLastError();
        return "no CUDA device";
    }
    for (int d = 0; d < count; ++d) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return "cannot read CUDA" + std::to_string(d) + "'s properties";
        }
        if (p.major != 6 || p.minor != 0)
            return "CUDA" + std::to_string(d) + " (" + p.name + ") is compute capability " + std::to_string(p.major) + "." +
                   std::to_string(p.minor) + ": the 4-bit slots are for compute capability 6.0 (GP100) only";
    }
    if (std::string e = nib::env_conflicts(); !e.empty()) return e;
    if (o.peer_device >= 1) return "--peer-device (its cache holds GGUF blobs)";
    for (size_t r = 0; r < o.expert_cache_remote.size(); ++r)
        if (o.expert_cache_remote[r] > 0 || o.expert_cache_remote_auto[r])
            return "remote expert caches (--expert-cache-device1..3 hold GGUF blobs)";
    if (o.kv_grow) return "--kv-grow (the elastic K/V moves slots at their GGUF size)";
    if (o.vram_elastic) return "--vram-elastic (it refills slots with GGUF blobs)";
    if (o.expert_profile.empty())
        return "no --expert-profile (every expert must be VRAM-resident from the profile fill)";
    if (o.expert_cache == 0) return "--expert-cache 0 (no VRAM slots to convert)";
    return {};
#endif
}


}  // namespace strata::program
