// src/program/residency_check/residency_check.cpp - residency read-back + startup GPU report.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; behaviour unchanged.
#include "strata/program/residency_check.hpp"
#include "strata/program/gpu_report.hpp"
#include "strata/core/on_device.hpp"
#include <cuda_runtime.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace strata::program {

/// STRATA_ADAPT_CHECKRES=1: before a verify window, the device's residency table read back into `back` and
/// compared with the host's (the pool's plan); the mismatched entries, the first ones reported.
int64_t res_check(const int32_t* d_res, const std::vector<int32_t>& host_res, std::vector<int32_t>& back,
                  int64_t n_expert, int64_t window) {
    if (cudaMemcpy(back.data(), d_res, host_res.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "strata: res check: the read-back failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 0;
    }
    static int printed = 0;
    int64_t bad = 0;
    for (size_t i = 0; i < host_res.size(); ++i)
        if (back[i] != host_res[i]) {
            ++bad;
            if (printed < 20) {
                ++printed;
                std::fprintf(stderr, "strata: res check: window %lld layer %lld expert %lld: host %d, device %d\n",
                             (long long) window, (long long) (i / (size_t) n_expert), (long long) (i % (size_t) n_expert),
                             (int) host_res[i], (int) back[i]);
            }
        }
    return bad;
}

/// #3797: when the engine cannot start for lack of GPU memory, the cards' free and total memory and the largest other
/// programs that hold some, as a warning added to the message that says it (program/gpu_report.hpp). Best effort: a
/// card that cannot be asked, or a driver that does not list its programs, is left out or said so; it never changes the
/// failure and never throws. `devices`: the CUDA ordinals to report (duplicates are skipped).
void print_startup_gpu_report(const std::vector<int>& devices) {
    namespace gr = strata::program::gpu_report;
    std::vector<gr::Card> cards;
    int count = 0, prev = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) { (void) cudaGetLastError(); return; }
    if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
    std::vector<int> seen;
    for (const int d : devices) {
        if (d < 0 || d >= count || std::find(seen.begin(), seen.end(), d) != seen.end()) continue;
        seen.push_back(d);
        if (cudaSetDevice(d) != cudaSuccess) { (void) cudaGetLastError(); continue; }   // no context fits there either
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { (void) cudaGetLastError(); continue; }
        gr::Card c;
        c.index = d;
        c.free_mib = (uint64_t) (free_b >> 20);
        c.total_mib = (uint64_t) (total_b >> 20);
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) == cudaSuccess) c.name = prop.name;
        else (void) cudaGetLastError();
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        char bus[64] = {};
        if (cudaDeviceGetPCIBusId(bus, (int) sizeof bus, d) == cudaSuccess) c.processes_known = gr::query_other_processes(bus, c.processes);
        else (void) cudaGetLastError();
#endif
        cards.push_back(std::move(c));
    }
    if (prev >= 0 && prev < count) (void) cudaSetDevice(prev);
    (void) cudaGetLastError();
    if (cards.empty()) return;
#if defined(_WIN32)
    const uint32_t self = (uint32_t) GetCurrentProcessId();
#else
    const uint32_t self = (uint32_t) getpid();
#endif
    std::fprintf(stderr, "strata generate: GPU memory right now (best effort):\n%s\n",
                 gr::format_gpu_memory_report(cards, self).c_str());
}

/// The pre-launch hook's patch: the changed entries of the host's residency table (`idx`) as (index, entry) pairs into
/// the mapped `pairs` (room for `cap`); their count, or -1 when they do not fit (then the whole table goes up).
int64_t res_patch_pairs(const std::vector<int32_t>& idx, const std::vector<int32_t>& host_res, int32_t* pairs, size_t cap) {
    if (pairs == nullptr || idx.size() > cap) return -1;
    for (size_t k = 0; k < idx.size(); ++k) {
        pairs[2 * k] = idx[k];
        pairs[2 * k + 1] = host_res[(size_t) idx[k]];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return (int64_t) idx.size();
}


/// Mapped host memory for res_patch_pairs (portable: every card of a layer split reads it), or null.  The kernels read
/// it at the host's address: each of `devs` (-1: the current device) must map it there, else the whole table goes up.
int32_t* res_pairs_alloc(size_t cap, const std::vector<int>& devs) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, cap * 2 * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    for (int dev : devs) {
        const strata::core::OnDevice on(dev);
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess || d != p) {
            (void) cudaGetLastError();
            cudaFreeHost(p);
            return nullptr;
        }
    }
    return (int32_t*) p;
}

}  // namespace strata::program
