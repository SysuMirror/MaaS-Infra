// src/program/preflight/hw_prime.cpp - PLE direct-io probe + HIP hardware-queue priming.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; behaviour unchanged.
#include "strata/program/preflight.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::program {

// #1425 #1549 #1629: --ple-io direct (the default) does unbuffered random reads of the n-gram table; on some drives
// (DRAM-less NVMe, Windows unbuffered I/O) they run at 34 MB/s or 4-8 tok/s and a prompt reads layer 1 for minutes.
// Rows per second of a short cold probe: a few batches of random rows through the same batched reader a prompt chunk
// uses, stopped after ~0.6 s. Returns <= 0 when nothing could be measured.
double ple_direct_rows_per_s(strata::kernels::PleTable& t) {
    const uint64_t n = t.rows();
    if (n < 4096) return -1.0;
    constexpr size_t kTok = 4;   // 64 rows a batch
    std::vector<uint32_t> rows(kTok * 16);
    // one token's PLE rows are PLE_N_HEADS x PLE_HEAD_DIM floats = the compiled hidden size (2560 for Flash-Next, 4096 for q4_big): a
    // buffer of 2560 floats a token was a heap overflow of 24 KB at hidden 4096 (found by an ASan run; on Metal it landed in Apple's
    // shader-cache objects and the first pipeline of the first window died in MTLCompilerFSCache::getElementImpl)
    std::vector<float> out(kTok * (size_t) strata::kernels::PLE_N_HEADS * (size_t) strata::kernels::PLE_HEAD_DIM);
    uint64_t x = 0x9E3779B97F4A7C15ull ^ n;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t done = 0;
    double el = 0;
    for (int b = 0; b < 64; ++b) {
        for (auto& r : rows) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; r = (uint32_t) (x % n); }
        std::string e;
        if (!t.gather_batch(rows.data(), kTok, out.data(), e)) return -1.0;
        done += rows.size();
        el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > 0.6) break;
    }
    return el > 0 ? (double) done / el : -1.0;
}



#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
// The R9700 / RX 9000 "bimodal prompt speed" (0.2.0 known limit).  The runtime opens the process's hardware queues
// lazily, as the first stream of each kind is used, and the kernel's scheduler (MES) puts a queue on one of the
// card's compute pipes when the queue first gets work.  The loader threads reach their streams in a different order
// every start, so in about half of the starts the prompt path's two busy queues (the compute stream and the expert
// staging stream) landed on the SAME pipe: every one of the ~30,000 hand-offs of a prompt then waits for the pipe to
// switch queues, and a 4K prompt reads 13% slower (p620, 1,980 vs 2,290 tok/s).  Opening the queues here, one after
// the other on the main thread and before any other thread exists, makes the placement the same in every start (and
// it is the fast one).  Streams are destroyed again; the runtime keeps the queues.
//   Two queues are enough (R9700, "nn": 0 slow of 32 fresh starts, unprimed 10 of 32); five (nnnnh) fixed the starts too but cost
//   decode 2 to 3.6% and two expert slots, four normal ones did not even fix the starts.
//   STRATA_HIP_QUEUE_PRIME unset: gfx1200 / gfx1201 on Linux only, "nn" (not when GPU_MAX_HW_QUEUES is 1 or 2, #3480); "0": off; any other string is a spec
//   ('n' = a stream at the default priority, 'h' = at the highest) for experiments on other cards.
void prime_hw_queues() {
    const char* env = std::getenv("STRATA_HIP_QUEUE_PRIME");
    if (env != nullptr && std::strcmp(env, "0") == 0) return;
    const char* pv = std::getenv("STRATA_PRIMARY_DEVICE");
    const int dev = pv != nullptr && std::atoi(pv) > 0 ? std::atoi(pv) : 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || dev >= n_dev) { (void) cudaGetLastError(); return; }
    const char* spec = env != nullptr && env[0] != 0 ? env : nullptr;
    if (spec == nullptr) {
#if defined(_WIN32)
        return;
#else
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || !strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName)) {
            (void) cudaGetLastError();
            return;
        }
        // #3480: with the runtime capped to two hardware queues (GPU_MAX_HW_QUEUES=1 or 2, the user's own setting) the two
        // primed queues are all of them: the high-priority draft stream and the side stream share them and a 4K prompt
        // reads 39% slower (RX 9060 XT, 681-753 against 1188-1238 tok/s).  Not primed then; a spec in
        // STRATA_HIP_QUEUE_PRIME still is.
        const char* cap = std::getenv("GPU_MAX_HW_QUEUES");
        if (cap != nullptr && std::atoi(cap) >= 1 && std::atoi(cap) <= 2) {
            std::fprintf(stderr, "strata generate: GPU queues not primed: GPU_MAX_HW_QUEUES=%s leaves none for the draft stream "
                                 "(STRATA_HIP_QUEUE_PRIME=nn primes them anyway)\n", cap);
            return;
        }
        spec = "nn";
#endif
    }
    if (dev != 0 && cudaSetDevice(dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    void* buf = nullptr;
    if (cudaMalloc(&buf, 256) != cudaSuccess) { (void) cudaGetLastError(); return; }
    int lo = 0, hi = 0;
    const bool have_prio = hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess;
    std::vector<cudaStream_t> ss;
    for (const char* c = spec; *c != 0; ++c) {
        cudaStream_t s = nullptr;
        const bool ok = (*c == 'h' && have_prio) ? hipStreamCreateWithPriority(&s, hipStreamNonBlocking, hi) == hipSuccess
                                                 : cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
        if (!ok) continue;
        cudaMemsetAsync(buf, 0, 256, s);
        cudaStreamSynchronize(s);
        ss.push_back(s);
    }
    for (cudaStream_t s : ss) cudaStreamDestroy(s);
    cudaFree(buf);
    (void) cudaGetLastError();
    std::fprintf(stderr, "strata generate: opened %zu GPU queues in a fixed order (STRATA_HIP_QUEUE_PRIME=0 turns it off)\n", ss.size());
}
#endif


}  // namespace strata::program
