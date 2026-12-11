// src/program/serve_env/serve_env.cpp - the serve env-switch readers and page-locking tools.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; behaviour unchanged.
#include "strata/program/serve_env.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/core/spill_gate.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::program {

bool pipe_byield_nodrain_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PIPE_BYIELD_NODRAIN");
        return v && v[0] != '0';
    }();
    return on;
}
// STRATA_ADMIT_MERGE_FIRST=1 (read once; off by default): a batch admission reads the last prompt tokens of its last
// windowed part (up to a window's max_t, the last prompt token included) and its first token in ONE window instead of
// the part's last windows and a window of the last token alone.  A row computes what it computes in any window while
// every expert is in VRAM, and row T-1 is the first window's position with its history and its Philox draw, so the
// token and the state are the same; the rows before it commit as the prompt windows commit them
bool admit_merge_first_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ADMIT_MERGE_FIRST");
        return v && v[0] != '0';
    }();
    return on;
}
// STRATA_CKPT_POOL=1 (read once; off by default): the serve loop keeps the running-state vectors of the conversation
// checkpoints it drops (evicted, pruned, a batch slot's old one) and saves the next checkpoint into them, so a save
// resizes nothing (no zero-fill of ~118 MB of fresh vectors) and a slot's copy reuses their pages.  Every byte is
// overwritten by the copy, so the checkpoints are the same
bool park_async_env() {   // STRATA_PARK_ASYNC (strata/core/conversation_snapshot.hpp)
    static const bool on = [] { const char* v = std::getenv("STRATA_PARK_ASYNC"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_CKPT_POOL: unset = the engine's default (on in a single-stage serve with a conversation cache: park_pool_plan), 0 = off, any
// other value = on.  -1 unset, 0 off, 1 on (read once)
int ckpt_pool_env_state() {
    static const int state = [] {
        const char* v = std::getenv("STRATA_CKPT_POOL");
        return v ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    return state;
}
bool ckpt_pool_env() { return ckpt_pool_env_state() == 1; }
// STRATA_CKPT_POOL_READY=N (opt-in, N = 1..16, read once; only with the pool on, STRATA_CKPT_POOL): the pool keeps N ready
// checkpoints, each a running-state image with its pages in (~118 MB on Qwen3.8-Flash-Next), allocated on a background
// thread after any take.  Unset: the pool holds the dropped checkpoints only, as with STRATA_CKPT_POOL=1 before - that
// variable alone allocates nothing ahead of time and its value is not a count.
// The engine's own count when STRATA_CKPT_POOL_READY is unset (park_pool_plan, set once at the start of a serve with a cache)
std::atomic<size_t>& ckpt_pool_ready_default() { static std::atomic<size_t> n{0}; return n; }
size_t ckpt_pool_ready_env() {
    static const long env = [] {
        const char* v = std::getenv("STRATA_CKPT_POOL_READY");
        return v ? std::atol(v) : -1L;
    }();
    if (env < 0) return ckpt_pool_ready_default().load();
    return env >= 1 ? (size_t) std::min(16L, env) : (size_t) 0;
}
// how many dropped checkpoints the pool keeps (a batch admission drops and takes about two): 2, or more when STRATA_CKPT_POOL_READY asks
size_t ckpt_pool_cap_env() { return std::max<size_t>(2, ckpt_pool_ready_env()); }
// STRATA_PARK_SEGPOOL_MIB=N (read once; Linux only, inert where the OS layer is not written - Windows, macOS): the host buffers of parked
// conversations (K/V segments of 512 KiB and more) come from one arena of N MiB (at most a quarter of the conversation cache) that a
// background thread makes resident, so a park's first touch of fresh pages is paid once at start instead of at every park (include/
// strata/core/conversation_segment_pool.hpp).  Unset: the engine's default, min(2 GiB, a quarter of the cache) in 64 MiB steps
// (park_pool_policy.hpp); 0: off (a diagnostic switch).  Its idle bytes count against --conversation-cache-mib and are given back
// before any parked conversation is evicted and before the RAM floor is reached.  Every byte a park writes is the same; only where
// the buffers live differs.  -1: unset.
long long park_segpool_env_mib() {
    static const long long mib = [] {
        const char* v = std::getenv("STRATA_PARK_SEGPOOL_MIB");
        if (v == nullptr) return -1LL;
        const long long n = std::atoll(v);
        return n > 0 ? n : 0LL;
    }();
    return mib;
}
// STRATA_CKPT_THREADS=1 (read once; off by default): a layer split's checkpoint saves every stage's part at once, the
// first on the calling thread and each later stage's on a thread of its own device (kept for the process: the copies'
// private streams are per thread), instead of one stage after the other.  Each part is the same copy of the same state
bool ckpt_threads_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_CKPT_THREADS");
        return v && v[0] != '0';
    }();
    return on;
}
// STRATA_SLOT_CKPT_MOVE=1 (read once; off by default): a batch admission MOVES its own turn checkpoint into the slot
// instead of copying it (~112 MB of host vectors).  The main session's chain no longer holds it, so the request path
// looks for it in the slots' checkpoints too: while the main session's cells still hold its tokens it is restored there
// as before (no K/V copy), else an active slot holding it gives it back like an idle one (a second request with the
// same history).  The same bytes are restored from another container, so the tokens are the same.  It keeps the
// dropped checkpoints' storage as STRATA_CKPT_POOL does (the slot's old checkpoint is the next save's)
bool slot_ckpt_move_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SLOT_CKPT_MOVE");
        return v && v[0] != '0';
    }();
    return on;
}
// STRATA_SLOT_COPY_BATCHSYNC=1 (read once; off by default): the direct slot copy (STRATA_SLOT_COPY_DIRECT) only queues
// its copies on each device's private copy stream and synchronizes every device once at the end, instead of waiting
// for each of its ~116 copies.  A streamed K/V state's residency refresh waits for its copies through an event.  The
// same copies in the same order on one stream, so the slot holds the same bytes
bool slot_copy_batchsync_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SLOT_COPY_BATCHSYNC");
        return v && v[0] != '0';
    }();
    return on;
}

// perf-review D-4: the lent slots are refilled with queued copies and one wait; STRATA_REFILL_BLOCKING=1 waits on each
// A file-backed arena on AMD (STRATA_ARENA_MMAP; the engine raises ROCclr's pin-in-place threshold, see main): an
// adaptive swap copies one expert straight from the mapped file.  Through ROCclr's staging that copy blocks the host
// (decode windows of 150+ ms); instead the batch's pages are locked here for the async copies and unlocked when they
// have landed (unpin_blobs), so the release that follows can hand them back.  Neighbouring experts share a page and
// a copy from a range only PART of which is registered fails ("invalid argument"), so the page ranges are merged
// first and each merged span is registered once.  A span that does not register is copied through the staging
// path.  Portable: a layer split copies to either card.
// Whether pin_blobs locks anything (AMD on Linux with STRATA_ARENA_MMAP=1): the callers only gather the swaps' spans
// then - `blob()` is not free (it counts reads, and the file tier may assemble the blob), so the default runs skip it.
bool pin_blobs_on() {
#if (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)) && !defined(_WIN32)
    static const bool on = std::getenv("STRATA_ARENA_MMAP") && std::getenv("STRATA_ARENA_MMAP")[0] == '1';
    return on;
#else
    return false;
#endif
}
// #884 (HIP, opt-in STRATA_HIP_ADAPT_KERNEL_COPY=1): an adaptive swap's host-to-device copy as a kernel on the refill stream
// instead of a copy-engine (SDMA) memcpy.  2x RX 6900 XT hung after a long prompt only with the MMQ prompt path, adaptive swaps
// AND SDMA together (any one off avoids it; the barrier packet that never passes is a ROCm-side problem, #884).  This keeps
// the swaps off SDMA without turning SDMA off for the prompt read (HSA_ENABLE_SDMA=0 costs 10-24% of it).  Needs the source to
// be mapped, 16-byte aligned memory (the registered arena); anything else takes the normal cudaMemcpyAsync.
cudaError_t adapt_copy_h2d(void* dst, const void* src, size_t bytes, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    static const bool kernel = [] {
        const char* e = std::getenv("STRATA_HIP_ADAPT_KERNEL_COPY");
        const bool on = e != nullptr && e[0] == '1';
        if (on) std::fprintf(stderr, "strata: STRATA_HIP_ADAPT_KERNEL_COPY=1: adaptive swaps copy with a kernel, not SDMA (#884)\n");
        return on;
    }();
    if (kernel && bytes % 16 == 0 && ((uintptr_t) src & 15) == 0 && ((uintptr_t) dst & 15) == 0) {
        void* dsrc = nullptr;
        if (cudaHostGetDevicePointer(&dsrc, const_cast<void*>(src), 0) == cudaSuccess && dsrc != nullptr) {
            strata::kernels::copy_from_mapped((float*) dst, (const float*) dsrc, (int64_t) (bytes / 4), (void*) st);
            return cudaGetLastError();
        }
        (void) cudaGetLastError();   // not registered / not mapped: the ordinary copy
    }
#endif
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st);
}
int pin_blobs(std::vector<std::pair<uintptr_t, uintptr_t>> r, std::vector<void*>& live) {
    int failed = 0;   // ranges left pageable (a copy from them still works, through the driver's staging)
#if (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)) && !defined(_WIN32)
    if (!pin_blobs_on() || r.empty()) return 0;
    for (auto& [a, e] : r) { a &= ~(uintptr_t) 4095; e = (e + 4095) & ~(uintptr_t) 4095; }
    std::sort(r.begin(), r.end());
    size_t k = 0;
    for (size_t i = 1; i < r.size(); ++i) {
        if (r[i].first <= r[k].second) r[k].second = std::max(r[k].second, r[i].second);
        else r[++k] = r[i];
    }
    r.resize(k + 1);
    for (const auto& [a, e] : r) {
        if (cudaHostRegister((void*) a, (size_t) (e - a), cudaHostRegisterReadOnly | cudaHostRegisterPortable) ==
            cudaSuccess)
            live.push_back((void*) a);
        else {
            (void) cudaGetLastError();
            ++failed;
        }
    }
#else
    (void) r; (void) live;
#endif
    return failed;
}
void unpin_blobs(std::vector<void*>& v) {
    for (void* p : v) (void) cudaHostUnregister(p);
    (void) cudaGetLastError();
    v.clear();
}

// STRATA_RSS_TRACE=1: the process's mapped file pages (the arena) at a startup step - who reads the arena back
void rss_probe(const char* where) {
    static const bool on = std::getenv("STRATA_RSS_TRACE") != nullptr;
    if (!on) return;
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, "RssFile:", 8) == 0) { kb = std::atoll(line + 8); break; }
    std::fclose(f);
    std::fprintf(stderr, "strata rss: %s: RssFile %.2f GiB\n", where, (double) kb / (1024.0 * 1024.0));
    std::fflush(stderr);
}

bool refill_blocking() {
    static const bool v = std::getenv("STRATA_REFILL_BLOCKING") != nullptr;
    return v;
}

using Clock = std::chrono::steady_clock;

// --pipeline-windows: every STRATA_PIPELINE_* test and tuning variable (THETA, FORCE_MISS, SWITCH, LOG, TRACE, DOOM_SKIP,
// LOOKUP_PON, PRESTAGE, AGREE, SNAP_OVERLAP, SPEC_DEPTH) is read only with STRATA_PIPELINE_DEBUG=1; without it the
// defaults apply.
const char* pipe_dbg_env(const char* name) {
    static const bool on = [] { const char* v = std::getenv("STRATA_PIPELINE_DEBUG"); return v != nullptr && v[0] != 0 && v[0] != '0'; }();
    return on ? std::getenv(name) : nullptr;
}


// May a start short of VRAM be moved off the GPU (strata/core/spill_gate.hpp)?  A discrete card only: not Metal, not an integrated GPU (Strix Halo and the other APUs share the host's RAM).
bool spill_discrete_gpu() {
#if defined(STRATA_GPU_METAL)
    return strata::spill_allowed(true, false);
#else
    static const bool ok = [] {
        int d = 0;
        cudaDeviceProp pr{};
        if (cudaGetDevice(&d) != cudaSuccess || cudaGetDeviceProperties(&pr, d) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        return strata::spill_allowed(false, pr.integrated != 0);
    }();
    return ok;
#endif
}


}  // namespace strata::program
