// src/core/kv_host_pool.cpp - the paged host block pool + ensure/free + prefix-share index (S2 core).
// [SSE decouple 2026-12-09] extracted VERBATIM from src/core/layer.cpp; behaviour unchanged.  layer.cpp keeps
// the gather/scatter/dump snapshot helpers and the SharedKV byte-delta sharing, and reaches the pool through
// kv_host_pool() / host_pool_init() / kv_paged_enabled() declared in strata/core/kv_host_pool.hpp.
#include "strata/core/kv_host_pool.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/prefix_share.hpp"   // [SSE prefix-share] content-addressed prefix-block index
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_q8.hpp"
#include <cuda_runtime.h>
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace strata::core {
using strata::kernels::QsaShapes;

bool kv_paged_enabled() {
    static const bool on = [] { const char* e = std::getenv("STRATA_KV_PAGED_HOST"); return e && e[0] == '1'; }();
    return on;
}

namespace {
HostBlockPool g_host_pool;             // single device pair shares one pool (portable pinned); per-dev lazy init
int64_t g_pool_block_bytes = 0;

// commit one chunk: make its pages resident + zero + GPU-mapped (registered).  Caller holds g_host_pool.mu.
void pool_chunk_commit(int64_t c) {
    HostBlockPool& P = g_host_pool;
    if (P.chunk_on[(size_t) c]) return;
    const int64_t b0 = c * P.chunk_blocks;
    const int64_t nblk = std::min<int64_t>(P.chunk_blocks, P.nblocks - b0);
    for (int a = 0; a < 4; ++a) {
        uint8_t* p = P.host[a] + b0 * P.bb[a];
        const size_t len = (size_t)(nblk * P.bb[a]);
        std::memset(p, 0, len);   // fault in + zero (range is RW from init; no mprotect — that poisons the GPU context)
        if (cudaHostRegister(p, len, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess)
            std::fprintf(stderr, "strata PagedAttention: chunk register failed (run %d)\n", a);
    }
    P.chunk_on[(size_t) c] = 1;
    ++P.committed_chunks;
    if (std::getenv("STRATA_PAGED_DEBUG"))
        std::fprintf(stderr, "[pool_phys] commit chunk %lld -> %lld chunks resident (~%.2f GiB)\n",
                     (long long)c, (long long)P.committed_chunks, (double)(P.committed_chunks * P.chunk_blocks * g_pool_block_bytes) / 1073741824.0);
}
// release one empty chunk: unmap from GPU, drop physical pages, guard the virtual range.  Caller holds mu.
void pool_chunk_release(int64_t c) {
    HostBlockPool& P = g_host_pool;
    if (!P.chunk_on[(size_t) c]) return;
    const int64_t b0 = c * P.chunk_blocks;
    const int64_t nblk = std::min<int64_t>(P.chunk_blocks, P.nblocks - b0);
    for (int a = 0; a < 4; ++a) {
        uint8_t* p = P.host[a] + b0 * P.bb[a];
        const size_t len = (size_t)(nblk * P.bb[a]);
        const cudaError_t ue = cudaHostUnregister(p);
        if (ue != cudaSuccess) {
            std::fprintf(stderr, "[pool_phys] unregister run %d chunk %lld FAILED: %s (len=%zu ptr=%p)\n",
                         a, (long long)c, cudaGetErrorString(ue), len, (void*)p);
            (void) cudaGetLastError();   // clear so it does not poison the next launch
            continue;                    // keep this run registered; do not drop pages we still map
        }
        madvise(p, len, MADV_DONTNEED);   // hand physical pages back to the OS (range stays RW; no mprotect)
    }
    P.chunk_on[(size_t) c] = 0;
    --P.committed_chunks;
    if (std::getenv("STRATA_PAGED_DEBUG"))
        std::fprintf(stderr, "[pool_phys] release chunk %lld -> %lld chunks resident (~%.2f GiB)\n",
                     (long long)c, (long long)P.committed_chunks, (double)(P.committed_chunks * P.chunk_blocks * g_pool_block_bytes) / 1073741824.0);
}
} // namespace

HostBlockPool& kv_host_pool() { return g_host_pool; }

void host_pool_init(const QsaShapes& s) {
    std::lock_guard<std::mutex> lk(g_host_pool.mu);
    if (g_host_pool.ready) return;
    const int64_t rows = (int64_t) s.n_head_kv * s.page_size;
    g_host_pool.bb[0] = rows * s.head_dim;                       // k_q codes
    g_host_pool.bb[1] = rows * s.head_dim;                       // v_q codes
    g_host_pool.bb[2] = rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;  // k_scale
    g_host_pool.bb[3] = g_host_pool.bb[2];                       // v_scale
    int64_t nb = 2000000;
    if (const char* e = std::getenv("STRATA_KV_POOL_BLOCKS")) nb = std::max<int64_t>(1024, std::atoll(e));
    g_host_pool.nblocks = nb;
    const char* lz = std::getenv("STRATA_KV_POOL_LAZY");
    // [SSE 2026-12-08] EXPERIMENTAL, default OFF: dynamic cudaHostRegister/Unregister of pool sub-ranges while the
    // engine runs poisons the CUDA context ("kv_stream: reset: invalid argument" -> crash).  The safe default is the
    // fixed cudaHostAlloc pool.  True lazy physical memory needs a redesign (cudaFreeHost chunks + kernel addressing,
    // or a quiesce-safe release); do not enable on production until that is solved.
    g_host_pool.lazy = lz && lz[0] == '1';
    const char* rel = std::getenv("STRATA_KV_POOL_RELEASE");
    g_host_pool.release_on = rel && rel[0] == '1';
    if (const char* e = std::getenv("STRATA_KV_POOL_CHUNK")) g_host_pool.chunk_blocks = std::max<int64_t>(64, std::atoll(e));
    g_host_pool.nchunks = (nb + g_host_pool.chunk_blocks - 1) / g_host_pool.chunk_blocks;
    if (g_host_pool.lazy) {
        for (int a = 0; a < 4; ++a) {
            const uint64_t bytes = (uint64_t) nb * g_host_pool.bb[a];
            void* h = mmap(nullptr, (size_t) bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (h == MAP_FAILED) { std::fprintf(stderr, "strata PagedAttention: lazy pool reserve run %d failed (%.2f GiB)\n", a, (double) bytes / 1073741824.0); g_host_pool.host[a] = nullptr; continue; }
            g_host_pool.host[a] = (uint8_t*) h;
            g_host_pool.base[a] = (uint8_t*) h;   // UVA: registered host ptr is its own device alias
        }
        g_host_pool.chunk_used.assign((size_t) g_host_pool.nchunks, 0);
        g_host_pool.chunk_on.assign((size_t) g_host_pool.nchunks, 0);
    } else {
        for (int a = 0; a < 4; ++a) {
            void* h = nullptr; void* d = nullptr;
            const uint64_t bytes = (uint64_t) nb * g_host_pool.bb[a];
            if (strata::core::host_alloc_guarded(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
                std::fprintf(stderr, "strata PagedAttention: host pool run %d alloc failed (%.2f GiB)\n", a, (double) bytes / 1073741824.0);
                g_host_pool.base[a] = nullptr; continue;
            }
            g_host_pool.base[a] = (uint8_t*) d;
            std::memset(h, 0, (size_t) bytes);
        }
    }
    g_host_pool.ref.assign((size_t) nb, 0);
    g_host_pool.free_list.reserve((size_t) nb);
    for (int64_t i = nb - 1; i >= 0; --i) g_host_pool.free_list.push_back((int32_t) i);
    g_pool_block_bytes = g_host_pool.bb[0] + g_host_pool.bb[1] + g_host_pool.bb[2] + g_host_pool.bb[3];
    g_host_pool.ready = g_host_pool.base[0] && g_host_pool.base[1] && g_host_pool.base[2] && g_host_pool.base[3];
    std::fprintf(stderr, "strata PagedAttention: host block pool %lld blocks x %lld B = %.2f GiB virtual (%s, chunk=%lld blocks)\n",
                 (long long) nb, (long long) g_pool_block_bytes, (double) (nb * g_pool_block_bytes) / 1073741824.0,
                 g_host_pool.lazy ? "LAZY: physical on demand, released when idle" : "fixed pinned", (long long) g_host_pool.chunk_blocks);
}

bool qsa_kv_paged_on() { return kv_paged_enabled(); }

bool qsa_kv_paged_ensure(const QsaState& st, const ModelGeometry& g, int64_t pos_lo, int64_t pos_hi, void* stream) {
    if (!kv_paged_enabled() || st.kv_mode != 1 || st.map.host_block == nullptr) return true;
    // [SSE PagedAttention] allocation is host-side and must NOT run inside graph capture (the sync is illegal
    // there and the table update would be baked).  Skip during capture; the real launch (non-capture) allocates.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing((cudaStream_t) stream, &cap);
    if (cap != cudaStreamCaptureStatusNone) return true;
    const QsaShapes s = qsa_shapes(g);
    const int64_t bhi = pos_hi / s.page_size + 1;   // [SSE fix] exclusive end: block containing pos_hi is pos_hi/page_size, +1
    if (bhi <= st.paged_frontier + 1) return true;   // already allocated up to here: no-op (the common case)
    const int64_t blo = st.paged_frontier + 1;
    std::vector<int32_t> vals; vals.reserve((size_t) (bhi - blo));
    {
        std::lock_guard<std::mutex> lk(g_host_pool.mu);
        for (int64_t b = blo; b < bhi && b < st.map.n_blocks; ++b) {
            if (g_host_pool.free_list.empty()) { std::fprintf(stderr, "strata PagedAttention: host pool exhausted\n"); return false; }
            int32_t pb = g_host_pool.free_list.back(); g_host_pool.free_list.pop_back();
            g_host_pool.ref[(size_t) pb] = 1; vals.push_back(pb);
            if (g_host_pool.lazy) {   // commit this block's chunk (resident + GPU-mapped) before the table points at it
                const int64_t c = pb / g_host_pool.chunk_blocks;
                if (!g_host_pool.chunk_on[(size_t) c]) pool_chunk_commit(c);
                ++g_host_pool.chunk_used[(size_t) c];
            }
        }
    }
    if (!vals.empty()) {
        // [SSE fix 2026-12-08] the host_block table lives on the STATE'S OWNING device.  A layer-split's main session
        // spans both cards, and the prefill entry ensure iterates every stage's states on one device: issuing the
        // stage-1 table H2D while device 0 is current fails/lags on cards without P2P peer access (RTX 4090D), so the
        // table is still -1 when the prefill append reads it -> the host-mirror write is skipped (hb<0 guard) -> the
        // stage-1 host pool stays zero -> admission copies zeros -> decode attends to empty KV (dual-card corruption).
        // Make the owning device current and write BLOCKING so the table is landed before any reader (append/resolve)
        // runs, on every device.  The update is a few ints; the pump/prefill order their kernels after ensure returns.
        int prevdev = -1; cudaGetDevice(&prevdev);
        cudaPointerAttributes attr{}; cudaPointerGetAttributes(&attr, st.map.host_block);
        const int pdev = attr.device;
        if (pdev != prevdev) cudaSetDevice(pdev);
        cudaMemcpy(st.map.host_block + blo, vals.data(), vals.size() * 4, cudaMemcpyHostToDevice);
        if (pdev != prevdev) cudaSetDevice(prevdev);
    }
    st.paged_frontier = blo + (int64_t) vals.size() - 1;
    if (std::getenv("STRATA_PAGED_DEBUG")) {
        std::vector<int32_t> chk((size_t) bhi);
        cudaMemcpy(chk.data(), st.map.host_block, (size_t) bhi * 4, cudaMemcpyDeviceToHost);
        std::fprintf(stderr, "[paged_dbg] ensure st=%p blo=%lld bhi=%lld frontier=%lld nblk=%lld table:",
                     (const void*) &st, (long long) blo, (long long) bhi, (long long) st.paged_frontier, (long long) st.map.n_blocks);
        for (int64_t b = 0; b < bhi && b < 10; ++b) std::fprintf(stderr, " %d", chk[(size_t) b]);
        std::fprintf(stderr, "\n");
    }
    return true;
}

// free this state's pool blocks (on reset / new conversation).
void qsa_kv_paged_free(const QsaState& st) {
    if (!kv_paged_enabled() || st.kv_mode != 1 || st.map.host_block == nullptr) return;
    if (std::getenv("STRATA_PAGED_DEBUG"))
        std::fprintf(stderr, "[free_dbg] st=%p frontier=%lld\n", (const void*) &st, (long long) st.paged_frontier);
    std::vector<int32_t> cur((size_t) st.map.n_blocks);
    // [SSE fix 2026-12-08] read/clear the table on its OWNING device (a layer-split's stage-1 table is device-1
    // memory; a cross-device D2H/H2D on a no-P2P card reads/writes the wrong place).  Same reason as the ensure fix.
    int prevdev = -1; cudaGetDevice(&prevdev);
    cudaPointerAttributes attr{}; cudaPointerGetAttributes(&attr, st.map.host_block);
    const int pdev = attr.device;
    if (pdev != prevdev) cudaSetDevice(pdev);
    cudaMemcpy(cur.data(), st.map.host_block, (size_t) st.map.n_blocks * 4, cudaMemcpyDeviceToHost);
    std::vector<int64_t> empty_chunks;
    {
        std::lock_guard<std::mutex> lk(g_host_pool.mu);
        for (int64_t b = 0; b < st.map.n_blocks; ++b) {
            int32_t pb = cur[(size_t) b];
            if (pb < 0) continue;
            if (--g_host_pool.ref[(size_t) pb] <= 0) {
                g_host_pool.ref[(size_t) pb] = 0; g_host_pool.free_list.push_back(pb);
                if (g_host_pool.lazy) {
                    const int64_t c = pb / g_host_pool.chunk_blocks;
                    if (--g_host_pool.chunk_used[(size_t) c] == 0) empty_chunks.push_back(c);
                }
            }
            cur[(size_t) b] = -1;
        }
    }
    cudaMemcpy(st.map.host_block, cur.data(), (size_t) st.map.n_blocks * 4, cudaMemcpyHostToDevice);
    // [SSE lazy pool] release emptied chunks back to the OS.  Sync the owning device first so no in-flight kernel
    // still reads a block we are about to unmap (free runs at session reset, after the request's work).
    if (g_host_pool.lazy && g_host_pool.release_on && !empty_chunks.empty()) {
        cudaDeviceSynchronize();
        std::lock_guard<std::mutex> lk(g_host_pool.mu);
        for (int64_t c : empty_chunks) pool_chunk_release(c);
    }
    if (pdev != prevdev) cudaSetDevice(prevdev);
    st.paged_frontier = -1;
}

// [SSE prefix-share 2026-12-08] content-addressed prefix-block sharing (S2 core, opt-in STRATA_PREFIX_SHARE).
// vLLM-APC shape over the paged host pool: g_prefix_index maps a chained block key -> pool block.  The prefill
// entry, at pos0==0, calls qsa_kv_prefix_borrow to map the longest cached token-prefix onto the donors' pool
// blocks (host_block[] = donor, ref++, frontier) so only the suffix is read; qsa_kv_prefix_register records the
// blocks written.  qsa_kv_paged_free already --ref per mapped block, so a shared block returns to the pool only
// after the last borrower releases; qsa_kv_prefix_release drops the index entry for a block whose ref hit 0.
// NOT wired to the prefill path yet (S3) — compiling and unit-triggerable, no behaviour change while off.
namespace {
// One index per layer-split stage: the single portable host pool is shared by the device pair, so the same token
// prefix maps to DIFFERENT pool blocks on stage 0 and stage 1 (different layers' K/V) - a single index would
// crossmap them.  Access is under g_host_pool.mu (the callers hold it).
inline strata::core::prefix_share::PrefixShare& prefix_idx(int stage) {
    static strata::core::prefix_share::PrefixShare idx[4];
    return idx[stage < 0 ? 0 : (stage > 3 ? 3 : stage)];
}
inline uint64_t prefix_block_key(uint64_t prev, const int64_t* tokens, int64_t base, int64_t ps) {
    int32_t toks[64];
    for (int64_t i = 0; i < ps && i < 64; ++i) toks[(size_t) i] = (int32_t) tokens[base + i];
    return strata::core::prefix_share::chain_key(prev, toks, (size_t) std::min<int64_t>(ps, 64));
}
}  // namespace

bool qsa_kv_prefix_share_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_PREFIX_SHARE"); return e && e[0] == '1'; }();
    return on && kv_paged_enabled();
}

int64_t qsa_kv_prefix_borrow(const QsaState& st, const ModelGeometry& g, const int64_t* tokens, int64_t n_tokens,
                             int stage) {
    if (!qsa_kv_prefix_share_on() || st.map.host_block == nullptr || tokens == nullptr) return 0;
    const QsaShapes s = qsa_shapes(g);
    const int64_t ps = s.page_size;
    const int64_t nblk = std::min<int64_t>(n_tokens / ps, st.map.n_blocks);
    if (ps <= 0 || ps > 64 || nblk <= 0) return 0;
    std::vector<int32_t> vals;
    uint64_t key = 0;
    {
        std::lock_guard<std::mutex> lk(g_host_pool.mu);
        for (int64_t b = 0; b < nblk; ++b) {
            key = prefix_block_key(key, tokens, b * ps, ps);
            const int32_t pb = prefix_idx(stage).lookup(key);
            if (pb < 0 || (size_t) pb >= g_host_pool.ref.size() || g_host_pool.ref[(size_t) pb] <= 0) break;
            prefix_idx(stage).acquire(key);
            ++g_host_pool.ref[(size_t) pb];
            vals.push_back(pb);
        }
    }
    if (vals.empty()) return 0;
    cudaMemcpy(st.map.host_block, vals.data(), vals.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    st.paged_frontier = (int64_t) vals.size() - 1;
    return (int64_t) vals.size() * ps;
}

void qsa_kv_prefix_register(const QsaState& st, const ModelGeometry& g, const int64_t* tokens, int64_t n_tokens,
                            int stage) {
    if (!qsa_kv_prefix_share_on() || st.map.host_block == nullptr || tokens == nullptr) return;
    const QsaShapes s = qsa_shapes(g);
    const int64_t ps = s.page_size;
    const int64_t nblk = std::min<int64_t>(n_tokens / ps, st.map.n_blocks);
    if (ps <= 0 || ps > 64 || nblk <= 0) return;
    std::vector<int32_t> hb((size_t) nblk);
    cudaMemcpy(hb.data(), st.map.host_block, (size_t) nblk * sizeof(int32_t), cudaMemcpyDeviceToHost);
    std::vector<int32_t> to_free;
    uint64_t key = 0;
    {
        std::lock_guard<std::mutex> lk(g_host_pool.mu);
        for (int64_t b = 0; b < nblk; ++b) {
            key = prefix_block_key(key, tokens, b * ps, ps);
            const int32_t pb = hb[(size_t) b];
            if (pb < 0) continue;
            const int32_t ev = prefix_idx(stage).insert(key, pb);
            if (ev >= 0 && ev != pb) to_free.push_back(ev);   // duplicate key: free the redundant block
        }
    }
    (void) to_free;   // S3: return these to the pool's free_list
}

void qsa_kv_prefix_release(const QsaState& st, const ModelGeometry& g, const int64_t* tokens, int64_t n_tokens,
                           int stage) {
    if (!qsa_kv_prefix_share_on() || st.map.host_block == nullptr || tokens == nullptr) return;
    const QsaShapes s = qsa_shapes(g);
    const int64_t ps = s.page_size;
    const int64_t nblk = std::min<int64_t>(n_tokens / ps, st.map.n_blocks);
    if (ps <= 0 || ps > 64 || nblk <= 0) return;
    std::vector<int32_t> hb((size_t) nblk);
    cudaMemcpy(hb.data(), st.map.host_block, (size_t) nblk * sizeof(int32_t), cudaMemcpyDeviceToHost);
    uint64_t key = 0;
    {
        std::lock_guard<std::mutex> lk(g_host_pool.mu);
        for (int64_t b = 0; b < nblk; ++b) {
            key = prefix_block_key(key, tokens, b * ps, ps);
            const int32_t pb = hb[(size_t) b];
            if (pb < 0) continue;
            if ((size_t) pb < g_host_pool.ref.size() && g_host_pool.ref[(size_t) pb] <= 1) prefix_idx(stage).release(key);
        }
    }
}

}  // namespace strata::core
