// src/core/kv_host_pool/kv_host_pool.cpp - paged host block pool with host-side shadow page tables,
// fast O(frontier) free (zero D2H cudaMemcpy), LRU prefix-cache eviction, and prefix-share index.
// [SSE opt 2026-12-10]
#include "strata/core/kv_host_pool.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/prefix_share.hpp"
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
HostBlockPool g_host_pool;
int64_t g_pool_block_bytes = 0;

inline strata::core::prefix_share::PrefixShare& prefix_idx(int stage) {
    static strata::core::prefix_share::PrefixShare idx[4];
    return idx[stage < 0 ? 0 : (stage > 3 ? 3 : stage)];
}

inline uint64_t prefix_block_key(uint64_t prev, const int64_t* tokens, int64_t base, int64_t ps) {
    int32_t toks[64];
    for (int64_t i = 0; i < ps && i < 64; ++i) toks[(size_t) i] = (int32_t) tokens[base + i];
    return strata::core::prefix_share::chain_key(prev, toks, (size_t) std::min<int64_t>(ps, 64));
}

void pool_chunk_commit(int64_t c) {
    HostBlockPool& P = g_host_pool;
    if (P.chunk_on[(size_t) c]) return;
    const int64_t b0 = c * P.chunk_blocks;
    const int64_t nblk = std::min<int64_t>(P.chunk_blocks, P.nblocks - b0);
    for (int a = 0; a < 4; ++a) {
        uint8_t* p = P.host[a] + b0 * P.bb[a];
        const size_t len = (size_t)(nblk * P.bb[a]);
        std::memset(p, 0, len);
        if (cudaHostRegister(p, len, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess)
            std::fprintf(stderr, "strata PagedAttention: chunk register failed (run %d)\n", a);
    }
    P.chunk_on[(size_t) c] = 1;
    ++P.committed_chunks;
    if (std::getenv("STRATA_PAGED_DEBUG"))
        std::fprintf(stderr, "[pool_phys] commit chunk %lld -> %lld chunks resident (~%.2f GiB)\n",
                     (long long)c, (long long)P.committed_chunks,
                     (double)(P.committed_chunks * P.chunk_blocks * g_pool_block_bytes) / 1073741824.0);
}

void sync_all_cuda_devices() {
    int prev = -1;
    cudaGetDevice(&prev);
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
        for (int d = 0; d < ndev; ++d) {
            if (cudaSetDevice(d) == cudaSuccess) cudaDeviceSynchronize();
        }
    } else {
        cudaDeviceSynchronize();
    }
    if (prev >= 0) cudaSetDevice(prev);
}

int64_t pool_warm_chunks() {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_KV_POOL_WARM_CHUNKS");
        if (e && *e) {
            const int64_t x = std::atoll(e);
            if (x >= 0) return x;
        }
        return (int64_t) 8;   // Keep chunks 0..7 (~132 MiB) warm to eliminate short-request cudaHostRegister thrash
    }();
    return v;
}

void pool_chunk_release(int64_t c) {
    HostBlockPool& P = g_host_pool;
    // [SSE 2026-12-10 critical fix]
    // 1. Re-check chunk_used[c] == 0 under lock (prevents TOCTOU unmap/MADV_DONTNEED race if another thread
    //    re-allocated a block in chunk c while we released mu for cudaDeviceSynchronize!).
    // 2. Keep lowest warm floor chunks registered to eliminate per-request 850ms cudaHostRegister thrashing.
    if (!P.chunk_on[(size_t) c] || P.chunk_used[(size_t) c] > 0 || c < pool_warm_chunks()) return;
    const int64_t b0 = c * P.chunk_blocks;
    const int64_t nblk = std::min<int64_t>(P.chunk_blocks, P.nblocks - b0);
    for (int a = 0; a < 4; ++a) {
        uint8_t* p = P.host[a] + b0 * P.bb[a];
        const size_t len = (size_t)(nblk * P.bb[a]);
        const cudaError_t ue = cudaHostUnregister(p);
        if (ue != cudaSuccess) {
            std::fprintf(stderr, "[pool_phys] unregister run %d chunk %lld FAILED: %s (len=%zu ptr=%p)\n",
                         a, (long long)c, cudaGetErrorString(ue), len, (void*)p);
            (void) cudaGetLastError();
            continue;
        }
#ifndef _WIN32
        madvise(p, len, MADV_DONTNEED);
#endif
    }
    P.chunk_on[(size_t) c] = 0;
    --P.committed_chunks;
    if (std::getenv("STRATA_PAGED_DEBUG"))
        std::fprintf(stderr, "[pool_phys] release chunk %lld -> %lld chunks resident (~%.2f GiB)\n",
                     (long long)c, (long long)P.committed_chunks,
                     (double)(P.committed_chunks * P.chunk_blocks * g_pool_block_bytes) / 1073741824.0);
}

// Allocate one block under g_host_pool.mu; if free_list is empty, evict LRU cold prefix-cache block first.
int32_t alloc_block_locked() {
    if (g_host_pool.free_list.empty()) {
        PagedBlockLRU::Entry ev;
        while (g_host_pool.lru.pop_oldest(ev)) {
            if (ev.block >= 0 && (size_t) ev.block < g_host_pool.ref.size() && g_host_pool.ref[(size_t) ev.block] == 0) {
                prefix_idx(ev.stage).release(ev.key);
                ++g_host_pool.evictions;
                g_host_pool.free_list.push_back(ev.block);
                break;
            }
        }
    }
    if (g_host_pool.free_list.empty()) return -1;
    const int32_t pb = g_host_pool.free_list.back();
    g_host_pool.free_list.pop_back();
    g_host_pool.lru.unmark_evictable(pb);
    g_host_pool.ref[(size_t) pb] = 1;
    ++g_host_pool.allocated_blocks;
    if (g_host_pool.allocated_blocks > g_host_pool.peak_allocated)
        g_host_pool.peak_allocated = g_host_pool.allocated_blocks;
    if (g_host_pool.lazy) {
        const int64_t c = pb / g_host_pool.chunk_blocks;
        if (!g_host_pool.chunk_on[(size_t) c]) pool_chunk_commit(c);
        ++g_host_pool.chunk_used[(size_t) c];
    }
    return pb;
}

std::vector<int32_t>& shadow_locked(const QsaState& st) {
    auto& v = g_host_pool.host_shadows[st.map.host_block];
    if ((int64_t) v.size() < st.map.n_blocks) v.resize((size_t) st.map.n_blocks, -1);
    return v;
}
}  // namespace

HostBlockPool& kv_host_pool() { return g_host_pool; }

HostPoolStats kv_host_pool_stats() {
    std::lock_guard<std::mutex> lk(g_host_pool.mu);
    HostPoolStats st;
    st.total_blocks = g_host_pool.nblocks;
    st.allocated_blocks = g_host_pool.allocated_blocks;
    st.free_blocks = (int64_t) g_host_pool.free_list.size();
    st.cached_prefix_blocks = g_host_pool.lru.size();
    st.evictions = g_host_pool.evictions;
    st.peak_allocated = g_host_pool.peak_allocated;
    return st;
}

void host_pool_init(const QsaShapes& s) {
    std::lock_guard<std::mutex> lk(g_host_pool.mu);
    if (g_host_pool.ready) return;
    const int64_t rows = (int64_t) s.n_head_kv * s.page_size;
    g_host_pool.bb[0] = rows * s.head_dim;
    g_host_pool.bb[1] = rows * s.head_dim;
    g_host_pool.bb[2] = rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
    g_host_pool.bb[3] = g_host_pool.bb[2];
    int64_t nb = 2000000;
    if (const char* e = std::getenv("STRATA_KV_POOL_BLOCKS")) nb = std::max<int64_t>(1024, std::atoll(e));
    g_host_pool.nblocks = nb;
    const char* lz = std::getenv("STRATA_KV_POOL_LAZY");
    g_host_pool.lazy = lz && lz[0] == '1';
    const char* rel = std::getenv("STRATA_KV_POOL_RELEASE");
    g_host_pool.release_on = rel && rel[0] == '1';
    if (const char* e = std::getenv("STRATA_KV_POOL_CHUNK")) g_host_pool.chunk_blocks = std::max<int64_t>(64, std::atoll(e));
    g_host_pool.nchunks = (nb + g_host_pool.chunk_blocks - 1) / g_host_pool.chunk_blocks;
    if (g_host_pool.lazy) {
        for (int a = 0; a < 4; ++a) {
            const uint64_t bytes = (uint64_t) nb * g_host_pool.bb[a];
            void* h = mmap(nullptr, (size_t) bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (h == MAP_FAILED) {
                std::fprintf(stderr, "strata PagedAttention: lazy pool reserve run %d failed (%.2f GiB)\n",
                             a, (double) bytes / 1073741824.0);
                g_host_pool.host[a] = nullptr;
                continue;
            }
            g_host_pool.host[a] = (uint8_t*) h;
            g_host_pool.base[a] = (uint8_t*) h;
        }
        g_host_pool.chunk_used.assign((size_t) g_host_pool.nchunks, 0);
        g_host_pool.chunk_on.assign((size_t) g_host_pool.nchunks, 0);
    } else {
        for (int a = 0; a < 4; ++a) {
            void* h = nullptr;
            void* d = nullptr;
            const uint64_t bytes = (uint64_t) nb * g_host_pool.bb[a];
            if (strata::core::host_alloc_guarded(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
                std::fprintf(stderr, "strata PagedAttention: host pool run %d alloc failed (%.2f GiB)\n",
                             a, (double) bytes / 1073741824.0);
                g_host_pool.host[a] = nullptr;
                g_host_pool.base[a] = nullptr;
                continue;
            }
            // [SSE opt 2026-12-10] keep CPU host pointer alongside device alias so direct RAM-to-RAM memcpy skips CUDA driver locks
            g_host_pool.host[a] = (uint8_t*) h;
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
                 g_host_pool.lazy ? "LAZY: physical on demand, released when idle" : "fixed pinned + host-shadow",
                 (long long) g_host_pool.chunk_blocks);
}

bool qsa_kv_paged_on() { return kv_paged_enabled(); }

bool qsa_kv_paged_read_table(const QsaState& st, int64_t count, std::vector<int32_t>& out) {
    if (!kv_paged_enabled() || st.kv_mode != 1 || st.map.host_block == nullptr) return false;
    const int64_t n = std::min<int64_t>(count, st.map.n_blocks);
    if (n <= 0) { out.clear(); return true; }
    {
        std::lock_guard<std::mutex> lk(g_host_pool.mu);
        auto it = g_host_pool.host_shadows.find(st.map.host_block);
        if (it != g_host_pool.host_shadows.end() && (int64_t) it->second.size() >= n) {
            out.assign(it->second.begin(), it->second.begin() + n);
            return true;
        }
    }
    // Fallback only if state was never touched via ensure/borrow
    out.resize((size_t) n, -1);
    int prevdev = -1; cudaGetDevice(&prevdev);
    cudaPointerAttributes attr{}; cudaPointerGetAttributes(&attr, st.map.host_block);
    const int pdev = attr.device;
    if (pdev >= 0 && pdev != prevdev) cudaSetDevice(pdev);
    cudaMemcpy(out.data(), st.map.host_block, (size_t) n * 4, cudaMemcpyDeviceToHost);
    if (pdev >= 0 && pdev != prevdev) cudaSetDevice(prevdev);
    return true;
}

bool qsa_kv_paged_ensure(const QsaState& st, const ModelGeometry& g, int64_t pos_lo, int64_t pos_hi,
                         void* stream, bool* allocated_out) {
    (void) pos_lo;
    if (allocated_out) *allocated_out = false;
    if (!kv_paged_enabled() || st.kv_mode != 1 || st.map.host_block == nullptr) return true;
    if (pos_hi < 0) return true;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing((cudaStream_t) stream, &cap);
    if (cap != cudaStreamCaptureStatusNone) return true;
    const QsaShapes s = qsa_shapes(g);
    const int64_t bhi = pos_hi / s.page_size + 1;
    if (bhi <= st.paged_frontier + 1) return true;   // common case: already allocated -> zero CUDA calls!
    const int64_t blo = st.paged_frontier + 1;
    std::vector<int32_t> vals;
    vals.reserve((size_t) (bhi - blo));
    {
        std::lock_guard<std::mutex> lk(g_host_pool.mu);
        auto& sh = shadow_locked(st);
        for (int64_t b = blo; b < bhi && b < st.map.n_blocks; ++b) {
            const int32_t pb = alloc_block_locked();
            if (pb < 0) {
                std::fprintf(stderr, "strata PagedAttention: host pool exhausted (alloc=%lld/%lld, evictions=%lld)\n",
                             (long long) g_host_pool.allocated_blocks, (long long) g_host_pool.nblocks,
                             (long long) g_host_pool.evictions);
                // Roll back blocks allocated in this partial ensure call so none leak
                for (size_t k = 0; k < vals.size(); ++k) {
                    const int32_t rb = vals[k];
                    sh[(size_t) (blo + (int64_t) k)] = -1;
                    g_host_pool.ref[(size_t) rb] = 0;
                    g_host_pool.free_list.push_back(rb);
                    --g_host_pool.allocated_blocks;
                    if (g_host_pool.lazy) --g_host_pool.chunk_used[(size_t) (rb / g_host_pool.chunk_blocks)];
                }
                return false;
            }
            sh[(size_t) b] = pb;
            vals.push_back(pb);
        }
    }
    if (!vals.empty()) {
        int prevdev = -1; cudaGetDevice(&prevdev);
        cudaPointerAttributes attr{}; cudaPointerGetAttributes(&attr, st.map.host_block);
        const int pdev = attr.device;
        if (pdev >= 0 && pdev != prevdev) cudaSetDevice(pdev);
        cudaMemcpy(st.map.host_block + blo, vals.data(), vals.size() * 4, cudaMemcpyHostToDevice);
        if (pdev >= 0 && pdev != prevdev) cudaSetDevice(prevdev);
        if (allocated_out) *allocated_out = true;
    }
    st.paged_frontier = blo + (int64_t) vals.size() - 1;
    return true;
}

void qsa_kv_paged_free(const QsaState& st) {
    if (!kv_paged_enabled() || st.kv_mode != 1 || st.map.host_block == nullptr) return;
    int64_t clear_hi = 0;
    std::vector<int64_t> empty_chunks;
    bool had_shadow = false;
    {
        std::lock_guard<std::mutex> lk(g_host_pool.mu);
        auto it = g_host_pool.host_shadows.find(st.map.host_block);
        if (it != g_host_pool.host_shadows.end()) {
            had_shadow = true;
            auto& sh = it->second;
            const int64_t hi = std::min<int64_t>(st.paged_frontier + 1, (int64_t) sh.size());
            if (hi <= 0) {
                st.paged_frontier = -1;
                return;   // already clean -> ZERO CUDA calls!
            }
            clear_hi = hi;
            for (int64_t b = 0; b < hi; ++b) {
                const int32_t pb = sh[(size_t) b];
                if (pb < 0) continue;
                if (--g_host_pool.ref[(size_t) pb] <= 0) {
                    g_host_pool.ref[(size_t) pb] = 0;
                    g_host_pool.free_list.push_back(pb);
                    --g_host_pool.allocated_blocks;
                    if (g_host_pool.lazy) {
                        const int64_t c = pb / g_host_pool.chunk_blocks;
                        if (--g_host_pool.chunk_used[(size_t) c] == 0) empty_chunks.push_back(c);
                    }
                }
                sh[(size_t) b] = -1;
            }
        }
    }
    if (!had_shadow) {
        if (st.paged_frontier < 0) return;   // never allocated -> zero CUDA calls
        const int64_t hi = std::min<int64_t>(st.paged_frontier + 1, st.map.n_blocks);
        std::vector<int32_t> cur((size_t) hi);
        int prevdev = -1; cudaGetDevice(&prevdev);
        cudaPointerAttributes attr{}; cudaPointerGetAttributes(&attr, st.map.host_block);
        const int pdev = attr.device;
        if (pdev >= 0 && pdev != prevdev) cudaSetDevice(pdev);
        cudaMemcpy(cur.data(), st.map.host_block, (size_t) hi * 4, cudaMemcpyDeviceToHost);
        {
            std::lock_guard<std::mutex> lk(g_host_pool.mu);
            for (int64_t b = 0; b < hi; ++b) {
                const int32_t pb = cur[(size_t) b];
                if (pb < 0) continue;
                if (--g_host_pool.ref[(size_t) pb] <= 0) {
                    g_host_pool.ref[(size_t) pb] = 0;
                    g_host_pool.free_list.push_back(pb);
                    --g_host_pool.allocated_blocks;
                    if (g_host_pool.lazy) {
                        const int64_t c = pb / g_host_pool.chunk_blocks;
                        if (--g_host_pool.chunk_used[(size_t) c] == 0) empty_chunks.push_back(c);
                    }
                }
            }
        }
        cudaMemset(st.map.host_block, 0xFF, (size_t) hi * 4);
        if (g_host_pool.lazy && g_host_pool.release_on && !empty_chunks.empty()) {
            // Only sync all GPUs if at least one candidate chunk is above the warm floor
            const int64_t warm = pool_warm_chunks();
            bool any_releasable = false;
            for (int64_t c : empty_chunks) if (c >= warm) { any_releasable = true; break; }
            if (any_releasable) {
                sync_all_cuda_devices();
                std::lock_guard<std::mutex> lk(g_host_pool.mu);
                for (int64_t c : empty_chunks) pool_chunk_release(c);
            }
        }
        if (pdev >= 0 && pdev != prevdev) cudaSetDevice(prevdev);
        st.paged_frontier = -1;
        return;
    }
    // Fast path: ZERO D2H cudaMemcpy, clear only [0..clear_hi) via GPU cudaMemset(0xFF == -1)
    if (clear_hi > 0) {
        int prevdev = -1; cudaGetDevice(&prevdev);
        cudaPointerAttributes attr{}; cudaPointerGetAttributes(&attr, st.map.host_block);
        const int pdev = attr.device;
        if (pdev >= 0 && pdev != prevdev) cudaSetDevice(pdev);
        cudaMemset(st.map.host_block, 0xFF, (size_t) clear_hi * 4);
        if (g_host_pool.lazy && g_host_pool.release_on && !empty_chunks.empty()) {
            // Only sync all GPUs if at least one candidate chunk is above the warm floor
            const int64_t warm = pool_warm_chunks();
            bool any_releasable = false;
            for (int64_t c : empty_chunks) if (c >= warm) { any_releasable = true; break; }
            if (any_releasable) {
                sync_all_cuda_devices();
                std::lock_guard<std::mutex> lk(g_host_pool.mu);
                for (int64_t c : empty_chunks) pool_chunk_release(c);
            }
        }
        if (pdev >= 0 && pdev != prevdev) cudaSetDevice(prevdev);
    }
    st.paged_frontier = -1;
}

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
        auto& sh = shadow_locked(st);
        for (int64_t b = 0; b < nblk; ++b) {
            key = prefix_block_key(key, tokens, b * ps, ps);
            const int32_t pb = prefix_idx(stage).lookup(key);
            if (pb < 0 || (size_t) pb >= g_host_pool.ref.size() || g_host_pool.ref[(size_t) pb] <= 0) break;
            prefix_idx(stage).acquire(key);
            g_host_pool.lru.unmark_evictable(pb);
            ++g_host_pool.ref[(size_t) pb];
            sh[(size_t) b] = pb;
            vals.push_back(pb);
        }
    }
    if (vals.empty()) return 0;
    int prevdev = -1; cudaGetDevice(&prevdev);
    cudaPointerAttributes attr{}; cudaPointerGetAttributes(&attr, st.map.host_block);
    const int pdev = attr.device;
    if (pdev >= 0 && pdev != prevdev) cudaSetDevice(pdev);
    cudaMemcpy(st.map.host_block, vals.data(), vals.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (pdev >= 0 && pdev != prevdev) cudaSetDevice(prevdev);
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
    std::vector<int32_t> hb;
    if (!qsa_kv_paged_read_table(st, nblk, hb)) return;
    uint64_t key = 0;
    {
        std::lock_guard<std::mutex> lk(g_host_pool.mu);
        for (int64_t b = 0; b < nblk; ++b) {
            key = prefix_block_key(key, tokens, b * ps, ps);
            const int32_t pb = hb[(size_t) b];
            if (pb < 0) break;
            prefix_idx(stage).insert(key, pb);
        }
    }
}

void qsa_kv_prefix_release(const QsaState& st, const ModelGeometry& g, const int64_t* tokens, int64_t n_tokens,
                           int stage) {
    if (!qsa_kv_prefix_share_on() || st.map.host_block == nullptr || tokens == nullptr) return;
    const QsaShapes s = qsa_shapes(g);
    const int64_t ps = s.page_size;
    const int64_t nblk = std::min<int64_t>(n_tokens / ps, st.map.n_blocks);
    if (ps <= 0 || ps > 64 || nblk <= 0) return;
    std::vector<int32_t> hb;
    if (!qsa_kv_paged_read_table(st, nblk, hb)) return;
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
