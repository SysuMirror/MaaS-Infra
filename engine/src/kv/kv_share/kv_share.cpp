// src/core/kv_share/kv_share.cpp - SharedKV zero-copy host prefix sharing (STRATA_KV_SHARE_PREFIX) and the
// paged gather/scatter/dump snapshot helpers.  [SSE decouple 2026-12-09] extracted VERBATIM from
// src/core/layer.cpp; behaviour unchanged.  The borrower registry and run helpers stay file-local.
#include "strata/core/kv_share.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/conversation_buffer.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace strata::core {
using strata::kernels::QsaShapes;

// ---- [SSE SharedKV stage 2] zero-copy prefix sharing of the streamed host K/V -------------------------
// A borrower's resolve reads the donor's physical host blocks via host_delta[b] = donor.k_q - borrower.k_q
// (stage 1 indirection).  The donor buffer must outlive the borrow; before the donor's prefix is overwritten
// (its session zeroes for a new conversation, whose appends then rewrite those cells) every borrower is
// materialized: the shared prefix is copied into the borrower's private host buffer and its delta cleared.
// Opt-in: STRATA_KV_SHARE_PREFIX=1.  Only the host K/V is shared; the indexer and running state are copied.
namespace {
struct KvBorrow { QsaState* borrower; int64_t pages; };
std::map<const void*, std::vector<KvBorrow>> g_kv_donors;   // donor host.k_q base -> borrowers
std::mutex g_kv_donors_mu;
bool kv_share_enabled() {
    static const bool on = [] { const char* e = std::getenv("STRATA_KV_SHARE_PREFIX"); return e && e[0] == '1'; }();
    return on;
}
struct HostRun { uint8_t* p; int64_t bb; };   // run base + bytes per block
std::vector<HostRun> kv_host_runs(const QsaState& st, const QsaShapes& s) {
    const int64_t rows = (int64_t) s.n_head_kv * s.page_size;
    const int64_t sc = rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
    std::vector<HostRun> r;
    if (st.kv_int8) {
        r.push_back({(uint8_t*)st.host.k_q, rows * s.head_dim});
        r.push_back({(uint8_t*)st.host.v_q, rows * s.head_dim});
        r.push_back({(uint8_t*)st.host.k_scale, sc});
        r.push_back({(uint8_t*)st.host.v_scale, sc});
    } else if (st.kv_hybrid) {
        r.push_back({(uint8_t*)st.host.k_q, rows * s.head_dim});
        r.push_back({(uint8_t*)st.host.k_scale, sc});
        r.push_back({(uint8_t*)st.host.v_q4, rows * strata::kernels::kv_q4_bytes_per_head((int)s.head_dim)});
    } else if (st.kv_q4) {
        const int64_t qb = rows * strata::kernels::kv_q4_bytes_per_head((int)s.head_dim);
        r.push_back({(uint8_t*)st.host.k_q4, qb}); r.push_back({(uint8_t*)st.host.v_q4, qb});
    } else {
        r.push_back({(uint8_t*)st.host.k_pool, rows * s.head_dim * 2});
        r.push_back({(uint8_t*)st.host.v_pool, rows * s.head_dim * 2});
    }
    return r;
}
// copy the donor's first `pages` host blocks into the borrower's private buffer, clear its delta + window.
void kv_materialize_one(const QsaState& donor, QsaState& b, int64_t pages, const QsaShapes& s, void* stream) {
    auto dr = kv_host_runs(donor, s); auto br = kv_host_runs(b, s);
    for (size_t a = 0; a < dr.size() && a < br.size(); ++a)
        cudaMemcpyAsync(br[a].p, dr[a].p, (size_t)(pages * dr[a].bb), cudaMemcpyDeviceToDevice, (cudaStream_t)stream);
    cudaMemsetAsync(b.map.host_delta, 0, (size_t)pages * sizeof(int64_t), (cudaStream_t)stream);
    strata::kernels::kv_stream_reset(b.map, stream);   // window re-resolves from the now-private host copy
}
} // namespace

// called at the start of qsa_state_zero: materialize anyone borrowing THIS state's host prefix, and drop
// this state from any donor's borrower list (it is starting over, no longer borrows).
void kv_share_before_zero(const QsaState& st, const ModelGeometry& g, void* stream) {
    if (!kv_share_enabled() || st.kv_mode != 1 || !st.host.present()) return;
    const QsaShapes s = qsa_shapes(g);
    std::lock_guard<std::mutex> lk(g_kv_donors_mu);
    auto it = g_kv_donors.find((const void*)st.host.k_q);
    if (it != g_kv_donors.end()) {
        for (const KvBorrow& bw : it->second)
            if (bw.borrower != &st) kv_materialize_one(st, *bw.borrower, bw.pages, s, stream);
        g_kv_donors.erase(it);
    }
    for (auto& kv : g_kv_donors) {
        auto& v = kv.second;
        v.erase(std::remove_if(v.begin(), v.end(), [&](const KvBorrow& b) { return b.borrower == &st; }), v.end());
    }
}

// [SSE SharedKV] COW for save/park: copy any borrowed (delta!=0) host blocks back into this state's private
// buffer and clear the delta, so a contiguous host read (conversation_kv_save) sees the real prefix bytes.
// The pointed-to host memory is mutable even through a const QsaState& (the pointers themselves are not changed).

// allocate pool blocks for logical blocks [blo, bhi] of this state if not yet allocated; update the device table.
// [SSE PagedAttention] gather pool blocks -> segmented image (save) / scatter image -> pool (restore).
// buf[4] = the int8 host runs (k_q,v_q,k_scale,v_scale) as contiguous-logical segmented ConversationBuffers.
// [SSE PagedAttention] gather/scatter batched by CONTIGUOUS pool-block runs: consecutive logical blocks whose
// physical indices are consecutive copy as one bulk run (image visit spans segments), not per-block cudaMemcpy.
// [SSE park-async 2026-12-10] STRATA_PAGED_MOVE_ASYNC=1 (opt-in, default OFF): enqueue every run-span on
// a per-device private non-blocking stream and sync ONCE at the end. Multi-GPU safe (one stream per device).
static bool paged_move_async_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PAGED_MOVE_ASYNC");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
static cudaStream_t paged_move_stream_for_cur_device() {
    static cudaStream_t streams[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    if (streams[dev] == nullptr) {
        cudaStream_t t = nullptr;
        if (cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking) == cudaSuccess) streams[dev] = t;
    }
    return streams[dev];
}
static bool qsa_kv_paged_move(const QsaState& st, const ModelGeometry& g, int64_t upto,
                              ConversationBuffer* const* buf, bool to_image, std::string& e,
                              int64_t start_block = 0) {
    if (upto <= 0) return true;
    const QsaShapes s = qsa_shapes(g); auto runs = kv_host_runs(st, s);
    const int64_t nb = std::min<int64_t>((upto + s.page_size - 1) / s.page_size, st.map.n_blocks);
    const int64_t b0 = std::max<int64_t>(0, start_block);
    if (b0 >= nb) return true;
    std::vector<int32_t> hb;
    if (!qsa_kv_paged_read_table(st, nb, hb)) { e = "paged move: read table failed"; return false; }
    const auto& hp = kv_host_pool();
    const bool cpu_direct = hp.ready && hp.host[0] && hp.host[1] && hp.host[2] && hp.host[3];
    cudaStream_t ms = (!cpu_direct && paged_move_async_on()) ? paged_move_stream_for_cur_device() : nullptr;
    const bool async = ms != nullptr;
    std::atomic<int64_t> nruns{0}, nspans{0};
    std::atomic<bool> copy_ok{true};
    const bool dbg = std::getenv("STRATA_PAGED_DEBUG") != nullptr;
    auto move_range = [&](int64_t lo, int64_t hi) {
        int64_t lr = 0, ls = 0;
        for (size_t a = 0; a < runs.size() && a < 4; ++a) {
            if (buf[a] == nullptr) continue;
            const int64_t bb = runs[a].bb;
            const uint8_t* base_ptr = cpu_direct ? hp.host[a] : runs[a].p;
            int64_t b = lo;
            while (b < hi) {
                if (hb[(size_t) b] < 0) {
                    if (to_image && cpu_direct) {
                        buf[a]->visit((size_t)(b * bb), (size_t) bb, [](uint8_t* p, size_t n, size_t) {
                            std::memset(p, 0, n); return true;
                        });
                    }
                    ++b;
                    continue;
                }
                int64_t b2 = b + 1;
                while (b2 < hi && hb[(size_t) b2] == hb[(size_t) (b2-1)] + 1) ++b2;
                const int64_t nblk = b2 - b;
                const uint8_t* pool = base_ptr + (int64_t) hb[(size_t) b] * bb;
                const size_t bytes = (size_t)(nblk * bb);
                const size_t run0 = (size_t)(b * bb);
                bool ok;
                ++lr;
                if (to_image) {
                    ok = buf[a]->visit(run0, bytes, [&](uint8_t* p, size_t n, size_t at) {
                        ++ls;
                        if (cpu_direct) { std::memcpy(p, pool + (at - run0), n); return true; }
                        const cudaError_t ce = async ? cudaMemcpyAsync(p, pool + (at - run0), n, cudaMemcpyDeviceToHost, ms)
                                                     : cudaMemcpy(p, pool + (at - run0), n, cudaMemcpyDeviceToHost);
                        if (ce != cudaSuccess) { copy_ok.store(false, std::memory_order_relaxed); return false; }
                        return true; });
                } else {
                    ok = buf[a]->visit(run0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
                        ++ls;
                        if (cpu_direct) { std::memcpy((void*)(pool + (at - run0)), p, n); return true; }
                        const cudaError_t ce = async ? cudaMemcpyAsync((void*)(pool + (at - run0)), p, n, cudaMemcpyHostToDevice, ms)
                                                     : cudaMemcpy((void*)(pool + (at - run0)), p, n, cudaMemcpyHostToDevice);
                        if (ce != cudaSuccess) { copy_ok.store(false, std::memory_order_relaxed); return false; }
                        return true; });
                }
                if (!ok || !copy_ok.load(std::memory_order_relaxed)) {
                    copy_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                b = b2;
            }
        }
        if (dbg) { nruns.fetch_add(lr, std::memory_order_relaxed); nspans.fetch_add(ls, std::memory_order_relaxed); }
    };
    // [SSE opt 2026-12-14] Parallelize cpu_direct paged gather/scatter across CPU threads for >= 4K tokens (256 blocks).
    const int hw = (int) std::thread::hardware_concurrency();
    const int64_t span = nb - b0;
    const int n_threads = (cpu_direct && span >= 256 && hw > 1) ? std::min<int>(8, std::max<int>(2, hw / 2)) : 1;
    if (n_threads <= 1) {
        move_range(b0, nb);
    } else {
        std::vector<std::thread> workers;
        workers.reserve((size_t) n_threads - 1);
        const int64_t stride = (span + n_threads - 1) / n_threads;
        for (int t = 1; t < n_threads; ++t) {
            const int64_t lo = b0 + t * stride;
            const int64_t hi = std::min<int64_t>(nb, lo + stride);
            if (lo < hi) workers.emplace_back(move_range, lo, hi);
        }
        move_range(b0, std::min<int64_t>(nb, b0 + stride));
        for (auto& w : workers) w.join();
    }
    if (!copy_ok.load(std::memory_order_relaxed)) { e = "paged move: image visit failed"; return false; }
    if (async && cudaStreamSynchronize(ms) != cudaSuccess) { e = "paged move: stream sync failed"; return false; }
    if (std::getenv("STRATA_PAGED_DEBUG"))
        std::fprintf(stderr, "[paged-move %s async=%d] upto=%lld blocks=%lld runs=%lld spans=%lld\n",
                     to_image ? "save" : "restore", (int)async, (long long)upto, (long long)nb,
                     (long long)nruns.load(), (long long)nspans.load());
    return true;
}
bool qsa_kv_paged_gather(const QsaState& st, const ModelGeometry& g, int64_t upto, ConversationBuffer* const* buf, std::string& e, int64_t start_block) {
    if (!kv_paged_enabled() || st.kv_mode != 1 || st.map.host_block == nullptr || !st.kv_int8) return false;
    if (upto <= 0) return true;
    // [SSE fix 2026-12-07] ensure the host blocks cover the parked range before gathering (mirrors scatter).
    // Without this, a block whose ensure ran on another stream/state read back -1 and the park aborted the engine.
    if (!qsa_kv_paged_ensure(st, g, 0, upto - 1, nullptr, nullptr, /*for_write=*/false)) { e = "paged gather: pool exhausted"; return false; }
    return qsa_kv_paged_move(st, g, upto, buf, true, e, start_block);
}
bool qsa_kv_paged_scatter(const QsaState& st, const ModelGeometry& g, int64_t upto, const ConversationBuffer* const* buf, std::string& e) {
    if (!kv_paged_enabled() || st.kv_mode != 1 || st.map.host_block == nullptr || !st.kv_int8) return false;
    if (upto <= 0) return true;
    qsa_kv_paged_free(st);  // [SSE PagedCoW] detach any shared blocks before full overwrite
    if (!qsa_kv_paged_ensure(st, g, 0, upto - 1, nullptr)) { e = "paged scatter: pool exhausted"; return false; }
    return qsa_kv_paged_move(st, g, upto, const_cast<ConversationBuffer* const*>(buf), false, e, 0);
}

// [SSE opt 2026-12-10] 1-pass direct host-pool -> host-pool block copy between two paged states
// (eliminates temp ConversationKv buffer, 2x cudaMemcpy, and per-layer cudaDeviceSynchronize).
bool qsa_kv_paged_direct_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto, std::string& e) {
    if (!kv_paged_enabled() || from.kv_mode != 1 || !from.kv_int8 || to.kv_mode != 1 || !to.kv_int8 ||
        from.map.host_block == nullptr || to.map.host_block == nullptr) return false;
    if (upto <= 0) return true;
    const auto& hp = kv_host_pool();
    if (!hp.ready || !hp.host[0] || !hp.host[1] || !hp.host[2] || !hp.host[3]) return false;
    // [SSE PagedCoW 2026-12-10] True refcounted CoW block-table sharing: zero-copy full prompt blocks + private tail block.
    // Cuts 1M copy_to_slot from ~8-10s -> <5ms and halves transient host-pool peak (2x -> 1x).
    if (qsa_kv_paged_cow_on()) {
        return qsa_kv_paged_cow_clone(from, to, g, upto, e);
    }
    if (!qsa_kv_paged_ensure(from, g, 0, upto - 1, nullptr, nullptr, /*for_write=*/false)) { e = "paged direct copy: source pool exhausted"; return false; }
    if (!qsa_kv_paged_ensure(to, g, 0, upto - 1, nullptr)) { e = "paged direct copy: target pool exhausted"; return false; }
    const QsaShapes s = qsa_shapes(g);
    const int64_t nb = std::min<int64_t>((upto + s.page_size - 1) / s.page_size,
                                         std::min(from.map.n_blocks, to.map.n_blocks));
    std::vector<int32_t> fh, th;
    if (!qsa_kv_paged_read_table(from, nb, fh) || !qsa_kv_paged_read_table(to, nb, th)) {
        e = "paged direct copy: read table failed"; return false;
    }
    // [SSE opt 2026-12-10] Parallelize large (>= 16K tokens) host-pool direct block copies across CPU threads.
    // Cuts 1M-context copy_to_slot (10.3 GiB across 10 QSA layers) from ~10.6s single-threaded to ~1.5-2s.
    auto copy_range = [&](int64_t lo, int64_t hi) {
        for (int a = 0; a < 4; ++a) {
            const int64_t bb = hp.bb[a];
            uint8_t* base = hp.host[a];
            int64_t b = lo;
            while (b < hi) {
                if (fh[(size_t) b] < 0 || th[(size_t) b] < 0) { ++b; continue; }
                int64_t b2 = b + 1;
                while (b2 < hi && fh[(size_t) b2] == fh[(size_t) (b2 - 1)] + 1 &&
                       th[(size_t) b2] == th[(size_t) (b2 - 1)] + 1) ++b2;
                const size_t bytes = (size_t) ((b2 - b) * bb);
                std::memcpy(base + (int64_t) th[(size_t) b] * bb, base + (int64_t) fh[(size_t) b] * bb, bytes);
                b = b2;
            }
        }
    };
    const int hw = (int) std::thread::hardware_concurrency();
    const int n_threads = (nb >= 4096 && hw > 1) ? std::min<int>(8, std::max<int>(2, hw / 2)) : 1;
    if (n_threads <= 1) {
        copy_range(0, nb);
    } else {
        std::vector<std::thread> workers;
        workers.reserve((size_t) n_threads - 1);
        const int64_t stride = (nb + n_threads - 1) / n_threads;
        for (int t = 1; t < n_threads; ++t) {
            const int64_t lo = t * stride;
            const int64_t hi = std::min<int64_t>(nb, lo + stride);
            if (lo < hi) workers.emplace_back(copy_range, lo, hi);
        }
        copy_range(0, std::min<int64_t>(nb, stride));
        for (auto& w : workers) w.join();
    }
    return true;
}

// [SSE paged-debug 2026-12-07] print this state's mapping head and block-0 bytes on both sides of the copy
// (host pool vs VRAM slot) so a launch-time dump can tell WHERE the prompt KV went and whether the two diverge.
void qsa_kv_paged_dump(const QsaState& st, const ModelGeometry& g, const char* tag, int aux) {
    if (std::getenv("STRATA_PAGED_DEBUG") == nullptr) return;
    if (!kv_paged_enabled() || st.kv_mode != 1 || st.map.host_block == nullptr || !st.kv_int8) return;
    const QsaShapes s = qsa_shapes(g);
    const std::vector<HostRun> runs = kv_host_runs(st, s);
    int32_t hb[8], pt[8];
    for (int i = 0; i < 8; ++i) { hb[i] = -9; pt[i] = -9; }
    cudaMemcpy(hb, st.map.host_block, sizeof hb, cudaMemcpyDeviceToHost);
    cudaMemcpy(pt, st.page_table, sizeof pt, cudaMemcpyDeviceToHost);
    std::fprintf(stderr, "[dump %s aux=%d] st=%p frontier=%lld hb:", tag, aux, (const void*) &st,
                 (long long) st.paged_frontier);
    for (int i = 0; i < 8; ++i) std::fprintf(stderr, " %d", hb[i]);
    std::fprintf(stderr, " pt:");
    for (int i = 0; i < 8; ++i) std::fprintf(stderr, " %d", pt[i]);
    if (!runs.empty() && hb[0] >= 0) {
        const int64_t bb = runs[0].bb;
        int8_t hk[8] = {0}, vk[8] = {0};
        cudaMemcpy(hk, const_cast<uint8_t*>(runs[0].p) + (int64_t) hb[0] * bb, 8, cudaMemcpyDeviceToHost);
        if (pt[0] >= 0 && st.k_q != nullptr)
            cudaMemcpy(vk, st.k_q + (int64_t) pt[0] * bb, 8, cudaMemcpyDeviceToHost);
        std::fprintf(stderr, " hostk=%d,%d,%d,%d vramk=%d,%d,%d,%d\n",
                     hk[0], hk[1], hk[2], hk[3], vk[0], vk[1], vk[2], vk[3]);
    } else {
        std::fprintf(stderr, " (no block 0)\n");
    }
}

void qsa_kv_materialize_self(const QsaState& st, const ModelGeometry& g, void* stream) {
    if (!kv_share_enabled() || st.kv_mode != 1 || st.map.host_delta == nullptr || !st.host.present()) return;
    const QsaShapes s = qsa_shapes(g);
    const int64_t nb = st.map.n_blocks;
    std::vector<int64_t> d((size_t) nb);
    if (cudaMemcpy(d.data(), st.map.host_delta, (size_t) nb * sizeof(int64_t), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    auto runs = kv_host_runs(st, s);
    bool any = false;
    for (int64_t b = 0; b < nb; ++b) {
        if (d[(size_t) b] == 0) continue;
        any = true;
        for (const HostRun& r : runs)
            cudaMemcpyAsync(r.p + b * r.bb, r.p + b * r.bb + d[(size_t) b], (size_t) r.bb,
                            cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    }
    if (!any) return;
    cudaMemsetAsync(st.map.host_delta, 0, (size_t) nb * sizeof(int64_t), (cudaStream_t) stream);
    cudaStreamSynchronize((cudaStream_t) stream);
    std::lock_guard<std::mutex> lk(g_kv_donors_mu);
    for (auto& kv : g_kv_donors) {
        auto& v = kv.second;
        v.erase(std::remove_if(v.begin(), v.end(), [&](const KvBorrow& b) { return b.borrower == &st; }), v.end());
    }
}

// [SSE hang/latency fix] a slot that is being OVERWRITTEN/discarded only needs its borrower entries dropped so the
// donor unlocks; copying its borrowed prefix (materialize_self) is wasted work AND its null-stream
// cudaStreamSynchronize stalls admission device-wide (GPU idle but TTFT long). Drop entries only: no copy, no sync.
void qsa_kv_release_borrow(const QsaState& st) {
    if (!kv_share_enabled() || st.kv_mode != 1 || st.map.host_delta == nullptr) return;
    std::lock_guard<std::mutex> lk(g_kv_donors_mu);
    for (auto& kv : g_kv_donors) {
        auto& v = kv.second;
        v.erase(std::remove_if(v.begin(), v.end(), [&](const KvBorrow& b) { return b.borrower == &st; }), v.end());
    }
}

// [SSE SharedKV] true if this state's host prefix is currently borrowed by another session (donor-locked):
// admitting a new conversation into it would overwrite the shared blocks under the borrower.  Refuse admission.
bool qsa_kv_is_donated(const QsaState& st) {
    if (!kv_share_enabled() || st.kv_mode != 1 || !st.host.present()) return false;
    std::lock_guard<std::mutex> lk(g_kv_donors_mu);
    auto it = g_kv_donors.find((const void*)st.host.k_q);
    return it != g_kv_donors.end() && !it->second.empty();
}

bool qsa_kv_share_prefix(const QsaState& from, QsaState& to, const ModelGeometry& g, int64_t upto, std::string& e) {
    if (!kv_share_enabled()) return false;
    if (from.kv_mode != 1 || to.kv_mode != 1 || from.max_cells != to.max_cells || from.n_slots != to.n_slots ||
        from.kv_int8 != to.kv_int8 || from.kv_hybrid != to.kv_hybrid || from.kv_q4 != to.kv_q4 ||
        !from.host.present() || !to.host.present() || &from == &to) { e = "share: layout mismatch"; return false; }
    const QsaShapes s = qsa_shapes(g);
    const int64_t pages = (upto + s.page_size - 1) / s.page_size;
    if (pages <= 0 || pages > to.map.n_blocks) { e = "share: bad page count"; return false; }
    const int64_t delta = (int64_t)((const uint8_t*)from.host.k_q - (const uint8_t*)to.host.k_q);
    strata::kernels::kv_stream_reset(to.map, nullptr);   // private window first (clears delta), then aim at donor
    std::vector<int64_t> d((size_t)pages, delta);
    if (cudaMemcpy(to.map.host_delta, d.data(), (size_t)pages * sizeof(int64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        e = "share: delta upload failed"; return false;
    }
    std::lock_guard<std::mutex> lk(g_kv_donors_mu);
    g_kv_donors[(const void*)from.host.k_q].push_back(KvBorrow{&to, pages});
    return true;
}


}  // namespace strata::core
