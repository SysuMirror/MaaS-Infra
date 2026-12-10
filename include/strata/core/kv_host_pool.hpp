// include/strata/core/kv_host_pool.hpp - the paged host block pool, its ensure/free, host shadow table,
// LRU prefix-cache eviction, and prefix-share index.
// [SSE decouple/opt 2026-12-10]
#pragma once

#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::kernels { struct QsaShapes; }

namespace strata::core {

struct QsaState;
struct ModelGeometry;

/// Pool observability counters (safe to read under lock or snapshot).
struct HostPoolStats {
    int64_t total_blocks = 0;
    int64_t allocated_blocks = 0;
    int64_t free_blocks = 0;
    int64_t cached_prefix_blocks = 0;
    int64_t evictions = 0;
    int64_t peak_allocated = 0;
};

/// Pure-C++ LRU eviction queue for unreferenced cached prefix blocks (ref==0, still indexed in PrefixShare).
/// Guarantees `alloc_one()` reclaims cold cached blocks before ever reporting host-pool exhaustion,
/// and NEVER evicts any block currently referenced by an active session (ref > 0).
class PagedBlockLRU {
public:
    struct Entry {
        int32_t block = -1;
        int stage = 0;
        uint64_t key = 0;
    };

    void mark_evictable(int32_t block, int stage, uint64_t key) {
        auto it = by_block_.find(block);
        if (it != by_block_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            it->second->stage = stage;
            it->second->key = key;
            return;
        }
        lru_.push_front(Entry{block, stage, key});
        by_block_[block] = lru_.begin();
    }

    void unmark_evictable(int32_t block) {
        auto it = by_block_.find(block);
        if (it == by_block_.end()) return;
        lru_.erase(it->second);
        by_block_.erase(it);
    }

    bool pop_oldest(Entry& out) {
        if (lru_.empty()) return false;
        out = lru_.back();
        by_block_.erase(out.block);
        lru_.pop_back();
        return true;
    }

    int64_t size() const { return (int64_t) lru_.size(); }
    void clear() { lru_.clear(); by_block_.clear(); }

private:
    std::list<Entry> lru_;
    std::unordered_map<int32_t, std::list<Entry>::iterator> by_block_;
};

struct HostBlockPool {
    // per-run device-mapped bases + per-block bytes (int8 layout: k_q,v_q codes; k_scale,v_scale)
    uint8_t* base[4] = {nullptr, nullptr, nullptr, nullptr};   // device alias (== host under UVA)
    uint8_t* host[4] = {nullptr, nullptr, nullptr, nullptr};   // CPU host pointer (set in BOTH fixed & lazy modes)
    int64_t bb[4] = {0, 0, 0, 0};
    int64_t nblocks = 0;
    bool lazy = false;
    bool release_on = false;
    int64_t chunk_blocks = 1024;
    int64_t nchunks = 0;
    std::vector<int32_t> chunk_used;
    std::vector<char> chunk_on;
    int64_t committed_chunks = 0;
    std::vector<int32_t> free_list;
    std::vector<int32_t> ref;            // active session refcount (0 = free or evictable prefix cache)
    PagedBlockLRU lru;                   // cold cached prefix blocks (ref == 0) eligible for LRU eviction
    int64_t allocated_blocks = 0;
    int64_t peak_allocated = 0;
    int64_t evictions = 0;
    // Host-side shadow mirror of each QsaState's device host_block[] table (eliminates D2H reads on free/move/copy)
    std::unordered_map<const int32_t*, std::vector<int32_t>> host_shadows;
    std::mutex mu;
    bool ready = false;
};

HostBlockPool& kv_host_pool();
HostPoolStats kv_host_pool_stats();
bool kv_paged_enabled();
void host_pool_init(const strata::kernels::QsaShapes& s);

bool qsa_kv_paged_on();
/// Allocate host pool blocks for [pos_lo, pos_hi]. Sets `*allocated_out = true` iff >= 1 new block was mapped.
bool qsa_kv_paged_ensure(const QsaState& st, const ModelGeometry& g, int64_t pos_lo, int64_t pos_hi,
                         void* stream, bool* allocated_out = nullptr, bool for_write = true);
/// True when refcounted CoW block-table sharing is enabled (default ON when paged host pool is on; STRATA_KV_PAGED_COW=0 disables).
bool qsa_kv_paged_cow_on();
/// Zero-copy CoW clone of full logical blocks [0 .. upto/ps) + private copy of partial tail block into `to`.
bool qsa_kv_paged_cow_clone(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto, std::string& e);
/// Return this state's host pool blocks (O(frontier) host-shadow path, zero D2H cudaMemcpy).
void qsa_kv_paged_free(const QsaState& st);
/// Read logical block mapping [0..count) from host shadow (falls back to D2H only if shadow absent).
bool qsa_kv_paged_read_table(const QsaState& st, int64_t count, std::vector<int32_t>& out);

bool qsa_kv_prefix_share_on();
int64_t qsa_kv_prefix_borrow(const QsaState& st, const ModelGeometry& g, const int64_t* tokens, int64_t n_tokens,
                             int stage);
void qsa_kv_prefix_register(const QsaState& st, const ModelGeometry& g, const int64_t* tokens, int64_t n_tokens,
                            int stage);
void qsa_kv_prefix_release(const QsaState& st, const ModelGeometry& g, const int64_t* tokens, int64_t n_tokens,
                           int stage);

}  // namespace strata::core
