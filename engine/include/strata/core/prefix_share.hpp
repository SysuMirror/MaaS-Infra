// include/strata/core/prefix_share.hpp - content-addressed prefix-block sharing for the paged host pool.
//
// The paged pool (layer.cpp: HostBlockPool) keeps fixed KV blocks with a per-block refcount ("sharing later").
// This header is the index that makes cross-request sharing real: a content-addressed prefix cache over
// (page_size) token blocks (vLLM Automatic Prefix Caching shape).  The key of a block is a hash CHAIN:
//   key_0 = H(0,  block_0 tokens)
//   key_b = H(key_{b-1}, block_b tokens)            (b >= 1)
// so two requests with the same token prefix produce the same key chain and hit the same entries, without
// storing the whole prefix.  An entry names the pool block that holds that block's K/V and a refcount; every
// request that mounts the prefix acquires (ref++) and the block returns to the pool only when the last borrower
// releases.  Opt-in (STRATA_PREFIX_SHARE); purely host-side bookkeeping, no kernels.
//
// Thread-safety: the caller drives it under the same lock it uses for the host pool (g_host_pool.mu); the class
// itself is not internally locked (keep it simple and lock with the pool).
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <unordered_map>
#include <algorithm>

namespace strata::core::prefix_share {

/// FNV-1a over a block of int32 tokens, chained onto the previous block's key.  `prev == 0` starts a chain.
inline uint64_t chain_key(uint64_t prev, const int32_t* toks, size_t n) {
    uint64_t h = prev == 0 ? 1469598103934665603ull : prev;
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = (uint32_t) toks[i];
        h ^= (uint64_t) v;
        h *= 1099511628211ull;
        h ^= (uint64_t) (v >> 16);
        h *= 1099511628211ull;
    }
    // mix so a chained key does not carry obvious structure
    h ^= h >> 33; h *= 0xff51afd7ed558ccdull; h ^= h >> 33;
    return h;
}

struct Entry {
    int32_t pool_block;   ///< host-pool block holding this prefix block's K/V
    int32_t ref;          ///< borrowers (sessions whose host_block[] points here)
    uint64_t stamp;       ///< last-use tick for LRU eviction
};

/// A content-addressed prefix cache: uint64 chain-key -> Entry.  The caller owns the pool and, on eviction /
/// last release, frees the returned pool block back to the pool's free_list.
class PrefixShare {
public:
    explicit PrefixShare(size_t capacity = 262144) : cap_(capacity) {}

    /// The pool block for `key`, or -1.  A hit advances the LRU stamp.
    int32_t lookup(uint64_t key) {
        auto it = map_.find(key);
        if (it == map_.end() || it->second.ref <= 0) return -1;
        it->second.stamp = ++tick_;
        return it->second.pool_block;
    }

    /// Record `pb` as the block for `key` with one owner.  Returns an evicted victim's pool block (-1 if none),
    /// which the caller must free back to the pool.  If the key is already present, the existing entry is kept
    /// and `pb` is returned so the caller frees it (the prefix was already cached).
    int32_t insert(uint64_t key, int32_t pb) {
        auto it = map_.find(key);
        if (it != map_.end() && it->second.ref > 0) {
            it->second.stamp = ++tick_;
            return pb;   // duplicate: caller frees the just-written block
        }
        int32_t victim = -1;
        if (map_.size() >= cap_) victim = evict_one_locked();
        map_[key] = Entry{pb, 1, ++tick_};
        return victim;
    }

    /// Add a borrower (a request mounting an existing prefix block).  True on hit.
    bool acquire(uint64_t key) {
        auto it = map_.find(key);
        if (it == map_.end() || it->second.ref <= 0) return false;
        ++it->second.ref;
        it->second.stamp = ++tick_;
        return true;
    }

    /// Drop one borrower.  Returns the pool block when the last borrower released it (caller frees it), else -1.
    int32_t release(uint64_t key) {
        auto it = map_.find(key);
        if (it == map_.end()) return -1;
        if (--it->second.ref > 0) return -1;
        const int32_t pb = it->second.pool_block;
        map_.erase(it);
        return pb;
    }

    size_t size() const { return map_.size(); }
    size_t capacity() const { return cap_; }

private:
    int32_t evict_one_locked() {
        // LRU: the entry with the smallest stamp among ref==... we only cache blocks whose KV is immutable, so
        // any entry can be evicted; a block still borrowed by another session must NOT be evicted (its pointers
        // are live).  Evict the least-recently-used entry with ref == 1 (only the cache holds it); if none, -1.
        auto victim = map_.end();
        for (auto it = map_.begin(); it != map_.end(); ++it) {
            if (it->second.ref != 1) continue;   // borrowed by a live session: keep
            if (victim == map_.end() || it->second.stamp < victim->second.stamp) victim = it;
        }
        if (victim == map_.end()) return -1;
        const int32_t pb = victim->second.pool_block;
        map_.erase(victim);
        return pb;
    }

    std::unordered_map<uint64_t, Entry> map_;
    size_t cap_;
    uint64_t tick_ = 0;
};

}  // namespace strata::core::prefix_share