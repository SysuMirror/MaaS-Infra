// include/strata/core/hybrid_prefix_tree.hpp - Multi-stage HybridPrefixTree (GDN recurrent state + QSA KV + MTP draft KV).
// Enables zero-quality-loss cross-request / cross-user prefix skipping for hybrid GDN+QSA models (e.g., Qwen4 30 GDN + 10 QSA)
// across both single-GPU and multi-GPU layer splits, with O(1) LRU eviction under an explicit RAM budget.
// [SSE 2026-12-10]
#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/prefix_share.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {

struct SessionState;
struct QsaState;
struct ModelGeometry;

struct HybridPrefixNode {
    uint64_t key = 0;
    std::vector<int32_t> tokens;                          ///< Exact prefix tokens [0..P) for collision-free check
    int32_t next_token = -1;                              ///< Token at index P (guards MTP draft cell P-1)
    bool cvec = false;
    bool has_mtp = false;
    int mtp_stage = -1;                                   ///< Stage index owning MTP draft KV (-1 if none)
    std::vector<ConversationCheckpoint> stage_ckpts;      ///< GDN recurrent state + QSA indexer tail per stage
    std::vector<std::vector<ConversationKv>> stage_kv;    ///< QSA KV [0..P) per stage
    ConversationKv draft_kv;                              ///< Optional MTP draft KV [0..P)
    size_t bytes = 0;                                     ///< Total RAM footprint of this node
};

struct HybridPrefixStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t inserts = 0;
    uint64_t evictions = 0;
    uint64_t saved_tokens = 0;
    size_t nodes = 0;
    size_t bytes = 0;
    size_t budget_bytes = 0;
};

/// Thread-safe LRU cache of hybrid (GDN + QSA + optional MTP) prefix snapshots indexed by rolling token-prefix hash.
/// Supports arbitrary exact prefix lengths (e.g. <|im_start|> system prompt boundaries) with O(N) single-pass lookup
/// and collision-free exact token verification.
class HybridPrefixTree {
public:
    explicit HybridPrefixTree(size_t budget_bytes = 0, int64_t min_tokens = 256)
        : budget_bytes_(budget_bytes), min_tokens_(min_tokens > 0 ? min_tokens : 256) {}

    bool enabled() const { return budget_bytes_ > 0; }
    int64_t min_tokens() const { return min_tokens_; }
    size_t budget_bytes() const { return budget_bytes_; }

    /// Compute canonical key for prefix tokens [0..len) + metadata.
    static uint64_t make_key(uint64_t token_hash, int64_t len, bool cvec, bool has_mtp, int32_t next_token) {
        int32_t meta[4] = {
            (int32_t) (len & 0xFFFFFFFFll),
            (int32_t) ((len >> 32) & 0xFFFFFFFFll),
            (cvec ? 1 : 0) | (has_mtp ? 2 : 0),
            has_mtp ? next_token : 0,
        };
        return prefix_share::chain_key(token_hash, meta, 4);
    }

    static inline uint64_t step_token_hash(uint64_t h, int32_t tok) {
        const uint32_t v = (uint32_t) tok;
        h ^= (uint64_t) v;
        h *= 1099511628211ull;
        h ^= (uint64_t) (v >> 16);
        h *= 1099511628211ull;
        return h;
    }

    static uint64_t hash_tokens_i64(const int64_t* ids, int64_t len) {
        uint64_t h = 1469598103934665603ull;
        for (int64_t i = 0; i < len; ++i) h = step_token_hash(h, (int32_t) ids[i]);
        return h;
    }

    /// Fast exact existence check (used before capturing so already-cached prefixes pay zero capture overhead).
    bool contains(const int64_t* ids, int64_t len, bool cvec, bool has_mtp, int32_t next_token) const {
        if (!enabled() || len < min_tokens_ || ids == nullptr) return false;
        const uint64_t th = hash_tokens_i64(ids, len);
        const uint64_t k = make_key(th, len, cvec, has_mtp, next_token);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_key_.find(k);
        if (it == by_key_.end()) return false;
        const auto& node = *it->second;
        if ((int64_t) node->tokens.size() != len || node->cvec != cvec || node->has_mtp != has_mtp) return false;
        if (has_mtp && node->next_token != next_token) return false;
        for (int64_t i = 0; i < len; ++i)
            if (node->tokens[(size_t) i] != (int32_t) ids[i]) return false;
        return true;
    }

    /// Find the longest cached prefix strictly shorter than `n_tokens` (`min_tokens <= P < n_tokens`).
    /// When `has_mtp` is true, also requires `ids[P] == node->next_token` so MTP cell P-1 is bit-exact.
    std::shared_ptr<const HybridPrefixNode> find_longest(const int64_t* ids, int64_t n_tokens,
                                                         bool cvec, bool has_mtp) {
        if (!enabled() || ids == nullptr || n_tokens <= min_tokens_) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        if (cached_lengths_.empty()) {
            ++stats_.misses;
            return nullptr;
        }

        // Single rolling-hash pass up to the largest cached length < n_tokens.
        uint64_t h = 1469598103934665603ull;
        int64_t pos = 0;
        std::list<std::shared_ptr<HybridPrefixNode>>::iterator best_it = lru_.end();
        int64_t best_len = 0;

        for (const int64_t target_len : cached_lengths_) {
            if (target_len >= n_tokens) break;
            while (pos < target_len) {
                h = step_token_hash(h, (int32_t) ids[pos++]);
            }
            const int32_t next_tok = (int32_t) ids[target_len];
            const uint64_t k = make_key(h, target_len, cvec, has_mtp, next_tok);
            auto it = by_key_.find(k);
            if (it == by_key_.end()) continue;
            const auto& node = *it->second;
            if ((int64_t) node->tokens.size() != target_len || node->cvec != cvec || node->has_mtp != has_mtp) continue;
            if (has_mtp && node->next_token != next_tok) continue;
            bool eq = true;
            for (int64_t i = 0; i < target_len; ++i) {
                if (node->tokens[(size_t) i] != (int32_t) ids[i]) { eq = false; break; }
            }
            if (eq && target_len > best_len) {
                best_len = target_len;
                best_it = it->second;
            }
        }

        if (best_it == lru_.end()) {
            ++stats_.misses;
            return nullptr;
        }
        // Touch MRU
        lru_.splice(lru_.begin(), lru_, best_it);
        ++stats_.hits;
        stats_.saved_tokens += (uint64_t) best_len;
        return *best_it;
    }

    /// Insert a newly captured node; evicts LRU entries as needed to stay within budget_bytes_.
    /// Returns false if the single node exceeds budget_bytes_ or tree is disabled.
    bool insert(std::shared_ptr<HybridPrefixNode> node) {
        if (!enabled() || !node || (int64_t) node->tokens.size() < min_tokens_) return false;
        if (node->bytes > budget_bytes_) return false;
        std::vector<int64_t> tmp(node->tokens.begin(), node->tokens.end());
        const uint64_t th = hash_tokens_i64(tmp.data(), (int64_t) tmp.size());
        node->key = make_key(th, (int64_t) node->tokens.size(), node->cvec, node->has_mtp, node->next_token);

        std::lock_guard<std::mutex> lk(mu_);
        auto existing = by_key_.find(node->key);
        if (existing != by_key_.end()) {
            // Refresh MRU and replace if identical key
            lru_.splice(lru_.begin(), lru_, existing->second);
            return true;
        }
        while (!lru_.empty() && bytes_ + node->bytes > budget_bytes_) {
            evict_oldest_locked();
        }
        if (bytes_ + node->bytes > budget_bytes_) return false;

        const int64_t len = (int64_t) node->tokens.size();
        bytes_ += node->bytes;
        ++len_counts_[len];
        cached_lengths_.insert(len);
        lru_.push_front(std::move(node));
        by_key_[lru_.front()->key] = lru_.begin();
        ++stats_.inserts;
        stats_.nodes = lru_.size();
        stats_.bytes = bytes_;
        return true;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        lru_.clear();
        by_key_.clear();
        len_counts_.clear();
        cached_lengths_.clear();
        bytes_ = 0;
        stats_.nodes = 0;
        stats_.bytes = 0;
    }

    HybridPrefixStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        HybridPrefixStats s = stats_;
        s.nodes = lru_.size();
        s.bytes = bytes_;
        s.budget_bytes = budget_bytes_;
        return s;
    }

private:
    void evict_oldest_locked() {
        auto victim = lru_.back();
        const int64_t len = (int64_t) victim->tokens.size();
        by_key_.erase(victim->key);
        bytes_ -= victim->bytes;
        auto lc = len_counts_.find(len);
        if (lc != len_counts_.end()) {
            if (--lc->second <= 0) {
                len_counts_.erase(lc);
                cached_lengths_.erase(len);
            }
        }
        lru_.pop_back();
        ++stats_.evictions;
        stats_.nodes = lru_.size();
        stats_.bytes = bytes_;
    }

    size_t budget_bytes_ = 0;
    int64_t min_tokens_ = 256;
    mutable std::mutex mu_;
    std::list<std::shared_ptr<HybridPrefixNode>> lru_;
    std::unordered_map<uint64_t, std::list<std::shared_ptr<HybridPrefixNode>>::iterator> by_key_;
    std::unordered_map<int64_t, int64_t> len_counts_;
    std::set<int64_t> cached_lengths_;
    size_t bytes_ = 0;
    HybridPrefixStats stats_;
};

/// Capture multi-stage GDN recurrent state + QSA KV + optional MTP draft KV at exact prefix `ids_prefix`.
bool hybrid_prefix_capture(HybridPrefixNode& out,
                           const std::vector<int32_t>& ids_prefix,
                           int32_t next_token,
                           bool cvec,
                           const std::vector<const SessionState*>& stage_states,
                           const std::vector<int>& stage_devs,
                           const ModelGeometry& g,
                           const QsaState* mtp_kv,
                           int mtp_dev,
                           const ModelGeometry& draft_g,
                           int mtp_stage,
                           std::string& error);

/// Validate and restore a cached HybridPrefixNode atomically onto all stages + optional MTP draft KV.
/// Pre-validates every KV layer before mutating any device state.
bool hybrid_prefix_restore(const HybridPrefixNode& node,
                           const std::vector<SessionState*>& stage_states,
                           const std::vector<int>& stage_devs,
                           const ModelGeometry& g,
                           const QsaState* mtp_kv,
                           int mtp_dev,
                           const ModelGeometry& draft_g,
                           std::string& error);

}  // namespace strata::core
