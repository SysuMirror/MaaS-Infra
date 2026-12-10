// src/core/hybrid_prefix_tree_test.cpp - Unit tests for HybridPrefixTree lookup, MTP next_token guard,
// cvec isolation, LRU eviction, and collision safety. [SSE 2026-12-10]
#include "strata/core/hybrid_prefix_tree.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

using namespace strata::core;

namespace {
int g_checks = 0;
void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

std::shared_ptr<HybridPrefixNode> make_node(const std::vector<int32_t>& toks, int32_t next_tok,
                                            bool cvec, bool has_mtp, size_t bytes) {
    auto n = std::make_shared<HybridPrefixNode>();
    n->tokens = toks;
    n->next_token = next_tok;
    n->cvec = cvec;
    n->has_mtp = has_mtp;
    n->bytes = bytes;
    return n;
}
}  // namespace

int main() {
    HybridPrefixTree tree(/*budget_bytes=*/3000, /*min_tokens=*/4);
    check(tree.enabled(), "tree enabled");

    // 1. Insert prefix of len 4 and len 8 sharing the same root
    std::vector<int32_t> p4 = {10, 20, 30, 40};
    std::vector<int32_t> p8 = {10, 20, 30, 40, 50, 60, 70, 80};
    check(tree.insert(make_node(p4, /*next_tok=*/50, false, true, 1000)), "insert p4");
    check(tree.insert(make_node(p8, /*next_tok=*/999, false, true, 1000)), "insert p8");

    // 2. Query [10..80, 999, 1000] -> should hit longest match p8!
    std::vector<int64_t> q_long = {10, 20, 30, 40, 50, 60, 70, 80, 999, 1000};
    auto h1 = tree.find_longest(q_long.data(), (int64_t) q_long.size(), false, true);
    check(h1 != nullptr && h1->tokens.size() == 8, "longest match hits p8");

    // 3. Query [10..80, 777, 1000] -> next_token at pos 8 is 777 != 999 (MTP guard!), so MUST fall back to p4 (whose next_token at pos 4 IS 50)!
    std::vector<int64_t> q_mtp_mismatch = {10, 20, 30, 40, 50, 60, 70, 80, 777, 1000};
    auto h2 = tree.find_longest(q_mtp_mismatch.data(), (int64_t) q_mtp_mismatch.size(), false, true);
    check(h2 != nullptr && h2->tokens.size() == 4, "MTP next_token mismatch falls back cleanly to p4");

    // 4. Query strictly shorter/equal to p4 -> must NOT hit (strictly < n_tokens required)
    std::vector<int64_t> q_eq = {10, 20, 30, 40};
    check(tree.find_longest(q_eq.data(), (int64_t) q_eq.size(), false, true) == nullptr, "exact-length query returns null");

    // 5. cvec isolation
    check(tree.find_longest(q_long.data(), (int64_t) q_long.size(), true, true) == nullptr, "cvec=true misses cvec=false node");

    // 6. contains() check
    check(tree.contains(q_long.data(), 8, false, true, 999), "contains p8 true");
    check(!tree.contains(q_long.data(), 8, false, true, 777), "contains p8 with wrong next_token false");

    // 7. LRU eviction under 3000-byte budget:
    // Currently MRU order: p4 (just hit in h2), p8 (hit in h1). Total bytes = 2000.
    // Insert p6 (1000B) -> total 3000B, 0 evictions.
    // Insert p6b (1000B) -> evicts oldest (p8, since p4 was touched more recently!).
    std::vector<int32_t> p6a = {1, 2, 3, 4, 5, 6};
    std::vector<int32_t> p6b = {9, 8, 7, 6, 5, 4};
    check(tree.insert(make_node(p6a, 100, false, false, 1000)), "insert p6a");
    check(tree.stats().evictions == 0 && tree.stats().nodes == 3, "no eviction at budget exact");
    check(tree.insert(make_node(p6b, 200, false, false, 1000)), "insert p6b triggers LRU eviction");
    check(tree.stats().evictions == 1 && tree.stats().nodes == 3 && tree.stats().bytes == 3000, "1 LRU eviction");

    // p8 should be evicted, p4 should STILL be present!
    check(!tree.contains(q_long.data(), 8, false, true, 999), "oldest p8 evicted");
    check(tree.contains(q_long.data(), 4, false, true, 50), "hotter p4 survived LRU eviction");

    // 8. Oversized single node rejected cleanly
    check(!tree.insert(make_node({7, 7, 7, 7, 7}, 0, false, false, 5000)), "oversized node rejected");

    // 9. Stats accounting
    const auto st = tree.stats();
    check(st.hits == 2 && st.saved_tokens == 12, "hits and saved_tokens exact");

    std::printf("hybrid_prefix_tree_test: ALL %d CHECKS PASS\n", g_checks);
    return 0;
}
