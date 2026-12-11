#include "strata/core/kv_host_pool.hpp"

#include <cassert>
#include <cstdio>

int main() {
    using strata::core::PagedBlockLRU;

    PagedBlockLRU lru;
    assert(lru.size() == 0);
    PagedBlockLRU::Entry e;
    assert(!lru.pop_oldest(e));

    // Insert blocks 10, 20, 30 -> oldest is 10
    lru.mark_evictable(10, 0, 1001ULL);
    lru.mark_evictable(20, 0, 1002ULL);
    lru.mark_evictable(30, 1, 1003ULL);
    assert(lru.size() == 3);

    // Touch 10 -> moves to most-recent; oldest is now 20
    lru.mark_evictable(10, 0, 1001ULL);
    assert(lru.size() == 3);

    // Unmark 20 (active borrower acquired it) -> oldest is now 30
    lru.unmark_evictable(20);
    assert(lru.size() == 2);

    assert(lru.pop_oldest(e));
    assert(e.block == 30 && e.stage == 1 && e.key == 1003ULL);

    assert(lru.pop_oldest(e));
    assert(e.block == 10 && e.stage == 0 && e.key == 1001ULL);

    assert(lru.size() == 0);
    assert(!lru.pop_oldest(e));

    std::printf("kv_host_pool_lru_test: ALL PASS\n");
    return 0;
}
