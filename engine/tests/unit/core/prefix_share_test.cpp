// prefix_share_test.cpp - checks the content-addressed prefix cache (S1: radix core) by hand.
#include "strata/core/prefix_share.hpp"
#include <cstdio>
#include <vector>
#include <cassert>

using namespace strata::core::prefix_share;

static int fails = 0;
#define CK(name, cond) do { if (!(cond)) { std::printf("FAIL %s\n", name); ++fails; } else std::printf("  ok %s\n", name); } while (0)

int main() {
    // 1) same token prefix -> same key chain; a differing token -> different chain
    std::vector<int32_t> a = {1,2,3,4, 5,6,7,8, 9,10,11,12};
    std::vector<int32_t> b = a;                        // identical prefix
    std::vector<int32_t> c = a; c[7] = 99;             // diverges in block 1 (block 0 still shared)
    std::vector<int32_t> d = a; d[0] = 99;             // diverges in block 0
    uint64_t k0 = chain_key(0, a.data(), 4);
    uint64_t ka1 = chain_key(k0, a.data()+4, 4);
    uint64_t kb1 = chain_key(chain_key(0, b.data(), 4), b.data()+4, 4);
    uint64_t kc1 = chain_key(chain_key(0, c.data(), 4), c.data()+4, 4);
    CK("block0 same prefix -> same key", chain_key(0, a.data(), 4) == chain_key(0, b.data(), 4));
    CK("chained block1 same prefix -> same key", ka1 == kb1);
    CK("diverged block1 -> different block1 key", kc1 != ka1);
    CK("diverged block1 -> block0 key STILL shared", chain_key(0, a.data(), 4) == chain_key(0, c.data(), 4));
    CK("diverged block0 -> different block0 key", chain_key(0, a.data(), 4) != chain_key(0, d.data(), 4));

    // 2) insert / lookup / acquire / release refcount
    PrefixShare ps(4);
    CK("miss on empty", ps.lookup(k0) == -1);
    CK("insert returns no victim", ps.insert(k0, 100) == -1);
    CK("lookup hit", ps.lookup(k0) == 100);
    CK("acquire hit", ps.acquire(k0));
    // two owners now: one release keeps it, second frees it
    CK("release with ref 2 -> keep", ps.release(k0) == -1);
    CK("still cached after 1 release", ps.lookup(k0) == 100);
    CK("release last -> returns pool block", ps.release(k0) == 100);
    CK("gone after last release", ps.lookup(k0) == -1);

    // 3) duplicate insert returns the just-written block (caller frees it)
    ps.insert(k0, 100);
    CK("duplicate insert returns new pb", ps.insert(k0, 200) == 200);
    CK("original stays", ps.lookup(k0) == 100);
    ps.release(k0);

    // 4) LRU eviction never takes a block borrowed by a live session
    PrefixShare ps2(2);
    uint64_t kx = 0x1111, ky = 0x2222, kz = 0x3333;
    ps2.insert(kx, 10);
    ps2.insert(ky, 11);
    ps2.acquire(ky);              // ky borrowed (ref 2): must not be evicted
    ps2.lookup(kx);              // touch kx so kx is more recent than... ky has ref 2 anyway
    int32_t vic = ps2.insert(kz, 12);   // over cap 2 -> evict one
    CK("evicted a ref==1 entry (kx)", vic == 10);
    CK("borrowed ky survives", ps2.lookup(ky) == 11);
    CK("new kz present", ps2.lookup(kz) == 12);

    std::printf(fails ? "FAILED %d\n" : "ALL OK\n", fails);
    return fails ? 1 : 0;
}