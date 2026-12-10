// src/core/kv_paged_incremental_test.cpp - Unit test for paged incremental park (unchanged_tokens),
// paged prefix restore, and 1-pass direct paged copy. [SSE 2026-12-10]
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/kv_host_pool.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/qsa.hpp"
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

namespace {
int g_checks = 0;
void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}
void cuda_ok(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct PagedFixture {
    ModelGeometry g;
    QsaState st;
    std::vector<void*> dev_ptrs;

    template <class T>
    void dalloc(T*& p, size_t bytes, int fill = -1) {
        void* raw = nullptr;
        cuda_ok(cudaMalloc(&raw, bytes), "cudaMalloc");
        if (fill >= 0) cuda_ok(cudaMemset(raw, fill, bytes), "cudaMemset");
        dev_ptrs.push_back(raw);
        p = static_cast<T*>(raw);
    }

    explicit PagedFixture(const ModelGeometry& geom, int64_t n_pages_in = 32) : g(geom) {
        const auto s = qsa_shapes(g);
        host_pool_init(s);
        const auto& hp = kv_host_pool();
        check(hp.ready, "host pool ready");

        st.kv_mode = 1;
        st.kv_int8 = true;
        st.n_pages = n_pages_in;
        st.n_slots = 4;
        st.max_cells = st.n_pages * s.page_size;
        st.idx_pooled_rows = st.max_cells / s.idx_block + 4;
        st.paged_frontier = -1;

        st.host.k_q = reinterpret_cast<int8_t*>(hp.base[0]);
        st.host.v_q = reinterpret_cast<int8_t*>(hp.base[1]);
        st.host.k_scale = reinterpret_cast<uint16_t*>(hp.base[2]);
        st.host.v_scale = reinterpret_cast<uint16_t*>(hp.base[3]);

        dalloc(st.idx_pooled, (size_t) st.idx_pooled_rows * g.idx_key_dim * sizeof(float), 0);
        dalloc(st.page_table, (size_t) st.n_pages * sizeof(int32_t), 0xFF);
        auto& m = st.map;
        m.page_table = st.page_table;
        m.n_blocks = st.n_pages;
        m.n_slots = st.n_slots;
        dalloc(m.slot_block, (size_t) st.n_slots * sizeof(int32_t), 0xFF);
        dalloc(m.slot_stamp, (size_t) st.n_slots * sizeof(uint32_t), 0);
        dalloc(m.slot_ref, (size_t) st.n_slots * sizeof(int32_t), 0);
        dalloc(m.miss_block, (size_t) st.n_slots * sizeof(int32_t), 0);
        dalloc(m.miss_slot, (size_t) st.n_slots * sizeof(int32_t), 0);
        dalloc(m.ctl, (size_t) kKvCtlInts * sizeof(int32_t), 0);
        dalloc(m.host_block, (size_t) st.n_pages * sizeof(int32_t), 0xFF);
    }

    ~PagedFixture() {
        qsa_kv_paged_free(st);
        for (void* p : dev_ptrs) (void) cudaFree(p);
    }

    void fill_block(int64_t logical_b, uint8_t tag) {
        const auto& hp = kv_host_pool();
        std::vector<int32_t> hb;
        check(qsa_kv_paged_read_table(st, logical_b + 1, hb), "read table for fill");
        const int32_t pb = hb[(size_t) logical_b];
        check(pb >= 0, "block allocated");
        for (int a = 0; a < 4; ++a) {
            uint8_t* dst = hp.host[a] + (int64_t) pb * hp.bb[a];
            for (int64_t i = 0; i < hp.bb[a]; ++i)
                dst[i] = (uint8_t) ((tag * 37 + a * 13 + i * 7) & 0xFF);
        }
    }

    void fill_pooled(int64_t rows, uint8_t tag) {
        const size_t n = (size_t) rows * g.idx_key_dim * sizeof(float);
        std::vector<uint8_t> buf(n);
        for (size_t i = 0; i < n; ++i) buf[i] = (uint8_t) ((tag * 19 + i * 3) & 0xFF);
        cuda_ok(cudaMemcpy(st.idx_pooled, buf.data(), n, cudaMemcpyHostToDevice), "fill pooled");
    }

    bool block_matches_tag(int64_t logical_b, uint8_t tag) const {
        const auto& hp = kv_host_pool();
        std::vector<int32_t> hb;
        if (!qsa_kv_paged_read_table(st, logical_b + 1, hb)) return false;
        const int32_t pb = hb[(size_t) logical_b];
        if (pb < 0) return false;
        for (int a = 0; a < 4; ++a) {
            const uint8_t* p = hp.host[a] + (int64_t) pb * hp.bb[a];
            for (int64_t i = 0; i < hp.bb[a]; ++i) {
                if (p[i] != (uint8_t) ((tag * 37 + a * 13 + i * 7) & 0xFF)) return false;
            }
        }
        return true;
    }
};

std::vector<uint8_t> flatten(const ConversationBuffer& buf) {
    std::vector<uint8_t> out(buf.size());
    buf.visit(0, buf.size(), [&](const uint8_t* p, size_t n, size_t at) {
        std::memcpy(out.data() + at, p, n);
        return true;
    });
    return out;
}
}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::fprintf(stderr, "SKIP: no CUDA device\n");
        return 77;
    }
    check(qsa_kv_paged_on(), "STRATA_KV_PAGED_HOST=1 must be set");

    ModelGeometry g{};
    const auto s = qsa_shapes(g);
    const int64_t ps = s.page_size;
    check(ps > 0, "valid page_size");

    {
        PagedFixture fa(g), fb(g);
        const auto& hp = kv_host_pool();
        const size_t blk_total = (size_t) (hp.bb[0] + hp.bb[1] + hp.bb[2] + hp.bb[3]);

        // 1. Initial full save at 6 * ps + 4 tokens (7 blocks: 0..5 full, 6 partial)
        const int64_t t1 = 6 * ps + 1;
        check(qsa_kv_paged_ensure(fa.st, g, 0, t1 - 1, nullptr), "ensure t1");
        for (int64_t b = 0; b < 7; ++b) fa.fill_block(b, (uint8_t) (10 + b));
        fa.fill_pooled(t1 / s.idx_block + 1, 1);

        ConversationKv img;
        std::string err;
        size_t reused = 0;
        check(conversation_kv_save(img, fa.st, g, t1, true, err, 0, &reused), "save t1");
        check(reused == 0, "t1 reused == 0");

        // 2. Grow to 8 * ps + 7 tokens (9 blocks: 0..5 unchanged, 6 modified partial, 7..8 new)
        // Intentionally overwrite block 0 in fa with sentinel 99 to PROVE incremental save does NOT re-read block 0!
        const int64_t t2 = 8 * ps + 2;
        check(qsa_kv_paged_ensure(fa.st, g, 0, t2 - 1, nullptr), "ensure t2");
        fa.fill_block(0, 99);   // sentinel: must NOT overwrite img's kept block 0
        fa.fill_block(6, 66);   // partial tail block MUST be re-gathered
        fa.fill_block(7, 77);
        fa.fill_block(8, 88);
        fa.fill_pooled(t2 / s.idx_block + 1, 2);

        reused = 0;
        check(conversation_kv_save(img, fa.st, g, t2, true, err, t1, &reused), "incremental save t2");
        const size_t expect_pooled_keep = (size_t) (t1 / s.idx_block) * g.idx_key_dim * sizeof(float);
        const size_t expect_reused = 6 * blk_total + expect_pooled_keep;
        check(reused == expect_reused, "incremental reused_bytes exact match");

        // Restore img into fb and verify: block 0 has original tag 10 (kept!), blocks 1..5 have 11..15,
        // block 6 has NEW tag 66, blocks 7..8 have NEW tags 77, 88!
        check(conversation_kv_restore(img, fb.st, g, t2, true, err), "restore t2 to fb");
        check(fb.block_matches_tag(0, 10), "block 0 preserved from incremental reuse");
        for (int64_t b = 1; b < 6; ++b) check(fb.block_matches_tag(b, (uint8_t) (10 + b)), "blocks 1..5 preserved");
        check(fb.block_matches_tag(6, 66), "partial block 6 freshly gathered");
        check(fb.block_matches_tag(7, 77), "new block 7 gathered");
        check(fb.block_matches_tag(8, 88), "new block 8 gathered");

        // 3. Exact block boundary reuse (unchanged == upto == 6 * ps -> 0 blocks copied, 100% reused)
        const int64_t t_exact = 6 * ps;
        reused = 0;
        check(conversation_kv_save(img, fb.st, g, t_exact, true, err, t_exact, &reused), "exact reuse save");
        const size_t expect_exact = 6 * blk_total + (size_t) (t_exact / s.idx_block) * g.idx_key_dim * sizeof(float);
        check(reused == expect_exact, "exact reuse reused_bytes == 100%");

        // 4. Paged conversation_kv_restore_prefix: restore first 3 * ps + 2 tokens (4 blocks) of t2 image into clean fb
        qsa_kv_paged_free(fb.st);
        // Re-save full clean t2 from fa (restore block 0 to tag 10 first)
        fa.fill_block(0, 10);
        ConversationKv img_full;
        check(conversation_kv_save(img_full, fa.st, g, t2, true, err, 0, nullptr), "full save t2");
        const int64_t prefix_tok = 3 * ps + 1;
        check(conversation_kv_restore_prefix(img_full, fb.st, g, t2, prefix_tok, true, err), "paged restore_prefix");
        for (int64_t b = 0; b < 4; ++b) check(fb.block_matches_tag(b, (uint8_t) (10 + b)), "prefix blocks 0..3 exact");
        check(fb.st.paged_frontier == 3, "prefix restore allocated only 4 blocks");

        // 5. Direct 1-pass paged copy (conversation_kv_copy)
        qsa_kv_paged_free(fb.st);
        check(conversation_kv_copy(fa.st, fb.st, g, t2, true, err, false), "paged direct copy");
        for (int64_t b = 0; b < 6; ++b) check(fb.block_matches_tag(b, (uint8_t) (10 + b)), "direct copy blocks 0..5");
        check(fb.block_matches_tag(6, 66), "direct copy block 6");
        check(fb.block_matches_tag(7, 77), "direct copy block 7");
        check(fb.block_matches_tag(8, 88), "direct copy block 8");

        // 6. Verify 0-token save succeeds cleanly without leaking/allocating
        ConversationKv img0;
        check(conversation_kv_save(img0, fa.st, g, 0, true, err, 0, nullptr), "zero-token save");
        check(img0.k.size() == 0 && img0.v.size() == 0 && img0.pooled.size() == 0, "zero-token buffers empty");
        (void) flatten(img0.k);
    }

    // 7. Large-scale multi-threaded qsa_kv_paged_direct_copy (nb=16384 >= 4096 -> 8 threads)
    {
        const int64_t big_pages = 16384;
        const int64_t big_ctx = big_pages * ps;  // 65,536 tokens = 16,384 blocks (~66 MiB per layer)
        PagedFixture ba(g, big_pages), bb(g, big_pages);
        std::string err;
        check(qsa_kv_paged_ensure(ba.st, g, 0, big_ctx - 1, nullptr), "big ensure src");
        const int64_t sample_bs[] = {0, 1, 2047, 2048, 4095, 4096, 8191, 8192, 12287, 12288, 16382, 16383};
        for (int64_t idx = 0; idx < (int64_t)(sizeof(sample_bs)/sizeof(sample_bs[0])); ++idx) {
            ba.fill_block(sample_bs[idx], (uint8_t)(30 + idx));
        }
        const auto t0 = std::chrono::steady_clock::now();
        check(conversation_kv_copy(ba.st, bb.st, g, big_ctx, true, err, false), "parallel direct copy 64K");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        for (int64_t idx = 0; idx < (int64_t)(sizeof(sample_bs)/sizeof(sample_bs[0])); ++idx) {
            check(bb.block_matches_tag(sample_bs[idx], (uint8_t)(30 + idx)), "parallel direct copy stripe bit-exact");
        }
        std::printf("  [bench] parallel qsa_kv_paged_direct_copy(16384 blocks / 65.9 MiB): %.2f ms (%.2f GiB/s)\n",
                    ms, (16384.0 * 4224.0 / (1024.0 * 1024.0 * 1024.0)) / std::max(ms / 1000.0, 1e-6));
    }

    // Both fixtures destroyed -> zero pool block leaks!
    const HostPoolStats st = kv_host_pool_stats();
    check(st.allocated_blocks == 0, "zero host pool block leaks after fixture teardown");

    std::printf("kv_paged_incremental_test: ALL %d CHECKS PASS\n", g_checks);
    return 0;
}
