// src/program/serve/engine/serve_engine_test.cpp - Unit tests for ServeEngine ipc_emit and scheduler.
// [SSE Stage 4 2026-12-10]
#include "strata/program/serve/engine/ipc_emit.hpp"
#include "strata/program/serve/engine/scheduler.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::program::serve::engine;

namespace {
int g_checks = 0;
void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); }
}

std::string capture_emit(auto&& fn) {
    std::FILE* f = std::tmpfile();
    check(f != nullptr, "tmpfile");
    fn(f);
    std::rewind(f);
    char buf[256] = {};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    return std::string(buf, n);
}
}  // namespace

int main() {
    // 1. Batched vs single token emission
    const int32_t t3[3] = {101, 202, 303};
    const int32_t t1[1] = {404};
    check(capture_emit([&](FILE* f) { emit_batch_tokens(2, t3, 3, f, true); }) == "TB 2 101,202,303\n",
          "batched TB frame");
    check(capture_emit([&](FILE* f) { emit_batch_tokens(2, t1, 1, f, true); }) == "BT 2 404\n",
          "single token falls back to BT");
    check(capture_emit([&](FILE* f) { emit_batch_tokens(2, t3, 3, f, false); }) == "BT 2 101\nBT 2 202\nBT 2 303\n",
          "legacy BT emission when batching disabled");
    check(capture_emit([&](FILE* f) { emit_solo_tokens(t3, 3, f, true); }) == "TT 101,202,303\n",
          "batched TT solo frame");
    check(capture_emit([&](FILE* f) { emit_solo_tokens(t1, 1, f, true); }) == "T 404\n",
          "single solo token falls back to T");

    // 2. Scheduler batch_max_t
    BatchWindowSpec cfg;
    cfg.spec = 4; cfg.batch = 8; cfg.batch_mtp = true; cfg.piped_mtp = false; cfg.verify_narrow_t = 8;
    check(compute_batch_max_t(cfg) == 8, "batch_mtp narrow window");
    cfg.batch_mtp = false; cfg.verify_max_t = 8;
    check(compute_batch_max_t(cfg) == 8, "plain batch window");

    // 3. Scheduler admission slot selection (prefix hit > empty > LRU idle; never active)
    std::vector<SlotSchedView> slots = {
        {true, true, 9999, 1},   // active -> must skip
        {false, true, 512, 10},  // cached prefix hit
        {false, false, 0, 5},    // empty
        {false, true, 2048, 20}, // deeper cached prefix hit -> winner
    };
    check(select_admission_slot(slots) == 3, "prefers deepest idle cached prefix");
    slots[1].prefix_match = 0; slots[3].prefix_match = 0;
    check(select_admission_slot(slots) == 2, "prefers empty slot when no prefix hit");
    slots[2].cached = true; slots[2].last_used = 3;
    check(select_admission_slot(slots) == 2, "falls back to LRU idle slot");
    for (auto& s : slots) s.active = true;
    check(select_admission_slot(slots) == -1, "returns -1 when all slots active");

    std::printf("serve_engine_test: ALL %d CHECKS PASS\n", g_checks);
    return 0;
}
