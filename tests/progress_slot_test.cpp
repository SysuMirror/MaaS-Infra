// [SSE 2026-12-02] progress_slot_test — the per-request progress the per-slot watchdog reads.
// Header-only: no GPU, no engine.  Build: g++ -std=c++20 -Iinclude tests/progress_slot_test.cpp
#include "strata/core/progress.hpp"

#include <cassert>
#include <cstdio>

using namespace strata::core;

int main() {
    Progress& p = progress();
    // prompt read
    progress_prompt_begin();
    assert(p.prompt_busy.load());
    const int64_t m0 = p.prompt_ms.load();
    progress_prompt_advance();
    assert(p.prompt_beats.load() == 1);
    assert(p.prompt_ms.load() >= m0);
    progress_prompt_end();
    assert(!p.prompt_busy.load());

    // a slot admitted but not yet decoding: state 1, not a decode-stall candidate
    progress_slot(0, true, 0);
    assert(p.slot_state[0].load() == 1);
    assert(p.slot_beats[0].load() == 0);

    // first produced token: state 2, one beat
    progress_slot(0, true, 5);
    assert(p.slot_state[0].load() == 2);
    assert(p.slot_beats[0].load() == 1);
    const int64_t s0 = p.slot_ms[0].load();

    // a later window with the same produced count must NOT beat (a stuck slot keeps its timestamp)
    progress_slot(0, true, 5);
    assert(p.slot_beats[0].load() == 1);
    assert(p.slot_ms[0].load() == s0);

    // progress beats again
    progress_slot(0, true, 6);
    assert(p.slot_beats[0].load() == 2);
    assert(p.slot_ms[0].load() >= s0);

    // a freed slot is off
    progress_slot(0, false, 6);
    assert(p.slot_state[0].load() == 0);

    // an out-of-range slot must not write anything
    progress_slot(Progress::kSlots + 3, true, 1);

    std::printf("progress_slot_test: OK\n");
    return 0;
}