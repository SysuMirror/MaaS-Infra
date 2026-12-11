// [SSE 2026-12-02] C3b: the MoE-entrance gate protocol (header-only; no GPU).
// Build: g++ -std=c++20 -Iinclude tests/moe_gate_test.cpp -pthread
#include "strata/prefill/moe_gate.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <thread>

using namespace strata::prefill;

int main() {
    // unarmed: boundary is a no-op
    {
        MoeGate g;
        for (int i = 0; i < 100; ++i) g.boundary(i, true);
        assert(g.layers() == 0);
        assert(!g.armed());
        g.finish();
        assert(!g.finished());
    }
    // armed: advance, pause freezes the count, resume continues; finish releases waiters
    {
        MoeGate g;
        g.begin();
        assert(g.armed());
        std::atomic<int> steps{0};
        std::thread worker([&] {
            for (int i = 0; i < 200; ++i) {
                g.boundary(i, true);
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                ++steps;
            }
            g.finish();
        });
        assert(g.wait_layers(20));
        uint64_t a = g.layers();
        assert(a >= 20);
        g.request_pause();
        assert(g.wait_paused());
        uint64_t frozen = g.layers();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        assert(g.layers() == frozen);           // the worker is parked at the MoE entrance
        g.resume();
        assert(g.wait_layers(frozen + 5));
        g.finish();                              // the read "ended"
        worker.join();
        assert(g.finished());
    }
    // a read that ends before the wait: wait_paused returns false and does not hang
    {
        MoeGate g;
        g.begin();
        g.finish();
        assert(!g.wait_paused());
    }
    std::printf("moe_gate_test: OK\n");
    return 0;
}