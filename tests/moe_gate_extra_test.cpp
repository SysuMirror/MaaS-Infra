// [SSE 2026-12-02] C3b-1: the MoE gate's fuse_extra handshake (header-only; no GPU).
// Build: g++ -std=c++20 -Iinclude tests/moe_gate_extra_test.cpp -pthread
#include "strata/prefill/moe_gate.hpp"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>

using namespace strata::prefill;

int main() {
    // begin(extra_max): the headroom the prompt keeps for decode rows
    {
        MoeGate g;
        assert(g.slots_max() == 0);
        g.begin(8);
        assert(g.armed());
        assert(g.slots_max() == 8);
        g.finish();
        assert(g.slots_max() == 0);
    }
    // per-layer handshake: the producer parks the prompt at layer l, offers its rows, and gets an answer
    {
        MoeGate g;
        g.begin(4);
        std::atomic<int> go{-1};   // the test's metronome: request_pause is set before the worker's boundary
        std::vector<int64_t> taken;
        std::thread worker([&] {
            for (int64_t l = 0; l < 4; ++l) {
                while (go.load(std::memory_order_acquire) != (int) l) std::this_thread::yield();
                g.boundary(l, true);
                ExtraRows e;
                if (g.take_extra(e)) {
                    taken.push_back(e.s);
                    g.extra_result(e.s != 2);   // layer with s == 2 declines, for the fallback path
                }
            }
            g.finish();
        });
        std::vector<int> results;
        for (int64_t l = 0; l < 4; ++l) {
            g.request_pause();
            go.store((int) l, std::memory_order_release);
            int64_t got = -1;
            bool can_fuse = false;
            assert(g.wait_paused(&got, &can_fuse));
            assert(got == l);
            assert(can_fuse);
            ExtraRows e;
            e.s = l + 1;
            e.k = 2;
            e.N = 8;
            e.rows = reinterpret_cast<const float*>(1);
            e.ids = reinterpret_cast<const int32_t*>(2);
            e.out = reinterpret_cast<float*>(3);
            assert(g.offer_extra(e));
            g.resume();
            results.push_back(g.wait_extra());
        }
        worker.join();
        assert((taken == std::vector<int64_t>{1, 2, 3, 4}));
        assert((results == std::vector<int>{1, 2, 1, 1}));
    }
    // a layer that cannot fuse is reported to the producer before it offers
    {
        MoeGate g;
        g.begin(2);
        std::atomic<bool> go{false};
        std::thread worker([&] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            g.boundary(0, false);
            ExtraRows e;
            if (g.take_extra(e)) g.extra_result(false);
            g.finish();
        });
        g.request_pause();
        go.store(true, std::memory_order_release);
        int64_t got = -1;
        bool can_fuse = true;
        assert(g.wait_paused(&got, &can_fuse));
        assert(got == 0 && !can_fuse);
        ExtraRows e;
        e.s = 2;
        assert(g.offer_extra(e));   // the producer may still offer; the prompt declines it
        g.resume();
        assert(g.wait_extra() == 2);
        worker.join();
    }
    // the read ends with a job taken but never completed: wait_extra wakes with -1 (fallback, never a hang)
    {
        MoeGate g;
        g.begin(2);
        std::atomic<bool> go{false};
        std::thread worker([&] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            g.boundary(0, true);
            ExtraRows e;
            assert(g.take_extra(e));
            g.finish();   // e.g. the read failed between the boundary and the scatter
        });
        g.request_pause();
        go.store(true, std::memory_order_release);
        int64_t got = -1;
        bool can_fuse = false;
        assert(g.wait_paused(&got, &can_fuse));
        ExtraRows e;
        e.s = 1;
        assert(g.offer_extra(e));
        g.resume();
        assert(g.wait_extra() == -1);
        worker.join();
    }
    // stepping mode (C3b-3): every boundary parks by itself; the producer resumes it layer by layer
    {
        MoeGate g;
        g.begin_stepping(4, true);
        assert(g.stepping());
        std::thread worker([&] {
            for (int64_t l = 0; l < 3; ++l) {
                g.boundary(l, true);
                ExtraRows e;
                if (g.take_extra(e)) g.extra_result(true);
            }
            g.finish();
        });
        for (int64_t l = 0; l < 3; ++l) {
            int64_t got = -1;
            bool can_fuse = false;
            assert(g.wait_paused(&got, &can_fuse));   // no request_pause in stepping mode
            assert(got == l);
            assert(can_fuse);
            ExtraRows e;
            e.s = 2;
            assert(g.offer_extra(e));
            g.resume();
            assert(g.wait_extra() == 1);
        }
        worker.join();
    }
    // step_off releases a parked read and later boundaries run free
    {
        MoeGate g;
        g.begin_stepping(0, true);
        std::atomic<int> reached{0};
        std::thread worker([&] {
            g.boundary(5, false);
            reached.store(5);
            g.boundary(6, false);
            reached.store(6);
            g.finish();
        });
        int64_t got = -1;
        bool can_fuse = true;
        assert(g.wait_paused(&got, &can_fuse));
        assert(got == 5);
        g.step_off();
        assert(!g.stepping());
        worker.join();
        assert(reached.load() == 6);
        assert(g.layers() == 2);
    }
    std::printf("moe_gate_extra_test: OK\n");
    return 0;
}