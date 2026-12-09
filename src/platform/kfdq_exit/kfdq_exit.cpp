// src/platform/kfdq_exit/kfdq_exit.cpp - signal handling for the KFD-quiet exit path.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; behaviour unchanged.
#include "strata/platform/kfdq_exit.hpp"
#include "strata/core/kfd_quiet.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/pinned.hpp"
#include "strata/platform/home_cpus.hpp"
#include "strata/platform/thread_name.hpp"
#include <cuda_runtime.h>
#include <fcntl.h>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace kfdq_exit {
std::atomic<std::atomic<bool>*> g_stop{nullptr};   // the serve loop's STOP flag while it exists
int g_pipe[2] = {-1, -1};
volatile sig_atomic_t g_count = 0;
int g_dev = 0;

void handler(int sig) {
    if (strata::core::kfd_quiet::on_signal((int) g_count) == strata::core::kfd_quiet::OnSignal::DefaultAction) {
        signal(sig, SIG_DFL);
        raise(sig);
        return;
    }
    g_count = g_count + 1;
    const unsigned char b = (unsigned char) sig;
    (void) !write(g_pipe[1], &b, 1);
}

[[noreturn]] void stop_and_end(int sig) {
    using clk = std::chrono::steady_clock;
    const clk::time_point base = clk::now();
    auto now = [&] { return std::chrono::duration<double>(clk::now() - base).count(); };
    auto stop = [] { if (std::atomic<bool>* f = g_stop.load()) f->store(true); };
    auto release = [](int ms) { return strata::core::release_gpu_waits_within(ms); };
    auto drain = [](int ms) {
        struct Shared { std::mutex mu; std::condition_variable cv; bool done = false, ok = false; };
        auto sh = std::make_shared<Shared>();
        std::thread([sh] {   // may never return on a GPU that hangs: the wait below is bounded, the process ends anyway
            (void) cudaSetDevice(g_dev);
            const bool ok = cudaDeviceSynchronize() == cudaSuccess;
            std::lock_guard<std::mutex> lk(sh->mu);
            sh->done = true;
            sh->ok = ok;
            sh->cv.notify_all();
        }).detach();
        std::unique_lock<std::mutex> lk(sh->mu);
        sh->cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return sh->done; });
        return sh->done && sh->ok;
    };
    int ranges = 0;
    auto unreg = [&] { ranges = strata::core::unregister_arena_ranges(); };
    const strata::core::kfd_quiet::TeardownResult r =
        strata::core::kfd_quiet::teardown(stop, release, drain, unreg, now, strata::core::kfd_quiet::kExitBoundS);
    if (std::getenv("STRATA_TRACE") != nullptr)
        std::fprintf(stderr, "strata trace: kfd quiet: signal %d: waits released %s, device drained %s, %d arena ranges unregistered, %.0f ms\n",
                     sig, r.released ? "yes" : "no", r.drained ? "yes" : "no", ranges, now() * 1000.0);
    std::fflush(stdout);
    std::fflush(stderr);
    signal(sig, SIG_DFL);
    raise(sig);
    _exit(128 + sig);
}

void install(int dev) {
    g_dev = dev;
    if (pipe2(g_pipe, O_CLOEXEC) != 0) return;
    std::thread([] {
        strata::platform::name_this_thread("strata-stop");
        unsigned char b = 0;
        for (;;) {
            const ssize_t n = read(g_pipe[0], &b, 1);
            if (n == 1) stop_and_end((int) b);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return;
        }
    }).detach();
    for (int sig : {SIGTERM, SIGINT, SIGHUP}) {
        struct sigaction old{};
        if (sigaction(sig, nullptr, &old) != 0 || (old.sa_flags & SA_SIGINFO) || old.sa_handler != SIG_DFL) continue;
        struct sigaction sa{};
        sa.sa_handler = handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        (void) sigaction(sig, &sa, nullptr);
    }
}
}  // namespace kfdq_exit

