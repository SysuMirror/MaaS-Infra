// include/strata/platform/kfdq_exit.hpp - the KFD-quiet signal exit path (AMD hang teardown).
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; one folder = one module.
#pragma once
#include <atomic>
#include <csignal>

namespace kfdq_exit {
extern std::atomic<std::atomic<bool>*> g_stop;   // the serve loop's STOP flag while it exists
extern int g_pipe[2];
extern volatile sig_atomic_t g_count;
extern int g_dev;
void handler(int sig);
[[noreturn]] void stop_and_end(int sig);
void install(int dev);
}  // namespace kfdq_exit
