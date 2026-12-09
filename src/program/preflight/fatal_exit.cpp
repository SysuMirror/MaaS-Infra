// src/program/preflight/fatal_exit.cpp - sticky fatal GPU error exit (+ STRATA_INJECT_FATAL test hook).
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; behaviour unchanged.
#include "strata/program/preflight.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::program {

// #4350: after a fatal GPU error (an illegal memory access, a launch failure) the device context cannot be used again, and unwinding the
// destructors on it can hang until the stall watchdog (#224).  A failed decode window / commit therefore ends the engine at once when the
// runtime holds a sticky error, with "ERR fatal GPU error: ..." as its last stdout line: the server fails the request in flight with a 503
// and starts the engine again on the next request, like any engine death.
// STRATA_INJECT_FATAL=N (a test hook, off when unset): the Nth decode window fails with the text of a real fatal error, the same way.
[[noreturn]] void exit_gpu_fatal(const std::string& what) {
    std::fprintf(stderr, "strata serve: fatal GPU error (%s): the engine ends so that the server can start it again\n", what.c_str());
    std::fflush(stderr);
    std::printf("ERR fatal GPU error: %s\n", what.c_str());
    std::fflush(stdout);
    std::_Exit(3);
}
void exit_if_gpu_fatal(const std::string& err) {
    static const long inject = [] { const char* v = std::getenv("STRATA_INJECT_FATAL"); return v != nullptr ? std::atol(v) : 0L; }();
    static long windows = 0;
    if (inject > 0 && ++windows == inject) {
        // STRATA_INJECT_FATAL_ONCE=<file>: fires once across restarts (the file is made when it fires; while it exists nothing is injected)
        const char* once = std::getenv("STRATA_INJECT_FATAL_ONCE");
        bool fire = true;
        if (once != nullptr && *once) {
            if (std::FILE* t = std::fopen(once, "rb")) { std::fclose(t); fire = false; }
            else if (std::FILE* t2 = std::fopen(once, "wb")) std::fclose(t2);
        }
        if (fire) exit_gpu_fatal("injected (STRATA_INJECT_FATAL): an illegal memory access was encountered");
    }
    const cudaError_t sticky = cudaPeekAtLastError();
    if (sticky != cudaSuccess) {
        // (by the runtime's own text, so that CUDA, HIP and SYCL builds read it the same way)
        const std::string text = cudaGetErrorString(sticky);
        static const char* const gone[] = {"illegal memory access", "illegal address", "unspecified launch failure", "launch failure",
                                           "hardware exception", "illegal instruction", "misaligned address", "uncorrectable", "launch timed out",
                                           "device-side assert"};
        bool context_gone = false;
        for (const char* w : gone)
            if (text.find(w) != std::string::npos) context_gone = true;
        if (context_gone) exit_gpu_fatal(err.empty() ? std::string(cudaGetErrorString(sticky)) : err);
    }
}


}  // namespace strata::program
