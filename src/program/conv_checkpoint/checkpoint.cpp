// src/program/conv_checkpoint.cpp - the serve conversation-checkpoint layer (save/restore wrappers).
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; behaviour unchanged.  The pool
// and budget classes are inline in strata/program/conv_checkpoint.hpp; the serve loop pulls the names in with
// using-declarations at the spot where they used to be defined.
#include "strata/program/conv_checkpoint.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <string>

namespace strata::program {

uint64_t fnv1a(const void* data, size_t n, uint64_t h) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

ConvStateSizes conv_state_sizes(const strata::core::ModelGeometry& g, const strata::core::SessionState& ss) {
    ConvStateSizes z;
    std::string error;
    // a split stage's session owns only its layer range's state (see SessionState's carve note); the geometry
    // and the carve have already passed engine validation
    strata::core::conversation_session_sizes(g, ss, z, error);
    return z;
}

/// Copies the running state out (this session's carve only).  The caller has synchronized the device.
bool checkpoint_save(ConvCheckpoint& c, const strata::core::SessionState& ss, const strata::core::ModelGeometry& g) {
    std::string error;
    if (strata::core::conversation_checkpoint_save(c, ss, g, error)) return true;
    std::fprintf(stderr, "strata serve: checkpoint save: %s\n", error.c_str());   // the caller's ERR has no reason
    return false;
}

/// #3350: a conversation checkpoint is an optimization, like parking.  After a failed save: true when the failure was
/// only the copy's memory (a host or driver allocation, which does not stick), so the caller goes on without that
/// checkpoint; false when the GPU itself is unwell (a sticky error comes back from the synchronize), which still ends
/// the request as before.
bool checkpoint_failure_is_survivable() {
    (void) cudaGetLastError();   // clears a failed allocation; a sticky error is not cleared and is returned again below
    return cudaDeviceSynchronize() == cudaSuccess;
}

/// Puts a checkpoint's running state back; the positional cells below it are the caller's to guarantee.
bool checkpoint_restore(const ConvCheckpoint& c, strata::core::SessionState& ss, const strata::core::ModelGeometry& g) {
    std::string error;
    if (strata::core::conversation_checkpoint_restore(c, ss, g, error)) return true;
    std::fprintf(stderr, "strata serve: checkpoint restore: %s\n", error.c_str());
    return false;
}

}  // namespace strata::program
