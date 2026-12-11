// include/strata/core/qsa_state.hpp - the QsaState lifecycle: KV plan, elastic pool, state sizing/init.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/core/layer.cpp (behaviour unchanged); one folder =
// one module: src/core/qsa_state/.  The public lifecycle API stays declared in layer.hpp; this header exports
// the two arena helpers the layer-buffer sizing in layer.cpp also uses.
#pragma once
#include <cstdint>

namespace strata::core {

inline uint64_t align_up16(uint64_t n) { return (n + 15) & ~15ull; }
/// One cursor over an arena, so every region is 16-byte aligned without a list of hand-added offsets.
struct Cursor {    uint8_t* p;    uint64_t used = 0;    template <typename T>    T* take(uint64_t count) {        T* r = (T*) (p + used);        used = align_up16(used + count * sizeof(T));        return r;    }    uint8_t* take_bytes(uint64_t n) {        uint8_t* r = p + used;        used = align_up16(used + n);        return r;    }};

/// The mapped slots of elastic pool `pool_index` (qsa_state_zero's live-range query; the pool vector
/// itself stays file-local in the module).
int64_t qsa_elastic_mapped_slots(int32_t pool_index);

}  // namespace strata::core
