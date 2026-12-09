// include/strata/core/kv_share.hpp - SharedKV byte-delta prefix sharing + the paged snapshot helpers.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/core/layer.cpp (behaviour unchanged); one folder =
// one module: src/core/kv_share/.  The public sharing/snapshot API stays declared in layer.hpp
// (qsa_kv_share_prefix / materialize_self / release_borrow / is_donated / paged_gather / scatter / dump);
// this header adds the one internal hook qsa_state_zero needs.
#pragma once
#include <cstdint>

namespace strata::core {
struct QsaState;
struct ModelGeometry;

/// Called at the start of qsa_state_zero: materialize anyone borrowing THIS state's host prefix, and drop
/// this state from any donor's borrower list (it is starting over, no longer borrows).
void kv_share_before_zero(const QsaState& st, const ModelGeometry& g, void* stream);

}  // namespace strata::core
