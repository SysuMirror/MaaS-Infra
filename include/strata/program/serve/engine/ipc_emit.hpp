// include/strata/program/serve/engine/ipc_emit.hpp - Batched token IPC framing (TB/TT with BT/T fallback).
// [SSE Stage 3/4 2026-12-10]
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace strata::program::serve::engine {

/// Opt-in via STRATA_IPC_BATCH_TOKENS=1: coalesce multi-token speculative bursts into single TB/TT lines.
bool ipc_batch_tokens_enabled();

/// Emit `n` tokens for batch slot `slot`: writes `TB <slot> t1,t2,...\n` if batched && n > 1, else `BT <slot> t\n`.
void emit_batch_tokens(int slot, const int32_t* toks, size_t n, std::FILE* out = stdout, bool force_batch = false);

/// Emit `n` tokens for solo request: writes `TT t1,t2,...\n` if batched && n > 1, else `T t\n`.
void emit_solo_tokens(const int32_t* toks, size_t n, std::FILE* out = stdout, bool force_batch = false);

}  // namespace strata::program::serve::engine
