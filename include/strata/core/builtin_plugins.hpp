#pragma once
// [SSE generic-engine 2026-12-10] Built-in model plugin & baseline kernel registry bootstrap.

namespace strata::core {

/// Idempotent registration of built-in model families (qwen4-35b-a3b, deepseek-v4, hy4-flash)
/// and baseline reference/fast-path kernel descriptors.
void register_builtin_plugins_and_kernels();

}  // namespace strata::core
