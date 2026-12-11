#pragma once
// [SSE generic-engine 2026-12-10] Registers Strata's built-in model plugins and
// reference/arch-specific kernels once per process, and exposes runtime helpers
// for startup capability resolution and CLI introspection (`strata --plugins`).

#include <string>
#include "strata/core/kernel_registry.hpp"

namespace strata::core {

void register_builtin_plugins_and_kernels();
ArchTag arch_tag_from_cc(int major, int minor);
const char* arch_tag_name(ArchTag arch);
std::string resolve_plugin_id_for_geometry(const char* geom_name);
std::string format_plugin_kernel_report(const std::string& plugin_id, ArchTag arch);
/// Bind live compiled Qwen4 CUDA layer function pointers into KernelRegistry (idempotent).
void register_qwen4_cuda_kernels();

}  // namespace strata::core
