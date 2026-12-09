// include/strata/program/serve_telemetry.hpp - the serve watchdog's telemetry: RAM/VRAM/disk readings,
// the stall report, pipeline diagnostics and the UMA launch probes.  [SSE decouple 2026-12-09] extracted
// VERBATIM from src/program/generate.cpp (behaviour unchanged); one folder = one module.
#pragma once
#include "strata/core/conversation_memory.hpp"
#include "strata/core/gpu_pause_time.hpp"
#include "strata/core/verify.hpp"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>

namespace strata::program {

// ---- issue #31: what the watchdog prints before it stops a stalled engine
struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;   // faults: hard (Linux) / all (Windows)
};
// --pipeline-windows: what the watchdog prints about the pipelined decode loop (set while it runs)
struct PlDiag {
    strata::core::Verifier* v[2][2] = {};
    std::atomic<int> a_seq{0}, a_bits{0}, b_bits{0}, d_bits{0}, chain_kind{0}, doomed{0}, ending{0}, chain_live{0};
    std::atomic<long long> iters{0};
};
constexpr int64_t kVramSafeMib =
#ifdef _WIN32
    1024;   // WDDM pages instead of failing (docs/DETAILS.md, the sysmem fallback): the line #2065 fell below
#else
    512;
#endif

std::string ram_note(const std::optional<strata::core::HostMemoryReading>& mem);
MemSample mem_sample();
uint64_t file_tier_activity();
std::string stage_text();
int on_rotational_disk(const std::string& path, std::string& dev);
void disk_wait_threads(std::FILE* f);
double drive_read_gbps(const std::string& path, std::string& why);
void pl_diag_print(std::FILE* f);
bool launch_blocking();
int64_t gpu_pause_now();
void stall_report(std::FILE* f, uint64_t layers_during);
bool uma_launch_probe(std::string& why);
void uma_refuse_chunk_if_full(int64_t chunk, bool borrows, double cache_gib);
void mem_mark(const char* where);

extern PlDiag g_pl_diag;
extern std::atomic<int64_t> g_req_vram_free_mib;
extern std::atomic<int64_t> g_req_gpu_pause_ms;
extern strata::core::GpuPauseIdle g_gpu_pause_idle;
extern std::atomic<bool> g_uma_pinned_complement;

}  // namespace strata::program
