// include/strata/program/serve_env.hpp - serve environment switches, page-locking tools and the
// resident-tier copy-back template.  [SSE decouple 2026-12-09] extracted VERBATIM from
// src/program/generate.cpp; one folder = one module: src/program/serve_env/.
#pragma once
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace strata::program {
namespace nib = strata::core::nibble;

using Clock = std::chrono::steady_clock;

bool pipe_byield_nodrain_env();
bool admit_merge_first_env();
bool park_async_env();
int ckpt_pool_env_state();
bool ckpt_pool_env();
std::atomic<size_t>& ckpt_pool_ready_default();
size_t ckpt_pool_ready_env();
size_t ckpt_pool_cap_env();
long long park_segpool_env_mib();
bool ckpt_threads_env();
bool slot_ckpt_move_env();
bool slot_copy_batchsync_env();
bool pin_blobs_on();
cudaError_t adapt_copy_h2d(void* dst, const void* src, size_t bytes, cudaStream_t st);
int pin_blobs(std::vector<std::pair<uintptr_t, uintptr_t>> r, std::vector<void*>& live);
void unpin_blobs(std::vector<void*>& v);
void rss_probe(const char* where);
bool refill_blocking();
bool spill_discrete_gpu();
const char* pipe_dbg_env(const char* name);

// The resident RAM mode and the adaptive tier.  A swap copies `in` (held in RAM) into the slot of `out` (held only
// by that slot).  Before the slot is overwritten, `out`'s bytes are copied back from it into an exchange buffer, so
// the CPU computes `out` from RAM while the swap is in flight; when the swap has landed, `commit_exchanges` moves
// them into `in`'s place in RAM.  The RAM copy then again holds exactly the experts no core slot does, and no swap
// reads the file.  Swaps that need no exchange (`out` in the lend region is held in RAM already; or `in` is not) go
// on as before; ones beyond the buffers' room wait for a later round.  Runs on the adaptive tier's thread while the
// GPU commits and drafts: the copies back are on its stream, and waited for before the refills are queued.
//
// With a layer split, `host_res` holds slot numbers of WHICHEVER cache owns the layer, so the copy back must read the
// owning card's cache on that card's stream: `locate(layer)` names them (cache, stream, device; -1 = CUDA0).  Reading
// a later stage's slot number out of CUDA0's cache copied another expert's bytes into RAM - the resident mode with a
// split then computed some experts from the wrong weights after the first adaptive swaps (garbage output).
struct SwapHome {
    strata::core::ExpertCache* cache;
    cudaStream_t stream;
    int dev;
};
template <class Swap, class Locate>
bool resident_stage_swaps(strata::core::FileExpertSource& src, const std::vector<int32_t>& host_res,
                          int64_t n_expert, std::vector<Swap>& swaps, Locate locate) {
    if (!src.complement_ready() || swaps.empty()) return true;
    struct Staged { int32_t layer, in, out; int64_t q; };
    std::vector<Staged> staged;
    std::vector<SwapHome> used;
    std::vector<Swap> kept;
    kept.reserve(swaps.size());
    for (const Swap& s : swaps) {
        if (!src.has_resident(s.layer, s.in) || src.has_resident(s.layer, s.out)) { kept.push_back(s); continue; }
        const int64_t q = (int64_t) staged.size();
        if (q >= src.exchange_capacity()) continue;
        const int32_t slot = host_res[(size_t) s.layer * (size_t) n_expert + (size_t) s.out];
        if (slot < 0) continue;
        const SwapHome home = locate(s.layer);
        const strata::core::OnDevice on(home.dev);
        nib::guard_raw(s.layer, "the adaptive tier's copy back (resident_stage_swaps)");
        if (const cudaError_t e = cudaMemcpyAsync(src.exchange_buffer(q, s.layer), home.cache->device_slot(slot),
                            (size_t) strata::kernels::cpu::expert_layout().blob_bytes(s.layer), cudaMemcpyDeviceToHost,
                            home.stream); e != cudaSuccess) {
            std::fprintf(stderr, "strata: copy back of layer %d slot %d (device %d) failed: %s\n", (int) s.layer,
                         (int) slot, home.dev, cudaGetErrorString(e));
            return false;
        }
        bool seen = false;
        for (const SwapHome& u : used) seen = seen || u.stream == home.stream;
        if (!seen) used.push_back(home);
        staged.push_back({s.layer, s.in, s.out, q});
        kept.push_back(s);
    }
    if (!staged.empty()) {
        for (const SwapHome& u : used) {
            const strata::core::OnDevice on(u.dev);
            if (const cudaError_t e = cudaStreamSynchronize(u.stream); e != cudaSuccess) {
                std::fprintf(stderr, "strata: copy back sync (device %d) failed: %s\n", u.dev, cudaGetErrorString(e));
                return false;
            }
        }
        for (const Staged& x : staged)
            if (!src.stage_exchange(x.layer, x.in, x.out, x.q)) {
                std::fprintf(stderr, "strata: stage_exchange refused layer %d in %d out %d\n", (int) x.layer,
                             (int) x.in, (int) x.out);
                return false;
            }
    }
    swaps.swap(kept);
    return true;
}


}  // namespace strata::program
