// src/program/serve/engine/slot_manager.cpp - ServeEngine SlotManager implementation.
// [SSE Stage 4 2026-12-10]
#include "strata/program/serve/engine/slot_manager.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/kv_host_pool.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/on_device.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

namespace strata::program::serve::engine {

namespace {
bool sync_all_stages(const std::vector<int>& devs) {
    bool ok = true;
    for (int d : devs) {
        const strata::core::OnDevice on_k(d);
        ok = (cudaDeviceSynchronize() == cudaSuccess) && ok;
    }
    return ok;
}
}  // namespace

bool DirectSlotCopy(const SlotTransferCtx& ctx, bool into_slot, const std::vector<int32_t>& ids, std::string& e) {
    const int64_t upto = (int64_t) ids.size();
    const auto& g = *ctx.g;
    auto failed = [&]() { (void) sync_all_stages(ctx.stage_devs); return false; };
    if (!sync_all_stages(ctx.stage_devs)) { e = "batch slot copy: device sync failed"; return false; }
    const bool queued = ctx.slot_copy_batchsync;
    for (size_t k = 0; k < ctx.main_ss.size(); ++k) {
        strata::core::SessionState& from = into_slot ? *ctx.main_ss[k] : *ctx.slot_ss[k];
        strata::core::SessionState& to   = into_slot ? *ctx.slot_ss[k] : *ctx.main_ss[k];
        const strata::core::OnDevice on_k(ctx.stage_devs[k]);
        if (!strata::core::conversation_checkpoint_copy(from, to, ids, g, e, queued)) return failed();
        for (int64_t j = 0; j < from.qsa_alloc; ++j)
            if (!strata::core::conversation_kv_copy(from.qsa_states[from.qsa_ord0 + j],
                                                    to.qsa_states[to.qsa_ord0 + j], g, upto, true, e, queued))
                return failed();
    }
    if (!sync_all_stages(ctx.stage_devs)) { e = "batch slot copy: device sync failed"; return false; }
    return true;
}

bool CopyMainToSlot(const SlotTransferCtx& ctx, const std::vector<int32_t>& ids, std::string& e) {
    const int64_t upto = (int64_t) ids.size();
    const auto& g = *ctx.g;
    if (ctx.slot_copy_direct) {
        if (!DirectSlotCopy(ctx, true, ids, e)) return false;
    } else {
        for (size_t k = 0; k < ctx.main_ss.size(); ++k) {
            strata::core::SessionState& from = *ctx.main_ss[k];
            strata::core::SessionState& to   = *ctx.slot_ss[k];
            const strata::core::OnDevice on_k(ctx.stage_devs[k]);
            if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
            strata::core::ConversationCheckpoint ck;
            ck.ids = ids;
            if (!strata::core::conversation_checkpoint_save(ck, from, g, e) ||
                !strata::core::conversation_checkpoint_restore(ck, to, g, e))
                return false;
            for (int64_t j = 0; j < from.qsa_alloc; ++j) {
                if (strata::core::qsa_kv_paged_on()) {
                    if (!strata::core::conversation_kv_copy(from.qsa_states[from.qsa_ord0 + j],
                                                            to.qsa_states[to.qsa_ord0 + j], g, upto, true, e, false))
                        return false;
                } else {
                    strata::core::ConversationKv img;
                    if (!strata::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], g, upto, true, e))
                        return false;
                    if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
                    if (!strata::core::conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], g, upto, true, e))
                        return false;
                }
            }
            if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
        }
    }
    if (ctx.copy_mtp && ctx.main_mtp != nullptr && ctx.slot_mtp != nullptr) {
        const strata::core::OnDevice on_mtp(ctx.main_mtp->device());
        if (!ctx.main_mtp->idle(e) || !ctx.slot_mtp->idle(e) ||
            !strata::core::conversation_kv_copy(ctx.main_mtp->kv_state(), ctx.slot_mtp->kv_state(),
                                                *ctx.draft_g, upto, false, e, false) ||
            cudaDeviceSynchronize() != cudaSuccess)
            return false;
        ctx.slot_mtp->set_prompt_len(upto);
    }
    return true;
}

bool CopySlotToMain(const SlotTransferCtx& ctx, int slot_id, const std::vector<int32_t>& slot_ids,
                    const strata::core::ConversationCheckpoint* at, std::string& e) {
    const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) slot_ids.size();
    const auto& g = *ctx.g;
    if (at != nullptr && at->stage_parts.size() + 1 != ctx.main_ss.size()) {
        e = "a checkpoint without its stage parts";
        return false;
    }
    if (ctx.kv_share_reuse)
        std::fprintf(stderr, "strata SharedKV: copy_from_slot b=%d at=%p upto=%lld\n",
                     slot_id, (const void*) at, (long long) upto);
    if (ctx.kv_share_reuse && at == nullptr) {
        const strata::kernels::QsaShapes sh = strata::core::qsa_shapes(g);
        for (size_t k = 0; k < ctx.main_ss.size(); ++k) {
            strata::core::SessionState& from = *ctx.slot_ss[k];
            strata::core::SessionState& to   = *ctx.main_ss[k];
            const strata::core::OnDevice on_k(ctx.stage_devs[k]);
            if (cudaDeviceSynchronize() != cudaSuccess) { e = "share restore: device sync failed"; return false; }
            strata::core::ConversationCheckpoint ck;
            ck.ids = slot_ids;
            if (!strata::core::conversation_checkpoint_save(ck, from, g, e) ||
                !strata::core::conversation_checkpoint_restore(ck, to, g, e))
                return false;
            for (int64_t j = 0; j < from.qsa_alloc; ++j) {
                const strata::core::QsaState& fj = from.qsa_states[from.qsa_ord0 + j];
                strata::core::QsaState& tj = to.qsa_states[to.qsa_ord0 + j];
                std::string se;
                if (strata::core::qsa_kv_share_prefix(fj, tj, g, upto, se)) {
                    const int64_t prows = std::min<int64_t>(fj.idx_pooled_rows, upto / sh.idx_block + 2);
                    cudaMemcpy(tj.idx_pooled, fj.idx_pooled, (size_t) prows * sh.idx_dim * 4, cudaMemcpyDeviceToDevice);
                    cudaMemcpy(tj.idx_dead, fj.idx_dead, (size_t) sh.idx_dim * 4, cudaMemcpyDeviceToDevice);
                    cudaMemcpy(tj.idx_tail, fj.idx_tail, (size_t) (sh.idx_block - 1) * sh.idx_dim * 4, cudaMemcpyDeviceToDevice);
                    cudaMemcpy(tj.idx_block_pos, fj.idx_block_pos, sizeof(int32_t), cudaMemcpyDeviceToDevice);
                } else {
                    strata::core::ConversationKv img;
                    if (!strata::core::conversation_kv_save(img, fj, g, upto, true, e)) return false;
                    if (cudaDeviceSynchronize() != cudaSuccess) { e = "share restore: device sync failed"; return false; }
                    if (!strata::core::conversation_kv_restore(img, tj, g, upto, true, e)) return false;
                }
            }
            if (cudaDeviceSynchronize() != cudaSuccess) { e = "share restore: device sync failed"; return false; }
        }
    } else if (ctx.slot_copy_direct && at == nullptr) {
        if (!DirectSlotCopy(ctx, false, slot_ids, e)) return false;
    } else {
        for (size_t k = 0; k < ctx.main_ss.size(); ++k) {
            strata::core::SessionState& from = *ctx.slot_ss[k];
            strata::core::SessionState& to   = *ctx.main_ss[k];
            const strata::core::OnDevice on_k(ctx.stage_devs[k]);
            if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
            if (at != nullptr) {
                if (!strata::core::conversation_checkpoint_restore(k == 0 ? *at : at->stage_parts[k - 1], to, g, e))
                    return false;
            } else {
                strata::core::ConversationCheckpoint ck;
                ck.ids = slot_ids;
                if (!strata::core::conversation_checkpoint_save(ck, from, g, e) ||
                    !strata::core::conversation_checkpoint_restore(ck, to, g, e))
                    return false;
            }
            for (int64_t j = 0; j < from.qsa_alloc; ++j) {
                if (strata::core::qsa_kv_paged_on()) {
                    if (!strata::core::conversation_kv_copy(from.qsa_states[from.qsa_ord0 + j],
                                                            to.qsa_states[to.qsa_ord0 + j], g, upto, true, e, false))
                        return false;
                } else {
                    strata::core::ConversationKv img;
                    if (!strata::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], g, upto, true, e))
                        return false;
                    if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
                    if (!strata::core::conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], g, upto, true, e))
                        return false;
                }
            }
            if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
        }
    }
    if (ctx.copy_mtp && ctx.main_mtp != nullptr && ctx.slot_mtp != nullptr) {
        const strata::core::OnDevice on_mtp(ctx.main_mtp->device());
        if (!ctx.slot_mtp->idle(e) || !ctx.main_mtp->idle(e) ||
            !strata::core::conversation_kv_copy(ctx.slot_mtp->kv_state(), ctx.main_mtp->kv_state(),
                                                *ctx.draft_g, upto, false, e, false) ||
            cudaDeviceSynchronize() != cudaSuccess)
            return false;
        ctx.main_mtp->set_prompt_len(upto);
    }
    return true;
}

}  // namespace strata::program::serve::engine
