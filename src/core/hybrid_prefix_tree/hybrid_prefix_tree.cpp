// src/core/hybrid_prefix_tree/hybrid_prefix_tree.cpp - CUDA capture/restore helpers for HybridPrefixTree.
// [SSE 2026-12-10]
#include "strata/core/hybrid_prefix_tree.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include <cuda_runtime.h>

namespace strata::core {

bool hybrid_prefix_capture(HybridPrefixNode& out,
                           const std::vector<int32_t>& ids_prefix,
                           int32_t next_token,
                           bool cvec,
                           const std::vector<const SessionState*>& stage_states,
                           const std::vector<int>& stage_devs,
                           const ModelGeometry& g,
                           const QsaState* mtp_kv,
                           int mtp_dev,
                           const ModelGeometry& draft_g,
                           int mtp_stage,
                           std::string& error) {
    if (ids_prefix.empty() || stage_states.empty() || stage_states.size() != stage_devs.size()) {
        error = "hybrid_prefix_capture: invalid stage list or empty prefix";
        return false;
    }
    const int64_t upto = (int64_t) ids_prefix.size();
    out = HybridPrefixNode{};
    out.tokens = ids_prefix;
    out.next_token = next_token;
    out.cvec = cvec;
    out.has_mtp = mtp_kv != nullptr;
    out.mtp_stage = mtp_kv != nullptr ? mtp_stage : -1;
    out.stage_ckpts.resize(stage_states.size());
    out.stage_kv.resize(stage_states.size());

    size_t total_bytes = ids_prefix.size() * sizeof(int32_t);
    for (size_t k = 0; k < stage_states.size(); ++k) {
        const SessionState* ss = stage_states[k];
        if (ss == nullptr) { error = "hybrid_prefix_capture: null stage session"; return false; }
        const OnDevice on_k(stage_devs[k]);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            error = "hybrid_prefix_capture: device sync failed";
            return false;
        }
        auto& ck = out.stage_ckpts[k];
        ck.ids = ids_prefix;
        if (!conversation_checkpoint_save(ck, *ss, g, error)) return false;
        conversation_checkpoint_join(nullptr);
        total_bytes += ck.bytes();

        auto& kvs = out.stage_kv[k];
        kvs.resize((size_t) ss->qsa_alloc);
        for (int64_t j = 0; j < ss->qsa_alloc; ++j) {
            if (!conversation_kv_save(kvs[(size_t) j], ss->qsa_states[ss->qsa_ord0 + j], g, upto, true, error))
                return false;
            total_bytes += kvs[(size_t) j].bytes();
        }
    }

    if (mtp_kv != nullptr) {
        const OnDevice on_mtp(mtp_dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            error = "hybrid_prefix_capture: mtp device sync failed";
            return false;
        }
        if (!conversation_kv_save(out.draft_kv, *mtp_kv, draft_g, upto, false, error)) return false;
        total_bytes += out.draft_kv.bytes();
    }

    out.bytes = total_bytes;
    return true;
}

bool hybrid_prefix_restore(const HybridPrefixNode& node,
                           const std::vector<SessionState*>& stage_states,
                           const std::vector<int>& stage_devs,
                           const ModelGeometry& g,
                           const QsaState* mtp_kv,
                           int mtp_dev,
                           const ModelGeometry& draft_g,
                           std::string& error) {
    if (node.tokens.empty() || stage_states.empty() || stage_states.size() != stage_devs.size() ||
        node.stage_ckpts.size() != stage_states.size() || node.stage_kv.size() != stage_states.size()) {
        error = "hybrid_prefix_restore: stage count mismatch";
        return false;
    }
    if (node.has_mtp != (mtp_kv != nullptr)) {
        error = "hybrid_prefix_restore: MTP availability mismatch";
        return false;
    }
    const int64_t upto = (int64_t) node.tokens.size();

    // 1. Pre-validate every stage's KV geometry before writing any device memory.
    for (size_t k = 0; k < stage_states.size(); ++k) {
        const SessionState* ss = stage_states[k];
        if (ss == nullptr || (int64_t) node.stage_kv[k].size() != ss->qsa_alloc) {
            error = "hybrid_prefix_restore: QSA layer count mismatch";
            return false;
        }
        const OnDevice on_k(stage_devs[k]);
        for (int64_t j = 0; j < ss->qsa_alloc; ++j) {
            if (!conversation_kv_validate(node.stage_kv[k][(size_t) j], ss->qsa_states[ss->qsa_ord0 + j],
                                          g, upto, true, error))
                return false;
        }
    }
    if (mtp_kv != nullptr) {
        const OnDevice on_mtp(mtp_dev);
        if (!conversation_kv_validate(node.draft_kv, *mtp_kv, draft_g, upto, false, error)) return false;
    }

    // 2. Restore QSA KV FIRST, THEN GDN recurrent state + QSA indexer tail/dead row (exact same order as conversation_snapshot_restore).
    for (size_t k = 0; k < stage_states.size(); ++k) {
        SessionState* ss = stage_states[k];
        const OnDevice on_k(stage_devs[k]);
        for (int64_t j = 0; j < ss->qsa_alloc; ++j) {
            if (!conversation_kv_restore(node.stage_kv[k][(size_t) j], ss->qsa_states[ss->qsa_ord0 + j],
                                         g, upto, true, error))
                return false;
        }
        if (!conversation_checkpoint_restore(node.stage_ckpts[k], *ss, g, error)) return false;
        if (cudaDeviceSynchronize() != cudaSuccess) {
            error = "hybrid_prefix_restore: stage sync failed";
            return false;
        }
    }
    if (mtp_kv != nullptr) {
        const OnDevice on_mtp(mtp_dev);
        if (!conversation_kv_restore(node.draft_kv, *mtp_kv, draft_g, upto, false, error)) return false;
        if (cudaDeviceSynchronize() != cudaSuccess) {
            error = "hybrid_prefix_restore: mtp sync failed";
            return false;
        }
    }
    return true;
}

}  // namespace strata::core
