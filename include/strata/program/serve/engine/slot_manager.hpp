// include/strata/program/serve/engine/slot_manager.hpp - ServeEngine SlotManager: multi-stage KV/GDN/MTP transfers.
// Extracted from generate.cpp (direct_slot_copy, copy_to_slot, copy_from_slot). [SSE Stage 4 2026-12-10]
#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core { class MtpDrafter; }

namespace strata::program::serve::engine {

struct SlotTransferCtx {
    const strata::core::ModelGeometry* g = nullptr;
    const strata::core::ModelGeometry* draft_g = nullptr;
    std::vector<strata::core::SessionState*> main_ss;      ///< Main session per stage (index 0..stages)
    std::vector<strata::core::SessionState*> slot_ss;      ///< Target batch slot session per stage
    std::vector<int> stage_devs;                           ///< CUDA device id per stage
    bool slot_copy_direct = false;
    bool slot_copy_batchsync = false;
    bool kv_share_reuse = false;
    bool copy_mtp = false;
    strata::core::MtpDrafter* main_mtp = nullptr;
    strata::core::MtpDrafter* slot_mtp = nullptr;
};

/// Direct device-to-device / paged host-pool 1-pass transfer between main sessions and batch slot sessions.
bool DirectSlotCopy(const SlotTransferCtx& ctx, bool into_slot, const std::vector<int32_t>& ids, std::string& e);

/// Copy main sessions (and optional MTP draft KV directly on drafter device) into batch slot `b`.
bool CopyMainToSlot(const SlotTransferCtx& ctx, const std::vector<int32_t>& ids, std::string& e);

/// Copy batch slot `b` sessions (or checkpoint `at`) back into main sessions (and optional MTP draft KV).
bool CopySlotToMain(const SlotTransferCtx& ctx, int slot_id, const std::vector<int32_t>& slot_ids,
                    const strata::core::ConversationCheckpoint* at, std::string& e);

}  // namespace strata::program::serve::engine
