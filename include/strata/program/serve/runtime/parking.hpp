// include/strata/program/serve/runtime/parking.hpp - serve parking helpers (idle-slot release).
// [DEC-3 2026-12-15] First module of serve/runtime/parking: FreeIdleSlot extracted verbatim from engine_main.
#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/session.hpp"
#include "strata/program/conv_checkpoint.hpp"
#include "strata/program/options.hpp"
#include "strata/program/serve/gpu_stage.hpp"
#include "strata/program/serve/runtime/slot_state.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include <functional>
#include <memory>
#include <vector>

namespace strata::program::serve::runtime {

struct FreeIdleSlotCtx {
    std::vector<BSlot>& bs;
    const std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>>& bslot_ss;
    const std::vector<std::unique_ptr<strata::program::serve::GpuStage>>& stages;
    const bool kv_paged_host;
    std::function<void(int)> park_slot;
};

/// STRATA_KV_FREE_IDLE=1: park an idle slot's conversation and return its paged pool blocks (opt-in).
void FreeIdleSlot(FreeIdleSlotCtx& ctx, int b);

/// What a park captures: the main session's conversation (park_current) or an idle batch slot's (park_slot:
/// the reply it decoded, before an admission overwrites it).  One budget / admission / snapshot path for both.
struct ParkSource {
    const std::vector<int32_t>& ids;
    const std::vector<strata::program::ImgKey>& imgs;
    std::vector<strata::program::ConvCheckpoint>& checks;          ///< moved apart into stage parts for the capture, put back after
    bool cvec;
    strata::core::SessionState& session;          ///< stage 0's
    std::vector<strata::core::SessionState*> stage_sessions;   ///< the later stages', in stage order (stages[k]->dev)
    const strata::core::QsaState* draft0;         ///< the draft layer's K/V saved with stage 0's image (or none)
    const strata::core::QsaState* draft_last;     ///< ... with the last stage's image (a split: the drafter's GPU)
    bool with_reuse;                              ///< the retained K/V describes this source (the main session's)
    std::string what;                             ///< the log's words after the token count ("", " from slot 1")
};

/// Conversation parking (capture checkpoints/K/V, budget/RAM admission, layer-split images, cache put).
struct ParkConversationCtx {
    const strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    strata::core::ConversationCache& conversations;
    strata::core::SegmentPool* segpool;
    strata::program::CheckpointPool& ckpt_pool;
    strata::program::ParkPoolsBudget& pools_budget;
    const std::vector<std::unique_ptr<strata::program::serve::GpuStage>>& stages;
    const std::function<bool(const strata::program::ConvCheckpoint&)>& park_drops;
    std::function<void()> pool_topup;
    std::function<void()> segpool_kick;
    std::function<std::string(const std::optional<strata::core::HostMemoryReading>&)> ram_note;
    size_t& ck_from_pool;
    std::string& err;
};

/// Park one conversation into the cache.  Returns false only on a capture error (err set); a skipped park
/// (minimum tokens, budget, RAM floor, bad_alloc) returns true, as the inline lambda did.
bool ParkConversation(ParkConversationCtx& ctx, const ParkSource& src, size_t held);

/// park_slot: save an idle batch slot's conversation before an admission overwrites it.
struct ParkSlotCtx {
    std::vector<BSlot>& bs;
    const std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>>& bslot_ss;
    strata::core::ConversationCache& conversations;
    const std::vector<int32_t>& live;
    bool live_ok;
    bool cvec_cached;
    const std::vector<strata::program::ImgKey>& live_imgs;
    const std::vector<std::unique_ptr<strata::program::serve::GpuStage>>& stages;
    const std::vector<std::unique_ptr<strata::core::MtpDrafter>>& slot_mtp;
    bool use_mtp;
    bool slot_drafts;
    bool mtp_first;
    bool batch_df2;
    bool fixed_df2;
    bool piped_df2;
    std::function<bool(const ParkSource&, size_t)> park_source;
    std::function<std::vector<strata::program::ImgKey>(const std::vector<strata::program::ImgKey>&, int64_t)> imgs_below;
    std::string& err;
};

void ParkSlot(ParkSlotCtx& ctx, int b);

}  // namespace strata::program::serve::runtime
