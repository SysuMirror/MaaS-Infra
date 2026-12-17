// include/strata/program/serve/runtime/session_io.hpp - serve session identity + SAVE/RESTORE command module.
//
// [DEC-3 2026-12-16] Extracted verbatim from engine_main (the session_identity lambda and the
// `SAVE <path> | RESTORE <path>` command body) to keep generate.cpp readable.  State enters through
// explicit contexts; the protocol output and side effects are unchanged.
#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/program/conv_checkpoint.hpp"
#include "strata/program/options.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace strata::core {
struct SessionState;
class MtpDrafter;
class Verifier;
}  // namespace strata::core

namespace strata::program::serve::runtime {

/// Inputs used to bind a session file to this engine (model fingerprint + resolved config fingerprint).
struct SessionIdentityCtx {
    const strata::program::Options& o;
    const strata::kernels::RopeScaling& rope_cfg;
    uint64_t cvec_digest = 0;
    /// The expert source's model inputs (empty when no expert source is attached).
    std::function<std::vector<std::pair<std::string, std::string>>()> expert_model_inputs;
    bool has_expert_source = false;
    std::optional<uint64_t>& model_fp;
    std::optional<uint64_t>& config_fp;
};

/// Build (and cache in ctx.model_fp/config_fp) the model and config fingerprints of a session file.
bool BuildSessionIdentity(SessionIdentityCtx& ctx, strata::core::SessionFileIdentity& id, std::string& e,
                          const std::function<void()>& next_file);

/// Everything the SAVE/RESTORE command handler reads or mutates in engine_main.
struct SessionIoContext {
    const strata::program::Options& o;
    const strata::core::ModelGeometry& g;
    bool has_stages = false;   ///< the engine has later layer-split stages (`!stages.empty()`)
    bool multi_gpu = false;
    strata::core::Verifier& ver;
    strata::core::SessionState& ss;
    strata::core::MtpDrafter& mtp;
    strata::core::ConversationCache& conversations;

    std::vector<int32_t>& live;
    std::vector<strata::program::ImgKey>& live_imgs;
    std::vector<strata::program::ConvCheckpoint>& checks;
    bool& live_ok;
    bool& cvec_cached;
    bool& nan_flush;
    int64_t& tail_ckpt_len;
    uint64_t& check_clock;

    strata::program::ParkPoolsBudget& pools_budget;
    std::function<void()> take_reuse;             ///< conversations.take_reuse()
    std::function<size_t()> clear_parked;         ///< conversations.clear()
    std::function<bool(int64_t, const std::function<void()>&)> kvg_ensure;
    std::function<void()> adapt_quiesce;
    std::function<bool(strata::core::SessionFileIdentity&, std::string&, const std::function<void()>&)> session_identity;
    std::function<bool()> has_live_session;
    std::string& err;
};

/// Handle `SAVE <path>` / `RESTORE <path>` (between requests).  Returns false when the engine must exit
/// (the command already printed ERR / FATAL); true means the command was handled and the loop continues.
bool HandleSessionFileCommand(SessionIoContext& ctx, const std::string& line);

}  // namespace strata::program::serve::runtime
