// include/strata/program/serve/runtime/slot_state.hpp - serve batch slot & pipelined group state structs.
// [DEC-3 2026-12-15] BSlot and PGroup moved verbatim out of engine_main so the runtime modules
// (batch_window / spec_decode / request_loop) can operate on them through a typed contract.
#pragma once

#include "strata/core/gated_proposal.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/program/conv_checkpoint.hpp"
#include "strata/program/serve_env.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace strata::program::serve::runtime {

using strata::program::Clock;

struct BSlot {
    bool active = false, stop = false;
    int32_t x = 0;                 ///< the token the next window feeds (not yet in the slot's state)
    std::array<int32_t, strata::kernels::kVerifyNarrowT> draft{}; ///< the slot's next MTP proposal
    bool draft_ready = false;
    std::array<float, strata::kernels::kVerifyNarrowT> dprob{};   ///< DFlash2 slot drafts: the selector's probability of each draft
    int n_drafts = 1;              ///< STRATA_PIPED_MTP: how many of `draft` its next window checks
    float spec_min_p = 0.0f;
    strata::core::gated::Packet proposal;
    int64_t p = 0;                 ///< its position
    int64_t produced = 0, max_new = 0;
    // [SSE 2026-12-02] per-slot MTP observability (goal.md blind spot: is the chain on, drafts/kept per slot)
    int64_t mtp_checked = 0, mtp_kept = 0;
    strata::core::SlotHold hold;   ///< GEN / BGEN hold=N:ID (the server's thinking budget): the slot ends with BDONE "hold" after N emitted tokens unless ID came first
    Clock::time_point t0;
    // the slot's own conversation cache: the tokens its sessions hold (the prompt, then every token a window
    // fed).  Kept when the request ends (`cached`), so the next turn of that conversation continues from it
    // instead of reading its history again (see `slot_source` in the request path).
    std::vector<int32_t> ids;
    int64_t reply0 = 0;            ///< the index in `ids` where its penalty window starts (the last prompt token; 0 with STRATA_PENALTY_PROMPT=1)
    int pen_n = 0;                 ///< its request's penalty window (penalty_last_n) when it has a repeat / frequency / presence penalty, else 0
    bool cached = false;           ///< idle, and its sessions still hold `ids`
    bool cvec = true;              ///< the control vector setting `ids` were read with
    bool img = false;              ///< the conversation has pictures (live-end reuse only in unified slots)
    std::vector<ImgKey> imgs;
    int64_t tail_ckpt_len = -1;
    // the checkpoint its prompt read took at the last turn boundary (the history before the new turn's
    // header): a client's next turn renders the history again WITHOUT this reply's thinking, so it matches
    // the slot's tokens only up to there - the slot's K/V up to it plus this state continue from it
    std::vector<ConvCheckpoint> checks;
    // a prompt read that gave way to a waiting request (BYIELD): `ids` is the part read so far, and the same
    // request continues from it (the read goes on with the same chunks; `from0`: it had started at token 0)
    bool partial = false, partial_from0 = false;
    // #879: it was running when non-finite logits dropped the cached state; its state may have started from
    // that state (a checkpoint, a parked conversation), so it is not kept as a cache when it ends
    bool tainted = false;
    ConvCheckpoint::PromptPlan partial_plan;   ///< --prefill-pipe: the segment it stopped in, read on in its chunks
};

struct PGroup {
    bool inflight = false;
    int stage = 0;                  ///< the stage it runs on or waits for
    int32_t tok[strata::kernels::kVerifyMaxT] = {};
    int64_t pos[strata::kernels::kVerifyMaxT] = {};
    int64_t since = 0;              ///< tick it started waiting (fairness)
    int S = 0;                      ///< slots in its window: up to its last active one (idle ones cost rows)
    int active = 0;                  ///< live slots at launch; S can also include idle padding rows
    Clock::time_point started;       ///< the group window's first stage launch
    // STRATA_PIPED_MTP (pmtp): S counts ROWS - each of the group's slots' token, then that slot's proposals - at
    // hand-off rows [hbase, hbase + S)
    int rows[strata::kernels::kVerifyMaxT] = {};
    int hbase = 0;
};

}  // namespace strata::program::serve::runtime
