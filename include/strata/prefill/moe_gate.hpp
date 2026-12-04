// include/strata/prefill/moe_gate.hpp - [SSE 2026-12-02] C3b: the pause point at a prompt layer's MoE entrance.
//
// The prefill's layer-top gate (E1-C1) pauses BEFORE the layer's attention, so a decode window can run between
// layers.  C3b needs a second pause point: after the router has produced the prompt rows' ids (and the prompt's
// attention is done) but BEFORE the routed experts run, so the same expert computation can absorb the decode
// rows.  This class is the protocol only (mutex/cv, header-only) - Prefill owns one and calls boundary(layer,
// can_fuse) at the MoE entrance; the serve thread arms it, waits until it is paused, optionally offers this
// layer's decode rows (ExtraRows, fuse_extra), and resumes.  The prefill copies the rows into its chunk's
// headroom, runs the routed experts over T + s rows and scatters the s k expert rows back; the producer waits
// for that result before it uses them.
//
// Inactive by default: boundary() is one relaxed atomic load, so an unarmed prefill reads its old behaviour.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace strata::prefill {

/// The rows a superstep hands the prompt's MoE for one layer.  The pointers are the verifier's pinned host
/// staging (its doorbell h_x_ / h_ids_ / h_ymiss_): the prompt copies them to and from its device on m.cs.
struct ExtraRows {
    const float* rows = nullptr;    ///< host: s * N floats, the window's MoE input rows (the verifier's h_x_)
    const int32_t* ids = nullptr;   ///< host: s * K routed ids (the verifier's h_ids_)
    int64_t s = 0;                  ///< the window's rows
    int64_t k = 0;                  ///< experts per token (the router's top-k; must equal the prompt's K)
    int64_t N = 0;                  ///< n_embd
    float* out = nullptr;           ///< host: s * K * N floats the prompt writes, row = token*k + j (h_ymiss_)
};

class MoeGate {
public:
    void begin() { begin(0); }
    /// `extra_max`: how many decode rows a layer may absorb (the chunk is shrunk by this many rows to keep the
    /// exact-sized buffers' headroom); 0 = pause only, never fuse.
    void begin(int64_t extra_max) { begin_stepping(extra_max, false); }
    /// Stepping mode (C3b-3): every MoE boundary parks until the producer resumes it, so a per-layer driver always
    /// finds the read waiting (no request_pause racing an approaching boundary).  step_off() lets it run free.
    void begin_stepping(int64_t extra_max, bool stepping) {
        std::lock_guard<std::mutex> lk(mu_);
        on_ = true;
        step_ = stepping;
        extra_max_ = extra_max > 0 ? extra_max : 0;
        extra_max_fast_.store(extra_max_, std::memory_order_release);
        on_fast_.store(true, std::memory_order_release);
        pause_ = paused_ = done_ = false;
        park_gen_ = resume_gen_ = left_gen_ = 0;
        layers_ = 0;
        layer_ = -1;
        can_fuse_ = false;
        has_job_ = took_job_ = false;
        extra_state_ = 0;
        job_ = ExtraRows{};
    }
    void request_pause() {
        std::lock_guard<std::mutex> lk(mu_);
        if (on_) pause_ = true;                 // the next MoE boundary takes it
    }
    bool wait_paused() { return wait_paused(nullptr, nullptr); }
    /// Waits until the prompt rests at a MoE entrance; fills the layer it stopped at and whether that layer can
    /// absorb extra rows (its expert path is the fused one).  False: the read ended before reaching one.
    bool wait_paused(int64_t* layer, bool* can_fuse) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return paused_ || done_; });
        if (!paused_) return false;
        if (layer != nullptr) *layer = layer_;
        if (can_fuse != nullptr) *can_fuse = can_fuse_;
        return true;
    }
    /// While paused: hand this layer's decode rows to the prompt.  False when the gate is not paused or a job is
    /// still outstanding.  The caller then calls resume() and wait_extra() for the result.
    bool offer_extra(const ExtraRows& e) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!on_ || !paused_ || has_job_ || took_job_) return false;
        job_ = e;
        has_job_ = true;
        extra_state_ = 0;
        return true;
    }
    void resume() {
        std::unique_lock<std::mutex> lk(mu_);
        if (!pause_ && !paused_) return;               // stepping: the read is between boundaries
        const uint64_t mine = park_gen_;
        pause_ = false;
        ++resume_gen_;
        cv_.notify_all();
        cv_.wait(lk, [&] { return left_gen_ >= mine || done_; });   // the worker has left THIS park (stepping may park again at once)
    }
    /// Stepping mode off: a parked read is released and later boundaries no longer park.
    void step_off() {
        std::unique_lock<std::mutex> lk(mu_);
        step_ = false;
        if (paused_) {
            const uint64_t mine = park_gen_;
            pause_ = false;
            ++resume_gen_;
            cv_.notify_all();
            cv_.wait(lk, [&] { return left_gen_ >= mine || done_; });
        } else if (pause_) {
            pause_ = false;
            ++resume_gen_;
            cv_.notify_all();
        }
    }
    bool stepping() const {
        std::lock_guard<std::mutex> lk(mu_);
        return step_;
    }
    /// The producer: 1 = the prompt fused the rows (the scatter copy is done - synchronise the prompt's extra
    /// event before reading `out`), 2 = declined (fall back to the normal pool for this layer), -1 = the read ended.
    int wait_extra() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return extra_state_ != 0 || done_; });
        if (extra_state_ == 0) return -1;
        const int r = extra_state_;
        extra_state_ = 0;
        return r;
    }
    bool wait_layers(uint64_t target) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return layers_ >= target || done_; });
        return layers_ >= target;
    }
    uint64_t layers() const {
        std::lock_guard<std::mutex> lk(mu_);
        return layers_;
    }
    bool finished() const {
        std::lock_guard<std::mutex> lk(mu_);
        return done_;
    }
    bool armed() const { return on_fast_.load(std::memory_order_acquire); }
    /// The rows a fused layer may absorb (0: pause only / not armed).
    int64_t slots_max() const { return on_fast_.load(std::memory_order_acquire) ? extra_max_fast_.load(std::memory_order_acquire) : 0; }
    /// The prefill thread: called once per layer at the MoE entrance (cheap when unarmed).
    void boundary(int64_t layer, bool can_fuse) {
        if (!on_fast_.load(std::memory_order_relaxed)) return;
        std::unique_lock<std::mutex> lk(mu_);
        if (!on_) return;
        ++layers_;
        layer_ = layer;
        can_fuse_ = can_fuse;
        cv_.notify_all();
        if (pause_ || step_) {
            pause_ = true;                             // stepping parks through the same release path
            const uint64_t mine = ++park_gen_;
            paused_ = true;
            cv_.notify_all();
            cv_.wait(lk, [&] { return resume_gen_ >= mine || done_; });
            paused_ = false;
            ++left_gen_;
            cv_.notify_all();
        }
    }
    /// The prefill thread, right after boundary(): takes the offered rows (if any) for this layer.
    bool take_extra(ExtraRows& e) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!has_job_) return false;
        e = job_;
        has_job_ = false;
        took_job_ = true;
        return true;
    }
    /// The prefill thread: this layer's answer for the taken job (after the scatter copy is enqueued, or at once
    /// when the layer cannot take it).  A no-op when no job was taken.
    void extra_result(bool fused) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!took_job_) return;
        took_job_ = false;
        extra_state_ = fused ? 1 : 2;
        cv_.notify_all();
    }
    /// The read returned (or failed): release every waiter, whichever way it ended.
    void finish() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!on_) return;
        done_ = true;
        on_fast_.store(false, std::memory_order_release);
        cv_.notify_all();
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> on_fast_{false};
    std::atomic<int64_t> extra_max_fast_{0};
    bool on_ = false, pause_ = false, paused_ = false, done_ = false, step_ = false;
    int64_t extra_max_ = 0;
    uint64_t layers_ = 0;
    uint64_t park_gen_ = 0, resume_gen_ = 0, left_gen_ = 0;
    int64_t layer_ = -1;
    bool can_fuse_ = false, has_job_ = false, took_job_ = false;
    int extra_state_ = 0;   // 0 none, 1 fused, 2 declined
    ExtraRows job_{};
};

}  // namespace strata::prefill