// include/strata/program/conv_checkpoint.hpp - the serve conversation-checkpoint layer.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp (behaviour unchanged): the
// save/restore wrappers, the dropped-checkpoint storage pool (STRATA_CKPT_POOL) and the park pools' idle-memory
// budget.  The serve loop keeps its admission/prefill orchestration; the prefix-cache plan's S3 hooks release at
// session end where a checkpoint's tokens are available (docs/plans/PREFIX-CACHE-IMPLEMENTATION-PLAN-2026-12-08.md §7).
//
// ---- --serve's conversation cache.  A chat or an agent sends the whole conversation again with every request, and
// reading it again is what made a long session wait minutes for every turn.  What a sequence leaves behind splits in
// two, and only one half needs copying:
//   * POSITIONAL state - the KV cache of the 12 QSA layers and their pooled indexer keys, the draft layer's KV.  A
//     cell is written once for its position and read only by later positions (the block scores take `dead` for the
//     block being filled, never its pooled row), so rewinding to a position just means writing from there again.
//   * RUNNING state - the 36 GDN recurrences and conv histories, each QSA layer's indexer tail (the unfinished
//     block's raw keys) and the PLE's normalized history.  Each describes "everything so far" and cannot be
//     rewound, so a checkpoint is a copy of exactly these: ~118 MB, the same set the verifier snapshots to roll
//     back rejected drafts.
// A checkpoint is only valid while the positional cells below it still hold ITS tokens, so the serve loop keeps
// just the checkpoints that are prefixes of the tokens the session holds now.
#pragma once

#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/conversation_segment_pool.hpp"
#include "strata/platform/home_cpus.hpp"
#include "strata/platform/aux_cpus.hpp"
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::program {

using ImgKey = strata::core::ConversationImageKey;
using ConvCheckpoint = strata::core::ConversationCheckpoint;

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull);

using ConvStateSizes = strata::core::ConversationStateSizes;

ConvStateSizes conv_state_sizes(const strata::core::ModelGeometry& g, const strata::core::SessionState& ss);

/// Copies the running state out (this session's carve only).  The caller has synchronized the device.
bool checkpoint_save(ConvCheckpoint& c, const strata::core::SessionState& ss, const strata::core::ModelGeometry& g);

/// #3350: a conversation checkpoint is an optimization, like parking.  After a failed save: true when the failure was
/// only the copy's memory (a host or driver allocation, which does not stick), so the caller goes on without that
/// checkpoint; false when the GPU itself is unwell (a sticky error comes back from the synchronize), which still ends
/// the request as before.
bool checkpoint_failure_is_survivable();

/// Puts a checkpoint's running state back; the positional cells below it are the caller's to guarantee.
bool checkpoint_restore(const ConvCheckpoint& c, strata::core::SessionState& ss, const strata::core::ModelGeometry& g);

/// STRATA_CKPT_POOL: the storage of dropped checkpoints, for the next save or slot copy to reuse.  `give` keeps a
/// checkpoint's vectors (its tokens, pictures and marks cleared), `take` hands one back (an empty checkpoint when none
/// is kept).  At most `cap` are kept (a batch admission drops and takes about two; STRATA_CKPT_POOL=N), the rest are
/// freed as before.
class CheckpointPool {
public:
    explicit CheckpointPool(bool on, size_t cap = 2) : on_(on), cap_(cap) {}
    /// Sets the switch and the cap once the serve loop knows its cache (before the first give or take, on the host thread)
    void configure(bool on, size_t cap) { std::lock_guard<std::mutex> lk(mu_); on_ = on; cap_ = cap; }
    bool on() const { return on_; }
    size_t cap() const { return cap_; }
    size_t held() { std::lock_guard<std::mutex> lk(mu_); return free_.size(); }
    /// The bytes of the kept checkpoints (idle memory), and giving them back to the system, newest first
    size_t idle_bytes() const { std::lock_guard<std::mutex> lk(mu_); size_t n = 0; for (const ConvCheckpoint& c : free_) n += c.bytes(); return n; }
    size_t shrink(size_t want) {
        std::vector<ConvCheckpoint> out;   // freed outside the lock
        size_t given = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (!free_.empty() && given < want) { given += free_.back().bytes(); out.push_back(std::move(free_.back())); free_.pop_back(); }
        }
        return given;
    }
    void give(ConvCheckpoint&& c) {
        if (!on_ || c.gdn.empty()) return;
        strata::core::conversation_checkpoint_join(c.gdn.data());
        clear_marks(c);
        std::lock_guard<std::mutex> lk(mu_);
        if (free_.size() < cap_) free_.push_back(std::move(c));
    }
    ConvCheckpoint take() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!on_ || free_.empty()) return ConvCheckpoint{};
        ConvCheckpoint c = std::move(free_.back());
        free_.pop_back();
        return c;
    }
    /// v.erase(remove_if(v, drop)) with the dropped ones given to the pool (the kept ones keep their order)
    template <class Drop> void erase_if(std::vector<ConvCheckpoint>& v, Drop drop) {
        size_t w = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            if (drop(static_cast<const ConvCheckpoint&>(v[i]))) { give(std::move(v[i])); continue; }
            if (w != i) v[w] = std::move(v[i]);
            ++w;
        }
        v.erase(v.begin() + (std::ptrdiff_t) w, v.end());
    }
private:
    static void clear_marks(ConvCheckpoint& c) {
        c.ids.clear(); c.imgs.clear(); c.used = 0; c.pinned = false; c.dev_tag = 0;
        for (ConvCheckpoint& part : c.stage_parts) clear_marks(part);
    }
    bool on_;
    size_t cap_;
    mutable std::mutex mu_;
    std::vector<ConvCheckpoint> free_;
};

/// What the conversation cache counts as the park pools' idle memory (ConversationCache::set_pool): the segment pool's resident
/// bytes that no image uses, and the checkpoint pool's kept checkpoints.  Giving back takes the arena first (it is the cheaper to
/// top up again), then the checkpoints.
class ParkPoolsBudget final : public strata::core::SegmentPoolBudget {
public:
    ParkPoolsBudget(strata::core::SegmentPool* seg, CheckpointPool* ck) : seg_(seg), ck_(ck) {}
    size_t idle_bytes() const override { return (seg_ ? seg_->idle_bytes() : 0) + (ck_ ? ck_->idle_bytes() : 0); }
    size_t shrink(size_t want) override {
        size_t given = seg_ ? seg_->shrink(want) : 0;
        if (given < want && ck_) given += ck_->shrink(want - given);
        return given;
    }
private:
    strata::core::SegmentPool* seg_;
    CheckpointPool* ck_;
};

/// STRATA_CKPT_THREADS: runs job(0) on the calling thread and job(k), k = 1..n-1, on persistent thread k at the same
/// time, and returns when all have.  The threads live as long as this object: a short-lived thread would leave its
/// private copy stream behind on every device it used (conversation_detail::copy_nonblocking).  A thread inherits the
/// host thread's one CPU (aux_cpus.hpp), where the copies would only take turns, so each first goes to the aux CPUs
/// (--aux-cpus) or else to every CPU the process may use.  One caller at a time; a job does not throw.
class StageThreads {
public:
    StageThreads() = default;
    StageThreads(const StageThreads&) = delete;
    StageThreads& operator=(const StageThreads&) = delete;
    ~StageThreads() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        go_.notify_all();
        for (std::thread& t : threads_) t.join();
    }
    void run(size_t n, const std::function<void(size_t)>& job) {
        if (n == 0) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (threads_.size() + 1 < n) {
                const size_t k = threads_.size() + 1;
                threads_.emplace_back([this, k] { loop(k); });
            }
            job_ = &job;
            n_ = n;
            pending_ = n - 1;
            ++round_;
        }
        go_.notify_all();
        job(0);
        std::unique_lock<std::mutex> lk(mu_);
        done_.wait(lk, [&] { return pending_ == 0; });
        job_ = nullptr;
    }
    static void spread_current_thread() {
#if defined(__linux__)
        // wide first: the mask the aux placement keeps as this thread's own is the one restore() puts back (a request
        // with aux_cpus=0), and the host's one CPU must not be it; wide = the process's CPU set from the start-up
        // (strata/platform/home_cpus.hpp)
        strata::platform::widen_to_home();               // the kernel keeps the CPUs the cgroup allows
        strata::aux_cpus::pin_current_thread();          // (a no-op while the feature is off)
#endif
    }
private:
    void loop(size_t k) {
        strata::platform::name_this_thread("strata-ckpt", (int) k);
        spread_current_thread();
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            go_.wait(lk, [&] { return stop_ || round_ != seen; });
            if (stop_) return;
            seen = round_;
            if (k >= n_) continue;   // a round with fewer jobs than threads
            const std::function<void(size_t)>* job = job_;
            lk.unlock();
            (*job)(k);
            lk.lock();
            if (--pending_ == 0) done_.notify_all();
        }
    }
    std::mutex mu_;
    std::condition_variable go_, done_;
    std::vector<std::thread> threads_;
    const std::function<void(size_t)>* job_ = nullptr;
    size_t n_ = 0, pending_ = 0;
    uint64_t round_ = 0;
    bool stop_ = false;
};

}  // namespace strata::program
