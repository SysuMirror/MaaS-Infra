// include/strata/program/step_stats.hpp - per-window self-describing stats, DeepInfer stats_logger.py shape.
//
// The engine's existing "strata batch: ..." line is an aggregate printed only when every slot goes idle; it cannot
// attribute a slow window to batch composition, draft width or context length. DeepInfer writes one record per
// decode step with the batch's own numbers (rows, verified tokens, cached tokens, preempted, ...). This writer is
// the same idea at our scale: one JSON line per batch/chain window, plus one per finished prompt read.
//
// It is opt-in (STRATA_STEP_STATS=<path>), append-only and allocation-light: the hot loop must not pay for it when
// the variable is unset. JSON is hand-written because every field is an integer or a plain double.
//
// 文件职责：每个批窗口一行自描述统计（JSONL），对应 DeepInfer 的 StepStats；仅在 STRATA_STEP_STATS 设置时开启。
#pragma once

#include <cstdio>   // std::FILE / std::fopen
#include <cstdlib>  // std::getenv
#include <ctime>    // std::time
#include <chrono>   // steady/system clock
#include <vector>   // std::vector

namespace strata::program {

class StepStatsWriter {
public:
    explicit StepStatsWriter(const char* path) {
        if (path != nullptr && *path != '\0') f_ = std::fopen(path, "ab");
    }
    ~StepStatsWriter() {
        if (f_ != nullptr) std::fclose(f_);
    }
    StepStatsWriter(const StepStatsWriter&) = delete;
    StepStatsWriter& operator=(const StepStatsWriter&) = delete;

    bool enabled() const { return f_ != nullptr; }

    // One batch/chain window. `positions` is each active slot's context position after the window (may be empty).
    void window(const char* kind, int slots, int rows, int drafts, int accepted, double ms,
                const std::vector<long long>& positions) {
        if (f_ == nullptr) return;
        const long long t = now_ms();
        std::fprintf(f_, "{\"t\":%lld,\"kind\":\"%s\",\"slots\":%d,\"rows\":%d,\"drafts\":%d,\"accepted\":%d,"
                         "\"step_ms\":%.3f,\"ctx\":[",
                     t, kind, slots, rows, drafts, accepted, ms);
        for (size_t i = 0; i < positions.size(); ++i) std::fprintf(f_, "%s%lld", i ? "," : "", positions[i]);
        std::fprintf(f_, "]}\n");
        std::fflush(f_);
    }

    // One chain window. `keeps` is each slot's committed row count (1 = golden only); drafts are per slot, so the
    // marginal acceptance is sum(keeps-1) / (slots * (L-1)).  Logging keeps (not just the sum) is what makes the
    // per-position acceptance recoverable: without it a 4-slot window looks like one long chain.
    void chain(int slots, int rows, int drafts_per_slot, int accepted, double ms,
               const std::vector<int>& keeps, const std::vector<long long>& positions) {
        if (f_ == nullptr) return;
        const long long t = now_ms();
        std::fprintf(f_, "{\"t\":%lld,\"kind\":\"chain\",\"slots\":%d,\"rows\":%d,\"drafts\":%d,\"accepted\":%d,"
                         "\"step_ms\":%.3f,\"keeps\":[",
                     t, slots, rows, slots * drafts_per_slot, accepted, ms);
        for (size_t i = 0; i < keeps.size(); ++i) std::fprintf(f_, "%s%d", i ? "," : "", keeps[i]);
        std::fprintf(f_, "],\"ctx\":[");
        for (size_t i = 0; i < positions.size(); ++i) std::fprintf(f_, "%s%lld", i ? "," : "", positions[i]);
        std::fprintf(f_, "]}\n");
        std::fflush(f_);
    }

    // One finished prompt read: fresh tokens read, reused from cache, wall time.
    void prefill(long long tokens, long long reused, double ms) {
        if (f_ == nullptr) return;
        const long long read = tokens - reused;
        std::fprintf(f_, "{\"t\":%lld,\"kind\":\"prefill\",\"tokens\":%lld,\"reused\":%lld,\"read\":%lld,"
                         "\"step_ms\":%.3f,\"tok_s\":%.2f}\n",
                     now_ms(), tokens, reused, read, ms, ms > 0.0 ? 1000.0 * (double) read / ms : 0.0);
        std::fflush(f_);
    }

private:
    static long long now_ms() {
        using namespace std::chrono;
        return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
    }
    std::FILE* f_ = nullptr;
};

}  // namespace strata::program