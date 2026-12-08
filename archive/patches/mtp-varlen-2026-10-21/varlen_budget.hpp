// include/strata/spec/varlen_budget.hpp - DeepInfer/DSpark-style verification budget for batch chain windows.
//
// The batch chain (--batch-mtp) verifies a UNIFORM window L = 1 + drafts for every slot, and L is currently fixed
// to min(chain_rows_per_slot, kVerifyMaxT / S). DeepInfer's DSpark instead spends a per-step token budget where it
// buys the most expected tokens: marginal acceptance is the cumprod of the conditional per-position acceptance, and
// the budget is the prefix of the sorted marginal rates that maximizes expected_tokens / step_ms.
//
// This file implements the same decision shape for our engine:
//   * plan_uniform: pick the uniform L maximizing expected tokens / estimated window time (usable today, because our
//     verifier takes one L for the whole group);
//   * plan_varlen: the per-request allocation (top-k cumprod), kept for when the verifier can take per-slot lengths;
//   * StepTimeEstimator: a windowed, bucketed-median fit of step_ms(rows) = baseline + row_ms * rows, the online
//     counterpart of DeepInfer's profile_decode_perf curve;
//   * AcceptanceTracker: per-position conditional acceptance with the same EMA the solo Controller uses.
//
// 文件职责：批链窗口的「按边际收益分配验证预算」。对应 DeepInfer 的 DSpark 变长验证：
//   逐位置条件接受率累乘得到边际接受概率，按它排序并取「期望 token / 估计耗时」最大的前缀。
//   当前校验器整组共用一个 L，因此先实现 plan_uniform（可直接接入）；plan_varlen 留给逐槽变长。
#pragma once  // 头文件保护

#include <array>     // std::array
#include <cstdint>   // int32_t
#include <functional> // std::function（代价查询）
#include <map>       // std::map（按 rows 分桶）
#include <utility>   // std::pair
#include <vector>    // std::vector

#include "strata/spec/controller.hpp"  // K_MAX

namespace strata::spec {  // 投机解码命名空间

// 一步的线性代价：T(rows) = baseline_ms + row_ms * rows + sampler_ms。
// DeepInfer 用 profile 出来的 (batch_size -> step_ms) 曲线；我们在线拟合同形状的直线。
struct LinearCost {
    double baseline_ms = 0.0;  // 固定开销（一次图重放 / 一次同步）
    double row_ms = 0.0;       // 每多一行验证的边际耗时
    double sampler_ms = 0.0;   // 采样与提交（与行数基本无关）

    // 估算 rows 行窗口的耗时（毫秒）。
    double ms(int rows) const {
        return baseline_ms + row_ms * (double) rows + sampler_ms;
    }
};

// 实测代价曲线：按 rows 分桶取中位数得到的 (rows -> step_ms) 表，查询时线性插值、超出最高档按末段斜率外推。
// DeepInfer 用的就是 profile 出来的表，而不是一条直线：直线拟合会把「行数变多时每行越来越便宜」
// 这个决定「要不要投机」的关键形状抹平（见 varlen_budget.cpp 顶部的推导）。
struct StepCurve {
    std::vector<std::pair<int, double>> pts;  // (rows, 中位 step_ms)，rows 升序

    // 查询 rows 行的估计耗时；pts 为空时返回 0（调用方应保证非空）。
    double ms(int rows) const;
    // 用线性代价生成一条覆盖 1..max_rows 的曲线（样本不足时的先验）。
    static StepCurve from_linear(const LinearCost& cost, int max_rows = 8);
};

// 滑窗估计器：最近 window 个 (rows, step_ms) 样本，按 rows 分桶取中位数，再对桶中位数做最小二乘。
// 用中位数而不是均值，和 DeepInfer 的 ForwardRuntimeEstimator 一样抗抖动；样本不足时回退到先验。
class StepTimeEstimator {
public:
    explicit StepTimeEstimator(int window = 200, int min_samples = 20);

    // 记录一个窗口：rows 行、耗时 ms。
    void add(int rows, double ms);
    // 样本是否足够拟合（且至少覆盖两个不同的 rows）。
    bool ready() const;
    // 用样本拟合；不满足条件时返回 prior。斜率保证非负，避免外推出非正耗时。
    LinearCost fit(const LinearCost& prior) const;
    // 用样本的桶中位数生成实测曲线；桶不足两个时退回 prior 生成的直线。
    StepCurve curve(const LinearCost& prior, int max_rows = 8) const;
    int samples() const { return count_; }

private:
    struct Sample {
        int rows;
        double ms;
    };
    std::vector<Sample> ring_;  // 环形窗口
    int next_ = 0;              // 下一个写入位置
    int count_ = 0;             // 已写入样本数（上限 window_）
    int window_;
    int min_samples_;
};

// 逐位置条件接受率（EMA）。observe 一次窗口的接受结果，rate(pos) 取当前位置的估计。
class AcceptanceTracker {
public:
    explicit AcceptanceTracker(double prior = 0.86, double ema = 0.1);

    // accepted 个草稿被接受（前缀），drafted 个草稿参与验证。
    void observe(int accepted, int drafted);
    // 第 pos 个草稿位置的条件接受率。
    double rate(int pos) const;
    // 重置为先验（槽位换了会话时调用）。
    void reset(double prior = 0.86);

private:
    std::array<double, K_MAX> p_{};
    double ema_;
};

// 每槽的逐位置条件接受率表：rates[s][j] = 槽 s 第 j 个草稿位置的接受率。
using RateTable = std::vector<std::vector<double>>;

// 整组统一 L 的预算结果。
struct UniformPlan {
    int length = 1;             // 每槽验证行数（含必然提交的 golden token）
    int rows = 0;               // 总行数 = total_slots * length
    double expected_tokens = 0; // 本窗口期望提交的 token 总数
    double est_ms = 0;          // 估计耗时
    double tokens_per_ms = 0;   // 期望吞吐
};

// 选择统一 L：枚举 1..max_length，最大化 expected / est_ms；并列时取更小的 rows。
// total_slots 是含 padding 的行槽数（未活跃槽也要占行），rates 只含活跃槽。
UniformPlan plan_uniform(const RateTable& rates, int total_slots, int max_length, const LinearCost& cost);
// 同上，但代价来自实测曲线（推荐：能表达行数的非线性）。
UniformPlan plan_uniform(const RateTable& rates, int total_slots, int max_length, const StepCurve& cost);

// 逐请求变长预算的结果（DSpark 形状）。
struct VarlenPlan {
    std::vector<int> length;    // 每个请求的验证行数（1 = 只验证 golden）
    int rows = 0;               // 总行数
    double expected_tokens = 0; // 期望提交 token 总数
    double est_ms = 0;
    double tokens_per_ms = 0;
};

// 逐请求分配：把所有 (请求, 位置) 的边际接受率（cumprod）降序排列，取吞吐最大的前缀。
// max_rows 是总行数上限（含每个请求的 golden 行）。
VarlenPlan plan_varlen(const RateTable& rates, int max_rows, const LinearCost& cost);
// 同上，但代价来自实测曲线。
VarlenPlan plan_varlen(const RateTable& rates, int max_rows, const StepCurve& cost);

}  // namespace strata::spec