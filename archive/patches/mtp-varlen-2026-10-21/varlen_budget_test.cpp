/* 文件职责：批链验证预算（varlen_budget）的单元测试，不依赖模型与 GPU。
   覆盖：统一 L 的边际吞吐扫描、逐请求 cumprod 分配、线性代价估计器的分桶中位数拟合、
   接受率跟踪器的 EMA 更新与重置。 */
// src/spec/varlen_budget_test.cpp - the batch-chain verification budget, no model and no GPU.
#include "strata/spec/varlen_budget.hpp"

#include <cmath>   // std::fabs
#include <cstdio>  // std::printf

using namespace strata::spec;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}
bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }

// 生成 n 条序列、每条 max_drafts 个位置的常数接受率表。
RateTable flat(int n, int max_drafts, double p) {
    return RateTable((size_t) n, std::vector<double>((size_t) max_drafts, p));
}
}  // namespace

int main() {
    // 1. 统一 L：p=0.9、每行 1ms、固定开销 10ms。期望随 L 增长，但吞吐会饱和；
    //    暴力扫描与 plan_uniform 的结果必须一致。
    {
        const RateTable r = flat(4, 7, 0.9);
        const LinearCost cost{10.0, 1.0, 0.0};
        const UniformPlan got = plan_uniform(r, 4, 2, cost);   // S=4 时 L 最大 2（8 行窗口）
        UniformPlan brute;
        double best = -1;
        for (int L = 1; L <= 2; ++L) {
            double e = 0;
            for (const auto& p : r) {
                double run = 1, x = 1;
                for (int j = 0; j < L - 1; ++j) { run *= p[0]; x += run; }
                e += x;
            }
            const double tpm = e / cost.ms(4 * L);
            if (tpm > best) { best = tpm; brute = UniformPlan{L, 4 * L, e, cost.ms(4 * L), tpm}; }
        }
        check(got.length == brute.length, "uniform: the chosen L matches a brute-force scan");
        check(near(got.est_ms, brute.est_ms) && near(got.expected_tokens, brute.expected_tokens),
              "uniform: expected tokens and time match the brute force");
        std::printf("uniform p=.9 S=4: L=%d rows=%d expected=%.2f est=%.1fms %.3f tok/ms\n", got.length, got.rows,
                    got.expected_tokens, got.est_ms, got.tokens_per_ms);
    }
    // 2. 统一 L：接受率极低且每行很贵时，不应投机（L=1）。
    {
        const RateTable r = flat(4, 7, 0.05);
        const UniformPlan got = plan_uniform(r, 4, 2, LinearCost{5.0, 8.0, 0.0});
        check(got.length == 1, "uniform: a low acceptance with expensive rows keeps L=1");
        std::printf("uniform p=.05: L=%d (expected, no speculation)\n", got.length);
    }
    // 3. 接受率越高，统一 L 不应变小（单调性）。
    {
        int prev = 0;
        for (double p : {0.2, 0.5, 0.7, 0.9, 0.99}) {
            const UniformPlan got = plan_uniform(flat(2, 7, p), 2, 4, LinearCost{8.0, 2.0, 0.0});
            check(got.length >= prev, "uniform: L is monotone in the acceptance rate");
            prev = got.length;
            std::printf("uniform p=%.2f: L=%d\n", p, got.length);
        }
    }
    // 4. 逐请求分配：高接受率的序列应拿到更多草稿，且位置顺序必须是前缀。
    {
        RateTable r(3);
        r[0] = std::vector<double>(7, 0.95);  // 高接受
        r[1] = std::vector<double>(7, 0.50);
        r[2] = std::vector<double>(7, 0.05);
        const VarlenPlan got = plan_varlen(r, 8, LinearCost{10.0, 1.0, 0.0});
        check(got.rows == 8, "varlen: the total row budget is used when it pays");
        check(got.length[0] >= got.length[1] && got.length[1] >= got.length[2],
              "varlen: higher acceptance gets at least as many drafts");
        check(got.length[0] >= 2, "varlen: the high-acceptance request drafts at least one token");
        std::printf("varlen rows=%d lengths=%d/%d/%d expected=%.2f %.3f tok/ms\n", got.rows, got.length[0],
                    got.length[1], got.length[2], got.expected_tokens, got.tokens_per_ms);
    }
    // 5. 逐请求分配：预算只有 golden 行时退化为 L=1。
    {
        const VarlenPlan got = plan_varlen(flat(2, 7, 0.99), 2, LinearCost{10.0, 1.0, 0.0});
        check(got.rows == 2 && got.length[0] == 1 && got.length[1] == 1, "varlen: no budget means golden only");
    }
    // 6. 估计器：带离群点的样本应拟合出接近真实的直线（分桶中位数抗尖刺）。
    {
        StepTimeEstimator est(200, 20);
        for (int i = 0; i < 60; ++i) {
            const int rows = 1 + (i % 8);
            double ms = 10.0 + 2.0 * rows;
            if (i % 13 == 0) ms += 50.0;   // 少量离群尖刺
            est.add(rows, ms);
        }
        check(est.ready(), "estimator: enough samples to fit");
        const LinearCost c = est.fit(LinearCost{0.0, 0.0, 0.0});
        check(std::fabs(c.row_ms - 2.0) < 0.15, "estimator: the row slope is recovered despite outliers");
        check(std::fabs(c.baseline_ms - 10.0) < 0.6, "estimator: the baseline is recovered despite outliers");
        std::printf("estimator: baseline=%.2fms row=%.2fms samples=%d\n", c.baseline_ms, c.row_ms, est.samples());
    }
    // 7. 估计器：样本不足时原样返回先验。
    {
        StepTimeEstimator est(200, 20);
        est.add(4, 12.0);
        const LinearCost prior{7.0, 3.0, 0.0};
        const LinearCost c = est.fit(prior);
        check(near(c.baseline_ms, prior.baseline_ms) && near(c.row_ms, prior.row_ms),
              "estimator: too few samples keeps the prior");
    }
    // 8. 接受率跟踪：一直接受会推高各位置，重置回到先验。
    {
        AcceptanceTracker t(0.5, 0.2);
        for (int i = 0; i < 50; ++i) t.observe(4, 4);
        check(t.rate(0) > 0.95 && t.rate(3) > 0.95, "tracker: repeated full acceptance raises every position");
        t.reset(0.7);
        check(near(t.rate(0), 0.7), "tracker: reset restores the prior");
        std::printf("tracker: p0 after full acceptance %.3f, after reset %.3f\n", t.rate(0), 0.7);
    }
    // 9. 实测曲线：插值与外推。rows=3 落在 2..4 之间，外推按末段斜率。
    {
        StepCurve c;
        c.pts = {{1, 7.0}, {2, 8.0}, {4, 10.0}, {8, 14.0}};
        check(near(c.ms(3), 9.0), "curve: interpolation between buckets");
        check(near(c.ms(16), 22.0), "curve: extrapolation uses the last segment's slope");
        std::printf("curve: ms(3)=%.1f ms(16)=%.1f\n", c.ms(3), c.ms(16));
    }
    // 10. 代价形状决定投机是否划算：同样的接受率，次线性曲线选 L=4，线性曲线选 L=1。
    //     这是把 DeepInfer 的 profile 表换成本地拟合直线时最容易丢掉的结论。
    {
        const RateTable r = flat(2, 7, 0.8);
        StepCurve sub;
        sub.pts = {{1, 7.0}, {2, 8.0}, {4, 10.0}, {8, 14.0}};
        const UniformPlan with_curve = plan_uniform(r, 2, 4, sub);
        const UniformPlan with_line = plan_uniform(r, 2, 4, LinearCost{0.0, 5.0, 0.0});
        check(with_curve.length == 4, "curve: a sublinear cost keeps the widest window profitable");
        check(with_line.length == 1, "curve: a linear cost makes speculation a loss");
        std::printf("curve vs line: L=%d vs L=%d (p=0.8, S=2)\n", with_curve.length, with_line.length);
    }
    // 11. 曲线单调化：一个小的污染桶（rows=6 的 51ms）不能把 rows=8 的代价推到它上面。
    //     PAVA 会把两个相邻桶按样本数加权池化；权重大的 8 行桶应该把 6 行桶拉回 ~33ms。
    {
        StepTimeEstimator est(200, 20);
        for (int i = 0; i < 10; ++i) est.add(4, 22.8);
        for (int i = 0; i < 3; ++i) est.add(6, 51.0);
        for (int i = 0; i < 100; ++i) est.add(8, 33.0);
        const StepCurve c = est.curve(LinearCost{12.0, 2.0, 0.0}, 8);
        check(c.pts.size() >= 2, "curve: enough buckets after pooling");
        bool mono = true;
        for (size_t i = 1; i < c.pts.size(); ++i)
            if (c.pts[i].second + 1e-9 < c.pts[i - 1].second) mono = false;
        check(mono, "curve: pooled buckets are monotone");
        check(c.pts.back().second < 40.0, "curve: the large 8-row bucket outweighs the small outlier");
        std::printf("curve PAVA: last=%.1fms buckets=%zu\n", c.pts.back().second, c.pts.size());
    }
    std::printf("varlen_budget tests: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}