/* 文件职责：批链验证预算的纯 CPU 实现（不依赖 GPU、模型或集群）。
   对应 DeepInfer 的 DSpark 变长验证与 profile_decode_perf 曲线，形状相同、常数由我们自己的在线样本拟合。 */
// src/spec/varlen_budget.cpp - see include/strata/spec/varlen_budget.hpp.
#include "strata/spec/varlen_budget.hpp"

#include <algorithm>  // std::clamp / std::sort / std::max
#include <functional> // std::function
#include <limits>     // std::numeric_limits

namespace strata::spec {
namespace {

// 统一 L 与逐请求分配的公共实现：代价查询抽成函数，LinearCost 与 StepCurve 都走这里。
using CostFn = std::function<double(int)>;

// 某条序列在长度 length 下的期望提交 token 数（含 golden）：1 + Σ cumprod(p[0..j])。
double expected_tokens(const std::vector<double>& p, int length) {
    double e = 1.0, run = 1.0;
    const int drafts = std::max(0, length - 1);
    for (int j = 0; j < drafts && j < (int) p.size(); ++j) {
        run *= std::clamp(p[(size_t) j], 0.0, 1.0);
        e += run;
    }
    return e;
}

// 中位数（调用方保证非空）。
double median(std::vector<double> v) {
    const size_t n = v.size();
    const size_t m = n / 2;
    std::nth_element(v.begin(), v.begin() + (long) m, v.end());
    const double hi = v[m];
    if (n % 2 == 1) return hi;
    const double lo = *std::max_element(v.begin(), v.begin() + (long) m);
    return 0.5 * (lo + hi);
}

UniformPlan plan_uniform_impl(const RateTable& rates, int total_slots, int max_length, const CostFn& cost_ms) {
    UniformPlan best;
    const int slots = std::max(0, total_slots);
    const int max_l = std::clamp(max_length, 1, K_MAX);
    best.rows = slots;
    best.expected_tokens = (double) rates.size();
    best.est_ms = cost_ms(best.rows);
    best.tokens_per_ms = best.est_ms > 0.0 ? best.expected_tokens / best.est_ms : 0.0;
    for (int L = 1; L <= max_l; ++L) {
        double exp = 0.0;
        for (const auto& p : rates) exp += expected_tokens(p, L);
        UniformPlan cand;
        cand.length = L;
        cand.rows = slots * L;  // padding 槽也占行
        cand.expected_tokens = exp;
        cand.est_ms = cost_ms(cand.rows);
        cand.tokens_per_ms = cand.est_ms > 0.0 ? exp / cand.est_ms : 0.0;
        // 更大 L 只有严格更优才替换（并列取更小 rows）。
        if (cand.tokens_per_ms > best.tokens_per_ms + 1e-12) best = cand;
    }
    return best;
}

VarlenPlan plan_varlen_impl(const RateTable& rates, int max_rows, const CostFn& cost_ms) {
    struct Marginal {
        double value;  // cumprod：验证到该位置的边际接受概率
        int seq;
        int pos;
    };
    std::vector<Marginal> margins;
    const int n = (int) rates.size();
    for (int s = 0; s < n; ++s) {
        double run = 1.0;
        for (int j = 0; j < (int) rates[(size_t) s].size() && j < K_MAX - 1; ++j) {
            run *= std::clamp(rates[(size_t) s][(size_t) j], 0.0, 1.0);
            margins.push_back(Marginal{run, s, j});
        }
    }
    // 降序；同率时按 (seq, pos) 升序，保证前缀顺序稳定。
    std::sort(margins.begin(), margins.end(), [](const Marginal& a, const Marginal& b) {
        if (a.value != b.value) return a.value > b.value;
        if (a.seq != b.seq) return a.seq < b.seq;
        return a.pos < b.pos;
    });
    VarlenPlan best;
    best.length.assign((size_t) n, 1);
    best.rows = n;
    best.expected_tokens = (double) n;  // 每个请求至少提交 golden token
    best.est_ms = cost_ms(best.rows);
    best.tokens_per_ms = best.est_ms > 0.0 ? best.expected_tokens / best.est_ms : 0.0;
    const int cap = std::max(0, max_rows - n);
    std::vector<int> length((size_t) n, 1);
    double run_exp = (double) n;
    int used = 0;
    for (const Marginal& m : margins) {
        if (used >= cap) break;
        if (!(m.value > 0.0)) break;  // 0 边际：加了也不增加期望，只会更慢
        // 同一条序列必须按位置顺序加：要加位置 pos，当前长度必须正好是 pos+1（前面已加）。
        if (length[(size_t) m.seq] != m.pos + 1) continue;
        length[(size_t) m.seq] += 1;
        ++used;
        run_exp += m.value;
        VarlenPlan cand;
        cand.length = length;
        cand.rows = n + used;
        cand.expected_tokens = run_exp;
        cand.est_ms = cost_ms(cand.rows);
        cand.tokens_per_ms = cand.est_ms > 0.0 ? cand.expected_tokens / cand.est_ms : 0.0;
        if (cand.tokens_per_ms > best.tokens_per_ms + 1e-12) best = cand;
    }
    return best;
}

}  // namespace

double StepCurve::ms(int rows) const {
    if (pts.empty()) return 0.0;
    if (rows <= pts.front().first) return pts.front().second;
    for (size_t i = 1; i < pts.size(); ++i) {
        if (rows <= pts[i].first) {
            const double x0 = pts[i - 1].first, x1 = pts[i].first;
            const double y0 = pts[i - 1].second, y1 = pts[i].second;
            if (x1 <= x0) return y1;
            return y0 + (y1 - y0) * ((double) rows - x0) / (x1 - x0);
        }
    }
    // 超出实测范围：按末段斜率外推，斜率钳到非负。
    const size_t n = pts.size();
    if (n < 2) return pts.back().second;
    const double x0 = pts[n - 2].first, x1 = pts[n - 1].first;
    const double y0 = pts[n - 2].second, y1 = pts[n - 1].second;
    const double slope = x1 > x0 ? std::max(0.0, (y1 - y0) / (x1 - x0)) : 0.0;
    return y1 + slope * ((double) rows - x1);
}

StepCurve StepCurve::from_linear(const LinearCost& cost, int max_rows) {
    StepCurve c;
    const int hi = std::max(2, max_rows);
    c.pts.push_back({1, cost.ms(1)});
    c.pts.push_back({hi, cost.ms(hi)});
    return c;
}

StepCurve StepTimeEstimator::curve(const LinearCost& prior, int max_rows) const {
    if (!ready()) return StepCurve::from_linear(prior, max_rows);
    std::map<int, std::vector<double>> buckets;
    for (int i = 0; i < count_; ++i) buckets[ring_[(size_t) i].rows].push_back(ring_[(size_t) i].ms);
    // 每个 rows 两个样本以上才采用该档（单样本档只说明来过一个窗口，噪声太大）。
    struct Block {
        double sum_w = 0.0, sum_y = 0.0;  // 加权和
        double mean() const { return sum_w > 0.0 ? sum_y / sum_w : 0.0; }
    };
    std::vector<int> at;       // 每一块的 rows 上界
    std::vector<Block> blocks; // 池化相邻违背（PAVA）
    for (const auto& [rows, values] : buckets) {
        if (values.size() < 2) continue;
        Block b{(double) values.size(), median(values) * (double) values.size()};
        at.push_back(rows);
        blocks.push_back(b);
        // 单调不降：新区间均值若低于前一块，就把相邻块并起来（按样本数加权）。
        while (blocks.size() >= 2 && blocks[blocks.size() - 2].mean() > blocks.back().mean()) {
            Block merged{blocks[blocks.size() - 2].sum_w + blocks.back().sum_w,
                         blocks[blocks.size() - 2].sum_y + blocks.back().sum_y};
            at[at.size() - 2] = at.back();  // 合并后的块代表它覆盖的最大 rows
            at.pop_back();
            blocks.pop_back();
            blocks.back() = merged;
        }
    }
    if (blocks.size() < 2) return StepCurve::from_linear(prior, max_rows);
    StepCurve c;
    for (size_t i = 0; i < blocks.size(); ++i) c.pts.push_back({at[i], blocks[i].mean()});
    return c;
}

StepTimeEstimator::StepTimeEstimator(int window, int min_samples)
    : ring_((size_t) std::max(1, window)), window_(std::max(1, window)), min_samples_(std::max(2, min_samples)) {}

void StepTimeEstimator::add(int rows, double ms) {
    if (rows <= 0 || !(ms > 0.0)) return;
    ring_[(size_t) next_] = Sample{rows, ms};
    next_ = (next_ + 1) % window_;
    if (count_ < window_) ++count_;
}

bool StepTimeEstimator::ready() const {
    if (count_ < min_samples_) return false;
    int first = -1;
    for (int i = 0; i < count_; ++i) {
        const int r = ring_[(size_t) i].rows;
        if (first < 0) first = r;
        else if (r != first) return true;
    }
    return false;
}

LinearCost StepTimeEstimator::fit(const LinearCost& prior) const {
    if (!ready()) return prior;
    std::map<int, std::vector<double>> buckets;
    for (int i = 0; i < count_; ++i) buckets[ring_[(size_t) i].rows].push_back(ring_[(size_t) i].ms);
    // 每个 rows 取中位数，再对 (rows, median) 做最小二乘；两层中位数抗单点尖刺。
    double sx = 0, sy = 0, sxx = 0, sxy = 0, n = 0;
    for (const auto& [rows, values] : buckets) {
        const double mx = (double) rows, my = median(values);
        sx += mx; sy += my; sxx += mx * mx; sxy += mx * my; n += 1.0;
    }
    const double den = n * sxx - sx * sx;
    if (!(den > 1e-9)) return prior;
    double slope = (n * sxy - sx * sy) / den;
    double intercept = (sy - slope * sx) / n;
    // 斜率负值说明窗口耗时与行数无关（或样本在抖动）：退回先验，别外推出非正耗时。
    if (!(slope >= 0.0)) return prior;
    if (!(intercept >= 0.0)) intercept = 0.0;
    LinearCost out = prior;
    out.baseline_ms = intercept;
    out.row_ms = slope;
    return out;
}

AcceptanceTracker::AcceptanceTracker(double prior, double ema) : ema_(std::clamp(ema, 0.0, 1.0)) {
    p_.fill(std::clamp(prior, 0.0, 1.0));
}

void AcceptanceTracker::reset(double prior) { p_.fill(std::clamp(prior, 0.0, 1.0)); }

void AcceptanceTracker::observe(int accepted, int drafted) {
    if (drafted <= 0) return;
    accepted = std::clamp(accepted, 0, drafted);
    // 位置 0..accepted-1 在其前缀下被接受；位置 accepted（若存在）被拒绝；更后的位置本次没被观测到。
    const int seen = std::min(drafted, accepted + 1);
    for (int i = 0; i < seen; ++i) {
        const double hit = i < accepted ? 1.0 : 0.0;
        double& p = p_[(size_t) std::min(i, K_MAX - 1)];
        p += ema_ * (hit - p);
    }
    // 全部接受时，窗口外的位置按最深处接受率缓慢靠拢（与 Controller::observe 同一处理）。
    if (accepted == drafted && drafted < K_MAX) {
        const double deep = p_[(size_t) (drafted - 1)];
        for (int i = drafted; i < K_MAX; ++i) p_[(size_t) i] += ema_ * (deep - p_[(size_t) i]);
    }
}

double AcceptanceTracker::rate(int pos) const {
    if (pos < 0) return 0.0;
    return p_[(size_t) std::min(pos, K_MAX - 1)];
}

UniformPlan plan_uniform(const RateTable& rates, int total_slots, int max_length, const LinearCost& cost) {
    return plan_uniform_impl(rates, total_slots, max_length, [&cost](int rows) { return cost.ms(rows); });
}

UniformPlan plan_uniform(const RateTable& rates, int total_slots, int max_length, const StepCurve& cost) {
    return plan_uniform_impl(rates, total_slots, max_length, [&cost](int rows) { return cost.ms(rows); });
}

VarlenPlan plan_varlen(const RateTable& rates, int max_rows, const LinearCost& cost) {
    return plan_varlen_impl(rates, max_rows, [&cost](int rows) { return cost.ms(rows); });
}

VarlenPlan plan_varlen(const RateTable& rates, int max_rows, const StepCurve& cost) {
    return plan_varlen_impl(rates, max_rows, [&cost](int rows) { return cost.ms(rows); });
}

}  // namespace strata::spec