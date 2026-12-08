// ============================================================================
// 文件职责：verify_wide_t_test.cpp —— P2「窗口超过 8 行」的 kernel 级一致性测试。
//
// 背景：kVerifyMaxT 以前是 8，而且这个 8 同时被当成「编译期容量」和「运行时上限」。
// P2 把它拆成两件事（容量 32、运行时上限 --max-rows），并把逐 token 展开的 kernel 改成
// 每 kVerifyUnrollT(=8) 个 token 一块。这个测试直接证明改动的核心不变量：
//
//   「宽窗口的每一行，与它单独跑一次窄窗口的结果逐位相同。」
//
// 做法：同一组随机输入，先按 T=8 分块跑（旧路径的窗口大小），再整窗跑 T=16 / 24 / 32（新路径），
// 比较 gate/beta 的**每一位**。任何分块边界错误（漏行、重复、错位）都会让某一行对不上。
// ============================================================================
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void report(const char* what, int ok) {
    std::printf("  %-46s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// 一块设备内存：测试里四处用到，析构即释放
template <typename T>
struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { cudaMalloc((void**) &p, n * sizeof(T)); }
    ~Dev() { if (p != nullptr) cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void put(const std::vector<T>& v) { cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); }
    void get(std::vector<T>& v) const { cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost); }
};

// 跑一次 gdn_ab_multi，返回 gate/beta 的整块输出（T 行）
void run_ab(const float* x, const uint16_t* wa, const uint16_t* wb, const float* dt, const float* ssa,
            float* gate, float* beta, int n, int h_v, int T) {
    strata::kernels::gdn_ab_multi(x, wa, wb, dt, ssa, gate, beta, n, h_v, T, nullptr);
    cudaDeviceSynchronize();
}

}  // namespace

int main() {
    // 真实模型的 GDN 头数与隐藏宽度（与 gdn_parity 一致）
    const int n = 512, h_v = 48;
    const int Tmax = strata::kernels::kVerifyMaxT;

    std::mt19937 rng(20261022u);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> x((size_t) Tmax * n), dt((size_t) h_v), ssa((size_t) h_v);
    for (auto& v : x) v = gauss(rng) * 0.5f;
    for (auto& v : dt) v = gauss(rng) * 0.1f;
    for (auto& v : ssa) v = -std::fabs(gauss(rng));
    // BF16 权重：直接取随机位型（kernel 只把它当两个 bf16 解释，任何位型都合法）
    std::vector<uint16_t> wa((size_t) 2 * h_v * n), wb((size_t) 2 * h_v * n);
    for (auto& v : wa) v = (uint16_t) (rng() & 0xffffu);
    for (auto& v : wb) v = (uint16_t) (rng() & 0xffffu);

    Dev<float> dx((size_t) Tmax * n), ddt((size_t) h_v), dssa((size_t) h_v);
    Dev<uint16_t> dwa(wa.size()), dwb(wb.size());
    Dev<float> dg((size_t) Tmax * h_v), db((size_t) Tmax * h_v);
    dx.put(x);
    ddt.put(dt);
    dssa.put(ssa);
    dwa.put(wa);
    dwb.put(wb);

    // 参考：每个 8 行块单独跑一次（旧路径的窗口大小）
    std::vector<float> g_ref((size_t) Tmax * h_v), b_ref((size_t) Tmax * h_v);
    for (int t0 = 0; t0 < Tmax; t0 += strata::kernels::kVerifyUnrollT) {
        const int tb = std::min(strata::kernels::kVerifyUnrollT, Tmax - t0);
        run_ab(dx.p + (size_t) t0 * n, dwa.p, dwb.p, ddt.p, dssa.p,
               dg.p + (size_t) t0 * h_v, db.p + (size_t) t0 * h_v, n, h_v, tb);
    }
    dg.get(g_ref);
    db.get(b_ref);

    std::printf("verify wide-T parity: n=%d h_v=%d capacity=%d unroll=%d\n", n, h_v, Tmax,
                strata::kernels::kVerifyUnrollT);
    for (int T : {8, 16, 24, Tmax}) {
        if (T > Tmax) continue;
        std::vector<float> g((size_t) Tmax * h_v, 0.0f), b((size_t) Tmax * h_v, 0.0f);
        // 设备缓冲会被上一次运行写脏：先清零，才能断言「窗口之外的行没被动过」
        cudaMemset(dg.p, 0, (size_t) Tmax * h_v * sizeof(float));
        cudaMemset(db.p, 0, (size_t) Tmax * h_v * sizeof(float));
        run_ab(dx.p, dwa.p, dwb.p, ddt.p, dssa.p, dg.p, db.p, n, h_v, T);
        dg.get(g);
        db.get(b);
        const bool gate_ok = std::memcmp(g.data(), g_ref.data(), (size_t) T * h_v * sizeof(float)) == 0;
        const bool beta_ok = std::memcmp(b.data(), b_ref.data(), (size_t) T * h_v * sizeof(float)) == 0;
        // 窗口外的行必须保持 0：驱动永远不读它们，但错写说明分块越界
        bool tail_ok = true;
        for (int t = T; t < Tmax; ++t)
            for (int h = 0; h < h_v; ++h)
                if (g[(size_t) t * h_v + h] != 0.0f || b[(size_t) t * h_v + h] != 0.0f) tail_ok = false;
        char line[128];
        std::snprintf(line, sizeof(line), "T=%d: gate bitwise == 8-row blocks", T);
        report(line, gate_ok);
        std::snprintf(line, sizeof(line), "T=%d: beta bitwise == 8-row blocks", T);
        report(line, beta_ok);
        std::snprintf(line, sizeof(line), "T=%d: rows beyond T untouched", T);
        report(line, tail_ok);
    }

    std::printf("%s (%d failure%s)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail, g_fail == 1 ? "" : "s");
    return g_fail == 0 ? 0 : 1;
}