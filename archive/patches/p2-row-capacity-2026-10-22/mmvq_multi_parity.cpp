/*
 * 文件职责：验证 native_mmvq 的 multi_exact 契约——多列调用（T 列）的每一列必须与单列调用逐位相同。
 * 对多种量化类型（Q4_0/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS）与多种列宽 T=1..8 做对比；权重用随机字节，
 * 但把每块的 fp16 缩放改写成有限正常值，避免 inf/NaN 使逐位比较失去意义；还包含负向对照：
 * 关闭 multi_exact 后必须在 T>4 处观察到差异，否则说明该类型的比较没有区分能力（测试无功效）。
 * 本文件是测试程序，不参与线上推理路径。
 */
// src/kernels/mmvq_multi_parity.cpp - the multi_exact contract of native_mmvq, tested bitwise.
//
//     build/mmvq_multi_parity
//
// WHY IT EXISTS.  `include/strata/kernels/native_mmvq.hpp` says of `native_mmvq_set_multi_exact`:
//
//     "true (default): the ncols == 1 layout, every column bitwise equal to a single-column call"
//
// and `include/strata/core/verify.hpp` counts "multi-column MMVQ in exact mode" among the reasons the verify window
// produces what greedy decode would, bit for bit.  Nothing tested that sentence: `iq_parity` calls `native_mmvq`
// with two columns and compares against a float64 reference at 2e-2, which cannot see a difference between one
// column and T columns.
//
// WHAT IT COMPARES.  The SAME Q8_1 bytes: one T-column call against T single-column calls, each reading column j
// from the same buffer (the header: "its Q8_1 blocks at j * n_in / 32").  The quantization is shared, so the only
// thing under test is how the columns are laid out.
//
// THE DATA.  The weights are random bytes, except each block's fp16 scales (`d`, and `dmin` where the format has
// one), which are rewritten as normal fp16 values in +-[2^-10, 2^-5): random bytes there would put inf and NaN in
// the outputs, and on the GPU every NaN comes out as the same canonical bit pattern, so a NaN output compares equal
// whatever operations produced it and proves nothing.  With finite scales and finite normal activations (the
// precondition the header puts on the input) every output is finite, and a non-finite one fails the test.
//
// THE NEGATIVE CONTROL.  The same comparison with `multi_exact` off must find differences, or the test has no power
// and its pass means nothing.  Where it has power depends on T: in `native_mmvq.cu` the generic layout uses
// `NW = NCOLS <= 4 ? 4 : 2` warps, and with `WARPS = 4` and `BPI = F::BPI * NW / WARPS` it coincides with the
// exact layout at T <= 4.  So the control is ASSERTED on T > 4 for every case, and at T <= 4 its silence is
// reported as that coincidence rather than skipped.  The control needs a row long enough for the two layouts to
// group blocks differently: IQ4_XS takes 16 blocks per iteration with 4 warps and 8 with 2, so at n_in = 2048 (8
// blocks of 256) each thread holds at most one block in both layouts and they coincide; its case uses n_in = 4096.
#include "strata/kernels/iq_kernels.hpp"    // IQ 类型支持性查询
#include "strata/kernels/native_mmvq.hpp"   // native_mmvq 接口与 multi_exact 开关

#include <cuda_runtime.h>  // CUDA 运行时

#include <cmath>      // std::isfinite
#include <cstdint>    // uint8_t/uint16_t/uint32_t
#include <cstdio>     // 标准输入输出
#include <cstring>    // std::memcpy
#include <random>     // 随机数
#include <vector>     // std::vector

namespace {  // 匿名命名空间（仅本文件可见）

// 单个测试用例的量化格式描述
struct Case {  // 结构体定义开始
    const char* name;   // 类型名称
    // 稳定的 GGML 类型 id（取自 native_mmvq.hpp 中的类型列表）
    int type;          // stable GGML type id, from the list in native_mmvq.hpp
    int n_in;           // 输入维（每行权重元素数）
    int n_out;          // 输出维（行数）
    int block_elems;   // elements per weight block；每个权重块的元素数
    int block_bytes;    // 每个权重块的字节数（不含缩放时为块结构大小）
    // 块内 fp16 缩放字段的字节偏移（对应 native_mmvq.cu 的块结构）；-1 表示该格式无此字段
    int scale_at[2];   // byte offsets of the block's fp16 scales in native_mmvq.cu's block structs; -1 = none
};  // 结构体定义结束

// the types a head or a projection can have in this model
// 本模型中 head 或投影层可能出现的量化类型
const Case CASES[] = {  // 局部常量声明
    {"Q4_0", 2, 2048, 512, 32, 18, {0, -1}},          // Q40Block: half d
    {"Q8_0", 8, 2048, 512, 32, 34, {0, -1}},          // Q80Block: half d
    {"Q4_K", 12, 2048, 512, 256, 144, {0, 2}},        // Q4KBlock: half2 dm
    {"Q5_K", 13, 2048, 512, 256, 176, {0, 2}},        // Q5KBlock: half2 dm
    {"Q6_K", 14, 2048, 512, 256, 210, {208, -1}},     // Q6KBlock: half d after ql, qh, scales
    {"IQ4_XS", 23, 4096, 512, 256, 136, {0, -1}},     // IQ4XSBlock: half d; n_in 4096, see THE NEGATIVE CONTROL
    {"Q5_K wide", 13, 4096, 2048, 256, 176, {0, 2}},  // Q5_K 宽输入矩阵用例
};  // 代码块结束

// a normal fp16 in +-[2^-10, 2^-5): exponent field 5..9 (bias 15), any mantissa, either sign
// 生成一个有限正常的 fp16 位模式：指数域 5..9（偏置 15），尾数任意，符号随机
uint16_t sane_half(std::mt19937& rng) {  // 局部变量声明
    const uint32_t r = rng();  // 取一个随机 32 位值
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));  // 拼出符号/指数/尾数
}  // 函数体结束

// T = 4 is the last width where the two layouts coincide, T = 5 the first where they differ
// 列宽扫描列表；T=4 是两种布局仍重合的最后宽度，T=5 起开始产生差异
// P2：加入 12/16/24 三个超过 MAX_NCOLS(=8) 的宽度——native_mmvq 会把它们按 8 列切块递归，
// 这里验证「切块后的结果与逐列单独调用逐位相同」，即宽窗口不丢行、不串列。
const int WIDTHS[] = {1, 2, 3, 4, 5, 6, 8, 12, 16, 24};  // 局部常量声明
constexpr int COINCIDE_MAX_T = 4;  // 布局重合的最大 T

// 检查 CUDA 调用；失败打印并返回 false
bool ck(cudaError_t e, const char* what) {  // 函数体开始
    if (e == cudaSuccess) return true;  // 成功
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));  // 打印错误
    return false;  // 返回失败
}  // 函数体结束

// Returns the number of outputs that differ bit for bit; counts the non-finite outputs and the differences on
// outputs that are finite in both paths.
// 对一个用例与列宽 T 执行比较：返回逐位不同的输出个数；同时统计非有限输出与两条路径均有限时的差异数
long long compare(const Case& c, int T, cudaStream_t s, long long& nonfinite, long long& diff_finite, bool& ran) {  // 局部变量声明
    ran = false;  // 默认未执行
    if (!strata::kernels::native_mmvq_supported(c.type)) return -1;  // 不支持的量化类型直接跳过

    const std::size_t wbytes = strata::kernels::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);  // 权重总字节数
    // 单列 Q8_1 的字节数
    const std::size_t qcol = strata::kernels::native_q8_1_bytes(c.n_in, 1);   // Q8_1 bytes of ONE column
    const std::size_t qall = strata::kernels::native_q8_1_bytes(c.n_in, T);   // T 列 Q8_1 字节数
    if (qall != qcol * (std::size_t) T) {  // 前提：T 列在内存中连续排列
        std::printf("%-12s T=%d: the Q8_1 bytes of T columns (%zu) are not T times those of one (%zu): the test "  // 打印诊断/结果信息
                    "assumes contiguous columns and they are not\n", c.name, T, qall, qcol);  // 续上一语句
        return -1;  // 不满足则跳过
    }  // if 分支结束

    std::mt19937 rng(1234u + (unsigned) c.type * 97u + (unsigned) T);  // 每个用例/T 独立且确定的种子
    std::vector<uint8_t> w(wbytes);  // 随机权重字节
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);  // 逐字节随机填充
    const std::size_t n_blocks = (std::size_t) c.n_out * (std::size_t) (c.n_in / c.block_elems);  // 权重块总数
    if (n_blocks * (std::size_t) c.block_bytes != wbytes) {  // 检查块布局与 native_mmvq 的期望一致
        std::printf("%-12s T=%d: %zu blocks of %d bytes are not the %zu weight bytes native_mmvq expects\n", c.name,  // 打印诊断/结果信息
                    T, n_blocks, c.block_bytes, wbytes);  // 续上一语句
        return -1;  // 不一致则跳过
    }  // if 分支结束
    // 把每个块的 fp16 缩放域改写为有限正常值，避免 inf/NaN
    for (std::size_t k = 0; k < n_blocks; ++k)  // 逐权重块遍历
        for (int at : c.scale_at)  // 遍历该格式的缩放字段偏移
            if (at >= 0) {  // 该格式存在此缩放字段
                const uint16_t h = sane_half(rng);  // 有限正常 fp16
                std::memcpy(&w[k * (std::size_t) c.block_bytes + (std::size_t) at], &h, 2);  // 覆写缩放字节
            }  // if 分支结束
    std::vector<float> x((std::size_t) T * c.n_in);  // T 条激活向量
    std::normal_distribution<float> nd(0.f, 1.f);    // 标准正态分布
    for (auto& v : x) v = nd(rng);                   // 随机激活

    void* dw = nullptr;      // 设备端权重
    void* xq = nullptr;      // 设备端 Q8_1 激活
    float* dx = nullptr;     // 设备端浮点激活（用于量化）
    float* dmulti = nullptr; // 多列调用输出
    float* dsingle = nullptr; // 单列调用输出
    const std::size_t ybytes = (std::size_t) T * c.n_out * 4;  // 输出字节数
    // 依次分配所有显存，任一失败则跳过
    if (!ck(cudaMalloc(&dw, wbytes), "malloc w") || !ck(cudaMalloc(&xq, qall), "malloc xq") ||  // CUDA 调用或分配失败
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc x") || !ck(cudaMalloc(&dmulti, ybytes), "malloc multi") ||  // 续上一语句
        !ck(cudaMalloc(&dsingle, ybytes), "malloc single"))  // 续上一语句
        return -1;  // 返回结果
    // 拷贝权重与激活到设备
    if (!ck(cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice), "copy w") ||  // CUDA 调用或分配失败
        !ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x"))  // 续上一语句
        return -1;  // 返回结果

    // ONE quantization, shared by both paths: the quantization is not under test
    // 只做一次量化，两条路径共用同一份 Q8_1 字节：量化本身不在测试范围内
    strata::kernels::quantize_q8_1_rows(dx, T, c.n_in, xq, s);  // 调用 kernel 库接口
    if (!ck(cudaStreamSynchronize(s), "quantize")) return -1;  // 等量化完成

    try {  // 捕获 kernel 抛出的异常
        strata::kernels::native_mmvq(c.type, dw, xq, dmulti, c.n_in, c.n_out, T, s);  // 一次 T 列调用
        // 再逐列做 T 次单列调用，每次指向第 j 列的 Q8_1 数据
        for (int j = 0; j < T; ++j)  // 逐列遍历
            strata::kernels::native_mmvq(c.type, dw, (const uint8_t*) xq + (std::size_t) j * qcol,  // 调用 kernel 库接口
                                         dsingle + (std::size_t) j * c.n_out, c.n_in, c.n_out, 1, s);  // 续上一语句
    } catch (const std::exception& e) {  // kernel 对不支持情形抛异常
        std::printf("%-12s T=%d: %s\n", c.name, T, e.what());  // 打印诊断/结果信息
        return -1;  // 返回结果
    }  // catch 块结束
    if (!ck(cudaStreamSynchronize(s), "mmvq")) return -1;  // 等待两个调用完成

    std::vector<uint32_t> a((std::size_t) T * c.n_out), b(a.size());  // 以 uint32 保存输出位模式
    // 取回多列与单列结果
    if (!ck(cudaMemcpy(a.data(), dmulti, ybytes, cudaMemcpyDeviceToHost), "read multi") ||  // CUDA 调用或分配失败
        !ck(cudaMemcpy(b.data(), dsingle, ybytes, cudaMemcpyDeviceToHost), "read single"))  // 续上一语句
        return -1;  // 返回结果

    long long diff = 0;         // 位模式不同的输出数
    nonfinite = 0;              // 非有限输出数
    diff_finite = 0;            // 两侧都有限但位模式不同的输出数
    for (std::size_t i = 0; i < a.size(); ++i) {  // 逐输出元素遍历
        float fa, fb;                          // 以 float 解释位模式
        std::memcpy(&fa, &a[i], 4);            // 多列结果
        std::memcpy(&fb, &b[i], 4);            // 单列结果
        const bool both_finite = std::isfinite(fa) && std::isfinite(fb);  // 两侧是否都有限
        if (!both_finite) ++nonfinite;         // 统计非有限
        if (a[i] != b[i]) {                    // 逐位比较
            ++diff;                            // 统计差异
            if (both_finite) ++diff_finite;    // 只统计有意义的差异
        }  // if 分支结束
    }  // for 循环结束
    cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(dmulti); cudaFree(dsingle);  // 释放显存
    ran = true;  // 标记已执行
    return diff;  // 返回逐位差异数
}  // 函数体结束

// 全局汇总统计
struct Totals {  // 结构体定义开始
    // 所有列宽的累计：比较数、逐位差异数、有限差异数、非有限数
    long long checked = 0, diff = 0, diff_finite = 0, nonfinite = 0;   // all widths
    // 仅统计 T>4（两种布局不同）时的有限差异数
    long long diff_finite_wide = 0;                                     // T > COINCIDE_MAX_T only
    // 负向对照在任何 T>4 都没找到差异的用例数（说明该用例无功效）
    int powerless_cases = 0;   // cases where the control found no difference at any T > COINCIDE_MAX_T
};  // 结构体定义结束

// 扫描全部用例与列宽；exact 指定 multi_exact 开关状态
int sweep(bool exact, cudaStream_t s, Totals& t) {  // 局部变量声明
    strata::kernels::native_mmvq_set_multi_exact(exact);  // 设置开关
    if (strata::kernels::native_mmvq_multi_exact() != exact) {  // 读回校验
        std::printf("native_mmvq_multi_exact() does not reflect what was set\n");  // 打印诊断/结果信息
        return 1;  // 读回不一致算失败
    }  // if 分支结束
    std::printf("\n=== multi_exact %s ===\n", exact ? "ON (the default)" : "off (negative control)");  // 打印模式
    std::printf("%-12s %3s %10s %10s %14s %10s\n", "type", "T", "outputs", "bits diff", "finite diff", "nonfinite");  // 表头
    int bad = 0;  // 本模式下的失败用例数
    for (const Case& c : CASES) {  // 遍历全部量化用例
        long long case_wide = 0;  // 本用例在 T>4 时的有限差异数
        for (int T : WIDTHS) {  // 遍历所有列宽
            long long nf = 0, dfin = 0;  // 非有限数、有限差异数
            bool ran = false;            // 是否实际执行
            const long long diff = compare(c, T, s, nf, dfin, ran);  // 执行比较
            if (!ran) { ++bad; continue; }  // 未执行算失败
            const long long n = (long long) T * c.n_out;  // 本组合比较的输出数
            t.checked += n;        // 累计比较数
            t.diff += diff;        // 累计差异
            t.diff_finite += dfin; // 累计有限差异
            t.nonfinite += nf;     // 累计非有限
            if (T > COINCIDE_MAX_T) { t.diff_finite_wide += dfin; case_wide += dfin; }  // 统计宽列差异
            const char* verdict;   // 判定字符串
            if (exact) verdict = diff == 0 ? "ok" : "FAIL";  // 精确模式要求零差异
            else if (dfin > 0) verdict = "control sees it";  // 负向对照看到差异
            else verdict = T <= COINCIDE_MAX_T ? "layouts coincide here (NW = 4)" : "no power at this T";  // 布局重合或无功效
            std::printf("%-12s %3d %10lld %10lld %14lld %10lld  %s\n", c.name, T, n, diff, dfin, nf, verdict);  // 打印行
            if (exact && diff != 0) ++bad;  // 精确模式下有差异算失败
        }  // for 循环结束
        if (!exact && case_wide == 0) ++t.powerless_cases;  // 负向对照在 T>4 也没差异 => 无功效
    }  // for 循环结束
    return bad;  // 返回失败数
}  // 函数体结束

}  // namespace

// 测试入口：先跑 multi_exact=on，再跑 off 作为负向对照
int main() {  // 测试入口函数体
    cudaStream_t s;  // CUDA 流
    if (!ck(cudaStreamCreate(&s), "stream create")) return 1;  // 创建流

    Totals on, off;                           // 两种模式的统计
    const int bad = sweep(true, s, on);       // 精确模式扫描
    const int bad_off = sweep(false, s, off); // 负向对照扫描
    // 恢复默认值（精确多列布局）
    strata::kernels::native_mmvq_set_multi_exact(true);   // back to the default

    std::printf("\nmulti_exact on:   %lld outputs compared, %lld differ bitwise, %lld non-finite\n",  // 打印诊断/结果信息
                on.checked, on.diff, on.nonfinite);  // 打印精确模式汇总
    std::printf("multi_exact off:  %lld outputs compared, %lld differ bitwise (%lld on finite outputs, %lld at T > %d)\n",  // 打印诊断/结果信息
                off.checked, off.diff, off.diff_finite, off.diff_finite_wide, COINCIDE_MAX_T);  // 打印对照汇总

    if (on.nonfinite != 0 || off.nonfinite != 0) {  // 出现非有限输出则测试无意义
        std::printf("\nmmvq_multi_parity: FAILED. %lld non-finite outputs from finite scales and activations: the "  // 打印诊断/结果信息
                    "bit comparison is only meaningful on finite outputs.\n", on.nonfinite + off.nonfinite);  // 续上一语句
        return 1;  // 返回结果
    }  // if 分支结束
    if (bad != 0 || bad_off != 0) {  // 精确模式有差异或对照未执行
        std::printf("\nmmvq_multi_parity: FAILED. %d case(s) with multi_exact on differ from single-column calls "  // 打印诊断/结果信息
                    "or did not run, %d case(s) did not run with it off. If they differ, the sentence in "  // 续上一语句
                    "native_mmvq.hpp does not hold, and neither does the bit-exactness verify.hpp claims.\n",  // 续上一语句
                    bad, bad_off);  // 续上一语句
        return 1;  // 返回结果
    }  // if 分支结束
    // THE NEGATIVE CONTROL, asserted where it can see something: past T = 4 the generic layout is a different one,
    // so if it still finds no difference the comparison cannot tell the layouts apart and the pass proves nothing.
    // 负向对照必须在 T>4 处看到差异，否则说明比较没有区分能力，通过也不足为证
    if (off.powerless_cases != 0) {  // 负向对照无功效
        std::printf("\nmmvq_multi_parity: FAILED (no power). In %d case(s) no output differs with multi_exact off at "  // 打印诊断/结果信息
                    "any T > %d, where the generic layout is not the exact one: for those cases this comparison "  // 续上一语句
                    "cannot tell the two layouts apart, so their pass above proves nothing.\n", off.powerless_cases,  // 续上一语句
                    COINCIDE_MAX_T);  // 续上一语句
        return 1;  // 返回结果
    }  // if 分支结束
    std::printf("\nmmvq_multi_parity: ok. With multi_exact on every column is bitwise equal to a single-column "  // 打印诊断/结果信息
                "call; with it off the control finds differences at T > %d in every case, so the comparison has "  // 续上一语句
                "power.\n",  // 续上一语句
                COINCIDE_MAX_T);  // 续上一语句
    return 0;  // 全部通过
}  // 函数体结束
