# SSEStraBed 引擎代码知识库 · 与后续改造方案

> 建立日期：2026-10-21（北京时间）
> 目的：**这是后续慢慢改代码的地基**。第一部分把引擎读通（带精确 `文件:行`），
> 第二部分把实测账算平、指出瓶颈在哪几行，第三部分给出分阶段改造方案与验收口径。
>
> 代码版本：`ssebed 0.1.38 build 5`（`SSEStraBed/`，8177 行的 `generate.cpp` 为主入口）
> 关联文档：`docs/plans/PREFILL-CONCURRENCY-PLAN-2026-10-21.md`（prefill 并发专题）、
> `docs/reports/PREFILL-CONCURRENCY-STUDY-2026-10-21.md`、`book/09-prefill-最大的瓶颈.md`
>
> 阅读约定：本文所有结论都来自**读源码 + 读运行日志**，凡未核实的一律标「待核实」。
> 行号对应上面这个版本，改代码后行号会漂。

---

## 目录

- 第一部分 代码知识库
  - 1. 系统全景与进程边界
  - 2. 权重的物理布局：每 token 到底读多少字节
  - 3. 代码地图（目录 / 文件 / 函数索引）
  - 4. 启动序列：谁在什么时候分配了什么
  - 5. serve 文本协议
  - 6. decode 主路径（逐行）
  - 7. prefill 主路径（逐行）
  - 8. 专家三级调度：VRAM / PCIe / CPU
  - 9. MTP 投机解码
  - 10. server.py（Python 侧）
  - 11. 硬上限：为什么到处是 8 和 16
- 第二部分 实测与归因
  - 12. 本次采集的实测数据
  - 13. 把账算平：时间都去哪了
  - 14. 并发退化的四个代码原因
- 第三部分 改造方案
  - 15. M0 零代码开关实验（先做，只需 lane A 重启）
  - 16. M1 命中率与快档扩容
  - 17. M2 去掉每层主机屏障
  - 18. M3 decode 与 prefill 同窗
  - 19. M4 行预算扩容（8 → 16/32）
  - 20. 验收指标与实验协议
  - 21. 旋钮与开关总表
  - 22. 速查：关键 `文件:行`
  - 23. 改代码的工作流（switch-engine dev 流程）
  - 24. 下一步（按顺序）

---

# 第一部分 代码知识库

## 1. 系统全景与进程边界

```
公网 https://ai.ssemarket.cn
   │
   ▼
rag-proxy (:8080，Python，rag-proxy/rag_proxy.py)
   │  按模型名钉死路由：qwen3.8-flash-fast → 8091；qwen3.8-flash → 8092
   ├──► lane A (:8091, GPU0, 快道)  Strata/serve/server.py  ──stdio──► ssebed（引擎）
   └──► lane B (:8092, GPU1, 普道)  Strata/serve/server.py  ──stdio──► ssebed（引擎）
```

- **一个 lane = 两个进程**：`server.py`（HTTP/OpenAI 兼容层）+ `ssebed`（C++ 引擎，`--serve` 文本协议）。
- 两者用**行协议**通过管道说话，命令是 `GEN/BGEN/BADM/BT/BDONE/BSTOP/BCHAIN`。
- 引擎是**单线程主循环**（`generate.cpp:6075` 的 `for (;;)`）：读一行、处理一行、再回来。**没有工作线程池做调度**。
- supervisor 拉起，日志 UTC：`~/deploy/logs/strata-{a,b}.out.log`。

**关键含义**：引擎侧所有"并发"都是**同一线程里时间片轮转**，不是真并行。任何一次阻塞调用（`sp.run`、`cudaStreamSynchronize`）都会让整条 lane 停住。

---

## 2. 权重的物理布局：每 token 到底读多少字节

### 2.1 文件

| 文件 | 大小 | 内容 |
|---|---|---|
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 47,039,860,096 B（43.8 GiB） | 稠密层 + 专家 |
| `...-00002-of-00002.gguf`（`--ple-gguf`） | 28,800,138,432 B（26.8 GiB） | **单个张量** `per_layer_token_embd.weight`（160 × 320,001,536）＝ 28.8 GB 查找表 |
| `Strata-data/packs/iq3_xxs/` | dense.bin 1.43 GiB + index.txt + native_experts.txt | 专家索引、格式、blob 偏移 |

**总权重 75.84 GB**。其中 28.8 GB 是 PLE 查找表，按行取，**不进每 token 的带宽账**。

### 2.2 模型几何（从 GGUF 元数据核实）

| 项 | 值 |
|---|---|
| 层数 | 48 = **36 层 SSM/GDN（线性注意力）+ 12 层 QSA（全注意力）** |
| 专家 | 512 个，top-10，专家 FF 640 |
| shared expert | FF 640（每层都有） |
| n_embd | 2560 |
| 上下文 | 262144；头 24，KV 头 2，head_dim 128 |
| indexer | 4 头（QSA 的稀疏检索） |

### 2.3 带宽账（这是所有速度讨论的基准）

| 张量类别 | 总量 |
|---|---|
| 专家（512×48） | 49.99 GB |
| 注意力（QSA） | 1.544 GB |
| hyper-connections | 1.270 GB |
| SSM/GDN | 0.418 GB |
| shared expert | 0.125 GB |
| indexer | 0.039 GB |
| emb / output | 29.523 GB（含上面 28.8 GB 的 PLE 表） |

**每生成 1 个 token 需要读的字节数**：

```
稠密部分（每层必读）            ≈ 3.0 GB
专家部分：10/512 × 49.99 GB     ≈ 0.98 GB
──────────────────────────────────────
合计                            ≈ 3.9 GB / token
```

RTX 4090 D 显存带宽 **1008 GB/s**：

```
3.9 GB ÷ 1008 GB/s ≈ 3.9 ms/token → 理论上限 ≈ 256 tok/s
```

**这是单流上限。** 现在实测 65–117 tok/s（命中率 75%–98%），差距来自下面第 2.4 节。

### 2.4 漏掉的专家走 PCIe，这一步才是斜率

专家命中 VRAM 时从显存读（快）；未命中时 blob 要从**锁页主机内存经 PCIe** 搬进显存：

- blob 大小 ≈ **1.87 MB/专家**（`native_experts.txt` 第 5 列）
- PCIe Gen4 x16 实测 ≈ **26–28 GB/s**（引擎启动时自测，`generate.cpp:2073` 打印 `PCIe probe: 22.6 GB/s → pcie_frac 0.55`）

实测斜率：**命中率每降 1pp，每 token 多 ~0.3 ms ≈ 30 GB/s 的等效带宽损失**。
（`--pcie-frac` 的默认 0.55 就是按这条链路算的，见 `pcie_frac_for_gbps`，`generate.cpp:1244`。）

---

## 3. 代码地图

### 3.1 目录

```
src/
├── artifact/     产物/二进制校验
├── core/         会话状态、层、专家缓存、专家来源、verifier（窗口）、MTP
├── kernels/      CUDA 与 CPU kernel（cpu/ 是 AVX2 专家池）
├── ngram/        n-gram 行号（PLE）
├── plan/         专家布局与计划
├── platform/     平台适配（线程亲和、cgroup 内存）
├── prefill/      预填充：chunk、流式专家、融合 MoE
└── program/      generate.cpp（主程序）、serve 循环
```

### 3.2 主要文件与规模

| 文件 | 行数 | 职责 |
|---|---|---|
| `src/program/generate.cpp` | 8177 | **主入口**：参数、权重装载、专家缓存、serve 循环、batch/chain 窗口、prefill 调用 |
| `src/core/expert_source.cpp` | 4801 | 专家来源（pack/GGUF）、锁页 arena、**每层计划（VRAM/PCIe/CPU 三分）**、预取、RouterLookahead |
| `src/kernels/cuda/iq_kernels.cu` | 3092 | 量化 GEMV/GEMM |
| `src/kernels/cuda/native_mmvq.cu` | 2900 | 原生 MMVQ |
| `src/prefill/prefill.cpp` | 2721 | **prefill 主实现**：chunk 循环、层循环、PLE、MoE |
| `src/core/layer.cpp` | 2414 | 单层前向（GDN / QSA） |
| `src/kernels/cuda/s2_expert_grouped.cu` | 2194 | 专家分组 kernel（`GMAX=8`） |
| `src/kernels/cuda/fused_gr.cu` | 2156 | 融合 GEMM 路径 |
| `src/core/verify.cpp` | 2001 | **验证窗口**：录 CUDA Graph、门铃、commit |
| `src/core/mtp.cpp` | 1215 | MTP 草稿层 |
| `src/core/expert_cache.cpp` | 849 | 显存专家缓存（槽位、admit、fill） |
| `src/kernels/cpu/pool.cpp` | 1461 | **CPU 专家线程池**（AVX2） |
| `Strata/serve/server.py` | 3459 | HTTP 层、槽位管理、控制线锁 |

### 3.3 `generate.cpp` 九段阅读地图（源码自带，`:1247-1258`）

1. 命令行解析 + 校验（→ ~1960）
2. rope 配置 + 模型几何（~2070）
3. 权重装载：arena、native 稠密投影、PLE（~2400）
4. 多卡切分（~2810）
5. CUDA0 会话、批槽、MTP 草稿（~2870）
6. 专家来源 + CPU 池 + 显存专家缓存 + profile 预填（~3360）
7. 会话捕获、CUDA Graph 录制（~3700+）
8. **生成主体：serve 循环（~6075）**
9. 统计输出、profile 回存

---

## 4. 启动序列（从日志能看到的分配）

摘自 `~/Strata/strata-iq3_xxs-a.log` 启动段（lane A 参数）：

| 分配 | 数字 | 出处 |
|---|---|---|
| 显存专家缓存 | **6434 槽 / 10.42 GiB**，共 24576 个候选 (层,专家) 对 | `expert cache 6434 slots, 10.42 GiB` |
| 主机锁页专家 arena | **39.97 GiB**（全量专家） | `expert arena` |
| PCIe 实测 | **22.6 GB/s → pcie_frac 0.55** | `PCIe probe` |
| KV | 每个 QSA 层 **32768 / 262144** cell 在显存，其余在 **3.09 GiB 锁页 RAM** | `KV streaming` |
| batch 会话 | 4 × 0.95 GiB | `--batch 4` |
| MTP 草稿 | 921 MiB | `--mtp rt` |
| prompt 借用槽 | 2845 槽（4.56 GiB） | 仅多 stage 时真正生效 |
| 剩余显存 | 1182 MiB | |

**注意 `--expert-cache auto` 是动态的**：显存空闲不同，槽数会在 4801–6434 之间变。槽数直接决定命中率，
而命中率直接决定每 token 时间（0.3 ms/pp）。

---

## 5. serve 文本协议

引擎从 stdin 读行，向 stdout 写行（`server.py` 逐行解析）。

| 命令 | 方向 | 语义 |
|---|---|---|
| `GEN max_new <sampling> <tokens...>` | py→C++ | 单发：独占生成（最快路径，有 draft） |
| `BGEN <slot> <max_new> ... <tokens...>` | py→C++ | 批槽：读 prompt 并准入到槽 |
| `BADM <slot> <1\|0>` | C++→py | 准入结果（1 = 继续在批窗口里跑） |
| `BT ...` / `BDONE` | C++→py | 槽的逐 token 输出 / 完成 |
| `BSTOP <slot>` | py→C++ | 停止某个槽 |
| `BCHAIN <slot> <L> <tok...>` | 双向 | 对某槽单独跑一个链式窗口 |

处理点：`BSTOP` `:6088`、`BCHAIN` `:6096`、`BGEN` `:6142`、`BADM` `:7175/7218`。

**重要**：主循环只有在**没有输入行**时才跑窗口（`generate.cpp:6077-6079`）：
```cpp
if (!try_next_line(line)) {
    if (!(o.batch_mtp ? chain_step() : (piped ? pump(true) : batch_step()))) return 1;
    continue;
}
```
所以"读一行并处理"和"跑一个解码窗口"是**互斥**的。BGEN 的处理里会同步读完整段 prompt（`sp.run`），
这段时间整个引擎不能跑任何解码窗口——**除了显式的让出点**（见 §7.1）。

---

## 6. decode 主路径（逐行）

### 6.1 批槽 `BSlot`

`generate.cpp:5592-5605`
```cpp
struct BSlot {
    bool active, stop;
    int32_t x;        // 下一个窗口要喂的 token（还没进状态）
    int64_t p;        // 位置
    int64_t produced, max_new;
    int32_t drafts[kVerifyMaxT]; int n_drafts; int row_base;
    bool sampled;     // 采样器非贪心 → 链式窗口让它退回老路径
};
```
- 槽数 = `--batch N`，**硬上限 `kVerifyMaxT = 8`**（校验：`generate.cpp:2959-2962`）。
- `sl.sampled = !req_sp.greedy`（`:7192`），`req_sp.greedy = temperature <= 0`（`:6725`）。

### 6.2 两条窗口路径

| 路径 | 入口 | 何时用 |
|---|---|---|
| `batch_step()` | `:5649` | 逐 token 窗口，每槽 1 行（**无投机**） |
| `chain_step()` | `:5769` | 链式窗口（MTP 投机），每槽 L 行 |

主循环选择：`o.batch_mtp ? chain_step() : batch_step()`（`:6078`）。

### 6.3 `chain_step`：行预算的除法在这里

`generate.cpp:5769-5845`
```cpp
int hi = -1;
for (int b = 0; b < (int) bs.size(); ++b) if (bs[b].active) hi = b;
const int S = hi + 1;                                  // 活跃槽数（含空洞）
const int L_max = std::min(chain_rows_per_slot,
                           std::max(1, (int) kVerifyMaxT / S));   // :5781  ★ 8 / S
...
for (int k = 0; k < S; ++k) {
    const BSlot& sl = bs[k];
    if (sl.active && sl.sampled) return one_token();    // :5823  ★ 一个采样槽拖垮全组
}
...
ver.run_slots_chain(0, S, L, tok, pos, win_pool_fn, win_pool_user, out_rows, err);  // :5842
```
- `chain_rows_per_slot = min(mtp_max_t, spec)`（`:4904`），生产 `--spec 4` → 4。
- 所以 **S=1 → L=4；S=2 → L=4（8/2=4）；S=3 → L=2；S=4 → L=2**。
- `L_max` 还被 `generate.cpp:4906` 的 `min(batch*spec, kVerifyMaxT)` 二次夹住。

**这是并发退化的第一因**：并发 4 路时每请求只剩 2 行投机额度，而单路有 4 行。

### 6.4 `run_slots_chain`：门铃握手

`src/core/verify.cpp:1755-1827`
```cpp
const int64_t R = (int64_t) S * L;
stage_batch_rows(base, S, L, tokens, pos, err);              // 填行参数（token/位置）
cudaGraphLaunch(exec_bm_[bm_key(base,S,L)], cs_);            // 整张 48 层的图，一次 launch
const int64_t steps = le_ - lb_;                             // = 48
for (int64_t k = 0; k < steps; ++k) {
    const uint32_t want = (uint32_t)(k + 1);
    while (*seq < want) { _mm_pause(); ... }                 // ★ 主机自旋等 GPU 到达第 k 层门铃
    set_plan_slot(0);
    if (pool != nullptr) pool(user, h_x_, h_ids_, (int) R, ss_->k, h_ymiss_, l);   // :1797 ★ 全部 R 行交给 CPU 池
    ...
    *flag = want;                                            // :1811 ★ 放行 GPU
    ms_wait += ...; ms_pool += ...;
}
```
**语义**：GPU 跑到第 k 层的专家处，把 `*seq` 抬到 k+1，停在 `wait_flag_ge_kernel<<<1,1>>>`；
主机看到后，**同步地**把这一层所有未命中的专家用 CPU 池算完，再抬 `*flag` 放行。

⇒ **每层一次主机↔GPU 往返**，48 层 = 48 次。**主机不快，GPU 就空转**。
实测这条通道的代价见 §13：GPU 在等主机上花掉窗口时间的 23%，主机在 CPU 专家上花掉 76%。

### 6.5 一个窗口里 48 层怎么排（`record_window`）

`src/core/verify.cpp:411` 起，整张图**捕获一次、反复 launch**（`capture_batch` `:1505`）。
层内结构（`:828-905` 的 `post(l, grp)`）：

```
等 plan flag → grouped(VRAM 命中专家, 0)          ← 显存里的专家，GPU 直接算
            → 等 PCIe flag → 可选 fetch_blobs 暂存
            → grouped(PCIe 专家, p_counts+2, kPcieGroupRows)
            → 等 CPU flag → copy_rows_from_mapped  ← CPU 算完的结果拷回来
            → moe_hit_add / combine
```
软件流水：先 `for (grp) pre(lb_, grp)`，再
```cpp
for (l) for (grp) { post(l, grp); if (l+1 < le_) pre(l+1, grp); }
```
即 GPU 的下一层 `pre` 在本层 `post` 之后立刻入队——**但顺序流里的依赖没有断**，
所以"下一层的 GPU 计算"并不能真正盖住"本层等 CPU 专家"的时间。

`profile_report()`（`verify.cpp:962`）能打印每阶段 ms/window，阶段名包括
`waitA / VRAM hits / waitB / PCIe grp / waitCPU / copy+combine`（`:965`），
用于直接量化 §13 的归因。**这个报告只在 `strata batch:` 汇总行旁边打印**，
而汇总行只在"所有槽都空闲"时出现（`:5714`），且需要 `prof_on_`。

### 6.6 commit 与输出

- `commit_chain(keeps, err)`（`verify.cpp:1843`）把每槽接受的 token 数写进状态。
- 采样在 `Verifier::run` 末尾：**贪心在 GPU 上**，非贪心**回到主机**（`verify.cpp` 内 `!sampling_.greedy && temperature>0`）。

---

## 7. prefill 主路径（逐行）

### 7.1 `generate.cpp` 侧：分段、让出、借槽

prompt 读完前，请求由 **serve 控制线锁**独占（Python 侧，见 §10）。

`generate.cpp:6806-6845`（都在 BGEN 的处理里）：
```cpp
int64_t at = read_from;
for (const int64_t to : {reread_to, root_at, turn_at, n - 1}) {
    const bool win = windows_ok(at, to);                 // :6546 短段（<= --short-read 64 token）走窗口
    if (win && !refill(err)) ...                         // 借出的槽还回来
    if (!win && !lend(to - at, err)) ...                 // 长段：把槽借给 prompt 路径
    if (win)              sp_ok = read_windows(at, to, err);
    else if (yield_chunks > 0) {
        const int64_t seg_tokens = yield_chunks * o.prefill_chunk;    // 2 × 8192 = 16384
        for (int64_t q = at; q < to && sp_ok; ) {
            const int64_t seg = std::min(to - q, seg_tokens);
            sp_ok = sp.run(ids.data() + q, seg, q, err);              // :6831 ★ 同步、独占 GPU
            q += seg;
            if (sp_ok && q < to)
                sp_ok = prompt_slot_steps(q, to - at);                // :6834 让出：refill + 12 个窗口 + lend
        }
    } else sp_ok = sp.run(ids.data() + at, to - at, at, err);          // :6837
}
```

两个环境变量（`generate.cpp:6768-6775`）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `STRATA_PREFILL_YIELD_CHUNKS` | 2 | 每段读几个 chunk（0 = 不让出） |
| `STRATA_PREFILL_YIELD_STEPS` | 12 | 段间跑几个解码窗口 |

`prompt_slot_steps`（`:6773-6804`）的成本结构：**`refill()` + 12 窗口 + `lend()`**，
注释写明借/还一轮 ≈ 300 ms PCIe（单 stage 时借槽不生效，成本主要在让出本身）。

**`read_windows`（`:6554`）是隐藏的宝贝**：它已经实现了"**用解码窗口读 prompt**"——
每窗 S 个 token，`ver.run(...)` 后 `commit`，并发给 MTP。也就是说
「prefill 和 decode 走同一套 48 层窗口」的**机制已经存在**，只是被 `--short-read 64` 限死在 64 token 以内。
方案 M3 就是把这个窗口路径推广到全部 prefill。

### 7.2 `prefill.cpp::run()`：chunk 循环

`src/prefill/prefill.cpp:1313`
```cpp
for (int64_t c0 = 0; c0 < n; c0 += m.T) {          // :1629 ★ 逐 chunk（T = --prefill，auto=8192）
    ...
    // embeddings（批量 gather 或逐 token）
    // PLE 行：主机线程异步从 SSD 读，双缓冲预取下一个 chunk（:1437-1467）
    // QSA step 表、专家流式序列 seq（:1520+）
    for (int64_t l = LB; l < LE; ++l) {            // :1651 ★ 逐层，48 次
        ...
        if (l == 1 && ple_on) { ... }              // PLE 块
        ...
        // ======================= MoE =======================      :1966+
        route(...)                                  // top-k 路由（GPU）
        // shared expert 的四个投影 + SwiGLU
        // 专家：融合路径 或 MMQ 路径（见 §7.4）
    }
    // 收尾：KV 落盘、统计
}
```

### 7.3 层内两条注意力路径

- 36 层 **GDN/SSM**：卷积 + 状态更新（`conv`、`ab`、`z`、`rec`）
- 12 层 **QSA**：indexer 选 top-k cell → 稀疏注意力；KV 超 32768 时**从锁页 RAM 流式读**

### 7.4 prefill 的 MoE：两条路，差别巨大

`prefill.cpp:1971-2034` 的判定：
```cpp
const bool use_mmq    = mmq_plan().any && mmq_plan().layer[l];
const bool fused_nat  = use_mmq && stream_all && no_peer && lay.native && fused::native_supported(gu, d);
const bool fused_l    = (use_mmq && stream_all && no_peer && !lay.native && fused::enabled()) || fused_nat;
```

| 路径 | 条件 | 主机同步 | 备注 |
|---|---|---|---|
| **融合**（fused） | `STRATA_PF_FUSED=1`（原生包**必须显式开**，见 `moe_fused.cu:428 requested()`） | **无**，路由在 GPU 上分组（`fused::group`） | 大环（512–1024 槽） |
| **MMQ** | 默认 | **每层一次 `cudaStreamSynchronize(m.cs)`**（`prefill.cpp:2055`），把路由 id 拷回主机再分组 | 每 chunk 48 次全流同步 |

**生产现状（本次核实）**：

1. lane A/B 的 profile 里 **没有 `STRATA_PF_FUSED`**（`~/deploy/engines/profiles/ssebed/strata-{a,b}.json` 的 `env` 只有 `STRATA_STEP_STATS`）。
2. 本项目的包（`~/Strata-data/packs/iq3_xxs/native_experts.txt`）里
   gu 类型 ∈ {16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS, 21 IQ3_S, 22 IQ2_S}，d 类型 ∈ {20 IQ4_NL, 42 Q2_0}；
   `gu_covered` 全包（`moe_fused_iq.cu:1089`），`d_covered` 全包（`:1095`）⇒ **每一层都能走融合**。
3. `fused::available()` 要求 compute capability ≥ 80（`moe_fused.cu:415`），4090 D 是 8.9 ⇒ 满足。
4. 引擎日志里**没有** `strata: prompt experts on the fused int8 kernels` 这一行 ⇒ **生产走的是 MMQ 路径**。

⇒ **生产 prefill 每层都做一次全流同步。** 48 层 × 每个 chunk，这是 prefill 期 GPU 无法与任何别的东西交错的直接原因，也是 M3 的第一个要拆的点。

### 7.5 prefill 的专家从哪来

- 主机**锁页 arena 39.97 GiB** 装着全量专家（`expert_source.cpp`），DMA 到显存环（ring）。
- 环大小 `ring_slots()`（`prefill.cpp:150`）：chunk ≥ 1024 token 时用大环（384 / 融合 512–1024），否则 8 槽暂存。
- `stream_all_min() = 1024`（`prefill.cpp:115`）：chunk 小于 1024 时退回"只流式路由到的专家"。
- 每层按**专家 id 顺序**预排好 `seq`，环上做生产者-消费者；注释里的实测：
  96 槽 1153 tok/s → 384 槽 1294 tok/s（Q2_0 / 8192 chunk）。

---

## 8. 专家三级调度：VRAM / PCIe / CPU

**每层每窗口**在 `expert_source.cpp:3330-3450` 做一次三分决策：

```cpp
const bool pcie_ok = d.pcie_num > 0 && d.src->pcie_layer(l);
const int  m       = pcie_ok ? (nmiss * d.pcie_num) >> 8 : 0;      // pcie_num/256 的未命中给 PCIe
...
if (miss_rank >= nmiss - m && fetches < P.staging_cap && fetches < 64) {   // ★ 三重上限
    const uint8_t* src = d.src->pinned(l, e) ? d.src->blob(l, e) : nullptr;
    ...
}
```

| 档 | 数据来源 | 谁来算 | 单条成本 |
|---|---|---|---|
| **VRAM 命中** | 显存专家缓存（6434 槽 / 10.42 GiB） | GPU 分组 kernel | 最快 |
| **PCIe** | 锁页 arena → 显存 staging（DMA） | GPU 分组 kernel | 1.87 MB ÷ 26 GB/s ≈ 70 µs/专家 |
| **CPU** | 锁页 arena | **AVX2 线程池**（`pool.cpp`） | 实测 ~1.46 ms/层 ÷ ~15 pair |

**PCIe 档的三个硬上限**（这是并发时最容易被忽略的天花板）：

1. `pcie_num/256`：由 `--pcie-frac` 定，生产 0.55
2. **`P.staging_cap` = `kStagingBlobs` = 16**（`include/strata/core/verify.hpp:357`，`verify.cpp:365`）
3. `fetches < 64`（代码里的固定数组）

⇒ 一个窗口里**最多 16 个未命中专家能走快档**。并发越高、活跃行越多、不同专家越多，
越过 16 的部分**全部落到 CPU 档**——这正是"并发一高，单请求就慢"的一条主因。

显存账：16 × 1.87 MB ≈ **30 MB**；启动时还剩 1182 MiB。**扩到 64 槽只需 +90 MB。**

---

## 9. MTP 投机解码

- 草稿层在 `src/core/mtp.cpp`：`load` `:170`、`capture_prefill` `:700`、`capture_round` `:720`、
  `capture_batch_chain` `:793`、`prefill` `:979`、`draft` `:1086`、`draft_batch` `:1142`。
- 窗口行数 L 就是"一次验证几个草稿"。接受率实测（§12）78–93%。
- **`--spec 4` + `chain_rows_per_slot=4`**，但被 `8/S` 一除就缩水。
- **`sl.sampled` 陷阱**（`generate.cpp:5823`）：只要组里有一个槽是非贪心（`temperature > 0`），
  整组退回逐 token 窗口。**网页默认 `temperature 0.6` ⇒ 真实流量基本没吃到投机**。
  （决策①：允许网页默认贪心，2026-10-21 已批准，**仅 lane A 的 `qwen3.8-flash-fast`**。）

---

## 10. server.py（Python 侧）

| 位置 | 内容 |
|---|---|
| `:412` | `self.ctl = threading.Lock()` —— **控制线锁**：读 prompt + 准入一次只放一个请求 |
| `:649` | `generate_batched()`：批模式主函数 |
| `:670` | `my_ctl.acquire(timeout=10)` —— 排队在这里（`self.waiting` 计数） |
| `:684-700` | "独占"判定：没有槽忙且没人等 → 走 `GEN` 单发（最快路径） |
| `:747` | `my_ctl.release()` —— 准入完成、进入槽后放锁 |
| `:748+` | 之后从 `slot_q` 取 `BT` 行，多请求真正并行 |

要点：
- **控制线是串行的、数据面是并行的**。一个长 prompt 读完，别的请求连准入都排不进去。
- `alone` 时才走 `GEN`（`generate.cpp` 的单发路径，有 draft）。并发一来就降级到批槽。
- 队列入队无上限、不拒绝（观测盲区之一）。

---

## 11. 硬上限：为什么到处是 8 和 16

| 常量 | 值 | 位置 | 后果 |
|---|---|---|---|
| `kVerifyMaxT` | **8** | `include/strata/kernels/verify_kernels.hpp:28` | 一个窗口最多 8 行 |
| `MAXT`（CPU） | **8** | `src/kernels/cpu/kq_avx2.cpp:43`、`include/strata/kernels/cpu/expert.hpp:169` | CPU 多 token kernel 最多 8 token |
| `GMAX`（分组） | **8** | `src/kernels/cuda/s2_expert_grouped.cu:1360` | 每个专家组最多 8 条目，`min(..., GMAX)` **静默丢弃**（`:1430`） |
| `static_assert` | `GMAX >= kVerifyMaxT` | `s2_expert_grouped.cu:1365` | 编译期保证两者同步 |
| `kStagingBlobs` | **16** | `include/strata/core/verify.hpp:357` | 每窗口 PCIe 快档最多 16 个专家 |
| `dma_src[64]` | 64 | `expert_source.cpp:3384` | PCIe 取数数组上限 |
| `--batch N` | 2..8 | `generate.cpp:2961` | 槽数上限 |

**"8" 不是一个随便的数字**：它同时出现在 GPU 分组 kernel（`GMAX`）、CPU kernel（`MAXT`）、
窗口行数（`kVerifyMaxT`）三处，改它要三处一起改并重录 CUDA Graph。

---

# 第二部分 实测与归因

## 12. 本次采集的实测数据

### 12.1 窗口时间 vs 并发（`~/logs/step-stats-a.jsonl`，8014 个 batch 窗口 + 4779 个 chain 窗口）

| 路径 | 活跃槽 | 窗口数 | 每槽行数 | 窗口 ms (p50) | **每请求 tok/s** |
|---|---|---|---|---|---|
| batch（无投机） | 1 | 12 | 1.00 | 12.2 | 82 |
| batch | 2 | 1393 | 1.00 | 14.0 | 71 |
| batch | 3 | 3485 | 1.00 | 54.4 | 18 |
| batch | 4 | 3124 | 1.00 | 39.4 | 25 |
| chain（MTP） | 1 | 317 | 3.44（接受 87%） | 17.7 | **194** |
| chain | 2 | 2573 | 2.74（59%） | 22.7 | 121 |
| chain | 3 | 104 | 2.00（93%） | 24.4 | 82 |
| chain | 4 | 1785 | 2.00（78%） | 30.0 | 67 |

（每请求 tok/s = 每槽行数 ÷ 窗口时间 × 1000；chain 的行数已是"被接受并提交"的行。）

> 横向对照：lane B（`step-stats-b.jsonl`，9.3 万窗口，2026-10-21 早些时候）测到
> 1/2/3/4 槽窗口 **13.8 / 22.0 / 28.2 / 46.5 ms**，拟合出"**11 ms 固定 + 7.05 ms × 行数**"，
> 聚合上限 ≈142 tok/s。两条 lane 的绝对数不同（上下文分布、命中率不同），
> 但**形状一致**：窗口时间随行数近似线性，每行成本远高于纯带宽应有值。

**结论**：并发 4 路时单请求 67 tok/s，单路 194 tok/s —— **掉到 35%**。
而物理上（每 token 3.9 GB、4 个请求共享 1008 GB/s）应有 **60%**。
**差的这 2 倍是代码。**

### 12.2 窗口时间在一天内漂移

同一份日志按时间八等分，batch 窗口中位数：**19.4 → 13.9 → 31.8 → 42.1 → 59.3 → 53.3 → 57.3 → 56.6 ms**。
同一进程、同样 3–4 槽，**慢了 4 倍**。同期日志里的命中率反而从 73% 升到 92%，所以**不是命中率**。
候选原因（需实验区分）：上下文变长后的 KV 流式读、主机 CPU 被别的服务抢占、显存碎片导致槽位复用变差。

### 12.3 引擎自己的分项账（`strata batch:` 行，历史样本 2 条）

```
5307 windows, avg 2.84 rows, 92.50 ms/window
  = run 90.86 (CUDA0 GPU-reach wait 21.14 + CPU experts 70.00) + commit 1.63 + emit 0.01
per layer-window: CPU experts 5.38, VRAM hits 18.36, PCIe 5.41
25.2 rows/s
```

换算：`5.38 + 18.36 + 5.41 = 29.15 ≈ 2.84 行 × 10 专家`，即
**每个 (层,窗口) 的 ~29 次专家查找里：63% 显存命中、18.5% 走 PCIe、18.5% 落到 CPU。**

> **读法限定（2026-10-21 补）**：这条校验只对 `batch_step` 打出的行成立
> （`bt_rows += S`，`generate.cpp:5683`）。`chain_step` 打出的行里 `avg rows` 实际是
> **每窗口提交的 token 数**（`:5894` 每提交一个 `++bt_rows`），分母要用 `S × L`。
> 例：一条 `avg 6.62` 的 chain 行其 `CPU+VRAM+PCIe = 146`，用 6.62×10 对账会得出"命中 220%"。

### 12.4 prefill 实测（同一份 step stats，`kind=prefill`）

| 读入 token | 耗时 ms | tok/s |
|---|---|---|
| 8026 | 2398 | 3348 |
| 32270 | 8604 | 3751 |
| 128166 | 36040 | 3556 |
| 3960 | 4292 | 923（碎片段，含固定成本） |
| 2217 | 1964 | 1129 |

⇒ 大 chunk 稳定 **3.3–3.7k tok/s**，即 **8192 token ≈ 2.4 s**。
一次 let-go 之间 = 2 × 8192 = **16384 token ≈ 4.9 s**，这就是"解码槽最长停 5 秒"的来源。

---

## 13. 把账算平：时间都去哪了

### 13.1 单 token 的理论 vs 实测

```
理论：3.9 GB ÷ 1008 GB/s                     = 3.9 ms/token  (256 tok/s)
实测（命中 97-98%）                            8.5–9.5 ms      (105–117)
实测（命中 90%）                              10 ms           (100)
实测（命中 75%）                              15.3 ms         (65)
```

把命中率因素剥掉（漏读量 × PCIe 时间）后，**仍有 ~4 ms/token 的固定开销**。
分解：

| 项 | 估计 | 依据 |
|---|---|---|
| VRAM 读（稠密 3.0 + 专家 0.98） | ~3.9 ms | 3.98 GB ÷ 1008 GB/s |
| 漏读 PCIe | (1-h) × 32 ms | 0.98 GB ÷ 30 GB/s × (1-h) |
| **固定开销（截距）** | **~3–4 ms** | 用上面三组实测反解 |

固定开销的物理来源：**48 层 × 每层一次主机↔GPU 握手**（§6.4），48 × ~70–85 µs。
（这一项在并发时会与"CPU 专家"合并成同一笔账，见 13.2。）

### 13.2 一个"典型负载"窗口（2.84 行，92.5 ms）

```
92.5 ms
├─ 70.0 ms  CPU 专家（主机 AVX2 池）        ← 76%  ★ 主要瓶颈
├─ 21.1 ms  GPU 等主机抬门铃（空转）        ← 23%
└─  1.6 ms  commit + emit
```

**GPU 在解码时基本是闲的。** 这不是带宽瓶颈，是"主机做的活没跟上"。
所以：

- 「提高 GPU 利用率」在这里**没有意义**——GPU 早就没活干了。
- 真正的问题是 **CPU 专家太多、太慢，而且和 GPU 严格串行**。

### 13.3 CPU 专家的成本拆解

每层 ~15.3 个 (行, 专家) 对，1.46 ms/层 ⇒ **平均 ~95 µs/对**。
一对的计算量：gate+up 2×640×2560 + down 2560×640 ≈ **9.8 MFLOP**。
95 µs ⇒ **~103 GFLOP/s**（13 个 worker 合计）。这个数字说明**kernel 本身没问题**，
问题是**量太大**：48 层 × 15.3 对 = 734 对/窗口，而配额只有 13 个 worker、32 个 CPU 的配额。

⇒ 三条正交的解法：
1. **少做**（提高命中率，让 CPU 档的 5.38 个/层降下来）
2. **换档**（把未命中推到 PCIe 快档：PCIe 是 70 µs/专家，比 CPU 的 ~95 µs/对还便宜，且不占 CPU）
3. ~~**加速**（加 worker）~~ —— **不可行**：`taskset -c 0-15` 把 lane 钉死在 16 核上，
   13 worker + 1 宿主线程已经饱和（详见 §15 M0-1 的否决理由）。

---

## 14. 并发退化的四个代码原因

| # | 原因 | 位置 | 表现 |
|---|---|---|---|
| 1 | **行预算被并发除**：`L_max = min(4, 8/S)` | `generate.cpp:5781` | 4 路时每请求投机额度 4→2，单请求吞吐直接腰斩 |
| 2 | **一个采样槽拖垮整组**：`if (sl.active && sl.sampled) return one_token()` | `generate.cpp:5823` | 网页默认 `temperature 0.6` ⇒ 全员 L=1，实测 batch 路径每槽 1.00 行 vs chain 2.00–3.44 行 |
| 3 | **槽间完全同步**：所有槽共用同一个 L、同一个窗口、同一个门铃 | `verify.cpp:1755-1827` | 一个慢槽（长上下文、低命中）拖住所有槽；没有"这个槽这一轮先不算"的机制 |
| 4 | **每层主机屏障 + CPU 专家串行** | `verify.cpp:1780-1812` | 窗口 76% 时间在主机；并发越高，未命中专家越多，越撞 16 个 staging 上限 |

外加两条输入侧的：

| # | 原因 | 位置 |
|---|---|---|
| 5 | **prefill 独占 GPU 且每层全流同步**（MMQ 路径） | `generate.cpp:6831`、`prefill.cpp:2055` |
| 6 | **控制线锁**：一次只有一个请求读 prompt | `server.py:412/670/747` |

**用户设想的"48 层逐层交错、decode 与 prefill 并行"在这个引擎里是可行的**，
但要注意它不是"给算子加锁"就能得到的东西，原因见下：

- 同一请求的层间是**强依赖**（第 l+1 层要用第 l 层的输出），所以单个请求内部**没有可并行的空间**；
- 真正可并行的是**不同请求**，而它们现在已经可以共享窗口——问题在**窗口的调度粒度是整窗、且被 8 行预算卡死**；
- prefill 与 decode 要并行，必须让 prefill **也走窗口**（§7.1 的 `read_windows` 已有原型），
  否则 prefill 是一个 2.4 s 的同步调用，中间插不进任何东西。

---

# 第三部分 改造方案

> 总原则：**先摘零代码的果子，再动手改代码；每一步都能单独验收、单独回滚。**
> 所有实验只在 **lane A（:8091，快道）** 上做；lane B 与公网流量不动。
> 每次重启 lane A 前需用户同意（服务对外在线）。

## 15. M0 零代码开关实验（只改 profile / 环境变量，不编译）

按收益排序。每一项都是独立的 A/B，建议一次只动一个。

### M0-1 ~~`--pool-workers 13 → 24`~~ —— **已否决（核数不够，不是 worker 不够）**

- 表面看：76% 的解码时间在 CPU 专家池，而 `--pool-workers` 只有 13、cgroup 配额 32 CPU。
- **真实约束**：`~/Strata/run-iq3_xxs-a.sh` 里 `TASKSET=0-15`（lane B 是 `38-53`），
  `taskset -c 0-15` 把整条 lane **钉死在 16 个核**上。13 worker + 1 个宿主线程 = 14 线程 / 16 核，**已经接近饱和**。
  再往上加只会互相抢核（memory `strata-concurrency-limits` 里 2026-10-07 已经踩过这个坑：
  "①②各 13 worker 仍崩，两引擎 worker 在共享核上互踩"）。
- 两条 lane 各钉 16 核 = 正好等于 cgroup 配额 32 CPU，**没有余量可分**。
- ⇒ 要加 CPU 只能**从 lane B 借核**（动普道 = 动公网流量），或放宽 cgroup 配额（找管理员）。
  **不作为第一步**。
- 若将来要做：`TASKSET=0-23` + `--pool-workers 22`，且必须同时在 `run-iq3_xxs-b.sh` 上让出 `54-69`，
  并确认 `/shared/pressure/pressure.json` 的 `cpu` 不在 `high`。

**⇒ 结论：CPU 专家这段只能"少做"（提命中率）或"换档"（走 PCIe/GPU），不能靠加线程。**
这让 M1（命中率 + staging 扩容）从"第二步"升为**真正的第一优先**。

### M0-2 `--pcie-frac 1.0`
- **依据**：§8，PCIe 档每专家 ~70 µs，CPU 档每对 ~95 µs 且占 CPU；现在只有 55% 的未命中走快档。
- **预期**：CPU 档专家数从 5.38/层 降到接近 0；窗口时间下降，但 PCIe 流量从 ~486 MB/窗口 涨到 ~970 MB/窗口（≈37 ms）——**可能不升反降，必须实测**。
- **注意**：真正卡住的是 `kStagingBlobs=16`，先做 M1-2 再调这个更有效。

### M0-3 `STRATA_PF_FUSED=1`
- **依据**：§7.4，本包全层类型都被融合 kernel 覆盖，只差这个开关。
- **预期**：prefill 去掉每层 `cudaStreamSynchronize`；融合大环 512 槽。
  上游注释在原生包上记的是 512 槽时 +8%/0%（相对 MMQ），**吞吐收益可能不大，但"prefill 不再每层卡主机"对 M3 是前提**。
- **风险**：数值路径不同，必须核对输出一致性（同一 prompt 贪心解码，比对前若干 token）。
- **验收**：prefill tok/s（step-stats 的 `kind=prefill`）；`strata: prompt experts on the fused int8 kernels` 出现；同 prompt 输出一致。

### M0-4 网页默认贪心（决策①）
- **依据**：§9，`temperature 0.6` ⇒ `sl.sampled` ⇒ 整组退化成 `one_token()`，实测 chain 路径 194 tok/s vs batch 路径 82 tok/s。
- **做法**：前端默认 `temperature: 0`（或只在"对话"预设里设 0），保留用户可调。
- **验收**：`step-stats-a.jsonl` 里 `kind=chain` 的占比从 ~37% 升到 >80%；`rows_per_slot` 从 1.00 升到 2+。

**M0 的判据**：只做 M0-4（贪心）就应把 4 槽 chain 每请求从 67 提到 **100+ tok/s**（不需要改一行 C++、不需要重启引擎）。

---

## 16. M1 命中率与快档扩容（小改，只动常量与分配）

### M1-1 提高显存专家缓存
- 现状 6434 槽 / 10.42 GiB，命中 63–92%（随负载波动）。
- 手段：`--vram-reserve-mib 1600` 略降；`--expert-cache auto` 已按空闲显存算，主要是**别让别的缓冲占着**。
- 收益：每 +1pp 命中 ≈ **−0.3 ms/token ≈ +3% 吞吐**（§2.4）。

### M1-2 `kStagingBlobs 16 → 32`（第一步；64 是第二步）
- **依据**：§8，每窗口最多 16 个未命中走 PCIe 快档，并发高时大量未命中被挤到 CPU 档。
- **成本**：64 × 1.87 MB ≈ **120 MB 显存**（启动剩 1182 MiB，够）。
- **改动**：`include/strata/core/verify.hpp:357` 一个常量 + 重编。
- **风险**：`staging_` 在 `Verifier::init` 里按 `max_t` 切一次（`verify.cpp:336`，arena 只分配一次），
  **每个 Verifier 一份、不是每个 batch 会话一份**（单卡 = 1 份）⇒ 16→64 就是 +90 MB 显存，可控。
  仍要确认 `arena_` 总量（`count.used`）与 `--expert-cache auto` 的余量不冲突。
  ⇒ 建议小步走：16 → 32（+30 MB）。

### M1-3 专家缓存的排序策略
- `--expert-profile` 已给热专家排序（PROFILE 策略，无驱逐）。
- 可做：**按"活跃会话的下一 token 预测"动态预热**（`FileExpertSource::prefetch` `:1366`、
  `prefetch_pairs` `:1415`、`RouterLookahead` `:1904` 都已存在）。
- 现状：`RouterLookahead` 只在 `src.warms()` 时启用（`generate.cpp:3673-3684`），
  即只对**文件层原地映射**有效；我们的 `--pack` 用的是锁页 arena，**大概率没开**（待核实：重启后在日志找 `routing-aware prefetch`）。

---

## 17. M2 去掉每层主机屏障（核心改动）

**目标**：让 GPU 不再等主机。三个层次，按风险递增：

### M2-1 CPU 专家的"下一层预取"
- 现状：`post(l)` 里等 CPU flag，主机算完才放行。
- 改法：主机在算第 l 层 CPU 专家的同时，**用 `RouterLookahead` 预测并预先算好第 l+1 层的 CPU 专家**
  （路由器权重在主机有 BF16 副本时可直接算）。
- 前提：路由器是 `ffn_gate_inp.weight`，BF16，`g.n_expert × g.n_embd × 2 = 2.6 MB`/层 —
  全部 48 层 **125 MB**，可以常驻主机。`RouterLookahead::start` 已经在做这件事（`expert_source.cpp:1904-2038`）。
- 预期：把 70 ms 的主机时间藏进 21 ms 的 GPU 时间里（理论上限），实际看能盖住多少。

### M2-2 把"等门铃"改成"两窗口流水"
- 现状：一个窗口 48 层，层间层层握手。
- 改法：**开两个 CUDA Graph 实例交替**（窗口 i 的第 l 层 与 窗口 i-1 的第 l 层 无依赖），
  用两条 stream 让 GPU 在上一个窗口还有活时就能领下一个窗口的专家。
- 风险：显存 ×2（staging、plan 缓冲）、`*seq`/`*flag` 需要按窗口编号区分。

### M2-3 把 CPU 专家搬到 GPU 直接算
- 现状：未命中且分不到 PCIe/staging 的专家由 CPU 算。
- 改法：这些专家**本来就在锁页主机内存里**，可以用 `cudaHostAllocMapped` 的零拷贝指针让 GPU 直接读
  （`device_plan_` / `mapped` 路径已有，`verify.cpp:862` 的 `pcie_mode` 分支）。
- 风险：零拷贝走 PCIe，延迟高但**不占 CPU**；带宽足够时比 CPU 算快。

---

## 18. M3 decode 与 prefill 同窗（用户设想的那条路）

### 18.1 结论先说
**机制已经有一半了**：`read_windows`（`generate.cpp:6554`）就是"用解码窗口读 prompt"。
要做的是让它**和别的槽的解码行共存**，并把长度上限从 64 放开。

### 18.2 三步

**M3-1 prefill 变成可恢复状态机**
- 现状：`sp.run()` 同步（`generate.cpp:6831/6837`），一次 16384 token。
- 改法：把 `sp.run` 拆成按 chunk 推进的对象：主循环每轮推一个 chunk（或半个 chunk），
  然后照常跑批窗口。等价于把 `STRATA_PREFILL_YIELD_CHUNKS` 从 2 降到 0.5，但**不再需要 refill/lend**。
- 预期：解码槽的最长停顿从 4.9 s 降到 ≤0.3 s；prefill 总时长不变（+5% 以内）。

**M3-2 prefill / decode 同窗**
- 现状：窗口的行由 `stage_batch_rows(base,S,L,...)` 统一填（`verify.cpp:1617`），
  所有行属于"槽"。
- 改法：把 prefill 的 prompt 行也编成一个"伪槽"，与真实槽一起进窗口。
  行里已经有独立的 `pos`/`token`，所以**数据结构层面不需要改**，改的是
  `chain_step` 的"每槽一行/多行"语义 → "每槽一个行数向量"。
- **真正要改的是 kernel 上限**：每专家组最多 8 条目（`GMAX`），并发 prefill 行 + decode 行会超。

**M3-3 打开 `--short-read` 的适用范围**
- 最小实验：`--short-read 256/512`，让更多短段走窗口路径，先验证"窗口读 prompt"在大段上的表现。
- 这是**唯一一个不用改代码、就能看到 M3 方向收益的实验**，建议排在 M0 之后第一个做。

### 18.3 收益预期
- TTFT：排队问题缓解（C 请求的 prompt 不再独占 GPU 2.4 s）。
- 解码侧：prefill 期间解码从"每 5 s 跑 12 个窗口"变成"每 0.3 s 跑 1–2 个窗口"，**抖动消失**。
- 总量：不增加 GPU 总工作量，所以**吞吐不变、延迟分布变好**——这符合 Sarathi-Serve 的结论（`docs/references/papers/sarathi-serve-osdi24.pdf`）。

---

## 19. M4 行预算扩容（8 → 16/32）

**为什么最后做**：它要同时改三处 kernel + 重录所有 CUDA Graph，收益又依赖前面的命中率/CPU 项先解决。

要改的：
1. `kVerifyMaxT` `verify_kernels.hpp:28`（8 → 16）
2. `MAXT` `kq_avx2.cpp:43` + `expert.hpp:169`
3. `GMAX` `s2_expert_grouped.cu:1360`（并去掉 `min(..., GMAX)` 的静默截断，改成显式报错或分多组）
4. `--batch` 上限 `generate.cpp:2961`
5. `dma_src[64]` 与 `staging_cap` 的联动
6. 所有 `capture_batch(base,S,L)` 的键空间（`S`、`L` 组合变多 ⇒ Graph 录制时间与显存上涨）

**收益模型**：`L = min(4, 8/S)` 变成 `min(4, 16/S)` ⇒ S=4 时仍是 4 行（`chain_rows_per_slot=4` 才是真上限）。
所以 **扩 `kVerifyMaxT` 只对 S≥3 有用，且要先放开 `chain_rows_per_slot`**。
更划算的替代是：**保持窗口 8 行，但让每个槽独立决定这一轮要不要参与**（M2-2 的副产品），
避免"3 个槽跑、第 4 个闲着也占份额"的浪费。

---

## 20. 验收指标与实验协议

### 20.1 唯一口径（都用现成的留档，不新写工具）

| 指标 | 来源 | 命令 |
|---|---|---|
| 每窗口时间、行数、槽数 | `~/logs/step-stats-a.jsonl` | `kind in (batch, chain)` |
| prefill 吞吐 | 同上 | `kind=prefill` |
| 命中率 | `~/deploy/logs/strata-a.out.log` | `decode expert cache hit rate` |
| 窗口分项（CPU 专家 / GPU 等待） | 同上 | `strata batch:` 行（槽全空时打印） |
| 单请求 tok/s | 上述组合 | 每槽行数 ÷ 窗口 ms × 1000 |
| 端到端 | `~/bench/` 现有压测台 | **只打 8091** |

### 20.2 协议
1. 每次只改**一个**变量；改前记录基线 30 分钟。
2. 重启 lane A 需用户同意；重启后确认 `strata ... ready` 与 `--batch 4` 生效。
3. 压测只打 8091，**不碰 8092**；先看 `/shared/pressure/pressure.json`。
4. 每个实验写一条 `~/bin/note`，并在 `docs/notes/agent-qa.md` 记结论。
5. 负结果也要记（比如 `--pcie-frac 1.0` 若无收益，说明卡在 staging 而不是份额）。

### 20.3 里程碑判据

| 里程碑 | 判据 |
|---|---|
| M0 | 4 槽 chain 每请求 ≥ 100 tok/s（现 67） |
| M1 | 命中率基线 +5pp；`strata batch:` 的 CPU experts 从 5.38 降到 ≤3.5 |
| M2 | 窗口里 `CUDA0 GPU-reach wait` 占比从 23% 降到 <10% |
| M3 | 解码槽最长停顿 ≤0.5 s（现 4.9 s）；prefill 总吞吐不掉 >5% |
| M4 | 8 槽并发时每请求 ≥ 60% 单路速度 |

---

## 21. 旋钮与开关总表

### 21.1 命令行（生产 lane A 现有值 → 建议实验值）

| 参数 | 现值 | 实验值 | 影响 |
|---|---|---|---|
| `--batch` | 4 | 4（上限 8） | 槽数 |
| `--spec` | 4 | 4 | 每槽投机行数上限 |
| `--mtp-varlen` | 开 | — | 变长验证 |
| `--batch-groups` | 1 | **保持 1** | >1 需要 layer split（`piped` 条件含 `!stages.empty()`），单卡无效 |
| `--pool-workers` | **13** | **保持 13** | 与 `TASKSET=0-15` 配套（14 线程 / 16 核）；加线程要先借核，见 §15 M0-1 |
| `TASKSET`（`run-iq3_xxs-a.sh`） | 0-15 | 保持 | lane B 是 38-53；两条合计 = cgroup 配额 32 核 |
| `--pcie-frac` | 0.55（实测得出） | 1.0 | 未命中走快档的比例（M0-2） |
| `--prefill` | auto(8192) | 8192 | chunk 大小 |
| `--short-read` | **64** | **256/512** | 多少 token 以内走窗口读（M3-3） |
| `--expert-cache` | auto | auto | 显存专家槽 |
| `--vram-reserve-mib` | 1600 | 1200 | 多留显存给缓存/staging |
| `--kv-resident` | 32768 | — | 每 QSA 层常驻 KV |

### 21.2 环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `STRATA_PF_FUSED` | 未设 | 原生包走融合 prefill 专家（**M0-3**） |
| `STRATA_PREFILL_YIELD_CHUNKS` | 2 | 每段读几个 chunk |
| `STRATA_PREFILL_YIELD_STEPS` | 12 | 段间跑几个窗口 |
| `STRATA_PREFILL_RING` | 自动 | prefill 专家环槽数 |
| `STRATA_PREFILL_STREAM_MIN` | 1024 | 全量流式的 chunk 阈值 |
| `STRATA_PREFILL_MMQ` | 1 | `0` = 全部走 FP16 路径（A/B） |
| `STRATA_LOOKAHEAD` | 1 | 文件层路由感知预取 |
| `STRATA_TRACE` | 未设 | 打印 chunk/yield 细节 |
| `STRATA_PREFILL_TIMING` | 未设 | prefill 分阶段计时 |
| `STRATA_VERIFY_PROFILE` | 未设 | 打开 `profile_report()` 的逐阶段计时（`verify.cpp:355`，`waitCPU`/`VRAM hits`/`PCIe grp` 等），是 M2 验收的关键观测 |
| `STRATA_STEP_STATS` | 生产已设 | 每窗口 JSONL |
| `STRATA_KV_STAGE_OWN` | 未设 | KV 暂存池独立分配 |

### 21.3 编译期

| 选项 | 本 build | 作用 |
|---|---|---|
| `STRATA_ENABLE_CUDA` | ON | CUDA 目标 |
| `STRATA_PREFILL_MMQ` | ON | prefill 的 MMQ 路径（必须配 `STRATA_NATIVE_EXPERTS=ON`） |
| `STRATA_NATIVE_EXPERTS` | ON（默认） | ggml-cpu 原生 IQ 专家 |
| `STRATA_MMQ_KQUANTS` | — | Q4_K/Q5_K/Q5_1 专家 |
| `STRATA_BUILD_TESTS` | — | `prefill_fused_iq_test` 等 |

---

## 22. 速查：关键 `文件:行`

### 主循环与协议
| 主题 | 位置 |
|---|---|
| serve 主循环 | `src/program/generate.cpp:6075` |
| 有输入行就不跑窗口 | `generate.cpp:6077-6079` |
| `BSTOP` / `BCHAIN` / `BGEN` | `generate.cpp:6088` / `:6096` / `:6142` |
| `BADM` | `generate.cpp:7175, 7218` |
| 单发 `GEN` 路径 | `generate.cpp:6170`（注释：缺省即贪心、无惩罚） |

### decode
| 主题 | 位置 |
|---|---|
| `BSlot` | `generate.cpp:5592` |
| `batch_step` | `generate.cpp:5649` |
| `chain_step` | `generate.cpp:5769` |
| `L_max = min(4, 8/S)` | `generate.cpp:5781` |
| 采样槽退化 | `generate.cpp:5823` |
| `sl.sampled = !greedy` | `generate.cpp:7192` |
| `run_slots_chain`（门铃） | `src/core/verify.cpp:1755-1827` |
| CPU 池调用（全部 R 行） | `verify.cpp:1797` |
| 放行 GPU | `verify.cpp:1811` |
| `record_window`（48 层） | `verify.cpp:411` |
| `post(l,grp)` 三级等待 | `verify.cpp:828-905` |
| `profile_report`（阶段名） | `verify.cpp:962-990` |

### prefill
| 主题 | 位置 |
|---|---|
| 分段 + 让出 + `sp.run` | `generate.cpp:6806-6845` |
| `windows_ok` / `read_windows` | `generate.cpp:6546` / `:6554` |
| yield 环境变量 | `generate.cpp:6768-6775` |
| `prompt_slot_steps` | `generate.cpp:6773-6804` |
| `Prefill::run` | `src/prefill/prefill.cpp:1313` |
| chunk 循环 | `prefill.cpp:1629` |
| 层循环 | `prefill.cpp:1651` |
| 融合专家分支 | `prefill.cpp:1971-2034` |
| **MMQ 路径每层全流同步** | `prefill.cpp:2055` |
| 环大小 | `prefill.cpp:150-172` |
| `stream_all_min()=1024` | `prefill.cpp:115` |
| `mmq_plan()` | `prefill.cpp:614-637` |

### 专家三级
| 主题 | 位置 |
|---|---|
| 每层三分决策 | `src/core/expert_source.cpp:3330-3450` |
| PCIe 三重上限 | `expert_source.cpp:3413` |
| `staging_cap` | `src/core/verify.cpp:365, 1326` |
| `kStagingBlobs=16` | `include/strata/core/verify.hpp:357` |
| 显存缓存 | `src/core/expert_cache.cpp:317/584/643` |
| CPU 池 | `src/kernels/cpu/pool.cpp:663/764/996/1347` |
| `GMAX=8` | `src/kernels/cuda/s2_expert_grouped.cu:1360` |

### 上限
| 常量 | 位置 |
|---|---|
| `kVerifyMaxT=8` | `include/strata/kernels/verify_kernels.hpp:28` |
| `MAXT=8`（CPU） | `src/kernels/cpu/kq_avx2.cpp:43` |
| `--batch 2..8` 校验 | `src/program/generate.cpp:2961` |
| `pcie_frac_for_gbps` | `generate.cpp:1244` |

### Python 侧
| 主题 | 位置 |
|---|---|
| `self.ctl` 控制线锁 | `Strata/serve/server.py:412` |
| `generate_batched` | `server.py:649` |
| 抢锁（排队点） | `server.py:670` |
| 放锁（准入完成） | `server.py:747` |

---

## 23. 改代码的工作流（每次改造都走这条）

现有工具链已经齐了，**不要手工 cmake/重启**，用 `deploy/switch_engine.py`（薄封装 `~/bin/switch-engine`）：

```bash
~/bin/switch-engine status                 # 当前 profile、supervisor、两条 lane 健康
~/bin/switch-engine dev build              # 构建改动后的引擎（产物进 deploy/engines/bin/<tag>/）
~/bin/switch-engine dev test               # 回归测试（默认只跑 CPU 用例）
~/bin/switch-engine dev run  --lane a --dry-run   # 演练：把新引擎切到 lane A
~/bin/switch-engine dev run  --lane a --yes       # 真切换（会重启 lane A = 短暂停服，须先经用户同意）
~/bin/switch-engine dev rollback --lane a --yes   # 回滚到上一版
~/bin/switch-engine dev status             # lane 健康 + 构建哈希/时间
```

- **`dev cycle`** 一条命令跑完 build + CPU 测试（+ 可选切 lane）：`dev cycle --lane a --yes`。
- **默认 lane 是 b**（`--lane` 缺省 `b`）——**本项目改动一律显式写 `--lane a`**，避免误停普道。
- 手工构建的原始命令（首次全量 20–40 分钟）在 `README-SSEStraBed.md:50-66`。
- 版本号：`build/BUILD.json` 记录 `version/build/built_at/sha256`；**每条 lane 一套**，
  换二进制后 `engine_version` / `engine_build` 会跟着变（见 memory `engine-build-version`）。
- 改动后记得：`~/bin/note --agent "..."` + `docs/notes/agent-qa.md` + MinIO 备份。

---

## 24. 下一步（按顺序）

1. **M0-4 网页默认贪心** —— 零风险、不用重启引擎，直接让投机生效（194 vs 82 tok/s）。
2. **M1-2 `kStagingBlobs 16 → 32`** —— 把未命中从 CPU 档转进 PCIe 快档，**直击那 76%**。
   这是第一处要改代码的地方，改动量一个常量 + 重编，但需要 lane A 重启。
3. **M0-2 `--pcie-frac 1.0`**（在 2 之后做才有意义） —— 配合扩容后的 staging 才吃得下。
4. **M0-3 `STRATA_PF_FUSED=1`** —— 去掉 prefill 每层全流同步，为 M3 铺路（只需环境变量 + 重启）。
5. **`--short-read 512`** —— 验证"窗口读 prompt"在大段上的可行性（M3 的最小原型）。
6. 视 1–5 的结果再决定 M2-1（下一层预取）与 M4。

> 原 M0-1「加 pool-workers」已否决：`taskset` 把 lane 钉在 16 核，13 worker 已饱和（§15）。

每一项都需要**重启 lane A**，须先经用户同意。lane B 与公网流量不动。

---

_本文档由 2026-10-21 会话的源码调查建立。所有行号对应 `ssebed 0.1.38 build 5`，改代码后需同步更新。_