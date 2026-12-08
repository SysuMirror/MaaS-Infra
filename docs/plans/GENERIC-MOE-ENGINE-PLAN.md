# 从专有到通用：Strata MoE 引擎改造方案（2026-10-17）

> 目标读者：决定改造方向的人 + 动手的工程师。
> 配套：《Strata 推理引擎学习路线》`ENGINE-LEARNING-ROADMAP.md`。
> 基线：引擎 **0.1.38**，生产二进制 `~/Strata/build/strata`，双实例 `strata-a`(8091/GPU0)、
> `strata-b`(8092/GPU1)，当前模型 Qwen3.8-Flash-Next IQ3_XXS。
> **红线不变**：服务对外在线；任何引擎重启/换二进制必须先经用户同意；压测只打普道 8092。

---

## 0. 结论先行（TL;DR）

1. **现状**：Strata 是为 `qwen4exp` 这一个模型做的全栈垂直优化。它第一行就把别的模型拒之门外：
   `include/strata/artifact/gguf_reader.hpp:575-600`
   > `if (arch->s != "qwen4exp") return "architecture is '...', this engine requires 'qwen4exp'";`

   几何常数（48 层 / 2560 维 / 512 专家 / top-10 / 12 层 QSA / 36 层 GDN / hc=4 / PLE 在第 1 层）
   写在 C++ 结构体默认值里，张量名、层类型、内核形状、打包工具全部按这个模型硬编码。

2. **不要做的事**：不要从零重写量化内核、CPU 专家池、pinned/页缓存、CUDA Graph 捕获。
   这些是 Strata 最值钱、也最难写对的部分，而且与模型架构无关。
   **也不要把「重写引擎」理解成「重写所有东西」。**

3. **推荐路线：分层重写（strangler pattern）**
   - **保留并抽象**：量化 kernel、专家三级存储、CPU 专家池、PCIe 分流、CUDA Graph 基础设施、
     Python HTTP 服务层。
   - **重写**：模型描述（ModelSpec）、张量角色解析、层图构建（Graph IR）、调度器
     （continuous batching + chunked prefill + paged KV）、观测协议。
   - **保留旧路径**：`qwen4exp` 作为第一个 `ModelAdapter` 原样跑，生产零回归；
     新模型走通用路径。
   - **先做标准解码器 MoE**（Mixtral / Qwen3-MoE），**暂不碰** MLA、线性注意力、MTP、视觉、PLE。

4. **范围与周期**（2–3 人、兼职投入）：
   - **MVP（能跑通一个标准 MoE + 不破坏生产）**：约 **8–10 周**。
   - **可用的通用引擎（含连续批处理 + 通用专家分层）**：约 **16–20 周**。
   - **DeepSeek 级（MLA + group routing）**：再加 **6–10 周**，建议放到第二阶段。
   - 如果只要「课程演示能跑另一个 MoE」，还有一条 **1–2 周的旁路**：
     网关后面挂 llama.cpp/llama-server 跑小模型（见 §3 路线 B），但它不解决 125B 级专家分层问题。

5. **最重要的认知**：prefill 的「并行化」不是让两个 prefill kernel 同时跑。
   单 GPU 上总 FLOPs 不变；真正要解决的是
   **队头阻塞（head-of-line blocking）**：一个 254K 的 prefill 不能把其他请求的 decode 冻住 80 秒。
   所以核心是 **chunked prefill + 连续批处理 + 可恢复状态**，不是「多线程 prefill」。

---

## 1. 「通用 MoE 引擎」到底指什么

先把目标拆成三层，避免一句话把范围无限放大：

| 层级 | 含义 | 本方案 |
|---|---|---|
| **L1 架构通用** | 同一份二进制能加载多种标准 GGUF MoE（Mixtral、Qwen-MoE、OLMoE…），不要求改代码 | **第一阶段目标** |
| **L2 运行时通用** | 专家分层、KV、批处理、前缀缓存与模型几何解耦；任意模型都能享受三级存储 | **第一阶段目标** |
| **L3 服务通用** | 一个进程/一个网关同时服务多个模型，按模型名路由、热切换 | 后续，先按「一模型一进程 + 网关路由」 |

**MVP 的能力边界（明确写死）**：

- 仅 **decoder-only**、标准 **MHA/GQA** 注意力、**RMSNorm**、**RoPE**、**SwiGLU**；
- MoE：softmax top-k，**可选 shared expert**；不做 group-limited routing、不做 sigmoid routing；
- 量化：先支持 **Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS**（GGUF 原生 block）；
- 单 GPU、单请求（batch=1）先跑通；随后加连续批处理；
- 不需要 MTP、视觉、PLE、线性注意力、MLA；
- tokenizer 仍在 Python 侧，引擎只收 token ids。

**明确不支持（第一阶段）**：DeepSeek MLA、Qwen4 的 GDN/QSA/hyper-connection/PLE、
任意 per-layer 混合注意力、视觉编码器、MTP 草稿层。

这样定义后，「通用」是可交付的，而不是一句口号。

---

## 2. 现状评估：哪些地方挡住了通用化

### 2.1 硬阻断点（必须拆）

| # | 阻断点 | 证据 | 难度 |
|---|---|---|---|
| B1 | **架构守卫只认 `qwen4exp`** | `include/strata/artifact/gguf_reader.hpp:575-600`；`src/program/generate.cpp:932-939` | 低（拆掉容易） |
| B2 | **几何常数写死在两个结构体默认值里** | `include/strata/core/layout.hpp:27-53` `ModelGeometry`；`include/strata/plan/plan.hpp:22-65` `Geometry`；只有 `n_expert`/`K` 从元数据覆盖（`generate.cpp:1882-1883`） | 中 |
| B3 | **层类型固定为二选一** | `is_qsa_layer` = `layer % 4 == 3`（`layout.hpp:63-65`）；`layout.cpp:150-166` 强制 12 QSA + 36 GDN | 中 |
| B4 | **张量名/角色固定** | `LayerView::name` → `blk.<l>.<suffix>`（`layout.cpp:137`）；`check_layer`（`:45-166`）要求 GDN/QSA/共享专家/GR 的全套名字 | 中 |
| B5 | **每层强制共享专家 + 强制 GR** | `layout.cpp:50-72`；`layer.cpp:355-392` | 中 |
| B6 | **专家布局固定为 3 个角色、最后一维是专家** | `expert_source.cpp:2333-2390`；`tools/iq_pack.py:430-473` | 中 |
| B7 | **原生快速内核是定形状的** | GDN S=128（`native_gdn.cu:37`）；QSA 24/2/256/idx 4×128（`qsa_decode_attn.cu:16`）；GR 2560/4/320（`fused_gr.cu:20-28`）；PLE 固定（`native_ple_postops.hpp:6`） | 高（但不阻塞通用路径） |
| B8 | **MTP / PLE 是私有 sidecar** | `src/core/mtp.cpp` 31 个固定张量名；`ngram.hpp:31-40` 哈希常数写死；PLE 固定第 1 层 | 高（第一阶段直接不做） |
| B9 | **打包/安装工具只认一个模型家族** | `setup.py:114-183, 3546-3551`；`strata_pack.py` / `pack_layer.py` / `make_profile.py` 的 48/512/2560/640 | 中 |
| B10 | **验证窗口上限 8 行** | `kVerifyMaxT=8`（`verify_kernels.hpp:21`）；`GMAX=8`（`s2_expert_grouped.cu:756`）；`--batch` 校验 2..8（`generate.cpp:2711`） | 中 |

### 2.2 可以直接复用的资产

| 资产 | 位置 | 为什么可复用 |
|---|---|---|
| GGUF 解析/多 shard | `include/strata/artifact/gguf_reader.hpp` | 通用 v3 解析；只有架构守卫是模型相关 |
| 量化/dequant kernel | `src/kernels/cuda/iq_kernels.cu`、`native_mmvq.cu`、`dequant_*`、`s_gemv*`、`src/kernels/cpu/*` | 按 ggml block 格式参数化 |
| ggml/MMQ | `third_party/ggml`、`src/prefill/moe_mmq.cu`、`moe_fused*.cu` | llama.cpp 上游，通用 |
| 专家 arena / mmap / pinned | `expert_source.cpp`、`pinned.cu`、`platform/memory.cpp` | 按 `(layer, expert)` 和 blob 大小工作 |
| 专家 VRAM 缓存 | `expert_cache.cpp` | 槽表 + residency 是通用的；需要加「淘汰」 |
| CPU 专家池 | `src/kernels/cpu/pool.cpp` | 调度协议通用；内核形状需参数化 |
| CUDA Graph / 会话机制 | `session.cpp`、`verify.cpp` | 结构可借鉴；几何需重写 |
| Python HTTP 层 | `serve/server.py` | OpenAI/Anthropic 双协议、SSE、工具、MCP 与模型无关 |
| 压测/观测 | `bench/`、`tools/*_test.py` | 复用口径与脚本 |

### 2.3 一句话判断

> **底层（量化 + 专家分层）是资产，中层（模型图 + 调度）是负债，上层（HTTP）是资产。**
> 改造的正确切法是在中层重写，而不是把三层一起推倒。

---

## 3. 三条路线对比

### 路线 A：在 Strata 里加适配器（增量改造）

保留现有 `generate.cpp` / `layer.cpp` / `session.cpp`，加 `ModelSpec` 和张量角色解析，
为每个新架构写一支 `if (arch == ...)` 的构图分支。

- ✅ 风险最低、可逐步上线、复用全部优化。
- ❌ 每来一个模型都要改 C++；`layer.cpp` 的「两层二选一」结构不适合 MLA/混合注意力；
  长期会变成一堆 `if`。**只适合 2–3 个模型，不适合「通用」。**

### 路线 B：以 llama.cpp 为底座，移植 Strata 的专家分层

用 llama.cpp 的模型加载/图构建覆盖架构，写一个自定义 backend/op 处理 `MUL_MAT_ID` 的
`(layer, expert)` 取数，把 Strata 的缓存/CPU 池/PCIe 分流接进去。

- ✅ 立刻获得几十种架构、量化、tokenizer、视觉、部分投机解码。
- ❌ ggml 的 backend 接口不是为「稀疏专家按需取 blob」设计的；要绕过整张 expert tensor
  的放置/拷贝语义，集成很深；性能可能回退；要长期维护一个 llama.cpp fork。
  **适合做参考实现/测试 oracle，不适合作为唯一主线。**

### 路线 C：干净重写（IR + 新 runtime）

定义 op IR、图编译器、调度器、KV、专家 store，全部新写，内核选择性复用。

- ✅ 架构最干净，长期最好。
- ❌ 工作量最大（粗估 6–10 人月），课程周期内风险高；会重复实现已解决的问题。

### 推荐：A+C 的「分层重写」

```
┌─────────────────────────────────────────────────────────────┐
│  serve/ (Python HTTP)           保留，少量适配              │
├─────────────────────────────────────────────────────────────┤
│  program/serve_next.cpp         新调度器 + 协议（重写）      │
│  runtime/{scheduler,kv,slots}   连续批处理 / paged KV（重写）│
│  model/{spec,roles,arch/*}      模型描述 + 适配器（新写）    │
│  graph/{op,builder,capture}     通用层图（新写）             │
├─────────────────────────────────────────────────────────────┤
│  core/{expert_source,expert_cache,pinned,conversation_*}     │
│  kernels/* (quant/CPU pool/MMQ) 保留，按需参数化             │
├─────────────────────────────────────────────────────────────┤
│  legacy/qwen4exp adapter        现有 generate/layer/session  │
│                                 包一层，生产路径零改动        │
└─────────────────────────────────────────────────────────────┘
```

**关键原则**：
- 新代码放新目录/新 target（`strata-next`），**不改生产二进制**；
- 旧路径原样保留，作为 `qwen4exp` adapter；
- 每完成一个模型，先在 `strata-next` 验证，再决定是否让网关路由过去；
- 单测/对照测试先于集成。

---

## 4. 目标架构设计

### 4.1 模块划分

| 模块 | 职责 | 新/旧 |
|---|---|---|
| `model/ModelSpec` | GGUF metadata → 与架构无关的规格 | 新 |
| `model/ArchRegistry` | `general.architecture` → 架构描述符 | 新 |
| `model/TensorRoles` | 角色 → 张量名候选；形状/类型校验 | 新 |
| `model/arch/*` | 每个架构的层图规则（Mixtral、Qwen3-MoE…） | 新 |
| `graph/Op` + `graph/Builder` | 薄 IR：Norm/RoPE/Attention/MatMul/MoE/Activation | 新 |
| `graph/Capture` | workspace 规划、CUDA Graph 捕获（decode 优先） | 新 |
| `runtime/Sequence` | 请求状态：tokens、KV block 表、采样状态、阶段 | 新 |
| `runtime/Scheduler` | 连续批处理、chunked prefill、抢占、公平性 | 新 |
| `runtime/KVCache` | paged KV、前缀哈希、量化、换出 | 新 |
| `runtime/ExpertStore` | `(layer,expert)` → blob；VRAM/RAM/文件；预取 | 新接口，复用旧实现 |
| `legacy/qwen4exp` | 现有 `generate.cpp`/`layer.cpp`/`session.cpp` | 旧，包 adapter |
| `serve/` | HTTP/SSE/tokenizer/template | 旧，少量适配 |

### 4.2 ModelSpec：把「模型」变成数据

```cpp
struct ModelSpec {
  std::string arch;              // general.architecture
  int n_layers, n_embd, n_vocab;
  int n_head, n_head_kv, head_dim;
  int n_ff;                      // dense FFN（若无 dense 层则为 0）
  int n_expert, n_expert_used, n_expert_ff;
  bool has_shared_expert;
  RouterKind router;             // SoftmaxTopK | SigmoidTopK | GroupTopK
  std::vector<LayerKind> layers; // Dense | MoE | Attn | LinearAttn ...
  AttnSpec attn;                 // MHA/GQA/MLA；rope；sliding window；qk_norm
  RopeSpec rope;                 // base / scaling / dimension_sections
  NormSpec norm;                 // RMSNorm eps / LayerNorm
  ResidualSpec residual;         // Standard | HyperConnection
  QuantMap quant;                // 每个角色/层的 ggml 类型
  std::optional<MtPSpec> mtp;
  std::optional<VisionSpec> vision;
};
```

**必须从元数据读，而不是从 C++ 默认值读**：
`block_count`、`embedding_length`、`attention.head_count`、`head_count_kv`、
`expert_count`、`expert_used_count`、`expert_feed_forward_length`、
`rope.*`、`context_length`、`full_attention_interval`、`ssm.*`、`hyper_connection.*`、`ple.*`。

### 4.3 张量角色解析

不要在每个 kernel 里写 `blk.N.attn_q.weight`。用**声明式候选表 + 校验**：

```cpp
// model/arch/mixtral.cpp
ROLE("attn.q",       "blk.{l}.attn_q.weight");
ROLE("attn.k",       "blk.{l}.attn_k.weight");
ROLE("attn.v",       "blk.{l}.attn_v.weight");
ROLE("attn.o",       "blk.{l}.attn_output.weight");
ROLE("ffn.router",   "blk.{l}.ffn_gate_inp.weight");
ROLE("ffn.gate_exps","blk.{l}.ffn_gate_exps.weight");
ROLE("ffn.up_exps",  "blk.{l}.ffn_up_exps.weight");
ROLE("ffn.down_exps","blk.{l}.ffn_down_exps.weight");
```

- `{l}` 是层号；角色可以有多个候选名（兼容不同导出器）。
- 加载时做 **形状/类型校验**，缺失/多余张量生成报告（离线工具先跑）。
- 每个张量记录 `ggml_type`、`ne0/ne1/ne2`、是否转置、是否按 expert 维度堆叠。
- **专家 blob 抽象**：不再假设 `gate/up/down` 一定打包在一起；按架构描述符生成
  `blob(layer, expert) = [slice of gate][slice of up][slice of down]` 或任意组合。

### 4.4 Graph IR（薄，不追求通用编译器）

第一版只需要这些 op：

```
Embedding, RMSNorm, RoPE, MatMul(quant), Attention(GQA),
SiLU/GELU, Mul, Add, TopK, Softmax, Sigmoid,
MoE_Route, MoE_Expert, MoE_Combine, LMHead
```

要求：
- 每个 op 有 shape/dtype 推导；构图时就能报错；
- buffer 生命周期由 builder 统一规划（避免现在 `prefill.cpp` 和 `layer.cpp` 两份名字表不同步）；
- **decode 路径**按 `(batch_bucket, kv_mode)` 捕获 CUDA Graph；
- **prefill 路径**先 eager 执行，稳定后再捕获；
- 不为第一版做复杂融合；先正确，再快。

### 4.5 调度器（治 #1 的核心）

```
Scheduler::step():
  1. 取新请求（非阻塞），加入 waiting
  2. 预算 = max_num_batched_tokens（如 8192）
  3. 先给 running 的 decode 留 token（每序列 1 个）
  4. 剩余预算按 FCFS/公平份额分给 prefill，按 chunk（如 2048/4096）推进
  5. 每步结束输出：每个 slot 的 phase/progress/tokens
```

必须有的能力：
- **chunked prefill**：一个长 prompt 分多步，步骤之间可以跑其他序列的 decode；
- **连续批处理**：running 序列的 decode 与 waiting 序列的 prefill 同一个 step 预算；
- **prefix cache**：按 block hash 复用 KV；命中后从命中点开始 prefill；
- **paged KV**：固定大小 block（16/32 token），支持共享、换出、抢占；
- **抢占**：显存不足时换出/重算，而不是 OOM 或全局阻塞；
- **可恢复**：prefill 中断后保留已完成的 block/checkpoint；
- **逐槽观测**：`SLOTS` 结构化输出（见 §4.7）。

**不要**在第一版做「多线程 prefill」。GPU 是串行的；要的是**时间切片和状态隔离**。

### 4.6 通用 ExpertStore

接口：

```cpp
struct ExpertKey { int32_t layer, expert; };
struct ExpertBlob { void* data; size_t bytes; QuantLayout layout; };

class ExpertStore {
public:
  virtual size_t blob_bytes(ExpertKey) const = 0;
  virtual bool   fetch(ExpertKey, void* dst, Stream) = 0;      // host -> device
  virtual bool   prefetch(std::span<const ExpertKey>) = 0;     // 异步预热
  virtual bool   contains(ExpertKey) const = 0;
};
```

两层：
- **Cache（VRAM）**：通用槽表；支持可变 blob 大小（按层/角色）；**必须有淘汰策略**
  （现在 `ExpertCache::admit` 不淘汰，见 `expert_cache.cpp:307`）；
- **Source（RAM/文件/远端）**：复用 `ArenaExpertSource` / `FileExpertSource` / `mmap`，
  但 key 从固定 512×48 改成 `ModelSpec` 驱动。

保留现有的三分流：命中 → GPU grouped kernel；未命中 → CPU 池；中间比例 → PCIe。
把 `GMAX`/`kVerifyMaxT` 从「架构常数」改成「调度器预算 + kernel tile 参数」，
并允许分多组处理。

### 4.7 协议与观测

**兼容策略**：先保留现有 line protocol（`GEN/BGEN/T/PP/DONE`），新增结构化行：

```
SLOTS {"t":..., "slots":[{"id":0,"phase":"prefill","read":12000,"total":254000,
        "ttft_ms":null,"tokens":0,"experts_hit":0.93}, ...]}
STAT  {"prefill_queue":3,"prefill_tokens_waiting":420000,"parked":12,"evictions":0}
```

- `serve/server.py` 解析后并入 `/metrics`、`/v1/status`、`/slots`；
- 新增请求 id，`T/PP/DONE` 都带上 id（或保持旧字段 + 新字段，向后兼容）；
- 观测项：每槽阶段/进度、prefill 排队、逐槽专家命中、MTP 链状态、停车占用/驱逐、
  图片展开 token 数、每请求 finish reason。

**先做观测再改调度**：没有槽位视角，无法证明 chunked prefill 有效。

---

## 5. 分阶段实施计划

假设 2–3 人兼职，按「模型图」和「调度器」两条工作流并行。
每个阶段都有**可验收的门禁**；不达标不进入下一阶段。

### P0：基线、观测与实验纪律（第 1–2 周）

**产出**
- 冻结基线：二进制 hash、配置、`/metrics` 快照、`bench/run.py conc|ctx|decode` 数字；
- 一页「实验协议」：何时可占用 GPU、如何停/起、如何回滚（参考 `tools/stageA-window.sh`）；
- **只读观测增强**：在 `serve/server.py` 增加 `/slots` 真实槽位视图（从引擎日志/新 `SLOTS` 行），
  不改引擎；
- 离线工具 `tools/model_inspect.py`：打印任意 GGUF 的元数据、张量角色覆盖、缺失项。

**门禁**
- 能在不重启引擎的情况下复现基线数字；
- 任意目标 GGUF 能生成「哪些张量能映射、哪些不能」的报告。

**风险**：GPU 被生产占满。对策：维护窗口；或申请第三张卡（文档提到宿主第三张 4090D 被别的 pod 占用）。

### P1：ModelSpec + 张量角色 + 架构描述符（第 3–5 周）

**产出**
- `src/model/ModelSpec.{hpp,cpp}`：从 GGUF 读全量几何；
- `ArchRegistry` + `TensorRoles`：Mixtral、Qwen3-MoE、Qwen2-MoE 的描述符；
- `tools/model_inspect.py` 与 C++ 解析结果交叉验证；
- 一份「目标模型矩阵」报告：每个模型的层类型、专家布局、特殊张量、预计工作量。

**门禁**
- 目标 GGUF 的必需张量 100% 映射，形状/类型全部校验通过；
- 对当前 qwen4exp 模型也能生成完整 spec（证明描述能力）；
- **不启动引擎、不改生产**。

### P2：通用 decode MVP（第 6–9 周）

**范围**：单 GPU、batch=1、decode-only（prefill 可以用简单的逐 token/eager 路径）、
标准 MHA/GQA + RMSNorm + RoPE + SwiGLU + softmax top-k MoE（可选 shared expert）。

**产出**
- `src/graph/`：Op/Builder/Capture；
- `src/model/arch/mixtral.cpp`、`qwen3moe.cpp`；
- 新 target `strata-next`，命令行 `--model path.gguf --arch auto`；
- 正确性工具：teacher-forced logits / greedy token 对比 llama.cpp。

**门禁**
- Qwen3-30B-A3B（Q4_K_M，能塞进 24 GB）与 Mixtral-8x7B（Q4，需后续分层）至少一个
  在单卡跑通；
- 与 llama.cpp 同 GGUF、同 ids：**top-1 一致率 ≥ 99.9%**（1K token），
  KL / logits 差异在阈值内；
- 不崩、不 OOM、可重复。

**注意**：Qwen3-30B-A3B 可能能整模进 24 GB，适合验证图；Mixtral 更适合验证后续分层。

### P3：调度器 + 连续批处理 + paged KV（第 10–13 周）

**产出**
- `runtime/Sequence`、`Scheduler`、`KVCache`；
- chunked prefill（默认 2048/4096，可配）、decode 优先、公平份额；
- prefix cache（block hash）；paged KV；
- 新协议 `SLOTS/STAT`；
- 抢占：至少支持「换出到 host」或「重算」之一。

**门禁**
- 4 路并发：一个 100K+ prompt 的 prefill 期间，其他序列的 decode 仍在推进
  （用 `/metrics` 的逐槽 token 间隔证明）；
- 贪心输出与 solo 逐 token 一致（`--pcie-frac 0` 等精确性条件）；
- 每槽观测字段齐全：phase、read/total、tokens、TTFT、finish；
- 无全局锁导致的队头阻塞（用时间线证明）。

### P4：通用专家分层（第 11–15 周，可与 P3 并行）

**产出**
- `runtime/ExpertStore` 接口 + `Arena/File` source 适配；
- 通用 `ExpertCache`：可变 blob、淘汰、profile、自适应、预取；
- 通用 CPU 专家池：形状参数化（先支持 2–3 种 FF 宽）；
- PCIe 分流与 `GMAX` 分组策略参数化；
- Mixtral/MoE 在 24 GB 卡上的端到端跑通。

**门禁**
- Mixtral Q4 在 24 GB 卡上稳定运行，无 OOM；
- 专家命中率、CPU/GPU/PCIe 时间可观测；
- 与 llama.cpp 输出一致率达标；
- 关闭分层（模型能整模放下）时，性能不低于 llama.cpp 的 90%。

### P5：集成、切换与回归（第 16–20 周）

**产出**
- `serve/server.py` 支持 `engine: strata-next`（或新配置）；
- 模型注册/路由：网关按模型名选进程；
- 每个模型的配置模板、启动脚本、压测报告；
- 回滚方案：随时切回旧引擎/旧模型。

**门禁**
- 生产模型 qwen4exp 回归为零：TTFT/吞吐/质量不低于基线；
- 新模型通过网关可服务，OpenAI/Anthropic 双协议、流式、工具正常；
- 24h 浸泡 0 错误、0 串上下文；
- 有完整的 A/B 数据和回滚演练记录。

### P6：高级能力（第二阶段，按需）

- DeepSeek MLA + group routing + sigmoid routing；
- MTP / 投机解码通用化（模型自带 draft head 时启用）；
- 视觉（mmproj）接入；
- 线性注意力/混合层（Mamba/GDN）通用化；
- 多模型同进程、热切换。

### 并行工作流视图

| 周 | 工作流 A：模型图 | 工作流 B：运行时 | 工作流 C：观测/工具 |
|---|---|---|---|
| 1–2 | 读代码/冻结基线 | 读 prefill/verify/scheduler | model_inspect、槽位视图 |
| 3–5 | ModelSpec/Roles/Arch | 调度器设计 | 模型矩阵报告 |
| 6–9 | Graph IR + decode MVP | 调度器原型（离线） | 对照测试工具 |
| 10–13 | 修正确性/量化覆盖 | chunked prefill + paged KV | 逐槽指标 |
| 11–15 | 第二个模型 | ExpertStore 通用化 | 压测/回归 |
| 16–20 | 集成/优化 | 切换/回滚 | 报告 |

---

## 6. 关键设计决策（含理由）

### D1. 输入格式：GGUF 优先，不强制私有 pack

- 新模型直接读 GGUF；私有 pack 只作为「专家分层 + 原生内核」的加速格式保留。
- 理由：通用化的第一诉求是「拿来就能跑」；要求每个模型先跑 `iq_pack.py` 会挡住 90% 的模型。
- 代价：GGUF 的专家张量是 `[in, out, experts]` 堆叠，取单个专家要按 stride 读三段；
  第一版接受这个开销，后续再做可选 pack。

### D2. 量化内核：复用，不重写

- 直接复用 `iq_kernels.cu` / `native_mmvq.cu` / ggml MMQ；新增架构只做「布局适配 + 调用」。
- 第一版支持 Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS；其他类型先 dequant 到 FP16 再算（慢但正确）。
- 理由：量化内核是最难写对的部分，且与架构无关。

### D3. 图捕获：decode 捕获，prefill 先 eager

- decode 形状稳定（batch bucket × 1 token），适合 CUDA Graph；
- prefill 形状随 prompt 变，第一版 eager，避免捕获爆炸；
- 捕获 key = `(arch, batch_bucket, kv_mode, quant_class)`。
- 理由：现有引擎每层两图、每个 `(base,S,L)` 都捕获，已经出现捕获失败回退；
  通用引擎不能把捕获数量做成乘积爆炸。

### D4. KV：paged + 前缀哈希

- block = 16 或 32 token；per-layer block 表；
- 前缀哈希用于跨请求复用；
- 量化先 int8/fp16，q4 后加；
- 理由：这是解决 parking 驱逐、prefix cache、抢占、连续批处理的共同基础设施。
  现有 `conversation_snapshot` 是「整段快照」，4.7 GB 超预算；paged 后按 block 管理。

### D5. 专家缓存：必须有淘汰

- 现有 `admit` 永不淘汰（`expert_cache.cpp:307`），只适合「槽比专家多」或固定 profile；
  通用模型/多模型切换需要 LRU/LFU/heat 淘汰。
- 保留 per-layer 配额（避免全局到达顺序只填前几层，实测 2.97% vs 21.4%）。
- 理由：Mixtral 8 专家、Qwen 128 专家、DeepSeek 256 专家的分布完全不同，
  不能假设 512×48 的固定表。

### D6. 调度器：token 预算制，不做多线程 prefill

- `step()` 按 token 预算分配 prefill chunk 与 decode；
- 长 prompt 分片，片间跑其他序列；
- 抢占用换出/重算；
- 理由：单 GPU 总算力固定；目标是消除队头阻塞，不是并行 kernel。

### D7. 协议：向后兼容 + 结构化扩展

- 保留 `GEN/BGEN/T/PP/DONE`，新增 `SLOTS/STAT` 和请求 id；
- 理由：`serve/server.py` 9.5k 行，双协议/工具/前端都在上面；一次性重写风险太大。

### D8. 旧路径保留为 adapter

- `qwen4exp` 继续走现有 `generate.cpp`/`layer.cpp`/`verify.cpp`；
- 新引擎通过 `LegacyAdapter` 调用同一套接口（或独立二进制）；
- 理由：生产零回归；新引擎不必第一天支持 GDN/QSA/PLE/MTP 这些异形结构。

---

## 7. 文档中的问题 → 改造映射

> 问题编号来自 `docs/项目背景与问题总览.md` §5、`docs/项目路线图与待解问题.md` §3。

| # | 问题 | 根因（代码位置） | 改造归属 | 阶段 | 快速缓解（不改引擎） | 验收指标 |
|---|---|---|---|---|---|---|
| 1 | **prefill 全局串行**：254K≈81–91s，8 并发 TTFT 4.7min | 单线程 serve loop（`generate.cpp:5640`）+ 单例 `Prefill`（`:4186`）+ 单例 `SessionState` + 借用专家槽（`lend/refill`）+ Python `ctl`/`fifo`（`server.py:1744,648`） | **调度器 + Prefill 状态隔离**（P3） | P3 | 调 `STRATA_PREFILL_YIELD_CHUNKS/STEPS`、增大 parking、按提示词长度准入 | 100K prompt 期间其他槽 decode 不中断；TTFT 排队可观测 |
| 2 | **1M 散落事实召回弱**（BABILong 2/15） | 原生窗口 262144 + 网关 RAG 组装的检索损失；未系统评估 YaRN | **引擎支持原生 1M（YaRN + paged KV）+ RAG 改进**（P3/P6） | P3/P6 | 在测试实例试 `--rope-scaling yarn --rope-scale 4`，重跑 NIAH/BABILong | 同一套 QA 在 1M 上的召回率；与 RAG 方案 A/B |
| 3 | 批槽 `timings` 缺失/错挂；惩罚参数不生效 | 批槽路径 `run_slots/commit_slots` 与 solo 路径字段不一致；`docs/BATCHING.md` Limits 明说惩罚不生效 | **调度器/采样统一**（P3） | P3 | 修 `DONE`/`timings` 的槽位归属；批槽补惩罚 | 1/2/4 路 timings 字段完整；惩罚与 solo 一致 |
| 4 | 长上下文只有 thinking、没有正文 | **主因已定位（2026-10-18）**：prompt/工具结果里的 `<|endoftext|>`/`<|im_end|>` 字面量被模型复述→引擎当 EOS 提前停止；不是输出预算，也不是单纯长上下文。残余“计划完即 EOS”模式待查（`docs/reports/CLAUDE-EARLY-STOP-2026-10-18.md`） | **server/template + gateway 消毒**（P0/P5 观测） | P0 | 网关转义特殊 token 字面量；serve 模板标记与消息内容分开编码；记录 stop token id / parser state | 含特殊 token 的请求不再 thinking-only；finish reason 可解释 |
| 5 | Claude 早停：该调 tool 没调 | **同一主因**：工具参数 JSON 在特殊 token 处被截断，未完成调用被 `frontend.py:560-575`（#211）静默丢弃；模板/工具解析是次因 | **server/template** | P0 | 对比 Anthropic 原始请求与渲染后 prompt；检查 stop 序列；对未完成 tool call 留痕 | tool_call 率与官方端点 A/B；坏 JSON 可观测 |
| 6 | 图片 token 从 100k 直接超 1M | 图片展开 token 数不可见；`strata-vision --max-tokens 1024` 与上下文守卫未对齐 | **引擎输出图片 token 数 + 网关守卫** | P0/P3 | 在 server 记录每张图 `n_tokens`，请求前做预算；限制单请求图片数 | 100k+图片请求不超窗；日志有实际 token 数 |
| 7 | 一直调用同一个 tool | 批槽惩罚不生效（#3）+ 采样/模板 | **调度器/采样 + server** | P3 | 开 `presence_penalty`/`repetition_penalty`；tool 结果去重 | 重复 tool 调用率下降 |
| 8 | 原生网页不监控并行 | 已解决（Vue3 并发监控台）；`/slots` 仍是单槽 | **观测协议**（P0） | P0 | 从 `/concurrency` + 引擎日志拼槽位视图 | 能看到每个真实槽 |
| 9 | 并发小、速度慢 | 批槽 4 上限、`GMAX/kVerifyMaxT=8`、prefill 串行、GPU 硬上限 | **P3 + P4** | P3/P4 | 先调 `--batch`/`--batch-mtp`、前缀缓存、parking | 4/8 路聚合吞吐；单路 TTFT |
| 10 | RAG 服务可能不稳定 | 网关全内存、无持久化、重启清空 | **网关（非引擎）** | 独立 | 持久化会话/嵌入缓存；健康检查/降级 | 网关重启后会话可恢复；错误率 |

### 7.1 可观测性盲区 → 对应改造

| 盲区 | 现在 | 改造后 |
|---|---|---|
| 4 个批槽谁在跑、进度 | `/slots` 永远 1 个 | `SLOTS` 每槽 phase/read/total/tokens/TTFT |
| 批槽 MTP 链状态 | 只有全局日志 | 每槽 `chain_on`、drafts/accept |
| 逐槽/逐层专家命中 | 只有请求结束一个全局值 | 每槽 hit/miss、CPU/PCIe/VRAM 时间 |
| prefill 排队 | 不可见 | `prefill_queue`、`waiting_tokens`、预计 TTFT |
| 停车占用/驱逐 | 只有日志 | `parked`、`parked_bytes`、`evictions` |
| 图片 token 数 | 不可见 | 每请求 `image_tokens` |
| 并行下 timings | 偶发缺失/错挂 | 统一结构 + 请求 id |

---

## 8. 验证与验收

### 8.1 正确性

| 层级 | 方法 | 门禁 |
|---|---|---|
| 单 op | numpy/torch 参考 + 现有 `*_parity` | 误差在阈值内 |
| 模型 | 同 GGUF、同 ids，与 llama.cpp 对比 teacher-forced logits | top-1 ≥99.9%；KL 阈值 |
| 批处理 | solo vs batch 逐 token | 贪心完全一致（精确性条件） |
| 前缀缓存 | 命中/不命中路径 | 输出一致 |
| 抢占/恢复 | 换出后恢复 | 输出一致 |
| 长上下文 | NIAH/BABILong/RAG 套件 | 不低于基线；有 A/B |

### 8.2 性能

| 指标 | 基线 | 目标 |
|---|---|---|
| 单路 decode | 现状（IQ3_XXS ~50–60 tok/s） | 新模型不低于 llama.cpp 90% |
| 4 路聚合 | 现状 | 提升 ≥20% 或证明瓶颈 |
| 长 prompt TTFT | 254K ≈81–91s | 排队可观测；decode 不被冻结 |
| 显存 | 24 GB 内 | 不 OOM；有 headroom |
| 内存 | 216 GiB 内 | 不超；parking 可控 |

### 8.3 稳定性

- 24h 浸泡、混合贪心/采样、断连/取消、OOM 注入、引擎重启；
- 0 错误、0 串上下文、可自动恢复。

### 8.4 切换与回滚

- 每个模型独立配置；网关按模型名路由；
- 保留旧二进制/旧配置；
- 回滚演练至少一次；
- 任何切换都需要维护窗口和用户同意。

---

## 9. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| **范围蔓延**：想一次支持所有架构 | 永远交付不了 | 用 §1 的 MVP 边界；每阶段一个模型 |
| **GPU 不可用**：生产占满 2 张卡 | 无法实验 | 维护窗口；申请第三张卡；CPU/小模型先验证 |
| **数值不一致**：量化/累加顺序 | 质量回退 | 先 FP16 参考，再逐类型对比；top-1/KL 门禁 |
| **性能回退**：通用图不如专用内核 | 用户可感 | 先正确后优化；旧路径保留；按模型切换 |
| **CUDA Graph 捕获爆炸** | 启动慢/显存涨 | decode 按 bucket 捕获；prefill eager |
| **专家分层改动破坏现有缓存** | 生产回归 | 新目录/新 target；旧路径不动；A/B |
| **llama.cpp fork 维护成本** | 长期负担 | 只作为参考/测试 oracle，不作为唯一主线 |
| **测试基建缺失**（无 CI、部分 parity 目标建不出） | 改坏不知道 | P0 补最小测试集；每个 PR 跑固定子集 |
| **团队学习曲线** | 进度慢 | 学习路线 + 每阶段 pairing/评审 |
| **密钥/配置泄漏** | 安全 | 配置文件不进文档；引用打码 |

---

## 10. 接下来两周就能做的事（不碰生产）

1. **冻结基线**：记录 `build/strata` 的 hash、`strata-iq3_xxs-{a,b}.json` 的 args（打码）、
   `/metrics` 快照、`bench/run.py conc|ctx|decode` 的当前数字。
2. **跑通现有测试**：
   ```bash
   cd ~/Strata
   ./.venv/bin/python -m unittest serve.test_server -v
   ./.venv/bin/ctest --test-dir build --output-on-failure -E '^(ple_parity|platform_memory_test)$'
   ```
3. **写 `tools/model_inspect.py`**：输入任意 GGUF，输出：
   - 元数据表（arch/层数/隐藏维/heads/experts/topk/rope）；
   - 张量名 → 角色候选的覆盖报告；
   - 缺失/多余/形状异常清单；
   - 对 Mixtral、Qwen3-MoE、Qwen2-MoE 各跑一遍。
4. **写 `ModelSpec` 的 C++ 原型**（只解析，不构图）：从 GGUF 读全量几何，替换
   `ModelGeometry` 的默认值；用当前 qwen4exp 模型做回归（解析结果应与硬编码一致）。
5. **设计 `SLOTS/STAT` 协议**：先在 Python 侧用日志拼出真实槽位视图，验证字段够用，
   再决定引擎侧怎么输出。
6. **画两张图**：
   - 「现有 engine 的 10 个串行点」；
   - 「新 scheduler 的 step 时间线（decode + chunked prefill）」。
7. **写一页 ADR**：为什么保留旧路径、为什么不做多线程 prefill、为什么 GGUF 优先。
8. **确认目标模型**（见 §11），下载/准备对应的 Q4 GGUF（注意 `/shared` 只读，权重放那里要管理员操作；
   本地盘只放小模型）。

---

## 11. 待你决策的点

这些问题会改变计划的工作量和顺序，建议先定：

1. **目标模型优先级**：
   - A. Qwen3-30B-A3B（与现有 Qwen 家族接近，Q4 能进 24 GB，适合先验证图）
   - B. Mixtral-8x7B（结构最简单，但 Q4 约 26 GB，必须用专家分层，适合验证 L2）
   - C. Qwen2-57B-A14B（带 shared expert，验证共享专家）
   - D. DeepSeek-V2-Lite（MLA + group routing，难度最高）
   **建议顺序：A → B → C → D。**
2. **是否接受「一模型一进程 + 网关路由」的过渡形态**（而不是一个进程多模型）？
3. **是否允许引入 llama.cpp 作为临时旁路**（小模型、快速可用），同时保留 Strata 主线？
4. **GPU 实验资源**：能否申请第三张卡，或固定每周维护窗口？
5. **时间盒**：MVP 是 8 周还是 16 周？如果只有 4 周，建议只做 P0+P1+离线原型，
   不要承诺端到端新模型。
6. **生产兼容**：`qwen4exp` 是否必须全程零回归？（建议是）

---

## 12. 附录

### A. 当前模型元数据（实测）

```
general.architecture = qwen4exp
qwen4exp.block_count = 48
qwen4exp.embedding_length = 2560
qwen4exp.attention.head_count = 24
qwen4exp.attention.head_count_kv = 2
qwen4exp.attention.key_length = 256
qwen4exp.attention.value_length = 256
qwen4exp.expert_count = 512
qwen4exp.expert_used_count = 10
qwen4exp.expert_feed_forward_length = 640
qwen4exp.expert_shared_feed_forward_length = 640
qwen4exp.full_attention_interval = 4
qwen4exp.ssm.state_size = 128
qwen4exp.ssm.time_step_rank = 48
qwen4exp.ssm.conv_kernel = 4
qwen4exp.ssm.group_count = 16
qwen4exp.ssm.inner_size = 6144
qwen4exp.hyper_connection.count = 4
qwen4exp.hyper_connection.low_rank = 320
qwen4exp.rope.freq_base = 10000000.0
qwen4exp.rope.dimension_sections = [11, 11, 10, 0]
qwen4exp.context_length = 262144
qwen4exp.ple.layers = [1]
qwen4exp.ple.ngram_size = 3
qwen4exp.ple.heads_per_ngram = 8
qwen4exp.embedding_length_per_layer_input = 160
```

### B. 目标模型矩阵（第一阶段）

| 模型 | GGUF arch | 注意力 | 专家 | shared | 难点 | 优先级 |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | `qwen3moe` | GQA + RoPE | 128 / top-8 | 以实际 GGUF 为准 | 标准 MoE，最接近现有家族 | P1 |
| Mixtral-8x7B | `llama`（专家字段） | GQA + RoPE | 8 / top-2 | 无 | Q4 仍超 24 GB → 必须分层 | P1 |
| Qwen2-57B-A14B | `qwen2moe` | GQA + RoPE | 64 / top-8 | 有 | 共享专家 + 更大模型 | P2 |
| OLMoE-1B-7B | `olmoe` | MHA/GQA | 64 / top-8 | 无 | 小，适合快速验证 | P2 |
| DeepSeek-V2-Lite | `deepseek2` | **MLA** | 64 路由 + 2 共享 / top-6 | 有 | MLA + group routing | P3 |

> 上表的专家数/是否 shared 以实际下载的 GGUF 元数据为准；`tools/model_inspect.py` 应先核对。

### C. 新目录建议

```
src/model/        ModelSpec, ArchRegistry, TensorRoles, arch/*.cpp
src/graph/        op.hpp, builder.cpp, capture.cpp
src/runtime/      sequence.cpp, scheduler.cpp, kv_cache.cpp, expert_store.cpp
src/program/      serve_next.cpp
src/legacy/       qwen4exp adapter（包装现有代码）
tools/            model_inspect.py, golden_compare.py, perf_gate.py
tests/            model/, graph/, runtime/
```

### D. 参考文档

- 现有学习路线：`docs/plans/ENGINE-LEARNING-ROADMAP.md`
- 引擎文档：`~/Strata/docs/DETAILS.md`、`HOW_IT_WORKS.md`、`BATCHING.md`、`MULTI_GPU.md`、`SSE-FORK.md`
- 项目问题：`docs/项目背景与问题总览.md` §5–§7、`docs/项目路线图与待解问题.md`
- 内核/内存：`include/strata/core/layer.hpp`、`include/strata/core/expert_cache.hpp`、`include/strata/plan/plan.hpp`
- 压测：`~/bench/report/REPORT.md`、`~/bench/1M上下文精度测试报告-2026-10-07.md`

---

## 13. 一页总结

```
现状：qwen4exp 专用；几何/张量/内核/工具全硬编码；但量化内核 + 专家分层 + HTTP 层是资产。
目标：L1 架构通用 + L2 运行时通用；L3 多模型后置。
路线：分层重写——中层（模型图/调度）重写，底层（内核/分层）保留，上层（HTTP）保留，旧路径做 adapter。
顺序：P0 基线/观测 → P1 ModelSpec/角色 → P2 decode MVP → P3 调度器 → P4 专家分层 → P5 集成。
原则：先正确后性能；先单模型后多模型；先标准 MoE 后 MLA/线性注意力；生产零回归。
红线：不停服、不压快道、不泄密钥、结论带实测。
```
