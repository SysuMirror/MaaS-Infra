# 从 Qwen 专有到通用引擎 + 自适应内存适配（V2，2026-10-21）

> 本文回答两个问题：
> **① 怎么把现在这套只认 Qwen 的引擎，改成能跑任意 MoE 模型的通用框架？**
> **② 怎么做到"用户只给 GPU/CPU 内存和模型路径，系统自己判断能不能跑、并自动算出最优权重放置"？**
>
> 前身是 `GENERIC-MOE-ENGINE-PLAN.md`（2026-10-17，下称 V1）。V1 的架构判断成立，本文做三件事：
> **把证据更新到 10-21 的真实行号**、**把"自动放置"从一句话补成可实施的求解器设计**、
> **和已有 M0–M4 性能改造排在同一张时间表上**（`ENGINE-OPTIMIZATION-PLAN-M0-M4-2026-10-21.md`）。
>
> 证据来自两轮只读源码调查（架构专有性 / 内存与放置逻辑），关键结论都在正文标了 `文件:行号`。
> 红线不变：服务对外在线；重启先经同意；压测只打 lane A；密钥不进文档。

---

## 0. 一页纸

### 结论一：不是"为 Qwen 优化过"，是"只认 Qwen"

三条独立证据：

1. **门禁**：`include/strata/artifact/gguf_reader.hpp:610`
   ```cpp
   if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this engine requires 'qwen4exp'";
   ```
   调用点在 `gguf_reader.cpp:65`、`native_head.cpp:38,126`、`native_dense.cpp:108`。

2. **只从 GGUF 读 2 个几何量**：`src/program/generate.cpp:2087-2115` 只覆盖
   `expert_count` / `expert_used_count`（再加 4 个 rope 键）；层数、隐维、QSA 维数、GDN 维数、
   中间维、门控残差全部来自 `layout.hpp:40-72` 的默认值。代码注释自己写着
   "canonical defaults; the model file overrides the MoE shape below"。

3. **同一组几何在 6 处各有一份字面量**（见 §1.2）。所以**改几何不是改一个结构体，
   而是逐 kernel 改契约**：CPU 专家、prefill、CUDA 分组专家、router、verify、plan 各写一遍。

### 结论二：放置是"数出来的槽 + 离线热度 + 粗调"，不是求解出来的最优

- `--expert-cache auto`（`generate.cpp:3196-3218`）：
  `slots = (free − reserve − mtp_bind) / max_blob`，再用 `profile.size()` 截断。
- 有 profile 时能按每个 `(layer, expert)` 的真实 blob 开槽（`generate.cpp:3290-3306`，`open_sized()`），
  同显存约多装 **30%**——但**默认按层配额是关的**（`--expert-cache-per-layer` 默认 0），
  不开它槽位按到达顺序填，实测命中率 **2.97%**；按层分 8 槽/层 **21.4%**、64 槽/层 **70.4%**（书 07 §7.5）。
- 热度表 `expert-profile.bin` 是**离线脚本**（`Strata/tools/make_profile.py`）用路由 trace 生成的；
  运行期只有 `adapt_every=4` / `adapt_swaps=96` / 衰减 0.7 / 收益差 ≥1.5 这一套局部换入换出。
- **已经有一个规划器 `strata-plan`**（`src/plan/plan_main.cpp`，`include/strata/plan/plan.hpp`），
  但它：几何写死 Qwen、池大小钉在 5.943 GB、**主引擎从不调用**，只有 `strata-plan` / `strata-device`
  两个自检工具在跑。也没有 dry-run / plan-only 入口。

所以准确说法是：**打包（量化/布局）是特化的；放置是启发式的；规划器有壳子，没接线。**
好消息是——"自动最优放置"不用推倒重来，而是**把已有的零件（槽表、真实 blob 尺寸、热度、
自适应执行器、plan 骨架）接上一个有目标函数的求解器**。

### 结论三：路线

| 阶段 | 做什么 | 产出 | 碰线上？ |
|---|---|---|---|
| **G0** | `model_inspect.py`：任意 GGUF → 几何/张量角色/"缺什么" | 离线报告 | 否 |
| **G1** | `ModelSpec` + 架构注册表 + 层类型数组（替换 `if (arch==...)`） | 新目录 `src/model/` | 否 |
| **G2** | **放置求解器**：泛化 `strata-plan`，给内存预算出方案 + 判可行性 | 离线 CLI + JSON | 否 |
| **G3** | 通用 decode MVP（Mixtral / Qwen3-MoE 级别的标准 MoE） | `strata-next` 二进制 | 否（旁路） |
| **G4** | 运行时接通：分层缓存按 plan 执行 + 在线自适应 | 新引擎可用 | 是（先 A） |
| **G5** | 多模型/热切换 + 生产 adapter 收口 | 网关可路由 | 是 |

**与 M0–M4 的关系**：M0/M1 用现有引擎立刻拿收益（1–2 周）；**G0–G2 纯离线、不碰 GPU**，
可与 M0/M1 并行（2–3 周）；G3 之后才和 M2（拆门铃）抢人力/GPU。详见 §5。

---

## 1. 现状证据

### 1.1 硬阻断点（更新到 2026-10-21 行号）

| # | 阻断点 | 证据 | 难度 |
|---|---|---|---|
| B1 | 架构守卫只认 `qwen4exp` | `gguf_reader.hpp:610`；`gguf_reader.cpp:65`；`native_head.cpp:38,126`；`native_dense.cpp:108` | 低 |
| B2 | 几何默认值兜底 | `layout.hpp:40-72`（`n_embd=2560`、`n_layers=48`、`n_expert=512`、`n_ff=640`）；`generate.cpp:2087-2115` | 高 |
| B3 | 层类型二选一 | `layout.hpp:84-86`（`is_qsa_layer` = `layer%4==3`）；`layout.cpp:251-282` 强制恰好 12 个 QSA | 高 |
| B4 | 张量名/角色写死 | `LayerView::name` → `blk.<l>.<suffix>`；`layout.cpp` 的 `check_all` 要求全套名字 | 中 |
| B5 | 每层强制共享专家 + 门控残差 | `layer.cpp:540-561`；`layout.hpp:66-67`（`hc=4 / hc_lr=320`） | 中 |
| B6 | 专家布局固定 3 角色 | `expert_source.cpp` 的 round-robin；`Strata/tools/iq_pack.py:429` 的 `expert_layout()` | 中 |
| B7 | 原生内核定形状 | GDN `S=128`（`native_gdn.cu:37`）；QSA `HD=256,G=12`（`qsa_decode_attn.cu:24-25`）；GR 10240→320→2560（`fused_gr.cu:3-4`） | 高 |
| B8 | PLE 私有 sidecar | `ngram.hpp:40-56`（头维 160、3-gram、8 头、卷积 4、表行 320,001,536、EOS 248044）；只挂第 1 层（`generate.cpp:2405-2460`） | 高 |
| B9 | pack 是自造契约 | 4 个固定 bin 名 + `index.txt` **19 字段**（`weights.cpp:40-52,78-88,188-200`）；`native_experts.txt` v3/v4（`expert_layout.hpp:26-42,86`） | 中 |
| B10 | 窗口行数上限 8 | `kVerifyMaxT=8`（`verify_kernels.hpp:28`）；`GMAX=8`（`s2_expert_grouped.cu:1360`）；`MAXT=8`（`kernels/cpu/expert.hpp:169`） | 中 |
| B11 | 特殊 token / 模板 / tool-call 是 Qwen 方言 | 引擎默认 EOS `{248044,248046}`（`generate.cpp:422-424`）、turn `248045`（`:453-455`）、图像 pad `248056`（`:5578-5584`）；serve 三处重复（`server.py:61,305,1197`）、模板兜底（`:3334-3337`）；控制 token 与 XML tool-call（`frontend.py:69-78,424-430,484-514`） | 中 |
| B12 | MTP 是 Qwen 特供草稿层 | `mtp.hpp:15-33`、`mtp.cpp:234,515-520`（固定张量名）；`generate.cpp:3003-3010` 用 `static const ModelGeometry draft_geometry{}` | 高 |

> **B2 是最容易被低估的一条**：V1 时代以为"几何写死在两个结构体里"，实际是**六份副本**（§1.2）。
> 这决定了通用化的工作量——不是"改默认值"，是"把契约抽出来"。

### 1.2 同一组几何的六份副本（"改一处不够"的证据）

| 副本 | 位置 | 里面写死了什么 |
|---|---|---|
| 1. 模型布局 | `include/strata/core/layout.hpp:40-72` | 2560 / 48 / 640 / 512 / QSA 24·2·256 / GDN 128 / hc 4·320 |
| 2. CPU 专家 | `include/strata/kernels/cpu/expert.hpp:41-52,56-59` | `H=2560, FF=640, NE=512, BB=18, BLOB=1,382,400` |
| 3. prefill | `src/prefill/prefill.cpp:102`；`kernels.hpp:78-79,116-117` | `N=2560, HC=4, D=10240, LR=320, K=10, NE=512`；softmax over 512、top-10 |
| 4. CUDA 分组专家 | `src/kernels/cuda/s2_expert_grouped.cu:54-60` | `H=2560, FF=640, ROW_GU=640` |
| 5. router | `layer.cpp:581-584`；`native_router.cu:223`；`verify.cpp:771-775` | 融合路径仅当 `n_expert==512 && k==10` |
| 6. 规划器 | `include/strata/plan/plan.hpp` | 又一份 Geometry + `expert_blob=1382400` |

**通用化的验收标准之一**：新增模型时，这六处一份都不该改。

### 1.3 可以直接复用的资产（不要重写）

| 资产 | 位置 | 为什么通用 |
|---|---|---|
| GGUF 解析 / 多分片 | `gguf_reader.hpp` | 通用 v3 解析；只有守卫那一行是模型相关（而且通用键**已被要求存在但只校验不消费**，`gguf_reader.hpp:616-621`） |
| 量化 / dequant 内核 | `iq_kernels.cu`、`native_mmvq.cu`、`kernels/cpu/*` | 按 ggml block 参数化 |
| MMQ / 融合专家 kernel | `prefill/moe_mmq.cu`、`moe_fused*.cu` | llama.cpp 上游 + 本仓泛化 |
| 专家 arena / pinned / mmap | `expert_source.cpp`、`pinned.cu`、`platform/memory.cpp` | 按 `(layer, expert)` 取 blob |
| 专家 VRAM 缓存 | `expert_cache.cpp` | 槽表 + `open_sized()` + profile 反查，通用 |
| CPU 专家池 | `kernels/cpu/pool.cpp` | 调度协议通用，形状要参数化 |
| **规划器骨架** | `src/plan/plan_main.cpp`、`plan.hpp` | 已有"预算 → 是否可以装下"的模型，只缺泛化 |
| **自适应执行器** | `generate.cpp:5277-5395`（换入换出） | 已有异步拷贝 + 迟滞 + 每轮上限 |
| **在线热度回写** | `--expert-profile-save`（`generate.cpp:5278-5292`） | 已有 heat 持久化 |
| 观测 | `STRATA_STEP_STATS`、`/metrics` | 逐窗口账，正好喂给求解器 |
| Python 服务层 | `serve/server.py` | 双协议/SSE/工具与模型无关（模板部分见 B11） |

### 1.4 为什么不直接换 vLLM / llama.cpp

- **vLLM / SGLang**：假设权重放得进显存。本模型专家 42.9 GB、单卡 24 GB，**必然放不下**。
- **llama.cpp**：能 mmap/offload，但放置粒度是"整层/整张量"，**没有"每层每专家按热度驻留"**
  ——这正是本系统在 24 GB 上跑 125B 级模型的全部价值。
- **KTransformers 类**：思路接近（GPU 注意力 + CPU 专家），但默认"整块专家放 CPU"，
  没有"哪些专家值得上 GPU"的求解。

所以路线不是换底座，而是**保留底座（量化/分层/池），重写中层（模型描述 + 调度 + 放置求解）**。

---

## 2. 目标与边界

### 2.1 三层"通用"

| 层 | 含义 | 本方案 |
|---|---|---|
| **L1 架构通用** | 同一份二进制加载多种标准 GGUF MoE，不改代码 | G1–G3 |
| **L2 运行时通用** | 专家分层、KV、批处理与几何解耦 | G4 |
| **L3 服务通用** | 多模型按名字路由、热切换 | G5（先"一模型一进程"） |

### 2.2 第一阶段能力边界（写死）

- decoder-only；MHA/GQA；RMSNorm；RoPE（含 M-RoPE 分段）；SwiGLU；
- MoE：softmax top-k，可选 shared expert；不做 group-limited / sigmoid routing；
- 量化：Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS；其他先 dequant 到 FP16（慢但正确）；
- **不做**：MLA、GDN/线性注意力、PLE、MTP、视觉——留在 legacy adapter，第二阶段接；
- tokenizer / chat template 留在 Python 侧，引擎只收 token ids。

### 2.3 非目标

- 不追求一个二进制同时跑多模型；
- 不为通用牺牲现有模型性能（legacy 零回归是硬门禁）；
- 不做训练框架。

---

## 3. 通用化设计：模型是数据，不是代码

### 3.1 核心原则

> **所有与架构有关的东西，必须能以"描述符 + 元数据"表达；C++ 里只留通用算子。**

判断标准：新增一个模型时，**只允许改描述符/配置，不允许加 `if (arch == ...)`**。
做不到就是抽象漏了。

### 3.2 四层结构

```
┌──────────────────────────────────────────────────────────────┐
│ serve/            HTTP/SSE/tokenizer/chat template（保留）    │
├──────────────────────────────────────────────────────────────┤
│ runtime/          Scheduler · KV · Sequence · ExpertStore     │ ← 重写（G4）
│ graph/            Op · Builder · Capture                      │ ← 新写（G3）
│ model/            ModelSpec · ArchRegistry · TensorRoles      │ ← 新写（G1）
├──────────────────────────────────────────────────────────────┤
│ core/ kernels/    arena · pinned · expert_cache · quant/CPU池 │ ← 保留，参数化
├──────────────────────────────────────────────────────────────┤
│ legacy/qwen4exp   现有 generate/layer/verify/session          │ ← 原样保留（生产零回归）
└──────────────────────────────────────────────────────────────┘
```

新代码进新 target `strata-next`，**不碰生产二进制**。

### 3.3 ModelSpec：从元数据来，不从默认值来

当前状况值得单独说：GGUF 里通用的几何键（`block_count`、`embedding_length`、`head_count`…）
**已经被要求存在，但只做校验、不消费**（`gguf_reader.hpp:596-621`）——
也就是说"读元数据"的管道已经铺好了，只差把值接进去。

| 字段 | GGUF 键 | 用途 |
|---|---|---|
| 层数 | `block_count` | 放置、KV、切分 |
| 隐维 | `embedding_length` | 形状校验 |
| 注意力 | `attention.head_count` / `head_count_kv` / `key_length` / `value_length` | KV 预算、kernel |
| FFN | `feed_forward_length` | dense 层 |
| 专家 | `expert_count` / `expert_used_count` / `expert_feed_forward_length` | 路由、blob 切分 |
| 路由 | `expert_gating_func` | 路由算子 |
| 共享专家 | `expert_shared_count` | 永远驻留 |
| 位置编码 | `rope.*`（含 `dimension_sections`） | M-RoPE / 普通 RoPE |
| 层类型 | `full_attention_interval`、`ssm.*` | 混合层（第二阶段） |
| 量化 | 每张量的 `ggml_type` | kernel 选择、blob 大小 |

原则：**未知键只警告**；**已知但形状不符，启动前拒绝**（先跑离线 `model_inspect`）。

### 3.4 张量角色：声明式候选表

```cpp
// model/arch/mixtral.cpp
ROLE("attn.q",        {"blk.{l}.attn_q.weight", "blk.{l}.wq.weight"});
ROLE("attn.k",        {"blk.{l}.attn_k.weight"});
ROLE("attn.v",        {"blk.{l}.attn_v.weight"});
ROLE("attn.o",        {"blk.{l}.attn_output.weight"});
ROLE("ffn.router",    {"blk.{l}.ffn_gate_inp.weight"});
ROLE("ffn.gate_exps", {"blk.{l}.ffn_gate_exps.weight"});
ROLE("ffn.up_exps",   {"blk.{l}.ffn_up_exps.weight"});
ROLE("ffn.down_exps", {"blk.{l}.ffn_down_exps.weight"});
```

- 一个角色多个候选名；加载时校验形状/类型/是否按 expert 堆叠；
- **专家 blob 不再假设 gate/up/down 打包在一起**：按描述符生成 `blob(l,e)`。

### 3.5 图与算子（先正确，再快）

```
Embedding · RMSNorm · RoPE · MatMul(quant) · Attention(GQA)
SiLU/GELU · Mul · Add · Softmax · TopK · Sigmoid
MoE_Route · MoE_Expert · MoE_Combine · LMHead
```

decode 按 `(batch_bucket, kv_mode)` 捕获 CUDA Graph；prefill 先 eager。

### 3.6 服务层也是"专有"的（B11，单独一条工作流）

引擎侧只认 token id，但 **serve 层把 Qwen 的方言写进了代码**：

| 项 | 位置 | 通用化做法 |
|---|---|---|
| tokenizer 路径 / 文件集 | `server.py:3243,3280-3291` | 由模型描述文件指定 |
| chat template | `server.py:3334-3337`（优先 `.jinja`，兜底 Qwen 模板） | 只允许模板文件，删掉兜底 |
| EOS / turn / 特殊 token | `server.py:61,305,1197,1306`；引擎 `generate.cpp:422-424,453-455` | 由 `specials` 配置注入 |
| 控制 token 剥离 | `frontend.py:69-78` | 配置驱动 |
| tool-call 解析（XML 方言） | `frontend.py:424-430,484-514` | 按模型声明 parser（qwen_xml / hermes / json） |
| 预分词正则 | `Strata/tools/strata_tokenizer.py:46-60`（`QWEN35_PATTERN`） | 从 tokenizer.json metadata 选 pattern |
| 图像 pad id / M-RoPE | `generate.cpp:5578-5584`；`mrope.hpp:11` | 模型配置；视觉编码器本身是通用 mtmd |

这一层不涉及 GPU，**可以独立于 G1–G3 先做**，风险低。

### 3.7 兼容层

- `qwen4exp` 继续走现有 `generate.cpp`/`layer.cpp`/`verify.cpp`，一条分支不改；
- 新引擎需要旧能力（PLE/MTP/GDN）时通过 adapter 调用或路由回旧二进制；
- **生产门禁**：旧模型 TTFT/吞吐/输出零回归。

---

## 4. 自适应适配：从"数槽"到"求解"

### 4.1 用户看到的形态

```bash
strata plan \
  --model /path/to/model.gguf \
  --gpu-mem 22G --gpu-count 1 \
  --cpu-mem 180G \
  --ctx 32768 --concurrency 4 \
  --workload chat        # chat | batch | longctx
```

输出两部分：

```
可行性：可以运行（余量 3.2 GiB）
  权重：dense 4.5 GiB + 专家 39.9 GiB（24,576 个，1.25–2.22 MB）
  显存驻留：11,900 / 24,576 个专家（48.4%），预测命中 91%（按 chat 路由分布）
  上下文：最多 65,536 token（4 并发时 32,768）
  预计速度：单请求 ~38 tok/s，4 并发 ~15 tok/s·每请求（**未校准，仅相对排序**）

放置方案（前 5 层示例）：
  L0  驻留 512/512      L1  驻留 388/512      ...
  L47 驻留 64/512
警告：专家总量 39.9 GiB > 主机可用 27 GiB，需要 mmap（首读慢，实测 34–72 ms/token）
```

引擎启动时跑同一套计算：**放不下就拒绝启动并给出"差多少 / 怎么办"**，而不是 OOM 或跑到一半卡死。
现有引擎在"缓存 0 槽"时已经会给缺口与建议（`generate.cpp:3248-3267`），但**没有 dry-run，
也不会回答"这个模型能不能跑"**——那正是 G2 要补的。

### 4.2 三步：可行性 → 求解 → 运行期自适应

#### 第一步：可行性判定（只读元数据与张量表）

```
显存必需 = dense + 共享专家 + 输出层
         + KV(ctx, concurrency, kv_type)
         + workspace(batch, shape)
         + reserve（驱动/碎片/草稿头，实测校准）

可运行 ⟺ 显存必需 ≤ GPU 可用显存
         且 专家总量 ≤ 主机可用内存，或 允许 mmap
```

两个边界单独报：

- **最小可运行配置**（`ctx=4096, batch=1`）：超过 GPU 容量 ⇒ 这个模型在该硬件上跑不了
  （除非换更小量化或切分到更多卡）。
- **最大上下文**：`ctx_max = (显存 − 权重 − workspace − reserve) / kv_per_token`。

#### 第二步：放置求解（离线可算，启动时算一次）

**决策变量**：每个 `(layer, expert)` → `VRAM` / `PCIE`（锁页 + DMA）/ `CPU`（现算）/ `DISK`（mmap）。

**目标函数**（最小化每窗口时间）：

```
T_window ≈ Σ_layers [ max(T_gpu(l), T_fetch(l)) + T_cpu(l) + T_barrier ]
T_cpu(l)   = Σ_{未驻留} p(l,e) · c_cpu(size_e)
T_fetch(l) = Σ_{走 PCIe} size_e / B_h2d
T_gpu(l)   = f(rows, 活跃专家数, 量化类型)
```

**约束**：

1. `Σ_{驻留} size_e ≤ 显存预算`（真实 blob，不用 `max_blob`）；
2. `Σ_{非驻留} size_e ≤ 主机预算`，否则 mmap；
3. **每层配额下限**（防"按到达顺序填满前几层"，2.97% vs 70.4%）；
4. KV 与驻留共享显存：`驻留 + KV + workspace + reserve ≤ 容量`；
5. 每层至少 1 槽，保证任何路由都不至于全落 CPU。

**算法**：

| 规模 | 方法 | 复杂度 |
|---|---|---|
| 单层、专家 ≤ 64 | 精确 DP / ILP（HiGHS/CBC） | 毫秒级 |
| 全局（24k blob / 4–6k 槽） | **按 `收益/字节` 贪心** + 每层拉格朗日价格 λ 调平 | O(N log N) |
| 多卡 | 先按层切（枚举切点），再每卡内部贪心 | 同上 |

`benefit(l,e) = p(l,e) · (c_cpu(size_e) − c_gpu(size_e))`。
贪心对背包有 (1−1/e) 保证；λ 让每层边际收益相等，从而满足"每层配额"这个软约束。

> **关键洞察**：现在的 `slots = (free−reserve)/max_blob` 等价于
> "所有专家收益相同 + 所有 blob 一样大"的退化贪心。换成真实 benefits/size，
> **先把 plan 生成出来、喂给现有 profile 机制就能验证收益**——不用等新运行时。

#### 第三步：运行期自适应

```
每 N 个窗口（或 M 个 token）：
  1. 更新每个 (l,e) 的 EWMA 路由计数（复用现有 heat 结构）
  2. 用同一套求解器重算 plan
  3. 差异超过阈值 θ 才换（迟滞，防抖动）
  4. 每轮最多换 K 个（沿用 --adapt-swaps 语义）
  5. 记录"预测命中率 vs 实际命中率"，偏差大就触发重校准
```

现有的执行器可以直接复用：`adapt_every=4` / `adapt_swaps=96` / 衰减 0.7 / 收益差 ≥1.5 /
异步 `cudaMemcpyAsync` + 上一轮未落地则跳过（`generate.cpp:5277-5395`）。
新方案只是**把"选谁换"从局部规则换成全局目标**。

预取（M2 之后）：

- **路由预测**：用 router 权重算下一层 top-k（Pre-gated MoE），提前 fetch；
- **层间相关性**：相邻 token/层路由高度相似（Mixtral-Offloading 的观察）；
- 现有 `probe_pcie_h2d_gbps` + staging 机制已具备，预取只是"提前发起"。

### 4.3 成本模型从哪来（校准，不靠拍脑袋）

引擎里其实**已经有两套成本模型**，泛化比新写便宜：

| 已有成本模型 | 位置 | 现在用来做什么 | 复用方式 |
|---|---|---|---|
| `--layer-split auto` | `generate.cpp:2710-2863` | 搜索最优切分：每层 `0.33 ms @5080`、未命中 `~190 ms/路由质量单位`、第 r 名质量 `(r+1)^-1.2` | 换成真实 `c_gpu/c_cpu`，并**按层类型计价**（现在假设每层同价，混合层会切偏） |
| `pcie_frac` probe | `generate.cpp:1179-1246` | 实测 H2D 带宽 → 份额 | 直接作为 `B_h2d` |
| step-stats | `STRATA_STEP_STATS` | 逐窗口 `step_ms / rows / keeps` | 拟合 `T_gpu(rows, experts)` |

新增需要测的：

| 系数 | 怎么测 | 工作量 |
|---|---|---|
| `c_cpu(size, quant)` | 构造 S 行 × E 专家 miss，测 CPU 池 | 半天 |
| `c_gpu(size, quant)` | 同构造，走命中路径 | 半天 |
| KV 读取代价 | 变 ctx 测 `step_ms` 斜率 | 已有数据可拟合 |
| reserve / workspace | 变 batch/ctx 测启动余量 | 半天 |

**没校准过的系数，plan 只能给相对排序，不能给绝对 tok/s**——CLI 输出必须标明。

### 4.4 现在离"自动最优放置"还差什么（逐条对照）

| 差距 | 现状证据 | G2/G4 怎么补 |
|---|---|---|
| 没有统一目标函数 | `expert-cache auto` 只"装满字节"；`layer-split auto` 只优化 decode 窗口；二者不共享目标 | 一个 `plan()`，输出同时给 cache 与 split |
| 预算顺序固定、不能反推 | 权重 → 会话 → 草稿 → 缓存依次分配，每步 `cudaMemGetInfo`（`generate.cpp:2267-2280,2901-2903,3167-3172`） | 先求解再分配 |
| 子项估算靠常数 | prefill `160 + 0.66 MiB/token`、drafter `1000 MiB`、窗口 `96 MiB`、vision `700 MiB` | 由 ModelSpec 计算 + 校准 |
| 没有 dry-run / 布尔"能跑吗" | 主引擎 grep `plan-only / dry-run` 无命中；失败 = `cudaMalloc` 报错退出 1 | `strata plan` + 启动预检 |
| 主机 RAM / 磁盘不在同一预算 | `--resident-*` / mmap 是独立分支；`setup.py:612-624` 在切分时直接删 RAM 预算 | 三档一起解 |
| 冷启动成本不进决策 | 专家 arena 8–10 分钟（0.07–0.14 GiB/s） | 目标函数加"加载时间"项（可切换） |
| profile 是离线产物 | `make_profile.py` 生成，引擎启动时不能按硬件重算 | 启动时用 ModelSpec + 预算重解 |
| 没有闭环校正 | 加载后只打印剩余显存 | 把实测 free/命中率回灌 |

### 4.5 与现有 pack / profile / 旋钮的关系

| 现有产物 | 本质 | 新方案里变成 |
|---|---|---|
| `packs/<name>/dense.bin` + `index.txt` | 预转换 dense + 19 字段契约 | **可选加速缓存**；没有也能直接读 GGUF |
| `native_experts.txt` | 每个 `(layer,expert)` 的真实 blob 偏移/大小 | 求解器**输入**（替代 `max_blob`） |
| `expert-profile.bin` | 离线路由热度（8 B/专家） | 求解器**初始分布**；运行期被 EWMA 取代 |
| `--expert-cache auto` | `(free−reserve)/max_blob`，profile 截断 | 求解器的**退化基线**（A/B 对照） |
| `open_sized()` | 有 profile 时按真实 blob 开槽（+30%） | 求解器输出直接决定每个槽的大小 |
| `--expert-cache-per-layer` | 按层配额（默认 0） | 变成求解器的硬约束（始终开） |
| `--resident-experts/--resident-budget-gib/--resident-soft` | 主机常驻专家的预算 + 热→冷填充 | 求解器的第二档（RAM tier） |
| `--expert-profile-save` | 运行期回写 heat | 自适应闭环的持久化 |
| `--adapt-every/--adapt-swaps` | 局部换入换出 | 求解器的**执行器** |
| `--split-skip-if-fits` | 能单卡就撤销切分 | 求解器的"切分=0"特例 |
| `--trim-stage-weights` | 每卡只加载自己层段 | 求解器的一个自由度 |
| `strata-plan` / `strata-device` | 未接线的规划器骨架 | **G2 的直接起点** |

### 4.6 多卡与层切分

- 先做**按层切分**（`--layer-split` 已有，管线本身与模型无关）；
- 每张卡各自跑单卡求解；共享专家与 router 复制（很小）；
- **修掉 `auto` 的"每层同价"假设**（`generate.cpp:2774-2835`）——混合 GDN/QSA 层实际不同价；
- 不做对称共享专家池（`--peer-device` 是主从语义，V1 已论证）。

### 4.7 用现有模型验算一下（说明"数槽"损失在哪）

真实数据：48 层 × 512 专家；单专家 blob **1,305,600–2,329,600 B**（两种层布局）；
专家总量 42,912,972,800 B；生产单卡驻留约 **4,105 槽**（书 07，较早）/
多卡配置报 **6,427 槽**（`CURRENT-VERSION-2026-10-21`）。

- **按 `max_blob` 数槽**：`(free−reserve)/2,329,600`。若 free−reserve ≈ 9.6 GB，
  得到 ≈ 4,105 槽。这是"最坏情况"假设。
- **按真实大小 + 热度**：同一预算下，先装 1,305,600 B 的小 blob，再装大 blob，
  再乘上"profile 有候选"的截断——`open_sized()` 的实测收益是**同显存多装约 30%**。
- **再按收益/字节排序**：把"永远不会被路由到的专家"挤出去，理论上还能再提一档
  （具体多少要跑 §6 的离线对照才知道，不在这里编数）。

**这就是为什么 G2 值得做**：它不改变运行时，只改变"选哪些专家、每个槽多大"，
而现有 `profile` 机制已经能承载这个输出。

---

## 5. 路线与排期

### 5.1 依赖关系

```
M0（四个开关，1 周）──► M1（kStagingBlobs，1 周）──► M2（拆门铃，1–2 周）──► M3（prefill 同窗，1–2 周）
                                                          │
G0 离线勘察（3 天）──► G1 ModelSpec（1–2 周）──► G2 放置求解器（2–3 周）──► G3 通用 decode（3–4 周）──► G4 接通（3–4 周）
                                                          ▲
                                              G2 的 plan 可以先喂给现有引擎验证
```

- **G0–G2 不需要 GPU、不改线上**，可与 M0/M1 并行；
- **G3 之后需要 GPU**，与 M2 争资源——建议 M2 完成后再启动 G3，或只在夜间窗口跑；
- **G2 的产出可立刻用**：plan 写成"哪些 `(layer,expert)` 驻留"的清单，现有 profile 机制就能吃。

### 5.2 时间估算（人周，2–3 人兼职；**估算不是承诺**）

| 阶段 | 内容 | 人周 | 需 GPU | 需停服 |
|---|---|---|---|---|
| G0 | `model_inspect.py` + 模型矩阵报告 | 1 | 否 | 否 |
| G1 | ModelSpec + ArchRegistry + 2 个架构描述符 + 层类型数组 | 3–4 | 否 | 否 |
| G2 | 求解器（泛化 `strata-plan`）+ CLI + 校准 | 4–6 | 少量 | 否 |
| G3 | Graph IR + 通用 decode（Mixtral/Qwen3-MoE） | 6–8 | 是 | 否（旁路） |
| G4 | 运行时接通 + 在线自适应 | 6–8 | 是 | 是（先 A） |
| G5 | 多模型/切换/回归 | 3–4 | 是 | 是 |

### 5.3 建议的第一周动作（不碰服务）

1. `model_inspect.py`（G0）对 3 个 GGUF 出报告：现模型（对照组）、Qwen3-30B-A3B（能塞进 24 GB）、
   Mixtral-8x7B（需要分层）。
2. **离线复算放置**（半天）：用 `native_experts.txt` 的真实 size + `expert-profile.bin` 的热度，
   对比"`max_blob` 数槽"与"真实 size + 收益贪心"的驻留集合与预测命中率。
   **如果差异不明显，G2 降优先级。**
3. 把结论写成一页报告。

---

## 6. 验收：用现在的模型当 oracle

**在信任求解器之前，先让它预测已知答案。**

| 验收项 | 判据 |
|---|---|
| 描述能力 | 现模型（qwen4exp）能被 ModelSpec 完整描述，0 个未知张量 |
| **放置预测**（离线） | 用真实 blob 大小 + 生产热度表，预测命中率与实测 step-stats 偏差 **≤3pp** |
| **收益**（离线） | 同显存预算下，预测 `CPU experts / 层窗` 比现状低 ≥15%（直接对应 70 ms 里的 CPU 段） |
| 可行性判定 | `--gpu-mem` 设 8G/12G/16G：分别正确输出"不能跑 / ctx 很小 / 能跑" |
| 通用 decode（G3） | 与 llama.cpp 同 GGUF 同 ids：top-1 一致率 ≥99.9%（1K token） |
| 生产零回归（G4/G5） | 旧模型 TTFT/吞吐/输出逐项不劣化 |

> 放置预测过不了，**不要继续 G3**——说明成本模型错了。

---

## 7. 风险

| 风险 | 表现 | 缓解 |
|---|---|---|
| 范围爆炸 | "通用"变成"支持所有架构" | §2.2 边界写死；每阶段一个模型矩阵 |
| 通用路径慢 | 新引擎只有 llama.cpp 的 70% | 门禁 ≥90%，否则只当 oracle |
| 求解器过拟合 | 换流量模式后放置变差 | 在线 EWMA + 迟滞 + 偏差触发重校准 |
| 主机内存不够 | 专家 42.9 GB，当前可用 27 GiB | 必须支持 mmap 降级；plan 显式报"需要 mmap" |
| 冷启动变慢 | 新放置导致首读变多 | 目标函数加"加载时间"项 |
| 人力冲突 | 与 M2/M3 抢人 | G0–G2 离线并行；G3 排在 M2 后 |
| 兼容性回归 | 新代码影响现有模型 | 新 target/新目录；生产二进制不动 |
| **六份几何副本漏改** | 改了一处、别处仍按 2560/512 算 | §1.2 当检查表；单测覆盖每份副本 |

---

## 8. 论文清单（你下载，我读）

标记：**●必读** / ○选读；★= 先读的 6 篇。arXiv 号可能有误，下载时以标题为准。

### 8.1 放置与 offloading（对应 §4）

| 标记 | 论文 | arXiv | 为什么读 |
|---|---|---|---|
| ★● | **FlexGen: High-Throughput Generative Inference of LLMs with a Single GPU** | 2303.06865 | "给定 GPU/CPU/磁盘预算求最优放置+调度"的线性规划原型 |
| ★● | **MoE-Infinity: Efficient Sparse MoE Inference with Offloading and Activation-aware Prefetching** | 2401.14361 | 专家缓存 + 成本模型 + 激活感知预取，最接近"每专家驻留决策" |
| ★● | **Fiddler: Speeding Up MoE-based LLM Inference with Fine-grained Resource Management** | 2402.07033 | GPU/CPU 协同算专家；决定"哪些层必须常驻" |
| ★○ | **Fast Inference of Mixture-of-Experts Language Models with Offloading**（Mixtral-Offloading） | 2312.17238 | 最简基线：LRU + 推测预取，当对照组 |
| ★● | **Pre-gated MoE: Algorithm-System Co-Design for Fast and Scalable MoE Inference** | 2308.12066 | 用 router 预测下一层专家做预取 |
| ● | **Klotski: Efficient MoE Inference via Expert-Aware Multi-Batch Pipeline** | 2502.06888 | 多批流水 + 只预取热专家；从实测算力/IO 比自动搜调度 |
| ○ | **ZeRO-Infinity: Breaking the GPU Memory Wall** | 2104.07857 | 多级存储的内存规划数学（训练向） |
| ○ | **PowerInfer: Fast LLM Serving with a Consumer-grade GPU** | 2312.12456 | 稠密模型的"热神经元上 GPU、冷留 CPU" |
| ○ | **DynaExq: Dynamic Expert Quantization for Scalable MoE Inference** | 2511.15015 | 预算约束下"精度+驻留"联合分配（2025-11） |
| ○ | **HOBBIT: A Mixed Precision Expert Offloading System** | 2402.14310 | 混合精度 + 放置联合优化 |

### 8.2 运行时与调度（对应 G3/G4 与 M3）

| 标记 | 论文 | arXiv | 为什么读 |
|---|---|---|---|
| ★● | **Sarathi-Serve: Chunked Prefills and Stall-free Scheduling** | 2403.02310 | chunked prefill + 解码优先，M3/调度器直接参考 |
| ● | **Efficient Memory Management for LLM Serving with PagedAttention**（vLLM） | 2309.06180 | paged KV 基础 |
| ○ | **SGLang: Efficient Execution of Structured LM Programs**（RadixAttention） | 2312.07104 | 前缀树复用，替代整段停车快照 |
| ○ | **DistServe** / **Splitwise** | 2401.09670 / 2311.18677 | prefill/decode 分离部署，M3 的另一条路 |
| ○ | **Llumnix: Dynamic Scheduling for LLM Serving** | 2406.03243 | 多实例动态迁移，L3 参考 |
| ○ | **A Survey of LLM Inference Systems** | 2506.21901 | 全景补盲 |

### 8.3 通用化与多卡

| 标记 | 论文 | arXiv | 为什么读 |
|---|---|---|---|
| ○ | **Alpa: Automating Inter- and Intra-Operator Parallelism** | 2201.12086 | 多卡自动切分 |
| ○ | **ServerlessLLM: Low-Latency Serverless Inference** | 2401.14351 | 大权重快速加载，G5 部署 |
| ○ | **DeepSpeed-Inference** | 2207.00032 | 多卡 + offload 的工程取舍 |

### 8.4 阅读顺序（两周）

FlexGen → MoE-Infinity → Fiddler → Pre-gated MoE → Klotski → Sarathi-Serve。

---

## 9. 附录

### A. 关键实测数据

| 项 | 数值 | 出处 |
|---|---|---|
| 专家总量 | 42,912,972,800 B（≈39.96 GiB），48 层 × 512 专家 | `packs/iq3_xxs/native_experts.txt` 头 |
| 单专家 blob | 1,305,600 – 2,329,600 B（两种布局） | 同上（逐层统计） |
| dense 权重 | 4.522 GiB（引擎口径） | `book/06` §6.6 |
| 驻留槽数 | 4,105（单卡较早，书 07）/ 6,427（多卡报告） | `book/07` §7.1；`CURRENT-VERSION-2026-10-21:49` |
| 专家缓存显存 | 10,651 MiB；arena 40,925 MiB；加载后 free 1,183 MiB | `CURRENT-VERSION-2026-10-21:49-50` |
| 三档每层窗 | CPU 5.38 / VRAM 18.36 / PCIe 5.41 | `~/Strata/strata-iq3_xxs-a.log:200` |
| 一窗时间 | 92.50 ms = CPU 70.00 + 等待 21.14 + commit 1.63 | 同上 |
| PCIe 实测 | 22.7 GB/s（→ pcie_frac 0.55） | lane A 启动日志 |
| 冷启动 | 8–10 分钟（0.07–0.14 GiB/s，读 40 GiB arena） | `CURRENT-VERSION-2026-10-21:84` |
| mmap vs arena | 71.97 / 34.78 ms/token vs 19.41 ms/token | `generate.cpp:3086` 注释内实测 |
| 主机内存 | 216 GiB 总 / 当前可用 27 GiB | `free -g`，2026-10-21 |
| GPU | 宿主 3 × 4090D 24G；本服务两条 lane 各占一张 | `nvidia-smi`；lane profile |
| 每条 lane CPU | `taskset` 16 核（cgroup 32 核是两条合计） | `run-iq3_xxs-{a,b}.sh` |

### B. 术语

| 词 | 含义 |
|---|---|
| blob | 一个专家的权重块（gate/up/down 切片），本模型 1.25–2.22 MB |
| 驻留 / resident | 专家常驻显存 |
| 三级存储 | VRAM 热缓存 → 主机锁页 arena → 磁盘 mmap |
| plan | 求解器输出的放置方案 |
| oracle 验收 | 用已知答案的旧模型验证新求解器 |

### C. 相关文档

| 文档 | 关系 |
|---|---|
| `GENERIC-MOE-ENGINE-PLAN.md`（V1，10-17） | 架构判断来源；本文更新行号并补放置求解器 |
| `ENGINE-OPTIMIZATION-PLAN-M0-M4-2026-10-21.md` | 性能改造主线；G3/G4 与 M2/M3 有重叠 |
| `ENGINE-CODEBASE-AND-OPTIMIZATION-PLAN-2026-10-21.md` | 源码证据底稿 |
| `book/07-专家三级存储与命中率.md` | 三级存储与命中率实测 |
| `book/06-引擎启动与内存计划.md` | 显存预算与 `slots` 公式 |
| `book/20-解码窗口的解剖.md` | 一窗 92.5 ms 的分解 |

---

## 一句话收尾

通用化的关键不是"重写引擎"，而是**把"模型"从代码里搬到数据里**——
今天同一组几何在六个地方各写了一遍，这就是"专有"的真实成本。
自适应放置的关键不是"更聪明的缓存"，而是**把"数槽"换成"有目标函数的求解"**——
而且骨架（`strata-plan`）、输入（真实 blob 尺寸）、执行器（`adapt_*`）都已经在仓库里了。

两件事都能从离线开始、不碰线上，并且能用现在的 Qwen 模型当标准答案来验证：
**在把新引擎放到公网之前，先证明它能算对已经知道答案的题。**