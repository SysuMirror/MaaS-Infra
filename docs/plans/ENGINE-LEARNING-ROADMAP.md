# Strata 推理引擎学习路线（2026-10-17）

> 读者：要动手改造引擎的团队成员。
> 目标：**4 周内**从「能跑服务」到「能独立定位一条链路、改一处代码、用数据证明没改坏」。
> 配套：《从专有到通用：Strata MoE 引擎改造方案》`GENERIC-MOE-ENGINE-PLAN.md`。
>
> **先读**：`~/.agent/goal.md` → `docs/项目背景与问题总览.md` → 本文。
> 版本基线：引擎 **0.1.38**，生产二进制 `~/Strata/build/strata`，两个单卡实例
> `strata-a`（8091 / GPU0）/ `strata-b`（8092 / GPU1），配置见 `strata-iq3_xxs-{a,b}.json`。

---

## 0. 先建立三个正确预期

### 0.1 Strata 不是通用引擎，它是「一个模型的全栈垂直优化」

仓库自己的架构守卫写得很直白：

```cpp
// include/strata/artifact/gguf_reader.hpp:575-600
if (arch->s != "qwen4exp")
    return "architecture is '" + arch->s + "', this engine requires 'qwen4exp'";
```

它的价值不在「通用 Transformer 图」，而在这四件事：

1. **超稀疏 MoE 的三级存储**：VRAM 热专家缓存 → pinned RAM 全量专家 arena → SSD/GGUF 兜底。
2. **CPU/GPU 真正并行**：GPU 算命中专家，CPU 池同时算未命中专家（doorbell），PCIe 再分走一部分。
3. **投机解码**：模型自带 MTP 草稿层 + prompt lookup，一次验证多个 token。
4. **面向单机小显存的整套工程**：量化内核、KV 分级、会话停车、批槽、前缀缓存、多卡流水。

**所以「通用化」不是把 48 层改成一个配置项那么简单**；要分清哪些是模型图（该通用化）、
哪些是运行时（该保留并抽象）、哪些是内核（尽量复用）。这是改造方案的主线。

### 0.2 一次请求真正经过哪些层

```
HTTP 客户端
  │  OpenAI /v1/chat/completions 或 Anthropic /v1/messages
  ▼
serve/server.py                     ← Python：协议、tokenizer、chat template、排队、SSE
  │  stdin:  GEN <max_new> [keys] <id,id,...>
  │  stdout: PP / T / DONE / ERR
  ▼
src/program/generate.cpp            ← C++：serve 主循环（单线程）、prefill、decode、调度
  │
  ├─ src/prefill/prefill.cpp        ← 读提示词（分块 8192）
  ├─ src/core/verify.cpp            ← 一次验证窗口（最多 8 行）
  ├─ src/core/layer.cpp             ← 48 层：GDN/QSA + MoE + 门控残差
  ├─ src/core/expert_source.cpp     ← 专家三分流：VRAM / PCIe / CPU
  └─ src/core/mtp.cpp               ← 草稿层
```

**关键事实**：引擎没有 JSON 解析器、没有 tokenizer。配置 JSON 由
`serve/server.py:3166` 读取并转成 argv；引擎只认命令行和「一行一条命令」的文本协议。
这个协议是学习链路的最佳切口。

### 0.3 当前模型到底长什么样（先记住这张表）

来自真实 GGUF 元数据（`general.architecture = qwen4exp`）：

| 项 | 值 | 含义 |
|---|---|---|
| 层数 | **48** | `qwen4exp.block_count` |
| 隐藏维 | **2560** | `embedding_length` |
| 注意力 | **24 Q heads / 2 KV heads / head_dim 256** | GQA，12 层全注意力 |
| 全注意力层 | **每 4 层一次**（layer 3,7,…,47，共 12 层） | `full_attention_interval=4` / 代码 `layer % 4 == 3` |
| 其余 36 层 | **GDN / DeltaNet 线性注意力** | `ssm.*`，state_size=128，v_heads=48 |
| 专家 | **每层 512 个，每 token 选 10 个** | `expert_count` / `expert_used_count` |
| 专家 FF 宽 | **640** | 每个专家 gate/up/down |
| 共享专家 | **每层 1 个** | `ffn_*_shexp` |
| 门控残差 | **4 条流，低秩 320** | `hyper_connection.count=4, low_rank=320`（代码里的 `hc` / GR） |
| PLE | **只在第 1 层** | 3-gram 哈希，16 个 head × 160 维，表 28.8 GB |
| 词表 | **248320** | `token_embd` / `output` |
| 原生上下文 | **262144** | 超窗需 rope scaling（linear / yarn） |
| 图像 token | **248056** | `<|image_pad|>` |
| EOS | **248044 / 248046** | 引擎默认 |

**一个专家 blob 多大？** `3 × 2560 × 640 × 18/64 = 1,382,400 B ≈ 1.32 MiB`
（`include/strata/kernels/cpu/expert.hpp:41`）。
48 × 512 × 1,382,400 B ≈ **33.97 GB**，这就是 RAM 里的全量专家 arena。

**每 token KV 多大？** 按 `include/strata/plan/plan.hpp:91-100` 的公式：
12 个全注意力层 ×（2×2×256 个 int8 值 + 32 B scale + 32 B indexer）≈ **13.1 KB/token**。
262K = 3.4 GB；1M = 13.1 GB（可放 RAM，靠 KV streaming 只把热窗口放 VRAM）。

---

## 1. 预备知识清单（缺什么补什么）

打勾后再进入阶段 1：

- [ ] Transformer 解码器：embedding → attention → FFN → residual → lm_head；prefill 与 decode 的区别
- [ ] MoE：router、top-k、softmax renormalize、shared expert、负载不均衡
- [ ] GGUF/ggml：tensor 名称、block 量化（Q4_K / Q6_K / Q8_0 / IQ4_XS）、`gguf-py`
- [ ] CUDA 基础：stream、event、pinned memory、CUDA Graph capture、shared memory、occupancy
- [ ] 投机解码：draft / verify / acceptance、greedy 等价性
- [ ] 服务并发：continuous batching、chunked prefill、prefix cache、KV paging（概念即可）
- [ ] 本项目名词：doorbell、三级存储、expert cache、parking、batch slot、chain、PLE

推荐外部材料（不必先全读，按需查）：
vLLM 的 PagedAttention/continuous batching 论文与文档、llama.cpp 的 `llama.cpp/src/llama-model.cpp`
中 MoE 图构建、ggml 的量化 block 定义、CUDA Graph 官方文档。

---

## 2. 分阶段路线（建议 4 周，约 15–20 个有效工作日）

每个阶段都有：**读什么 → 回答什么问题 → 动手做什么 → 什么算学会**。
所有「动手」默认是**只读/离线/单测**；任何要占用 GPU 或重启服务的实验，
先看 §5 的安全边界。

### 阶段 0：全局与术语（0.5–1 天）

**读**
- `~/Strata/README.md`、`docs/HOW_IT_WORKS.md`、`docs/DETAILS.md` 的 *How it works*
- `~/Strata/docs/SSE-FORK.md`、`docs/BATCHING.md`、`docs/MULTI_GPU.md`
- `~/docs/项目背景与问题总览.md` §3–§10；`~/docs/项目路线图与待解问题.md`
- `~/docs/deployment/Strata-项目全景描述.md` §3–§6（中文速览）

**必须能回答**
1. 125B 模型为什么能放进 24 GB 显存？三级存储各放什么？
2. prefill 和 decode 各算什么？为什么本项目瓶颈在 prefill？
3. doorbell 解决什么问题？它和「一层延迟」的 bug 是什么关系？
4. 双通道（8091/8092）为什么是两个独立引擎，而不是一个引擎分两张卡？
5. `--batch 4`、`--batch-mtp`、`--layer-split` 三者分别是什么并行？

**动手**
- 画一张自己的「一次请求」数据流图（纸/画板），标出 Python/C++/GPU/CPU/RAM 边界。
- 打开 `/shared/pressure/pressure.json` 看当前宿主压力；`nvidia-smi`、`free -g`、`taskset -pc` 对照。

**验收**：不看文档讲 10 分钟，能画出上面 §0.2 的图并解释每条箭头。

---

### 阶段 1：服务层与引擎协议（1–1.5 天）

**读（按顺序）**
1. `serve/server.py:1240` `Service.fifo`：非 batch 模式下一把锁罩住整个请求。
2. `serve/server.py:3166` 配置读取；`:1080` `engine_args()` 把 JSON 转 argv。
3. `serve/server.py:330-420` `StrataEngine.__init__`：`Popen([exe, "--serve", *args])`、等待 `READY`、`_pump` 线程。
4. `serve/server.py:550-635` `_control`：读 `PP/T/DONE/ERR`。
5. `serve/server.py:637-781` `generate_batched`：`self.ctl` 只罩住「准入 + 读 prompt + 首 token」；
   slot 的并发 decode 由 `slot_q` / `slot_busy` 管理。
6. `src/program/generate.cpp:4032` 起 serve 段；`:5063-5130` stdin 读线程与 `in_lines`；
   `:5640-5650` 主调度循环；`:5735-5805` `GEN/GENI` 解析。
7. `_control` 的目标行：`PP`、`T`、`DONE`、`ERR`；batch 的 `BGEN/BADM/BT/BDONE/BSTOP`。

**必须能回答**
1. 非 batch 模式为什么一次只能跑一个请求？是哪把锁、在哪一行？
2. batch 模式下，prefill 为什么仍然串行？`self.ctl` 持有多久？
3. `GET /slots` 为什么永远只有一个槽？数据从哪来？
4. `T` 和 `DONE` 之间引擎还可能发什么？`DONE` 的 15 个字段各是什么？
5. 客户端断开时，`STOP` / `BSTOP` 分别怎么走？

**动手（不碰生产）**
- 读 `serve/test_server.py` 的 `MockEngine`，跑：
  ```bash
  cd ~/Strata
  ./.venv/bin/python -m unittest serve.test_server -v
  ```
- 用 `tools/strata_tokenizer.py` 把一句话转成 token ids，理解「引擎只收 ids」。
- 在纸上手写一轮 `GEN 16 1,2,3` 的完整 stdout 序列。

**验收**：能解释「HTTP 请求 → 文本协议 → 引擎 → 回到 SSE」的每一步，并指出串行点。

---

### 阶段 2：模型加载、权重布局与内存规划（2–3 天）

**读（按顺序）**
1. GGUF 元数据：用 `build/strata-gguf` + `third_party/llama.cpp/gguf-py` 打印当前模型（见 §4 命令）。
2. `include/strata/artifact/gguf_reader.hpp:340-470` `GgufFile`；`:501` 多 shard；`:575` 架构守卫。
3. `include/strata/core/weights.hpp:41-96` `WeightKind` / `WeightRef`；`src/core/weights.cpp:64` pack 文件编号、`:89` `pool_bytes`、`:144` `load`。
4. `tools/iq_pack.py`：GGUF → 原生 pack（`index.txt` / `native_experts.txt` / `dense.bin`）。
5. `src/core/layout.cpp:45-166`：
   - `LayerView::name` → `blk.<l>.<suffix>`
   - `check_one` / `check_layer` / `check_all` 要求哪些张量
   - `is_qsa_layer` 的 `layer % 4 == 3`
6. `include/strata/core/layout.hpp:27-53` `ModelGeometry`：**所有默认常数在这里**。
7. 专家两条路：
   - `src/core/expert_source.cpp:292` `FileExpertSource::open`（mmap）
   - `:2560` `ArenaExpertSource::open`（pinned RAM 全量）
   - `src/core/expert_cache.cpp:161/237/307` 槽分配、`slot_of`、`admit`（**不淘汰**）
8. `include/strata/plan/plan.hpp:22-152` 内存规划公式（KV、state、cache slots）。
9. `src/core/pinned.cu` / `src/platform/memory.cpp`：pinned arena 与 `mlock` 限制。
10. `src/core/native_dense.cpp` / `native_head.cpp`：哪些张量走原生 GGUF、哪些走 pack。

**必须能回答**
1. `--pack`、`--native`、`--ple-gguf`、`--mtp` 分别加载什么？缺一个会怎样？
2. 一个专家 blob 的 1,382,400 B 是怎么算出来的？为什么 gate/up/down 放在一个 blob？
3. `--expert-cache auto` 的槽数是怎么算的？KV resident、dense、MTP、workspace 各占多少？
4. 为什么 `ExpertCache::admit` 不淘汰？全局槽和 per-layer 槽的命中率差异（2.97% vs 21.4% vs 70.4%）说明了什么？
5. PLE 表为什么不在 VRAM、也不在普通 RAM？`--ple-io direct|mmap|ram` 的区别？
6. `--trim-stage-weights` 为什么能释放 VRAM 给专家缓存？

**动手（离线）**
```bash
cd ~/Strata
# 1) 打印元数据
PYTHONPATH=third_party/llama.cpp/gguf-py ./.venv/bin/python - <<'PY'
import gguf
r = gguf.GGUFReader("/home/cloud/Strata-data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
for k, v in r.fields.items():
    if k.startswith(("qwen4exp.", "general.architecture", "tokenizer.ggml.eos")):
        print(k, "=", v.contents() if hasattr(v, "contents") else v)
PY
# 2) 看 pack 清单
head -5 ~/Strata-data/packs/iq3_xxs/index.txt
head -20 ~/Strata-data/packs/iq3_xxs/native_experts.txt
# 3) 规划器（只读，不起服务）
./build/strata-plan --help 2>&1 | head -20
```
- 手算：`48*512*1382400`、`262144*13056`、当前 24 GB 卡大约能放多少槽。
- 用 `tools/make_profile.py --help` 看专家 profile 的格式；用 python 读 `data/expert-profile.bin`
  的前 16 字节（`STRP` + 版本 + 层数 + 专家数 + 槽数）。

**验收**：能独立解释「模型文件 → pack → 显存/内存/SSD → 槽位」的全过程，并能算出任意显存下的槽数。

---

### 阶段 3：单 token 前向（3–5 天，最核心）

**读（按顺序，先粗后细）**
1. 驱动主循环：`src/program/generate.cpp:1076` `main` → `:7042` `session_loop` / `:7037` `session_run_token`
   → `:1081` `lm_head` → `src/kernels/cuda/sampler.cu:977`。
2. `include/strata/core/session.hpp:30-122` `SessionState`；`src/core/session.cpp:54-139` 大小/初始化。
3. `src/core/layer.cpp:1142` `block_layer_pre` 与 `:1291` `block_layer_post`：**一层的完整 op 顺序**。
4. 两种 mixer：
   - `src/core/layer.cpp:223-335` `gdn_layer`（36 层）：qkv → conv+SiLU → L2 norm(q,k) → beta/gate → 递归 → RMSNorm·sigmoid → `ssm_out`。
   - `src/core/layer.cpp:848-995` `qsa_layer`（12 层）：indexer K → K/V → q/gate 拆半 → indexer top-k → gather → attention → sigmoid gate → `attn_output`。
5. 门控残差（GR / hyper-connection）：
   - `include/strata/kernels/gr.hpp`
   - `src/core/layer.cpp:1218-1250` 读、`:1233/1301` 写
   - `src/kernels/cuda/fused_gr.cu`
   - 重点：**4 条流**（`hc=4`），`R` 是 `4 × 2560`，不是 `1 × 2560`。
6. MoE：
   - `src/core/layer.cpp:355-392` `moe_route`：BF16 router → top-10 → doorbell publish
   - `src/core/layer.cpp:1294` `moe_combine_parts`
   - `include/strata/core/layer.hpp:104-190` 的 MoE 缓冲区与「为什么 `parts` 必须属于本层」
7. PLE：`src/core/layer.cpp:1157-1195`、`src/kernels/ngram.cpp:167-208`、
   `src/ngram/ple_reader.cpp:421-484`、`include/strata/kernels/ngram.hpp:31-102`。
8. 参考实现：`ref/load.py`（懒加载单个专家做 FP32 对照）；`bench/micro/*_parity.cpp` 里的
   `gdn_parity` / `moe` / `gr` 对照思路。
9. 图形捕获：`src/core/session.cpp:191` `session_capture`（每层两个图：`pre` 到 router，`post` 从 combine 到残差）。

**必须能回答**
1. 48 层里哪 12 层是全注意力？为什么是 `layer % 4 == 3`？
2. GDN 的 q/k/v 怎么切？为什么 SiLU 在 split 之前？v 为什么不 L2 norm？
3. QSA 的 indexer 选的是什么（key 的 block），top-k 2048 是什么意思？
4. `hc_attn_*` / `hc_ffn_*` 的两组读写分别在 attention 和 FFN 的哪一侧？
5. router 为什么必须用 BF16 激活？（注释里「最高代价的舍入」）
6. 专家输出 `parts` 为什么不能跨层复用？doorbell 的「一层延迟」bug 是什么？
7. PLE 的 3-gram 怎么变成 16 个表行？为什么它是模型结构的一部分，不是 drafter？
8. 一层为什么捕获成两个 CUDA Graph，而不是一个？

**动手（离线/单测优先，GPU 实验见 §5）**
```bash
cd ~/Strata
# 只跑的、不需要完整模型的 kernel 对照测试（需要 GPU，但不占生产服务时可在维护窗口跑）
./.venv/bin/ctest --test-dir build --output-on-failure --timeout 60 \
  -R 'gdn_parity|gr_parity|shared_expert_parity|router_top10_parity|ple_parity' 
```
- 用 `ref/load.py` 取 `blk.3.attn_q.weight` 与 `blk.3.ffn_gate_exps.weight` 的一个专家，打印 shape/dtype。
- 画一张「一层」的 op 图，标出 buffer 名（`bb.mixed`、`bb.inject`、`bb.block_out`、`R`、`parts`）。
- 把 `include/strata/core/layer.hpp:104-190` 的注释逐段翻译成自己的话。

**验收**：能在纸上默写一层的 op 顺序（GDN 与 QSA 各一遍），并解释每个 buffer 的生命周期。

---

### 阶段 4：prefill、KV 与前缀缓存（2 天）

**读**
1. `include/strata/prefill/prefill.hpp:43-176`：`init / relayout / bytes_needed / run / set_stage / on_chunk`。
2. `src/prefill/prefill.cpp:665` `init`、`:780` `carve`、`:1156` `bytes_needed`、`:1304` `run`。
3. `run` 内：`:1362` 分块循环；`:1379-1422` embedding；`:1425-1458` PLE 异步；`:1502-1630` 专家流式与 Stager；`:1645` 逐层；`:2600-2665` 收尾。
4. KV：`include/strata/core/layer.hpp:197-260` `QsaState`（fp16/int8/q4/hybrid + resident/streamed/ring）。
5. 会话快照/停车：`src/core/conversation_snapshot.cpp`、`conversation_cache.cpp`；
   `generate.cpp:4688-4809` 停车，`:5937-6027` 恢复。
6. 前缀缓存与 checkpoint：`generate.cpp:5927-6100`、`:6306-6440`；
   参数 `--prompt-cache` / `--prompt-cache-every` / `--prompt-cache-root`。
7. **串行的真正原因**：
   - 单线程 serve loop：`generate.cpp:5640-5650`
   - 单例 `Prefill` 对象：`generate.cpp:4186`，内部只有一套 chunk buffer/stream/ring/stager
   - 单例 `SessionState`：prefill 直接写主 session
   - 借用专家缓存槽：`lend`/`refill`（`:6204-6270`）
   - Python 侧：`server.py:1744`（非 batch）、`:648-729`（batch 的 `ctl`）
   - 协作式让出：`generate.cpp:6326-6373`（`STRATA_PREFILL_YIELD_CHUNKS=2`、`_STEPS=12`）

**必须能回答**
1. prefill 为什么不能两个请求同时跑？是「一把锁」还是「单例对象 + 单线程 + 共享 session」？
2. 一个 chunk 里，专家是怎样从 RAM/SSD 到 GPU 的？Stager 的 ring 和 issuer 线程各做什么？
3. 为什么 prefill 要「借」专家缓存槽？yield 时 `refill` 为什么约 300 ms？一个 decode window 约 23 ms，说明什么？
4. 前缀命中的判定是什么？为什么「组装块 TTL 内稳定」能把 64K TTFT 从 13.4 s 降到 0.79 s？
5. KV streaming（`--kv-resident 32768`）把什么放 VRAM、什么放 RAM？为什么能腾出专家槽？
6. 会话停车（parking）与 prompt checkpoint 的区别？为什么 4.7 G 快照会超过 8 GiB 预算并全天驱逐？
7. 被取消的 prefill 为什么不能从半截 chunk 恢复？现有 checkpoint 为什么仍可用？

**动手**
- 读一次生产日志里的这些行（只读）：
  ```bash
  grep -E 'prompt .* tokens = .* reused|prefill yield|expert tiers|decode expert cache hit rate' \
    ~/Strata/strata-iq3_xxs-b.log | tail -30
  ```
- 用 `bench/parse_engine_log.py` 解析一份日志，画出 prompt 长度 vs prefill tok/s。
- 手算：254K prompt 在 1,600 tok/s 下约 159 s；若 8 并发串行，总 prefill 时间与 TTFT 下界。
- 设计题（不写代码）：如果给每个请求独立的 prefill workspace，VRAM 需要多少？
  共享 workspace 的 chunked prefill 调度器该按什么 token 预算切？

**验收**：能画出 prefill 的时间线（chunk、expert stream、yield、decode window），并解释每一项开销。

---

### 阶段 5：投机解码与批槽（2–3 天）

**读**
1. `include/strata/core/verify.hpp:43-120` `Verifier`；`src/core/verify.cpp:1139` `run`、`:399` `record_window`、`:1413` `commit`。
2. `kVerifyMaxT = 8`：`include/strata/kernels/verify_kernels.hpp:21`；CPU 镜像 `src/kernels/cpu/kq_avx2.cpp:28`。
3. `include/strata/core/mtp.hpp` 顶部注释（草稿层的算术）；`src/core/mtp.cpp:150` `load`、`:1006` `draft`、`:1060` `draft_batch`。
4. prompt lookup：`src/spec/suffix_drafter.cpp`、`src/spec/draft_policy.cpp`；serve 用法 `generate.cpp:6493-6508`。
5. 批槽：
   - `generate.cpp:5233-5246` `BSlot`
   - `:5289-5361` `batch_step` → `Verifier::run_slots` / `commit_slots`
   - `:5388-5510` `chain_step`（`L = min(rows_per_slot, 8/S)`）
   - `--batch` 校验 `2..kVerifyMaxT`：`:2711-2712`
6. 上限：`src/kernels/cuda/s2_expert_grouped.cu:756-759` `GMAX=8`；
   `src/kernels/cuda/iq_kernels.cu:864-884/1389-1399` `NC` 是吞吐选择、不是正确性上限。
7. 精确性条件：`docs/BATCHING.md` §Exactness；`tools/batch_test.py`、`tools/batch_chain_live_test.py`。

**必须能回答**
1. 一次 verify window 的 T 行是什么？MTP 草稿、prompt lookup、batch 槽的 token 怎么排？
2. 接受判定的条件是什么？为什么贪心可以逐 token 等价？
3. `GMAX=8` 卡的是「每组专家条目数」还是「batch 数」？把它提到 16 的代价是什么（shared memory/寄存器/occupancy）？
4. 为什么 `--batch 8` 时 chain 可能退化成每槽 1 token？
5. 为什么批槽精确性需要 `--pcie-frac 0 --adapt-every 1000000`（以及 `STRATA_IQ_MT_MIN=1`）？
6. 惩罚类采样参数在批槽为什么不生效？（`docs/BATCHING.md` 的 Limits）

**动手（维护窗口/测试实例）**
```bash
cd ~/Strata
./.venv/bin/python tools/batch_test.py --exe build/strata --config strata-iq3_xxs-b.json \
  --batch 4 --n 4 --max-new 64 --extra "--pcie-frac 0 --adapt-every 1000000"
```
- 先在 `--help` 里确认参数；不要对生产 8092 直接打（压测只打普道也要注意在途用户）。

**验收**：能解释「batch 4 + chain + 8 行窗口」的所有组合，并能算出 8 路以上需要改哪些常量。

---

### 阶段 6：多卡、内存规划与部署形态（1 天）

**读**
- `docs/MULTI_GPU.md`
- `generate.cpp:1378-1421` split 边界、`:2342-2376` `GpuStage`、`:2024-2031` `range_skip`
- `src/core/peer_experts.cpp`、`remote_experts.cpp`（主从/远程专家）
- `include/strata/plan/plan.hpp` 与 `src/plan/plan_main.cpp`
- `tools/stageA-window.sh` / `stageB-window.sh`（部署窗口脚本）

**必须能回答**
1. layer split 是 pipeline 还是 tensor parallel？一次 token 跨卡几次？
2. `--layer-split auto` 按什么打分选边界？
3. `--peer-device` 为什么不能和 layer split 同时用？
4. 双实例（8091/8092）与双卡切分（8090）各自的取舍是什么？为什么现在生产是双实例？
5. `taskset` 为什么是命门？不钉核会掉到多少 tok/s？

**验收**：能根据显存/层数/专家数写出一份「该切分还是该双实例」的判断。

---

### 阶段 7：观测、压测与定位（1–2 天）

**读**
- `serve/server.py:1554-1589` `/metrics` 构造；`:1590-1633` `/v1/status`；`:2503-2509` `/slots`
- `rag-proxy/rag_proxy.py` 的 `/concurrency`（代理视角）
- `bench/run.py`、`bench/scenarios.py:281-295`、`bench/lib/client.py`、`bench/parse_engine_log.py`
- `docs/项目背景与问题总览.md` §6（可观测性盲区）

**必须能回答**
1. `/metrics` 里哪些字段是**引擎**给的，哪些是**代理**算的？
2. 为什么 `/slots` 看不到 4 个批槽？要改哪里才能真正看到？
3. 一次慢请求如何拆成：排队 / prefill / decode / 专家 miss / parking 驱逐？
4. `PP` 行、`DONE` 行、引擎 stderr 日志各能提供什么？

**动手（维护窗口）**
```bash
cd ~/bench
./venv/bin/python smoke.py            # 先跑 smoke，不要一上来全量
./venv/bin/python run.py conc         # 约 6 分钟
./venv/bin/python analyze.py runs/<run> --md /tmp/out.md
```
- 用 `bench/parse_engine_log.py` 对照一次请求的客户端 TTFT 与引擎 `prompt_ms`。

**验收**：给定一份 `/metrics` + 日志，能在 10 分钟内指出瓶颈在 prefill、decode、专家 miss 还是排队。

---

## 3. 代码地图（放在手边）

| 想看什么 | 去哪 |
|---|---|
| 进程入口 / CLI / serve 主循环 | `src/program/generate.cpp:1076`、`:4032`、`:5640` |
| 配置 JSON → argv | `serve/server.py:1080`、`:3166` |
| 文本协议（GEN/BGEN/T/PP/DONE） | `generate.cpp:5063-5130`、`:5735-5805`、`:6733`；`serve/server.py:550-635` |
| 模型几何（所有默认常数） | `include/strata/core/layout.hpp:27-53` |
| 层张量/形状校验 | `src/core/layout.cpp:45-166` |
| 架构守卫（只认 qwen4exp） | `include/strata/artifact/gguf_reader.hpp:575-600` |
| 权重加载 / pack | `src/core/weights.cpp:89-190`、`tools/iq_pack.py` |
| 专家 arena / mmap | `src/core/expert_source.cpp:292`、`:2560` |
| 专家 VRAM 缓存 | `src/core/expert_cache.cpp:161-430` |
| 单层 op 顺序 | `src/core/layer.cpp:1142-1313` |
| GDN | `src/core/layer.cpp:223-335` + `include/strata/kernels/gdn.hpp` |
| QSA / indexer | `src/core/layer.cpp:848-995` + `include/strata/kernels/qsa.hpp` |
| 门控残差 / hyper-connection | `src/core/layer.cpp:1218-1250` + `src/kernels/cuda/fused_gr.cu` |
| MoE router / combine | `src/core/layer.cpp:355-392`、`:1294` + `include/strata/core/layer.hpp:104-190` |
| PLE | `src/core/layer.cpp:1157-1195`、`src/kernels/ngram.cpp:167-208`、`src/ngram/ple_reader.cpp` |
| prefill | `src/prefill/prefill.cpp:1304` + `include/strata/prefill/prefill.hpp` |
| verify / 批槽 | `src/core/verify.cpp:1139/1456/1671/1743` |
| MTP / 草稿 | `src/core/mtp.cpp:150/1006/1060` + `include/strata/core/mtp.hpp` |
| KV 模式 | `include/strata/core/layer.hpp:197-260` |
| 会话停车 / 快照 | `src/core/conversation_{snapshot,cache}.cpp` |
| 内存规划 | `include/strata/plan/plan.hpp:22-152` |
| 服务端 HTTP | `serve/server.py`（路由 `:2438-2510`，生成 `:1740-1900`） |
| 代理 / 并发监控 | `~/rag-proxy/rag_proxy.py`（`/concurrency` 约 `:2025-2150`） |

---

## 4. 常用离线命令（不碰生产）

```bash
cd ~/Strata

# 构建（工具链在 .venv 里，不在 PATH）
./.venv/bin/cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
./.venv/bin/cmake --build build --target strata -j

# C++ 单元/对照测试
./.venv/bin/ctest --test-dir build --output-on-failure --timeout 60 \
  -E '^(ple_parity|platform_memory_test)$'

# Python 服务层测试（不需要 GPU，MockEngine）
./.venv/bin/python -m unittest serve.test_server -v

# 打印 GGUF 元数据 / 张量
PYTHONPATH=third_party/llama.cpp/gguf-py ./.venv/bin/python - <<'PY'
import gguf
p = "/home/cloud/Strata-data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
r = gguf.GGUFReader(p)
for t in r.tensors[:20]:
    print(t.name, list(t.shape), t.tensor_type)
PY

# 只读日志分析
grep -E 'prompt .* tokens|prefill yield|expert tiers|hit rate' \
  ~/Strata/strata-iq3_xxs-b.log | tail -50
```

> 注意：`STRATA_BUILD_TESTS` 在当前 cache 里是 OFF，`tests/CMakeLists.txt` / `bench/micro/`
> 也不在当前 checkout；部分 parity 目标可能建不出来。先用 `build/` 里已有的测试二进制，
> 或显式 `-DSTRATA_BUILD_TESTS=ON` 再试。没有 CI，测试要自己跑。

---

## 5. 安全边界：哪些实验现在就能做

| 实验 | 是否安全 | 说明 |
|---|---|---|
| 读代码、画图、读日志 | ✅ 随时 | 不影响服务 |
| `strata-gguf` / `strata-plan` / Python 读元数据 | ✅ 随时 | 纯离线，不占 GPU |
| C++ parity/unit tests | ⚠️ 会占 GPU | 先看 GPU 空闲度；**不要在用户高峰** |
| `serve/test_server.py`（MockEngine） | ✅ 随时 | 不启真引擎 |
| 起一个测试实例（哪怕换端口） | ❌ 需停服/窗口 | 24 GB×2 已被生产占满；加载 34–43 GB RAM |
| 改引擎代码并部署 | ❌ **必须先经用户同意** | 换二进制 = 重启 = 停服 |
| 改 `serve/server.py` / 前端 | ⚠️ 需重启对应 supervisor 进程 | 不是引擎，但仍是生产进程 |
| 压测 | ⚠️ 只打普道 8092，且避开真实用户 | `go.md` 红线 |

**建议**：所有 GPU 实验集中在约定的维护窗口；窗口脚本参考
`tools/stageA-window.sh` / `tools/stageB-window.sh`：停服务 → 等 VRAM → 跑测试 → 部署/回滚 → 起服务 → 回归压测。

---

## 6. 4 周日程（可直接抄）

| 周 | 阶段 | 产出 |
|---|---|---|
| 第 1 周 | 0 + 1 + 2 | 数据流图；协议时序图；模型/内存布局笔记；能算槽数 |
| 第 2 周 | 3 | 一层 op 图（GDN/QSA 各一张）；能讲清 MoE/GR/PLE |
| 第 3 周 | 4 + 5 | prefill 时间线；batch/chain 参数表；跑通 batch_test |
| 第 4 周 | 6 + 7 | 部署形态判断；一次端到端慢请求定位报告 |

每天结束写 3 行笔记：**今天读了哪个文件、回答了什么、还有什么不懂**。
不懂的问题记到 `~/docs/notes/`，不要留在脑子里。

---

## 7. 常见坑（来自本 Pod 的实测）

1. **cgroup 32 核 ≠ 看到的 76 核**：必须 `--pool-workers 13`（每实例），并用 `taskset` 钉核；
   否则 CFS 节流，prompt 掉到 5 tok/s。
2. **两个引擎不钉不同核会互相踩**：实测掉到 9 tok/s。A=0-15，B=38-53。
3. **`mlock` 硬限 8 MB**：PLE 表走页缓存；不要指望把 28.8 GB 表锁进 RAM。
4. **前缀缓存是数量级差异**：64K prompt 13.4 s → 0.79 s。改网关/组装块时优先保稳定性。
5. **`engine/strata` 与 `build/strata` 是两个二进制**：配置文件里 `exe` 指向 `build/strata`；
   重新构建不会自动更新 `engine/strata`。部署前确认 `BUILD.json` 与进程 argv。
6. **serve 模式强制 MTP**：缺 `--spec` / `--mtp` / `--prefill` 直接 exit 2，不存在「关 MTP 跑基线」。
7. **密钥不进代码/文档**：`strata-*-a/b.json` 里有 API key，引用时一律打码。
8. **文档与现状可能不一致**：以进程 argv、`/metrics`、日志为准；docs 里「16 核 / 232 GiB」是旧口径。

---

## 8. 自测题（全部答得上再动手改引擎）

1. 48 层中哪几层有 KV cache？为什么？
2. 一个专家 blob 的字节数，以及它在 RAM/VRAM/文件中的三种形态？
3. doorbell 写入了什么？为什么 `parts` 不能用上一层的？
4. GDN 的 recurrence state 形状？为什么它不能被专家缓存淘汰？
5. QSA 的 indexer 缓存的是什么？每 token 多少字节？
6. PLE 的 3-gram 哈希如何映射到 16 个 head？为什么它读 SSD 而不是 RAM？
7. prefill 的 chunk buffer 从哪里借？yield 的 refill 代价是多少？
8. verify window 的 8 行限制来自哪里？GMAX 与它的关系？
9. MTP 草稿最多几个？接受率怎么统计？prompt lookup 什么时候才划算？
10. 非 batch 的 FIFO 锁在哪？batch 的 `ctl` 锁在哪？为什么 batch 仍然串行 prefill？
11. `/metrics` 的 `live`、`requests`、`totals` 各是什么口径？
12. 为什么 `--layer-split` 是 pipeline 而不是 tensor parallel？
13. 会话停车快照由哪些部分组成？为什么 4.7 GB 会超过 8 GiB 预算？
14. 如果要把 batch 从 4 提到 8，需要改哪些常量/缓冲/内核？
15. 如果要做通用 MoE，第一件要拆的守卫是什么？

---

## 9. 下一步

读完这份路线后，进入
[`GENERIC-MOE-ENGINE-PLAN.md`](GENERIC-MOE-ENGINE-PLAN.md)：
它把「哪些代码要重写、哪些要保留、按什么顺序做、每个阶段怎么验收」写成可执行方案。
