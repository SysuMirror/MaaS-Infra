# Qwen3.8-Flash-Next vs DeepSeek-V4.1-Flash-1017 —— 架构、推理与引擎优化对比

> 写于 2026-10-26（北京时间）。素材全部来自代码与文档实据，出处见文末。
> 本篇同时是 **strata-dsv41 引擎合并**（`~/SSEStraBed`、`~/SSEStraBed-engine`）的交付说明。

---

## TL;DR

- **两个都是"巨型 MoE + 消费级显卡可跑"路线**，但分工不同：Qwen3.8-Flash-Next 是我们现生产的
  48 层线性注意力混合 MoE；DeepSeek-V4.1-Flash 是 40 层、带 **Engram n-gram 查找表**（203 GB）的
  1M 上下文 MoE，靠上游新引擎 `strata-dsv41`（移植自 Project Maya，MIT）落地。
- 引擎的核心思路一致：**专家放显存装不下的部分，放内存/SSD，CPU 和 GPU 同时算**；
  DeepSeek 多一层"每词查 Engram 表"，投机从 MTP 头换成了独立草稿模型 DSpark。
- 本 Pod 现状：**编译与单元测试全绿**（两棵树都产出 48.2 MB 的 `strata-dsv41`）；权重主体
  `/shared/weights/deepseek-v4.1-flash-1017` 4 分片 **sha256 4/4 对上官方钉值**；缺的 Engram(110.6GB)
  + DSpark(8GB) + 元数据分片(5.8MB) 正在从 hf-mirror 补齐。**部署需要停服窗口，必须先经用户同意**。

---

## 1. 长什么样（总体对照）

| | **Qwen3.8-Flash-Next**（现生产） | **DeepSeek-V4.1-Flash-1017**（新适配） |
|---|---|---|
| 定位 | 48 层 trunk 混合注意力 MoE，27B 级激活 | 763.2B 总参（backbone 551.9B + Engram 196.6B），1M 上下文 |
| 层数 | 48（+1 个 MTP 块） | 40 |
| 注意力 | **GDN 线性注意力 ×36 + QSA 稀疏全注意力 ×12**（每 4 层一个） | 常规注意力（dense 权重合计仅 16.8 GB） |
| 专家 | **512 选 10**/层（共 24,576 个专家），另有 1 个共享专家（FFN 宽 640 同专家） | **384 选 6**/层（共 15,360 个专家，单个约 18.8 MB@Q8_XL）；无共享专家 |
| 特色结构 | Hyper-Connection（残差增强，hc=4，低秩 320）、MTP 多 token 预测块 | **Engram**：两张 n-gram 查找表（IQ4_NL，203 GB），每词读几行；DSpark 独立草稿模型（8 GB） |
| 隐藏宽度 | 2560（头 24/KV 2，head_dim 256，rotary 64；indexer 4 头 top-k 2048） | 5120（`kTqMaxN` 注释：DeepSeek-V4.1 hidden width） |
| 词表 | 248,320 | GGUF 自带 chat 模板；思考档位 1–100（low50/med62/high75 默认/max100） |
| 官方量化集 | GSQ-RCO Q2_0/IQ2_XS/IQ3_XXS/IQ3_S | 官方 2-bit：IQ1_M 1.75bpw(121G) / **IQ2_XXS 2.00bpw(138G)** / IQ2_XS 2.25bpw(155G)；Unsloth UD-Q8_K_XL(508G) 多卡用 |
| 引擎 | `strata`（我们 fork：SSEStraBed 0.1.38-b1） | `strata-dsv41`（独立二进制，Qwen 引擎零改动） |
| 运行时上下文 | 256K 原生、生产开到 512K（lane A） | **默认 8192**（验证过的长度；`--context` 可加大） |
| 并行请求 | 多路批槽（实测最优 S=4） | **本版不支持**（`--parallel` 忽略并告警）、不支持图片 |

---

## 2. 每一层是啥

### 2.1 Qwen3.8-Flash-Next（48 层，每 4 层一个循环）

一层里的部件（几何出处：`include/strata/core/geometry.hpp`，qwen4exp）：

1. **Hyper-Connection**（hc=4，low-rank 320）：4 路残差流之间的低秩混合，替代朴素残差。
2. **注意力**：
   - 3/4 的层是 **GDN（Gated DeltaNet 线性注意力）**：ssm_state=128、k_heads=16、v_heads=48、
     d_conv=4，值维 6144；递推式注意力，KV 近似 O(状态) 而非 O(序列)。
   - 每 4 第 4 层是 **QSA 全注意力**：24 头 / 2 KV 头 / head_dim 256；再配一个 **indexer**
     （4 头、key_dim 128、每 4 个 cell 池化成 1 key、**top-k 2048 选择预算**）做稀疏检索——
     这是 1M 长上下文可行的关键。
3. **MoE FFN**：router 打分 512 个专家取 **top-10** + 1 个共享专家（各自 FFN 宽 640）。
   专家就是三个小矩阵（gate/up/down），单专家很小，靠"量大 + 稀疏激活"堆能力。
4. trunk 后接 **1 个 MTP 块**（多 token 预测头）——我们拿它做投机解码的草稿来源（批槽链 + `--mtp-varlen` 变长预算）。

### 2.2 DeepSeek-V4.1-Flash（40 层）

一层里的部件（出处：`docs/DEEPSEEK41.md`、`src/dsv41/ds4_model.hpp`、ISTA model card）：

1. **注意力 + dense 部分**：40 层合计只有 **16.8 GB**，多卡时"一层块一张卡"（4 卡各约 3.9 GB）。
2. **MoE FFN**：每层 **384 专家取 top-6**；专家路由矩阵逐层一个门（引擎源码里"每层门铃"的形状与我们 Qwen 引擎类似）。
   专家合计 **288.8 GB@Q8_XL / 138 GB@IQ2_XXS**——显存装不下，这就是三层内存体系的用武之地。
3. **Engram 查找**（模型级而非层内小算子，但每词都参与）：两张 n-gram 表（196.6B 参数，IQ4_NL，203 GB
   存 SSD/RAM），**每生成一个词查几行**——n-gram 命中直接给出条件分布信息，
   用"查表"换算力。引擎统计它 `eg_rows/eg_hits/eg_reads`（命中免读、未命中读文件）。
   ⚠️ 1017 版换了 Engram 内容，老版表的不能混用（上游 download.json 明确警告）。
4. **DSpark 草稿模型**：一个独立的小模型（8 GB，pack 里的 `mtp.*` 块），做**投机解码的 drafter**，
   不是 MTP 头。装载有自动规则：只有"路由专家装得进 GPU"时才开（verify 一轮要读 3.3× 字节，
   装不下时实测不比直解码快；`--dspark on/off/none/auto`）。
5. 视觉/工具：官方 GGUF 带 mmproj（1 GB），**本引擎版本忽略 vision**；工具调用走 DSML 文本协议，
   由 serve 层翻译成 OpenAI/Anthropic 格式（未并入，属 serve 层后续）。

---

## 3. 推理过程怎么跑（两者的关键差异）

**共同骨架**（Strata 系引擎）：prefill 分块读提示词 → 逐 token 解码 → 采样/流式返回。

**每解码一步（decode）：**

| 步骤 | Qwen3.8（strata / SSEStraBed） | DeepSeek（strata-dsv41） |
|---|---|---|
| 注意力 | GDN 递推 + 每 4 层 QSA 稀疏检索（indexer top-k 2048） | 常规注意力（dense 全在显存） |
| 路由 | 512 取 10 | 384 取 6（`--experts auto`：GPU 总 ≤16 GiB 时取 5 档提速，权重重归一） |
| 专家执行 | **热专家常驻显存（hot-expert profile 放置）+ 其余 CPU 就地算**（从文件直接读权重，页缓存/RAM store 兜底）；GPU/CPU 并行流水 | 同思路：显存放装得下的（实测 4×R9700 放 6167 个、CPU 侧 9163 个），CPU 腿从 GGUF **原地读**；`--mmap-experts auto`、RAM 富余 8 GB 时整份拷入 RAM 免 demand store（0.2.6 新） |
| n-gram 查表 | 无 | **每词查 Engram 几行**（SSD 上，IO 被流水隐藏大半） |
| 投机解码 | **MTP 块出草稿**，批槽链验证（我们的 `--mtp-varlen` 变长预算；实测最优批槽 S=4） | **DSpark 独立模型出草稿**，验证一轮（`--dspark-block` 控草稿长度）；auto 规则决定开不开 |
| 会话保持 | 前缀缓存 + 停车快照（曾被驱逐重读 238k 的教训见 [[strata-ttft-prefill-queue]]） | **ds4-slots 对话槽**：别的请求抢占模型时，把本会话存档（约 17 MB / 6.5K token），下一条续上，**引擎重启也接得上**；2 GB 上限、一周清理 |
| 采样默认 | 我们生产网页默认 0.6（教训：曾致 MTP 被跳过） | **temperature 1.0 / top_p 1.0**（请求不带就用这个） |

一句话：**Qwen 用"线性注意力+检索+MTP"省显存省时间；DeepSeek 用"Engram 查表+DSpark 草稿"换算力**，
两者都靠 Strata 的三层存储（显存/内存/SSD）把模型塞进消费级机器。

---

## 4. 引擎做了哪些优化（strata-dsv41 侧 + 我们 SSEStraBed 侧）

**dsv41 引擎（上游 0.1.51，本次并入）**：
1. **专家三层分级**：VRAM 放最热的（`--vram-experts` 预算比例、hot-expert profile `data/dsv41/profile-2.00.bin`
   放置并可回写学习）；RAM demand store（`--ssd-cache`，默认自动 ≤48 GB，LRU/LFU/LFU+LRU 可换）；
   其余从 SSD 文件原地读（`--mmap-experts auto`）。
2. **跨层 lookahead 预取**：解第 L 层时猜第 L+1 层的 top-k（下一层门在本层 FFN 输入上），
   提前把可能要的专家搬进 store；命中率按 1/2 层前分别统计（`ds4_model.hpp` 观测字段）。
3. **CPU 专家腿**：GGUF 低比特行（IQ2_XXS…Q4_K）用 AVX-512/AVX2 自研解码内核
   （`iq512x_rows`/`iq256x_rows`，含 VPOPCNTDQ/BMI2/VNNI 快速路径）+ ggml-cpu 兜底；
   实验性 trellis 压缩专家（TQK4–7）另有一套内核。
4. **多卡**：`--gpus` 列表 + `--tp`（同型号连续卡按"层跑"切分）、`--threads`（每 GPU 一条主机提交线程）。
5. **prefill**：`--prefill-chunk` 自动按卡选分块，长提示词走引擎自己的快速分块路径（无需开关）。
6. **观测**：`--verbose` 分层计时（layer/head/engram IO 各段毫秒）、`DS4_PROF` 六段 GPU 阶段分布、
   `eg_rows/eg_hits` Engram 命中统计、`--pack-info` 打包自检、`/metrics`。

**我们 SSEStraBed 已有的同类工作**（Qwen 通道，实测结论，详见 [[strata-concurrency-limits]] 等记忆）：
批槽与 MTP 变长预算（`--mtp-varlen`）、贪心采样默认、层优先调度试验（S=48 撞带宽墙，最优 4–16）、
分流比例已在最优（P4 NO-GO）、放置策略收益微小（P1 NO-GO）、容量杠杆是 `--max-context`（P5）。
**解码 94% 时间在等专家搬运**——这正是 dsv41 的 demand store + lookahead 瞄准的同一堵墙。

---

## 5. 本次合并记录与部署就绪度（2026-10-26）

- **上游项目**：Niko1221/Strata（github.com/Niko1221/Strata），v0.2.6（2026-10-25 发布，引擎 0.1.51）。
  dsv41 适配自 0.2.4（2026-10-17，随 DeepSeek-V4.1-Flash-1017 发布）。
  Pod 直连 GitHub 不通，走 `https://gh-proxy.com/https://...` 通路取回（tarball sha256 已记录）。
- **并入内容**（两棵树一致：`/home/cloud/SSEStraBed` 主副本、`/home/cloud/SSEStraBed-engine` 工作副本）：
  `src/dsv41`（约 2.5 万行 C++/CUDA）、`include/strata/dsv41`、`tests/dsv41`、`tools/dsv41`+`tools/trellis`、
  `data/dsv41`（热专家 profile）、`third_party/project-maya`（MIT 许可）、`third_party/ggml-tq` + `ggml-common-tq.h`；
  CMake 的 dsv41 整块（原样，含溯源注释）；**CPU 内核层整体升到 0.1.51**（我们的旧改动验证为纯注释，0 行代码漂移；
  已备份到 `vendor-backup/kernels-cpu-0.1.38-2026-10-26/`）；新增 `core/geometry.hpp`+`artifact/model_family.hpp`+
  `platform/aux_cpus.hpp`/`thread_name.hpp`（上游新依赖闭包）。
- **合并测试**：`strata-dsv41` 两棵树编译通过（48,220,312 字节，`--version` 报 0.1.38 build ea7601461）；
  `ds4_slot_test / ds4_experts_rule_test / ds4_pick_rule_test` **3/3 全绿**；`--pack-info`/`--help` 路径正常。
  ⚠️ 生产 Qwen 通道**未被触碰**（supervisor 仍跑原二进制；本构建在独立目录 `build-dsv41`）。
- **权重盘点**：
  - 已有：`/shared/weights/deepseek-v4.1-flash-1017` = IQ2_XXS（2.00bpw）4 分片 138.2 GB，
    GGUF v3 头正常，**sha256 4/4 对上上游 10-24 钉值**（校验日志 `~/logs/dsv41-sha-verify.log`）。
  - 在补：Engram 110.6 GB + DSpark 8 GB + Unsloth 元数据分片 5.8 MB（/shared 只读，落到
    `~/models/deepseek-v4.1-flash-1017-shared`，脚本 `~/tools/ds41_download_shared.sh`，日志 `~/logs/ds41-download.log`，
    全部 sha256 校验；元数据分片已完成）。
  - 齐了之后用 `tools/dsv41/pack_gguf.py` 打包（配方见 DEEPSEEK41.md，**不要加 `--skip-tensors/--dense-override`**），
    `--pack-info` 自检 + `tools/dsv41/smoke.py` 冒烟。
- **serve 层接线（2026-10-26 已完成，纯增量、config 门控，Qwen 通道零行为变化）**：
  - `tools/strata_tokenizer.py` 升到 0.1.51（升级前后用生产 Qwen 词表 A/B 五组用例逐 id **完全一致**；旧文件备份
    `.bak-0.1.38-2026-10-26`）；支持 pack 的 `tokenizer.json`（pre="deepseek3" + special_ids）。
  - 新增 `serve/dsml.py`（DSML→Qwen 形式翻译器 + DsmlOutputParser，上游逻辑原样 + 两处适配：0.1.38 基类
    `finish()` 无 reason 参数；DeepSeek 关思考时直接以 <tool_call> 开头、前面没有 end-think 标签，
    我们 0.1.38 基类会把这段吞进 reasoning 态（上游 0.1.51 原生支持"思考内调用"，基类不同故补守卫：
    translated 中出现 <tool_call> 而解析器仍在 reasoning 初态时先切到 content））。
  - 新增 `serve/fixtures/deepseek41/`（V4.1 chat 模板 + golden，DSML 拼写守卫 `pick_template` 用）。
  - `serve/server.py` 以 **`"arch": "deepseek41"` 配置键**门控接入：tokenizer tcfg 加载、ds4-slots 对话槽目录、
    model-card 采样默认（1.0/1.0）、DsmlOutputParser、`ds_kwargs` effort 词映射（low50/medium62/high75/max100、
    "none"→关思考）、模板选择守卫、`stop_ids={1}`（DeepSeek 结束符）。Qwen lane 无该键时**一行都不执行**。
  - 测试：新增 `serve/test_ds41_serve.py` **7/7 绿**（DSML 工具调用端到端、effort 映射、模板守卫、家族切换、
    Mock 引擎按 [DONE id 1] 停）；全量 `test_server` **131 项仅 1 项预存在失败**
    （`WebApp.test_page_and_files` 断言旧 `web/app.js`，是 Vue 重写遗留的静态资源名，非本次引入）。
  - 示例配置 `strata-ds41.example.json`（未激活；密钥占位）。
  - 已知限制（继承上游本版）：`--parallel` 多请求并行不支持、`--vision` 不支持、默认上下文 8192。
- **部署前提（下一步，需用户点头）**：
  1. **停服窗口**：新引擎上 8092/新端口 = 换二进制 = 重启，红线要求先经同意。
  2. **RAM**：机器 216 GiB，Qwen 双通道现占 ~187 GiB，空余 ~28 GiB。2.00 集 CPU 侧专家需要
     约 100+ GiB 量级（可 `--ssd-cache` 缩 + mmap 模式跑但慢）。**必须先做通道让位/共存测算**。
  3. **GPU**：2× 4090D 24G（dsv41 支持 NVIDIA，MXFP4/i-quant 腿在 CUDA 上是 FMA 路径为主）；
     默认上下文 8K，与 1M 卖点有距离，属引擎现状。
  4. **serve 层接线**：`serve/dsml.py`（工具调用翻译）与 server.py 的 dsv41 启动/槽位逻辑未并入
     （属 Python 服务层，改动不影响引擎编译，但上线要重启验证）。
  5. 12 小时预期：Engram 下载 ~4-5 小时（hf-mirror 实测 ~7 MB/s），下载完即可离线打包测试。

---

## 6. 出处

- 上游：`~/archive/incoming/strata-upstream/v026/Strata-0.2.6/`（`docs/DEEPSEEK41.md`、`docs/HOW_IT_WORKS.md`、
  `setup.py` 钉值表、`include/strata/core/geometry.hpp`、`src/dsv41/ds4_model.hpp`、v0.2.6 release notes）
- 权重仓库：HF `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF`（rev cb02422c…，10-24 final）、
  `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`（DSpark/mmproj）
- 本 Pod：`~/logs/dsv41-sha-verify.log`、`~/logs/ds41-merge-build.log`、`~/logs/ds41-download.log`、
  `~/docs/项目背景与问题总览.md`；记忆 [[engine-optimization-plan]] [[strata-concurrency-limits]]
  [[batch-slot-optimum]] [[decode-expert-bandwidth-bound]]
- 检索自网络（DeepSeek 官方动态、社区实测帖）经 WebSearch/iwiki，结论以上游仓库文档为准。
