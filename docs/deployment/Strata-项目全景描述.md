# Strata 项目全景描述

> 分析对象：`github.com/Niko1221/Strata`（第三方开源项目，非本仓库）  
> 本地副本：`D:/strata/Strata` · 引擎版本 **0.1.38** · 许可 **MIT** · 最近提交 2026-10-03

---

## 一、它是什么

**一句话**：Strata 是一个让 **1250 亿参数（125B）的 MoE 大模型 Qwen3.8-Flash-Next** 跑在**普通消费级 PC** 上的本地推理引擎 —— 一张 12 GB 显存的 NVIDIA 或 AMD 显卡 + 32 GB 以上内存即可，Windows / Linux 一键安装，自带 OpenAI 与 Anthropic 兼容的本地 API 和 Web 应用。

**元信息**

- **作者 / 组织**：Niko1221（个人项目，接受 Buy Me a Coffee 赞助：`strataengine`）
- **语言构成**：C++（115 个 `.cpp`、100 个 `.hpp`）+ CUDA（54 个 `.cu`）+ Python（75 个 `.py`），共 584 个文件
- **核心思路**：把模型拆成 24,576 个"专家"，按使用频率分布在 **显存 / 内存 / SSD** 三层上，并让 **CPU 与 GPU 同时干活**
- **生态位**：llama.cpp 的同类物，但专为"超稀疏 MoE + 消费级硬件"这一特定组合做了极端优化

---

## 二、它解决的核心问题

Qwen3.8-Flash-Next 是个 **MoE（混合专家）模型**：125B 总参数，但每个 token 只激活约 **6B**。它的稀疏性极端到什么程度：

| 事实                 | 数值                                          |
| ------------------ | ------------------------------------------- |
| 总参数                | 125B                                        |
| 每 token 激活         | ~6B                                         |
| 层数                 | 48 层（36 层 Gated DeltaNet + 12 层 Qwen 稀疏注意力） |
| 每层专家数 / 每 token 选用 | 512 个中选 **10 个**                            |
| 专家总数               | **24,576 个**                                |
| 一个 token 真正触碰的权重   | 约 **2%**，即 **0.66 GB/token**                |

这意味着：**没必要把 125B 全塞进显存**，只要解决"如何快速拿到当前这 10 个专家"即可。Strata 的全部工程设计都围绕这一点。

---

## 三、整体架构

项目由三层组成（`AGENTS.md` 的官方划分）：

```mermaid
graph TB
    A["用户 / 应用<br/>Claude Code · Cursor · 任意 OpenAI 客户端"] --> B["Python 服务层 serve/<br/>OpenAI + Anthropic 兼容 API · Web UI · MCP"]
    B -->|"stdin/stdout 文本管道<br/>GEN / T / PP / DONE"| C["C++ 推理引擎 src/<br/>strata generate --serve"]
    C --> D["CUDA / HIP kernels<br/>src/kernels"]
    C --> E["CPU AVX2/AVX-512 专家内核<br/>src/kernels/cpu"]
    F["安装器 setup.py<br/>检测硬件 · 下载 · 打包 · 启动"] --> C
    F --> B
```

| 层       | 目录                                                                                 | 职责                                                        |
| ------- | ---------------------------------------------------------------------------------- | --------------------------------------------------------- |
| **安装器** | `setup.py`（220 KB / 3701 行）、`START-HERE.bat`、`SETUP.bat`、`setup.sh`                | 检测 GPU/CPU/RAM/磁盘 → 推荐模型 → 下载 ~70 GB 模型 → 取/编引擎 → 打包 → 启动 |
| **服务层** | `serve/server.py`（177 KB / 3060 行）、`serve/web/`、`serve/mcp.py`、`serve/frontend.py` | HTTP 服务、双协议适配、Web UI、工具调用、遥测                              |
| **引擎**  | `src/` + `include/strata/`、`CMakeLists.txt`（70 KB）                                 | 模型加载、专家调度、GPU/CPU 内核、投机解码、KV/会话管理                         |

**安装器与服务层都是"超大单体文件"** —— 这是该项目最显著的工程特征。

---

## 四、核心技术机制

### 4.1 三层放置（显存 / 内存 / SSD）

厨房类比：常用食材放台面（显存），全部食材放储藏室（内存），大菜谱书放架子（SSD）。

| 层                | 放什么                                                           | 实测带宽            | 代码落点                                                      |
| ---------------- | ------------------------------------------------------------- | --------------- | --------------------------------------------------------- |
| **VRAM 12 GB**   | dense 权重 ~3.3 GB + **专家缓存** ~6 GB + MTP 草稿层 0.8 GB + KV/state | **672 GB/s**    | `src/core/expert_cache.cpp`、`device.cu`                   |
| **PCIe 4.0 x16** | 未命中专家的 DMA 搬运（i-quant 55%、Q2_0 20%）                           | **~26 GB/s**    | `--pcie-frac` 参数控制                                        |
| **系统 RAM 64 GB** | **全部 24,576 个专家**（pinned arena，Q2_0 34 GB / IQ3_XXS 43 GB）    | **~41–52 GB/s** | `src/core/pinned.cu`、`src/platform/memory.cpp`            |
| **NVMe SSD**     | **28.8 GB n-gram 表（PLE）**，每 token 只读 16 行 ≤23 KB              | 异步直读            | `src/ngram/ple_reader.cpp`、`src/platform/direct_file.cpp` |

### 4.2 专家缓存与自适应换入

- `ExpertCache`（`src/core/expert_cache.cpp`）维护 VRAM slot 表 + `profile.bin`（魔数 `STRP`）预填，**不做 LRU 淘汰**，满了就返回 `kNotResident`
- 实测命中率（12 GB 卡 / 4K 上下文）：**Q2_0 0.72 / IQ2_XS 0.78 / IQ3_XXS 0.71**
- 静态 profile（4,500 slots）命中 **50%**；开启自适应交换（每 4 轮换入最多 96 个专家）后升到 **~72%**
- RTX 5090（32 GB，17,463 slots）命中率 **97.8–99.7%**
- `RouterLookahead` 用第 l+1 层的路由结果**预取**下一层专家

### 4.3 CPU / GPU 并行（doorbell 机制）

GPU 算出 10 个 expert id 后写进 pinned 内存的 "**doorbell**"，CPU 自旋收到后立刻分流：

- 已缓存的 → GPU 算（`s2_expert_grouped.cu`）
- 一部分未命中的 → PCIe DMA 送进 GPU
- 其余 → **CPU 就地算**（AVX-512 / AVX2 内核，`src/kernels/cpu/pool.cpp` 线程池）

整个 48 层一次 CUDA graph 捕获。Q2_0 的 CPU 专家内核可达 **~42 GB/s**（逼近内存带宽上限）；i-quant 受算术限制，六核只有 23–26 GB/s。

### 4.4 投机解码（guess, then check）

- 模型自带 **MTP 层**最多草稿 3 token → 一次过 48 层验证 → 平均 **2.4–3.2 tokens/pass** → 加速 **1.6–1.8×**
- `MtpDrafter`（`src/core/mtp.cpp`，512 专家全放 VRAM，708 MB）与 `SuffixDrafter`（无权重 trigram 查表）二选一，由 `src/spec/controller.hpp` 按 EMA 接受率与代价模型动态决策
- 正确性：与 llama.cpp 的 next-token KL 散度 **0.022**（低于 llama.cpp 自身 CPU/GPU 差异的 0.058）
- 代码落点：`src/core/mtp.cpp`、`src/core/verify.cpp`（`Verifier::commit(n_keep)`）、`src/spec/`

### 4.5 长文本处理

- **prefill 分块 8,192 token**（`src/prefill/`，旧版 2048，长 prompt 速度约翻倍）
- 上下文支持到 **262K**，超出训练长度 262,144 需 rope scaling（linear / yarn）
- `--kv-streaming` 让 KV 只留最热部分在显存，其余从 RAM 流式换入（约 13.7 KB RAM/token）
- 560,000 上下文下 512K needle 测试全部 FOUND

### 4.6 PLE n-gram 表

**不是 drafter，而是模型结构的一部分**：`per_layer_token_embd.weight`，320,001,536 行 × 90 字节的 IQ4_NL 表，**常驻 SSD、按需 4 KiB 直读、永不进 RAM**。用 3-gram 哈希出 16 个行索引，提前一步异步发出读请求。

### 4.7 量化与打包

`tools/iq_pack.py` / `strata_pack.py` 把 GGUF 转成 Strata 的原生 pack（`experts.bin` / `native_experts.txt` / `index.txt` / `dense.bin` / `conversions.json`）；i-quant 专家保留原 GGUF block 形式，GPU 侧由 `iq_kernels.cu`（83 KB）直接消费量化块。

---

## 五、模型变体与规格

| 变体                                | 下载体积        | 内存需求                       | RTX 5070 12 GB 速度（写 / 读 32K prompt） |
| --------------------------------- | ----------- | -------------------------- | ----------------------------------- |
| **Q2_0**                          | 66 GB       | 37.6 GB                    | 94 / 2,650 tok/s（最快）                |
| **IQ2_XS**                        | 68 GB       | 39.2 GB                    | 79 / 2,090（**官方推荐**）                |
| **IQ3_XXS**                       | 76 GB       | 47.0 GB                    | 62 / 1,750                          |
| **IQ3_S**                         | —           | 54.8 GB                    | 53 / 1,620（质量最好）                    |
| **Coder (IQ1_M)**                 | 与原版共用 shard | **32 GB 可跑**（专家裁到 256/512） | 55 / 2,180                          |
| **Swift 1.5**                     | 同尺寸         | ≈原版                        | 思考 token 少 63%，速度相近                 |
| **Unsloth UD-Q4_K_XL**            | 111.3 GB    | ≥48 GB + NVMe              | **7–8.5 tok/s**（实验性，最贴近原模型）         |
| **OrcaRouter 无 censored IQ3_XXS** | 85.2 GB     | ~49.8 GiB                  | 77.7 tok/s（短测）                      |

选型规则：**32 GB → Coder；48 GB → IQ2_XS；64 GB → IQ2_XS / IQ3_XXS / IQ3_S；96 GB+ → IQ3_S**。

> 注意：Coder 在**中文等 CJK 文本上明显更弱**（issue #438），中文用户应选 Q2_0 / IQ2_XS / IQ3_S。

---

## 六、实测性能

| 平台                                      | 配置               | 结果                                                                   |
| --------------------------------------- | ---------------- | -------------------------------------------------------------------- |
| **RTX 5070 12 GB** + R5 7600 + 64 GB    | Q2_0，1K→128K 上下文 | 输出 87.3 → 73.7 tok/s；prompt 2,171–2,653 tok/s                        |
| **RTX 5090 32 GB** + Core Ultra 9 285K  | IQ2_XS，131K 上下文  | decode **179.4 / 165.0** tok/s；prompt **5,778** tok/s；命中率 97.8–99.7% |
| **RX 9070 XT 16 GB** + R9 3900X + 47 GB | Coder，32K        | 4K prompt 782 / decode 30.8 tok/s                                    |
| **Radeon AI PRO R9700 32 GB**           | Coder，32K        | 4K prompt 982 / decode **48.3** tok/s                                |
| **2× RTX 3090** + EPYC 7453             | Coder，32K        | 单卡 66.8 → 双卡 **103.3 tok/s**                                         |
| **RTX 5080 + RTX 3090** 层切分             | Coder，32K        | prompt +18–20%，decode 84–110 tok/s                                   |

AMD 方面，新 HIP 后端相对旧运行时 fresh prefill 快 **1.80–2.02×**（RX 7900 XTX：8,830 token 热 prompt 966.5 tok/s，decode 59.2）。

---

## 七、安装与使用

### 安装流程（`setup.py` 的 0–7 步）

```
step0 已装过 → 直接启动
step1 查硬件（nvidia-smi / sysfs KFD / 注册表 / CPUID 手写机器码测 AVX-512）
step2 提问（模型族 · 尺寸 · 上下文 · 是否图片）—— 回车即推荐值
step3 装 Python 包 → step4 取引擎（预编译或本地编译）
step5 下载 GGUF（HF pinned 版本 + HTTP Range 断点续传，最多 30 次重试）
step6 打包 pack + 拉 MTP 草稿层 → step7 写 run-<model>.bat 并启动
```

每一步都有 `.done` 标记文件，**中断后重跑可续**。也支持让 AI 助手代装（`docs/AI_SETUP.md`）或通过 MCP server 安装。

### 使用方式

- **浏览器**：`http://127.0.0.1:8080` —— Chat / Monitor / About 三个 tab
- **OpenAI 兼容客户端**：base URL `http://127.0.0.1:8080/v1`，任意 API key，任意模型名
- **Anthropic 兼容**：`http://127.0.0.1:8080/v1/messages`（Claude Code 设 `ANTHROPIC_BASE_URL`）
- **终端**：`chat.py`（支持 `/image`、`/reset`）
- **远程**：`START-HERE.bat --setup --host 0.0.0.0 --api-key <secret>`（**必须带 key**）

### 服务层关键点

- 与引擎之间用 **常驻子进程 + stdin/stdout 文本管道**通信：`GEN <max_new> <sampling> <ids>` → 回读 `T <id>` / `PP` / `DONE`，取消发 `STOP`
- 图片走第二个常驻进程 `strata-vision`（`ENC <image> <out>`）
- 同一 `Service.run()` 事件流由 `openai_chunks()` 与 `anthropic_events()` 两个适配器分别翻译成两种协议
- 工具调用解析 XML `<tool_call>`；结构化输出是 **schema prompting + 服务端 jsonschema 校验**（非 grammar-constrained）
- `serve/frontend.py` 用 Jinja 沙箱渲染模型自带聊天模板，并有 `chat_golden.json` 10 例回归
- 前端是**纯原生 JS**（无框架无构建），`fetch` + `getReader()` 手工解析 SSE 流，1 秒轮询 `metrics`；自带 Markdown 渲染与暗色主题

---

## 八、工程结构速览

| 目录                  | 内容                                                                                                                                          |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/core/`         | 引擎核心：`expert_source.cpp`(130 KB)、`layer.cpp`(104 KB)、`verify.cpp`(77 KB)、`session.cpp`、`mtp.cpp`、`conversation_*.cpp`（会话快照/校验）              |
| `src/kernels/cuda/` | 全部 GPU 算子：`router_top10.cu`（路由）、`iq_kernels.cu`、`s2_expert_grouped.cu`、`gdn.cu`、`qsa*.cu`、`sampler.cu` 等                                    |
| `src/kernels/cpu/`  | `iq_avx2/avx512.cpp`、`kq_avx2.cpp`、`q2_avx2.cpp`、`pool.cpp`（线程池 + doorbell）                                                                 |
| `src/platform/`     | 跨平台：Windows `VirtualLock` + IOCP vs Linux `mlock` + `O_DIRECT`                                                                              |
| `src/ngram/`        | `ple_reader.cpp`，SSD 上的 28.8 GB n-gram 表按需直读                                                                                                |
| `src/spec/`         | 投机解码策略层：drafter 选择与 k 值决策                                                                                                                   |
| `src/prefill/`      | 批量 prompt 处理（172 KB）                                                                                                                        |
| `tools/`            | 打包（`strata_pack.py`）、量化（`iq_pack.py`）、校准（`calibrate.py`）、profile（`make_profile.py`）、基准（`needle_bench.py`）、MTP 抓取、`tools/vision`、`tools/hip` |
| `serve/web/`        | 原生 JS 前端：`app.js`(53 KB)、`monitor.js`、`index.html`、`monitor.html`                                                                           |
| `bench/results/`    | 16 组按日期归档的实测结果                                                                                                                              |
| `docs/`             | 17 篇文档，`DETAILS.md` 76 KB 是技术百科；另有 `docs/paper/Strata-Paper.pdf`                                                                            |
| `data/`             | `expert-profile.bin`、draft vocab、实验性速度投影向量                                                                                                  |

### 构建与测试

- **构建**：`STRATA_ENABLE_CUDA` / `STRATA_ENABLE_HIP` 互斥；`CMAKE_CUDA_ARCHITECTURES=120`（低于 sm_75 直接 FATAL）；AMD 侧**没有 .hip 文件**，靠 `include/strata/hip_compat/` 把 CUDA 源码翻译给 hipcc
- **主要目标**：`strata`（主程序，`src/program/generate.cpp` 455 KB）、`strata-device`、`strata-load`、`strata-overlap`、`strata-plan`、`strata-gguf`、`strata-dequant`
- **测试**：ctest 约 **83 个**（大量 `*_parity --selftest` 逐位对拍，无需 GPU 和模型）+ Python **约 484 个 test 方法**；golden 文件 `serve/chat_golden.json`、`tools/test_setup_golden.json`
- **CI**：`.github/` 下**只有 FUNDING.yml，没有任何 CI 工作流或 issue 模板**

---

## 九、已知局限（文档明确承认的）

- **一次只能处理一个请求**（single slot），不支持并发
- **AMD Windows 不支持图片**（CPU 编码器仅 Linux），且只能单卡
- 结构化输出不支持 grammar-constrained decoding，与 tools/MCP 组合会被拒绝
- 默认自适应专家层**结果不可复现**（需 `--adapt-every 100000` 等参数固定）
- IQ3_XXS / IQ3_S 在 262K 上下文未测（64 GB 内存不够）
- 多 GPU 要求每张卡 compute capability ≥ 7.5、≥8 GB，不支持 Intel 卡与 N/A 混插
- 首次启动会**锁住几十 GB 内存，PC 可能卡死 1–3 分钟**

---

## 十、社区 issue 全景（截至 2026-10-03）

Open issue 编号已排到 **#616**，活跃度很高（大量 issue 都是当天开的）。按主题分四类：

**A. AMD / ROCm（占比最大，说明 AMD 支持仍是最短板）**

- #613 RX 9070 XT 触发 `VIDEO_ENGINE_TIMEOUT_DETECTED`（Windows 蓝屏级）
- #579 gfx1201 在 ROCm 10.0 下批量 prompt 摄入卡顿
- #590 RX 7900 XTX 仅 0.8 tok/s、GPU 100% / 320 W
- #612 请求支持 gfx1151 · #566 希望把校准扩展到 Linux HIP · #557 AMD 多卡

**B. NVIDIA 构建与性能**

- #601 Ubuntu 26.04（glibc 2.43）+ CUDA 12.9 编译失败（nvcc host-math 冲突）
- #585 sm_70 Volta 链接失败 LNK1169（cudart_static vs cudart）
- #616 / #610 i-quant kernel 精度与带宽瓶颈分析（AVX2 codebook gather 逐位一致但慢 1.0%）
- #588 专家缓存命中率统计**未计入 `--pcie-frac` 专家**，导致"命中率随 tok/s 下降反而升高"

**C. 服务端健壮性**

- #606 155K 上下文下请求 36,689 token 后，后续请求只重复输出单个 token（需重载引擎）
- #605 `--ple-io direct` 在机械盘上 prefill 死锁，看门狗只报通用 stall
- #592 畸形 `"tools"` 值导致请求线程崩溃（应返回 400 而非 connection reset / 502）
- #609 请求 `--no-browser` 参数 · #596 会话缓存管理 UI · #564 GUI 设置

**D. 生态与其他**

- #573 Intel Arc B580 支持请求 · #574 请求支持支付宝 / 微信支付 · #607 有人愿捐赠算力


> 一个值得注意的现象：issue 里出现了大量**带精确复现步骤、实测数字和根因定位的高质量报告**（如 #616、#605、#588），这说明项目吸引了相当多懂底层的贡献者。

---

## 十一、总体评价

**技术含量高且定位精准。** Strata 不是通用推理引擎，而是为"超稀疏 MoE × 消费级硬件"这一个问题做了从文件系统（`O_DIRECT` / IOCP 直读）、内存管理（大页 + `VirtualLock`）、内核（AVX-512 专家 matvec、i-quant MMVQ）到调度（doorbell + 路由预取 + 自适应专家换入）的**全栈垂直优化**。仓库里还有一篇正式论文（`docs/paper/Strata-Paper.pdf`）支撑其设计。

**工程风格务实但粗放。** 220 KB 的 `setup.py` 和 177 KB 的 `server.py` 说明项目是快速迭代出来的；**完全没有 CI**（`.github/` 只有一个赞助配置），质量主要靠本地 ctest parity 与 Python golden 测试兜底。文档质量反而相当好（17 篇、数字密集、风格统一要求"不测量不宣称"）。

**当前最大的风险面是 AMD 生态**：issue 里 AMD 相关问题最多也最严重（超时崩溃、性能仅 0.8 tok/s），而 README 又把 AMD 列为一等公民，两者之间存在明显落差。
