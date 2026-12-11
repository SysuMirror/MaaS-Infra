# Strata（Qwen3.8-Flash-Next）部署文档

| | |
|---|---|
| 部署日期 | 2026-10-04 |
| 平台 | k3s pod `group-qwen-3-8-flash-next-…`（namespace `clouds`） |
| 软件 | Strata v0.1.38（llama.cpp/ggml 系推理引擎，C++/CUDA + Python 服务层） |
| 模型 | Qwen3.8-Flash-Next GSQ-RCO **IQ3_XXS**（3-bit，76.7GB，官方固定 revision `ed59f92`） |
| 引擎构建 | 源码编译，CUDA 12.4 toolkit，sm_89（RTX 4090 D） |
| 运行硬件 | **GPU1**（RTX 4090 D 24GB）+ Xeon 8368Q（cgroup 16 核）+ 100GiB RAM |
| 服务状态 | `0.0.0.0:8080`，OpenAI + Anthropic 双协议，**多模态已启用**，上下文 **262144** |

---

## 1. 背景与模型

### 1.1 模型介绍：Qwen3.8-Flash-Next

**Qwen3.8-Flash-Next** 是 Qwen 团队新一代旗舰级开源模型（**Qwen4 架构预览版**，权重元数据 architecture=`qwen4exp`，自我描述为 "A Preview of the Qwen4 Architecture"）：**125B 参数级稀疏 MoE + 原生多模态**。正常体量需要服务器集群承载，本部署经 Strata 压缩后运行在单张 24GB 消费级显卡 + 100GB 内存上。

核心规格（均为从 GGUF 权重元数据中实测）：

| 维度 | 规格 |
|---|---|
| 架构 | Qwen4（预览）：48 层混合注意力 MoE |
| 稀疏 MoE | 每层 **512 个专家，每 token 仅激活 10 个**（全模型共 24,576 个专家），另有共享专家 |
| 注意力 | 每 4 层 1 个全注意力（24 头 GQA / 2 KV 头，头维度 256，RoPE 千万级基频）；其余层为 **DeltaNet 线性注意力**（状态 128×16 组） |
| 稀疏注意 | QSA 索引器（4 头，top-k 2048）：长上下文按需取 key |
| 超连接 | Hyper-Connection（4 路，低秩 320）替代传统残差 |
| PLE | Per-Layer Embedding：**3-gram 查表（3.2 亿行）** 逐层注入输入——独立存放于 shard2（28.8GB） |
| 上下文 | **262144 tokens（256K）**（原生训练长度；本部署取满，无需 RoPE 外推；≈ 20 万英文词 / 30–40 万汉字） |
| 词表 | 248,320（qwen35 BPE），含图像/视频特殊 token |
| 多模态 | 视觉编码器 449M（768px / patch 16 / 27 层 / `qwen3vl_merger` 投影 / spatial-merge 2 / deepstack） |
| 投机解码 | 自带 **MTP（多 token 预测）头**（31 个张量，5.2GB）：一次并行验证多个草稿 token |
| 量化 | 本部署：ISTA-DASLab **GSQ-RCO IQ3_XXS**（3-bit 混合精度 + imatrix 校准，官方称质量对标全精度）；原版 BF16 checkpoint 约 360GB / 131 分片 |
| 许可 | qwen-community-1.0 |

同系列其他选择（本部署未采用）：量化档 Q2_0（最快）/ IQ2_XS / IQ3_S（质量最好）；变体 Coder（专家砍半、代码向）、Swift 1.5（思考精简，答案出现快 1.8 倍）、Unsloth UD-Q4_K_XL（4-bit 实验性）。

模型**支持思考档位**：`none` / `low` / `medium` / `high`（默认 high）——详细说明见 §6.8。

### 1.2 本次部署目标

把 Qwen3.8-Flash-Next（125B 级稀疏 MoE、原生多模态）部署到本 pod 对外提供 OpenAI 兼容推理服务：

- API 对外（跨 pod）可访问，带鉴权；
- **尽量长的上下文**（取模型原生上限 262144 tokens）；
- **保留原生多模态能力**（图像理解）；
- 权重与 MTP 归档到对象存储（MinIO）。

## 2. 系统架构与原理

### 2.1 请求链路

```
调用方 (OpenAI/Anthropic SDK)
  │  HTTP :8080
  ▼
serve/server.py  ── 单序列 FIFO 排队、API key 鉴权、图像预处理(→strata-vision)、
  │                  /health /status /slots /v1/* 等端点
  ▼
engine/strata（C++ 引擎，超进程，由 server.py 拉起并与之管道通信）
  │
  ├─ GPU（VRAM 23.8GB）：热专家缓存 16.6GB + KV 常驻窗口(32K cells) + MTP 草稿层 0.8GB
  │                      + 视觉编码器 + 工作缓冲
  ├─ RAM（~80GB）：全部专家 arena ~47GB + KV 流式缓冲 3.1GB + MTP 运行数据
  └─ 磁盘：PLE n-gram 查表 28.8GB（shard2）、模型分片（shard1）
```

### 2.2 为什么 125B 模型能跑在 24GB 显卡上（Strata 的核心机制）

- **MoE 稀疏**：512 个专家/层，每 token 只激活 10 个 → 只有"热门专家"需要进 VRAM；
- **专家三级存储**：VRAM（热缓存，命中率 93%+）→ RAM（全量 arena）→ 磁盘（兜底）；
- **PLE 查表**：模型自带 3.2 亿行的 per-layer embedding 表（shard2，28.8GB），读盘量小但频繁；本部署已把整表缓存进内存；
- **KV 流式**：262144 长上下文的 KV 不全部驻留显存，常驻窗口 32K，其余在 RAM（int8 量化，全上下文仅 ~3.6GB）；
- **MTP 投机解码**：从原始 BF16 checkpoint 抠出的 31 个 mtp.* 张量（5.2GB）打包成草稿层，一次验证多个草稿 token（实测接受率 ~65%）。

### 2.3 服务层并发模型（重要）

- HTTP 层 `ThreadingHTTPServer`：**入口全部接收**，不限连接数；
- 生成：**批槽并发**（本地集成了社区 PR #559，`--batch 4`）——
  - **单请求独享**：走 solo 路径（带 MTP 投机解码，最快单流）；
  - **第二个请求到达**：前一个被 STOP 并**无缝迁入批槽**（prompt 缓存保证零重读），之后每个 verify 窗口携带 **4 个会话各一个 token**，dense/共享专家/head 每窗口只读一遍；
  - 槽满（>4 并发）时新请求在入口等待空槽，不拒绝；
  - 贪心解码下批槽输出与单路**逐 token 一致**（已用官方测试脚本实测）；
- 可观测：`GET /status`（`busy / queued / phase / tokens_per_s`）、`GET /slots`——需 API key；
- **无内建队列上限 / 超时 / 429**；`/v1/status` 的 `concurrency` 字段已修正为真实槽位数。
- ⚠️ 已知限制（见 §9）：批槽模式下扩展字段 `timings` 偶有缺失/错挂（核心字段不受影响）；本部署自带加固补丁修掉了引擎重启竞态与 unload 竞态。

## 3. 文件布局

```
/home/cloud/                          # 持久化 hostPath（pod 重建不丢）
├── Strata/                           # 引擎源码 + 构建产物
│   ├── engine/strata, strata-vision  # 编译好的引擎与视觉编码器
│   ├── .venv/                        # Python 依赖（服务层）
│   ├── strata-iq3_xxs.json           # ★ 全部引擎参数（改后 restart 生效）
│   └── run-iq3_xxs.sh                # ★ 启动脚本（supervisord 调用）
├── Strata-data/                      # 数据目录
│   ├── models/IQ3_XXS/               # 模型分片（符号链接 → /shared，见 4.4）
│   ├── packs/iq3_xxs/                # 预备包（tokenizer、dense.bin、索引）
│   └── mtp/                          # MTP：tensors/（原始张量）+ mtp-q2_0.gguf + rt/（运行态）
├── deploy/
│   ├── supervisord.conf              # ★ 进程管理（autostart/autorestart）
│   ├── supervisord.pid, supervisor.sock
│   └── logs/                         # strata.out.log / strata.err.log / supervisord.log
└── logs/strata-api-key.txt           # ★ API key（600 权限，勿外传）
```

`/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS/`：只读权重库（模型分片 + mmproj + mtp/），
与对象存储桶 `qwen-3.8-flash` 中的归档一一对应。

## 4. 部署过程（可复现）

### 4.1 权重准备

- 模型（模型下载脚本 + 指南，含 SHA-256 校验）→ `/shared/weights/…`；
- MTP：`download-mtp-draft.sh`（从原始 checkpoint 按 HTTP Range 只取 31 个张量）；
- 全部逐文件校验过官方 SHA-256（模型 3 文件 + MTP 31 张量，pod 侧独立复核 31/31 通过）。

### 4.2 引擎编译（Linux 没有官方预编译包）

- 官方 release 仅有 Windows 资产 → **必须源码编译**；
- 编译依赖：llama.cpp 源码（固定 commit）——**github.com 主站不通，用 `codeload.github.com` 预置**到 `third_party/llama.cpp/`；
- CUDA：容器挂载的 12.4 toolkit（`/usr/local/cuda`），sm_89 无版本门槛；编译约 10 分钟；
- 视觉编码器（strata-vision）同样源码编译（CUDA），约 15 分钟。

### 4.3 安装与配置

```bash
cd ~/Strata
HF_ENDPOINT=https://hf-mirror.com ./setup.sh --setup --yes \
  --family qwen --model IQ3_XXS --context 262144 \
  --vision gpu --gguf-dir ~/Strata-data/models/IQ3_XXS \
  --gpu 1 --port 8080 --host 0.0.0.0 --api-key "$(cat ~/logs/strata-api-key.txt)" --no-start
```

要点：`--gpu 1` 锁定释放的 GPU1；`--host 0.0.0.0` 对外必须同时给 `--api-key`；
`--context 262144` 为模型原生上限（再往上要 yarn 外推、超出训练范围，不建议）。

### 4.4 三个关键适配（踩坑记录）

| 问题 | 现象 | 解决 |
|---|---|---|
| **/shared 只读** | setup 校验分片后要写 `.done` 标记，只读盘直接崩 | 在 pod 数据目录放**符号链接**指向 /shared（标记写本地、数据读共享、零拷贝）；MTP 拷入 pod 后本地打包 |
| **CPU 线程超额 → CFS 节流** | prompt 处理 5.5 tok/s（官方参考 1750），累计节流 2242 秒 | 引擎 `--pool-workers` 默认"每个物理核"=76，而 cgroup 配额 16 核；改为 **12**，节流归零 |
| **机械盘随机读 6.9ms** | PLE 查表读盘拖慢每 token | `--ple-io ram`（把 28.8GB 表读进内存；mlock 因硬限 8MB 不可用，引擎自动降级为页缓存方案） |

以上三条均已写入 `strata-iq3_xxs.json` 的参数，持久生效。

### 4.5 进程管理（pod 重建自动恢复）

`~/deploy/supervisord.conf`：`[program:strata]` → `run-iq3_xxs.sh`（autostart、autorestart、stopasgroup）。
pod 的 PID1 初始化脚本会在重建后自动校验并启动 supervisord（socket/pid 路径与本配置一致），
因此**pod 重建后服务自动恢复**，无需人工介入。

## 5. 验证结果

### 5.1 功能验证（全部通过）

| 测试 | 结果 |
|---|---|
| `GET /health` | `{"status":"ok","max_context":262144,"images":true,"loaded":true,...}` |
| 无 key 访问 | `401`（鉴权生效） |
| `GET /v1/models` | 模型 `loaded`，`n_ctx: 262144` |
| OpenAI 对话 | 中文回答正常 |
| Anthropic `/v1/messages` | 标准 messages 格式（含 thinking 块） |
| **图像理解** | 自绘测试图："STRATA-42" 文字/红色圆环/颜色描述**全部正确** |
| 并发 3 请求 | 全部成功，`/status` 显示 `{busy:true, queued:2}`（排队行为符合预期） |
| **批并发正确性** | 官方 `tools/batch_test.py`：4 个会话在批槽中与单路输出**逐 token 完全一致**（IDENTICAL ×4） |
| 超槽（5 路并发 vs 4 槽） | 第 5 个排队等空槽；5 个回答全部对题、无串流 ✓ |
| 断连（early close） | 流式中途断开后，紧随请求干净（无前请求内容）✓ |
| **崩溃注入** | 在途批请求时 `kill -9` 引擎：请求全部**干净快速失败**（HTTP 503 + 原因），无挂死、无跨请求串流；挂起的慢客户端连接干净关闭；下一请求自动重启恢复 ✓ |

### 5.2 性能实测（IQ3_XXS @ GPU1，100GiB RAM）

| 场景 | 速度 |
|---|---|
| 冷启动首个请求 | 8.5 tok/s（首次触达页/专家缓存） |
| 缓存渐热 | 22.9 tok/s |
| **缓存热（稳态，短答）** | **71.8 tok/s**（官方同档参考 62） |
| 带图请求 | 37.4 tok/s |
| 草稿接受率 | ~65% |

**并发矩阵**（`--batch 4`，热态，各请求独立话题）：

| 并发 | 每路 tok/s | 合计 tok/s |
|---|---|---|
| 1（solo，含 MTP 草稿） | **88.1** | 87.9 |
| 2 | **55.8 / 55.2** | **110.4**（+26%） |
| 4 | **34.7 / 34.4 / 35.1 / 34.6** | **137.5**（+56%） |

（并发 2-4 路时每路仍有 35-56 tok/s，远高于阅读速度；总吞吐明显提升。）

### 5.3 限制与注意

- **冷启动/首触慢**：本盘是共享机械盘（随机读 6.9ms），新话题首问 = 2-9 tok/s；话题内追加提问为热态。
- **重启代价**：每次服务重启需重载模型（本盘约 12-15 分钟），属正常现象。
- **内存余额**：cgroup 100GiB 已被 anon+页缓存占满——PLE 表驻留依赖页缓存，若别的进程大量吃内存，长尾性能可能退化。
- **并发**：批槽 4 路（单请求独享 solo 路径仍最快）；超过 4 个同时在途才排队。批槽模式的两条已知限制与加固说明见 §7。
- **磁盘 I/O 是全局瓶颈**：批量任务（如对象存储归档）会与推理抢盘，建议错峰或降优先级。

## 6. 如何请求

### 6.1 服务规格与基本参数

**接口**

| 项目 | 值 |
|---|---|
| OpenAI Base URL（本 pod 内） | `http://127.0.0.1:8080/v1` |
| OpenAI Base URL（同集群其他 pod） | `http://10.42.0.232:8080/v1`（pod IP，重建后可能变化，以服务日志打印的地址为准） |
| Anthropic Base URL | 同上，端点 `/v1/messages` |
| API Key | 文件 `~/logs/strata-api-key.txt`（勿外传）；请求头 `Authorization: Bearer <key>`，Anthropic 风格 `x-api-key: <key>` 也接受 |
| 模型名 | 任意（如 `strata`）；`/v1/models` 返回实际名 `qwen3.8-flash-next-iq3_xxs` |

**能力与限额（重点）**

| 项目 | 值 / 说明 |
|---|---|
| **上下文长度** | **262144 tokens（256K）** —— 模型原生训练上限，本部署已取满，无需任何 RoPE 外推。直观感受：≈ 20 万英文单词 / 约 30–40 万汉字（随内容浮动）。KV 不全部驻留显存：常驻窗口 32768 cells，其余 int8 KV 流式放内存（全上下文合计仅 ~3.6GB） |
| **最大输出长度** | 单次请求上限 = **262144 − 8 − 输入 tokens**（8 为引擎安全余量，实测报错格式精确）。不传 `max_tokens` 时默认生成到上下文放满或模型自行停止；传了就以其为准。**超限不会静默截断**：返回 400 并告知"此处最多可生成多少"（实测：输入 53 tokens → 最多 262083）；配置 `"fit_max_tokens": true` 可改为自动钳到剩余空间。⚠️ **思考 token 计入 `max_tokens`**（见 §6.8） |
| **输入模态** | 文本 + **图像**（视觉编码器，单图固定 1024 图像 tokens；实测识别准确，见 §6.4）；模板含视频 token 但**未验证，不承诺** |
| **输出模态** | 文本；思考内容单独回传（OpenAI `reasoning_content` 字段 / Anthropic thinking block，见 §6.8） |
| **思考等级** | `none` / `low` / `medium` / `high`，默认 `high`；可选思考 token 预算 `reasoning_budget_tokens` → 详见 §6.8 |
| **流式输出** | 支持（OpenAI `stream: true`，标准 SSE，含 `: keep-alive` 心跳） |
| **并发** | **批槽 4 路**：单请求走 solo（最快）；2-4 路并发走批槽（实测每路 55/35 tok/s）；>4 个同时在途才在入口排队、不拒绝；客户端超时建议 ≥300s。详见 §2.3、§5.2、§7 |
| **采样参数**（请求体可选，非法值报错） | `temperature`(0–2，0=贪心)、`top_p`(0–1)、`top_k`(1–64)、`min_p`、`repetition_penalty`、`presence_penalty`、`frequency_penalty`、`penalty_last_n`、`seed`、`max_tokens`；不传则用服务端配置的默认值 |

### 6.2 curl（OpenAI 格式）

```bash
KEY=$(cat ~/logs/strata-api-key.txt)
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"strata","messages":[{"role":"user","content":"你好"}],
       "max_tokens":256,"reasoning_effort":"none"}'
```

**流式**：请求体加 `"stream": true` → 标准 SSE（`data:` 分片 + `: keep-alive` 心跳，已实测）。

### 6.3 Python（OpenAI SDK）

```python
from openai import OpenAI

client = OpenAI(base_url="http://10.42.0.232:8080/v1",
                api_key=open("/home/cloud/logs/strata-api-key.txt").read().strip())

r = client.chat.completions.create(
    model="strata",
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=256,
)
print(r.choices[0].message.content)
```

### 6.4 图像（多模态，已实测）

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://10.42.0.232:8080/v1", api_key=KEY)
b64 = base64.b64encode(open("photo.png", "rb").read()).decode()
r = client.chat.completions.create(model="strata", max_tokens=512, messages=[{
    "role": "user", "content": [
        {"type": "text", "text": "描述这张图"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ]}])
```

### 6.5 Anthropic 协议 / Claude Code

```bash
# Anthropic Messages 格式
curl http://127.0.0.1:8080/v1/messages \
  -H "x-api-key: $KEY" -H "Content-Type: application/json" \
  -d '{"model":"claude-sonnet","max_tokens":64,
       "messages":[{"role":"user","content":"你好"}]}'
```

Claude Code 直连：

```bash
export ANTHROPIC_BASE_URL=http://10.42.0.232:8080
export ANTHROPIC_AUTH_TOKEN=$(cat ~/logs/strata-api-key.txt)
# ANTHROPIC_MODEL 填任意 Claude 模型名即可（Strata 忽略名字）
```

### 6.6 观测端点（需 API key，`/health` 除外）

| 端点 | 用途 |
|---|---|
| `GET /health` | 健康状态（`loaded / max_context / images`），**无需 key** |
| `GET /status` | `busy / queued / phase / generated / tokens_per_s` —— 看排队深度 |
| `GET /slots` | 单槽状态（`is_processing`） |
| `GET /v1/models`、`/props` | 模型列表 / 模板与参数信息 |

### 6.7 排队与超时（重要）

生成是**4 槽批并发**（见 §2.3、§5.2）：最多 4 个请求并行解码；**超过 4 个**才在入口排队，全部接收、不拒绝。
客户端**超时必须设大**（建议 ≥300s，长回答/排队时更要放宽）；网关侧如需限流，
用 `/status` 的 `queued` 与 `/v1/status` 的 `concurrency`（现为真实槽位数）判断深度，自行返回 429 + 原因。

### 6.8 思考等级（reasoning_effort）——**支持，共 4 档**

请求体加 `"reasoning_effort"`，**默认 `high`**：

| 等级 | 行为 | 实现机制（服务端 + chat 模板） |
|---|---|---|
| `none` | **关闭思考**，直接作答，最快 | 模板写空 `<think>` 块（Anthropic 侧等价 `thinking.type="disabled"`） |
| `low` | 简短思考，直奔结论 | 模板注入指令："保持简短、直接给结论" |
| `medium` | 中等（模型默认行为） | 不注入额外指令 |
| `high`（默认） | 深度思考 | 归一化为模型原生最高档 **`xhigh`**，注入"仔细推演、验证假设、权衡备选、优先正确性"指令 |

- 模型原生枚举为 `low / medium / xhigh`，请求里的 `high` 自动映射为 `xhigh`；服务端校验非法值直接报错。
- **思考内容回传**：OpenAI 格式在 `message.reasoning_content` 字段；Anthropic 格式是 `thinking` block。
- **可选硬预算**：请求体加 `"reasoning_budget_tokens": <整数>`——思考到达预算即按模型自身方式收尾（不设置则不限）。网页聊天界面也有 off/low/medium/high 下拉菜单。
- ⚠️ **思考 token 计入 `max_tokens`**：max_tokens 太小可能全被思考消耗、正文为空（实测 `max_tokens=24` + `high` → `finish_reason=length`、回答为空）。带思考时建议 `max_tokens ≥ 1024`，或用 `reasoning_budget_tokens` 限制思考量，或直接 `reasoning_effort: "none"`。
- **实测**（同一道鸡兔同笼题，热缓存，四档均答对）：

| 等级 | 思考字符数 | 生成 tokens | 速度 |
|---|---:|---:|---:|
| `none` | 0 | 626 | 99.9 tok/s |
| `low` | 276 | 565 | 141.3 tok/s |
| `medium` | 288 | 688 | 146.9 tok/s |
| `high` | 310 | 338 | 115.0 tok/s |

（简单题上各档差异主要在指令风格；难题上 `high` 的思考明显更深。对延迟敏感的场景用 `none`。）

## 7. 并发实现说明（--batch）与本地加固

> 本章是"单序列→4 路并发"这一步的技术记录，供平台维护与上游沟通使用。

### 7.1 来源

- 集成社区 PR **#559**（`blange48/Strata`，commit `bd400f77`；base 恰为本仓库 `99f3dbd`；17 文件 +2057/−110），提供 `--batch N`（2..8）批槽解码：verifier 的每个窗口携带 N 个会话各一个 token，各槽状态独立（GDN 递归/卷积、QSA K/V+索引器、PLE 历史）。
- 本部署另有**本地加固补丁**（`strata-hardening.patch`，仅改 `serve/server.py` 与 `tools/batch_test.py`，无需重编引擎）。

### 7.2 本地加固内容

| 补丁 | 问题 | 修复 |
|---|---|---|
| **epoch 失效** | 引擎崩溃→自动重启会重建队列/锁；在途批请求会读到**新引擎**的队列：可跨请求串流（一个客户端收到别人的 token）、永久挂起、误放新槽 | 请求记住自己的引擎代次；重启后任何在途请求立即 `EngineDied` 干净失败；队列/锁引用在请求内捕获 |
| **unload 守卫** | --batch 模式不再拿 FIFO，`/unload`/idle 卸载可与在途请求并发 | 有请求等待/持锁/占槽时拒绝卸载 |
| **状态字段** | `/v1/status` 与 `/props` 写死 `1` | 现在报告真实槽位数（4） |
| **测试工具** | PR 的 `batch_test.py` 假设单卡配置是列表 | 兼容 setup 生成的整数 `--gpu N` 写法 |

加固验证：崩溃注入实测——在途批请求时 `kill -9` 引擎 → 所有请求干净快速失败（503+原因），挂起的慢客户端连接干净关闭、无串流；自动重启后服务恢复正常（见 §5.1）。

### 7.3 精确性口径（重要）

- 官方验证口径：贪心 + `STRATA_IQ_MT_MIN=1` + `--pcie-frac 0` 时，批槽输出与单路**逐 token 一致**（本部署已复测通过）。
- **本部署生产配置**使用自适应 `--pcie-frac`（默认）：输出连贯可用，但理论上可能因浮点舍入路径差异与单路轨迹**不完全一致**（与"两次单路运行窗口不同也会漂移"同理）。对聊天/接 agent 无影响；如某场景需要绝对可复现，再加那两个开关（会慢）。

### 7.4 已知限制（批槽模式）

- 槽内**不带 MTP 草稿**（1 token/窗口，这也是 solo 更快的原因）；惩罚类采样参数（repetition/frequency/presence penalty）在批槽不生效；
- 扩展字段 `timings` 在并发下偶有缺失/错挂（核心字段 choices/usage 正确）——上游 `engine.last` 共享所致，未修；
- 单个批窗口出错会终止引擎（错误后下一请求自动重启恢复）；
- 未接"引擎沉默看门狗"（引擎自身 no-progress 看门狗兜底）；本部署未配置 `engine_silence_s`。

### 7.5 回滚路径

```bash
# 回到批处理前的状态（解包即刻，另加重载时间）
cp ~/Strata/engine/strata.pre-batch ~/Strata/engine/strata
python3 - <<'PY'
import json; p="/home/cloud/Strata/strata-iq3_xxs.json"
c=json.load(open(p)); a=c["args"]
i=a.index("--batch"); del a[i:i+2]
json.dump(c, open(p,"w"), indent=1)
PY
~/.local/bin/supervisorctl -c ~/deploy/supervisord.conf restart strata
# 源码级回滚：git checkout -- <archive/patches/strata-pr559-files.txt 中的 13 个文件>；补丁可重放（archive/patches/strata-pr559.patch / strata-hardening.patch）
```