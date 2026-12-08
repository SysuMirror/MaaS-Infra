# 生图部署方案 — 用 Strata 引擎在卡2 上跑 Qwen-Image-2.1

_成文 2026-10-29（北京时间）。所有结论均在本 Pod 上实测，非文档转述。_

## 0. 一句话结论

**现在的生产引擎不能生图**；能力在上游 Strata v0.2.6 里已经存在（可选模块），
走的是 `stable-diffusion.cpp` 的 `sd-cli` 子进程。在这台 Pod 上部署的**最佳形状不是升级生产 lane，
而是在卡2 旁挂一个独立生图服务**——因为文本模型在卡0/卡1，生图不抢它的显存，
上游那套复杂的显存腾挪机制（我们引擎里根本没有）可以整个跳过。

## 1. 现状核实：不支持生图（逐条证据）

| 检查项 | 结果 |
| --- | --- |
| `Strata/serve/images.py` | **不存在**（`serve/` 只有 frontend/server/structured/dsml/mcp/telemetry/winjob） |
| 生产路由表 | 只有 `/health` `/api/health` `/models` `/v1/chat/completions{,/batch,/count_tokens}` `/v1/messages{,/count_tokens}` `/v1/models` `/v1/load` `/v1/unload` `/v1/status`，**无 `/v1/images/generations`** |
| lane 配置 `strata-a.json` / `strata-b.json` | 键里**没有 `images` 段**（上游正是用它作启用开关） |
| `engine-image/`、`sd-cli` 二进制 | 全盘不存在 |
| `SSEStraBed/third_party/llama.cpp/examples/diffusion/` | 只是随 vendored llama.cpp 带来的**源码**，`build/` 里没编出任何 diffusion 可执行文件 |
| 运行中的 `strata-vision` + `mmproj-*.gguf` | 是**读图**（输入侧 image encoder），与生图无关 |
| `/v1/models` 自报架构 | `input_modalities: ["text","image"]`，`output_modalities: ["text"]` —— 官方口径就是"不收图不吐图"里的"不吐图" |

> 坑：8091/8092 上直接 POST `/v1/images/generations` 返回 **401**，那是鉴权先于路由，
> **不能当作"路由存在"的证据**。要看代码和路由表。

## 2. 对你那份参数说明的核对（两条必须纠正）

| 你的信息 | 实测 | 出处 |
| --- | --- | --- |
| `--image-quant` 选量化档 | ✅ **真实存在**，`choices=["Q4_K_M","Q6_K","Q8_0"]` | 上游 `setup.py:8569` |
| `--image-gpu-policy` 让文本模型腾显存 | ✅ **真实存在**，`choices=["auto","keep","shrink","unload"]` | 上游 `setup.py:8575` |
| `--image-ssd-offload on` 强制不降级、从 SSD 读 | ❌ **这个参数不存在**。全树搜 `ssd` 只命中 README 里讲**文本引擎**低内存模式（专家权重放不进内存就从 SSD 读，`--resident-budget-gib`），与生图无关 | — |
| "Q6_K 约 5.88 GB / Q4_K_M 约 4.60 GB" | ⚠️ 真实字节数：Q4_K_M **4,199,565,120 B = 4.20 GB（3.91 GiB）**、Q6_K **6,271,551,296 B = 6.27 GB（5.84 GiB）**、Q8_0 7.64 GB。你的 5.88 是 Q6_K 的 **GiB** 值，4.60 对不上任何一档 | `tools/image/qimage.py` FILES + hf-mirror 实测 |
| "部署完整版（非 Turbo）" | ⚠️ 上游 **只 pin Turbo**：三个量化文件全指向 `unsloth/Qwen-Image-2.1-Turbo-GGUF`，文件名 `qwen-image-2.1-turbo-*.gguf`，且 SHA256 逐一校验 | 同上 |

### 2.1 `--image-ssd-offload` 的"真实对应物"（你要的能力确实存在，而且比你想的更完整）

参数名是错的，**但你描述的行为——"坚持用我指定的量化档，放不下的部分分层调入，而不是自动降级"——
在 sd.cpp 里是一等公民**。我从编好的二进制里实测确认了这组开关（`sd-cli --help`）：

| 真实开关 | 语义（help 原文摘要） |
| --- | --- |
| `--params-backend <disk\|cpu\|模块=…>` | **参数存放在哪**。`disk` = 权重驻磁盘；`te=cpu,vae=cpu` = 指定模块驻内存 |
| `--auto-fit on\|off`（默认 on） | 保留 `--backend` 选定的卡，**按可用内存自动决定参数放置**；显式给 `--params-backend` 时它让位 |
| `--max-vram <卡=GiB>` | 给每张卡设**受管权重 + runner 缓冲的预算**（是预算，不是硬物理上限） |
| `--offload-to-cpu` | 权重放 RAM、需要时自动搬进显存 |
| `--split-mode layer\|row` | 一个模块跨多卡时的权重切法（整块 transformer layer / matmul row，CUDA only） |
| `--disable-prefetch` | 关掉"下一段权重异步预取"（默认开；`model_manager_prefetch.cpp`） |

⇒ 也就是说：**指定 Q8_0 而卡装不下时，它不会偷偷换成 Q4_K_M**，而是靠
`--params-backend disk`/`--offload-to-cpu` + 预取把放不下的分层读进来。这正是你要的形状。

Strata 的 `images.py` 把配置里的 `images.args` **原样追加**到 sd-cli 命令行末尾，所以写法不是找
`--image-ssd-offload`，而是在 run config 里：

```json
"images": { "args": ["--params-backend", "te=cpu,vae=cpu", "--max-vram", "cuda0=12", "--offload-to-cpu"] }
```

（`--clip-on-cpu` / `--vae-on-cpu` / `--control-net-cpu` 都已 deprecated，统一写作 `--backend <模块>=cpu`；
模块名大小写不敏感、连字符下划线等同。）

**注意 `--max-vram` 里的卡名**：sd-cli 自己从 0 编号（`CUDA0/CUDA1/CUDA2`）。
若用 `CUDA_VISIBLE_DEVICES=2` 只暴露物理卡2，它在 sd-cli 里就叫 **`CUDA0`**——这个错位很容易把预算设到别人的卡上。

### 2.2 完整版 vs Turbo：换权重不够，还得改一行

`serve/images.py` 的 `sd_cli_args()` 把 **Turbo 的采样配方写死**了：

```python
"--steps", str(job["steps"]), "--cfg-scale", "1.0", "--sampling-method", "euler",
if job["steps"] == 8:  cmd += ["--sigmas", TURBO_SIGMAS]     # 只有 8 步才注入 Turbo sigmas
```

- `steps` 可由请求覆盖（1~100），≠8 时会回落到 sd.cpp 自己的 schedule —— 这条对完整版友好；
- 但 **`--cfg-scale 1.0` 是硬编码**。而 sd.cpp 官方 `docs/qwen_image_2.1.md` 给完整版的示例是
  **`--cfg-scale 6.0 --sampling-method euler --offload-to-cpu --fa`**。CFG 1.0 意味着完全关掉 classifier-free guidance，
  非蒸馏的完整版在这个配方下会出废图。

**⇒ 要走完整版，必须改 `sd_cli_args()` 那一行（把 cfg-scale 做成可配），这是唯一的硬改动。**
好消息：完整版与 Turbo **参数量/文件体积几乎一致**（差的是一百来字节的元数据），
所以显存预算表对两个版本同样适用；差别在**速度**（完整版 20~50 步 vs Turbo 8 步，约 3~6 倍时间）。

## 3. 这台 Pod 的独特优势：不需要 shrink

上游设计假设"一个 GPU 同时扛文本和图像"，所以搞了三档腾挪策略。我们的实际情况不同：

| 卡 | 谁在用 | 显存 |
| --- | --- | --- |
| 卡0 | 我们的 lane A | 23,224 / 24,564 MiB（空闲 **857 MiB**） |
| 卡1 | 我们的 lane B | 23,368 / 24,564 MiB（空闲 **714 MiB**） |
| **卡2** | 邻居 Pod 的 GPT-SoVITS TTS 占 10,509 MiB，**我们的文本模型不在这里** | 空闲 **13,572 MiB ≈ 13.25 GiB**，util 0% |

**结论：生图放卡2 → `gpu_policy: "keep"` 即可，文本模型根本不用动。**

而 `shrink` / `auto→shrink` 在我们这儿**技术上不可用**（实测我们的树里既没有 `--vram-elastic`，
也没有 `POST /v1/vram`，`images.py` 依赖的 `svc._turn` 也不存在）；`unload` 更是要停在线服务。
所以"卡2 + keep"不只是省事，是**唯一可行的形状**。

## 4. 显存/内存预算（含不确定性）

三件套（上游 pin 的组合）：DiT + 文本编码器 `Qwen3-VL-8B-Instruct-UD-Q4_K_XL` **5.15 GB** + VAE **0.68 GB**。

上游 `need_mib()` 的估式：`文件总字节 + 2 GiB + 4 GiB/百万像素`。按 1024×1024 算：

| 档位 | 文件合计 | 估算总需 | 卡2 空闲 13.25 GiB |
| --- | --- | --- | --- |
| Q4_K_M | 10.03 GB (9.34 GiB) | ≈ 15.3 GiB | **超**，需卸 CPU |
| Q6_K | 12.1 GB (11.3 GiB) | ≈ 17.3 GiB | 超更多 |
| Q8_0 | 13.5 GB (12.6 GiB) | ≈ 18.6 GiB | 不可行 |

两个缓解手段（都是实测存在的开关）：

1. `--backend te=cpu`：把 **5.15 GB 的文本编码器**留在主机内存 → Q4_K_M 的显存需求降到 ≈ 10 GiB，**卡2 放得下**。
2. `--offload-to-cpu`：DiT 权重驻内存、按需进显存。代价是走 PCIe（我们正是 PCIe 受限的机器）。
3. 可选：`--vae-tiling`（Vulkan 路径上游默认开，CUDA 不必）。

**内存侧实测通过**：cgroup 限额 **216 GiB**，当前用 156.9 GiB，**剩 ≈59 GiB**，`psi.mem = 0.0`。
卸到内存的前提成立。

> ⚠️ 上表是**外推估算**（上游那句 4 GiB/MP 来自 Radeon 780M 的实测峰值 7.4 GB 外推）。
> 真数只有第一次跑图才知道——这也是我坚持先跑 CLI 冒烟的原因。

## 5. 通路 / 工具链（全部实测，不是"应该能"）

| 项 | 实测结果 |
| --- | --- |
| `git clone https://github.com/…` | ❌ **直连不通**（`git ls-remote` 40 s 超时；`curl github.com` HTTP 000） |
| `git clone https://gh-proxy.com/https://github.com/…` | ✅ **可用**，我已用它浅克隆 v0.2.6，且 `serve/images.py` 与本地归档 **逐字节一致**（不必你手动 clone） |
| sd.cpp 源码包（上游 pin 的 commit） | ✅ gh-proxy 取到 **124 MB / 22 s / 5.6 MB/s**，zip 完整、含 `VERSION_QWEN_IMAGE_2_1` 与 qwen 资源 |
| ggml 子模块（leejet fork，pin 的 commit） | ✅ 可取，已放入 `stable-diffusion.cpp/ggml` |
| `huggingface.co` | ❌ 直连不通；✅ **`hf-mirror.com` 可用**（`curl` 记得加 `-L`，否则只拿到 1 KB 跳转页） |
| 编译工具链 | nvcc **CUDA 12.4**（`/usr/local/cuda/bin`）、cmake **4.4.3** + ninja **1.13.2**（在 `Strata/.venv/bin`，**不在 PATH**——所以裸 shell 看着像"缺失"）、g++ 13.3；RTX 4090 D = `sm_89` |
| sd-cli 编译 | ✅ **已完成**（2026-10-29）：`cmake -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89` → `make -j16 sd-cli`，exit 0，产物 `~/sd-build/stable-diffusion.cpp-2988060a…/build/bin/sd-cli`（242 MB）。`--list-devices` 实测认到 3 张 4090 D（compute capability **8.9**、VMM: yes）。日志 `~/logs/sdcli-build.log` |
| 生成器坑 | ⚠️ 虽然 `ninja` 可用，但没传 `-G Ninja` 时 CMake 默认 **Unix Makefiles**（`build/` 里是 `Makefile` 而非 `build.ninja`）→ 直接跑 `ninja` 会 `loading 'build.ninja': No such file`。要么用 `make -j`，要么重配时加 `-G Ninja` |
| 磁盘 | `/home/cloud` 剩 **12 TB**；`/shared` **只读**写不进去（CLAUDE.md §3），所以权重只能落 home 或 MinIO |

## 6. 三条路线（推荐 A）

### A. 卡2 旁挂独立生图服务 —— **推荐**
复用上游 `serve/images.py` 的 `ImageGen` 类（它只 import 标准库，`self.lock` 自己管串行，
对 `svc` 的依赖只在可选的 `gpu_turn()` 包装里），外面套一个极薄 HTTP 层，`CUDA_VISIBLE_DEVICES=2`，
监听内部端口。**不重启在线 lane、零停服、可随时回滚**。

代价：对外暴露需要单独决策（平台只放 8080 出去，见 CLAUDE.md §1），API key/计费要自己接一遍。

### B. 把 images 模块移植进我们的 Strata fork
拷 `images.py` + 在 `server.py` 路由分派处加 `elif path == "/v1/images/generations"` + config 写 `images` 段。
收益：单一入口、与 chat 共用鉴权与计费。
**代价：改 config / 换二进制 = 重启 = 停服，必须先经你同意（硬红线）**；
且我们树上 `_turn` / `--vram-elastic` / `/v1/vram` 全缺 → `gpu_policy` 只能用 `keep`。

### C. 整体升级到上游 v0.2.6 —— **不建议**
我们的 `serve/server.py` **3580 行**，上游同文件 **8718 行**，这不是"落后几个版本"，是分叉：
我们树里有 `dsml.py`、批处理、文档抽取、引擎切换等自有改动。覆盖上去等于重写 + 全量回归，
风险远大于收益。生图这个功能用 A/B 都能拿到，不必走 C。

（另：我们 vendored 的 llama.cpp 里有 `examples/diffusion/` 源码，但它不支持 Qwen-Image-2.1 这条链，也要编译，无额外收益 → 排除。）

## 7. 权重清单（等你定版本，下载脚本我来给）

无论哪个版本都需要这三件；**VAE 必须用 2.1 的**（sd.cpp 文档明确：Qwen-Image 与 Wan 2.2 的 VAE **不通用**）。

| 角色 | Turbo 路线 | 完整版路线 |
| --- | --- | --- |
| DiT | `unsloth/Qwen-Image-2.1-Turbo-GGUF`<br>`qwen-image-2.1-turbo-Q4_K_M.gguf` (4.20 GB) | `leejet/Qwen-Image-2.1-GGUF`（`Q4_K`/`Q6_K`/`Q8_0`…）<br>或 `unsloth/Qwen-Image-2.1-GGUF`（`qwen-image-2.1-Q4_K_M.gguf`，大小与 Turbo 同） |
| 文本编码器 | `unsloth/Qwen3-VL-8B-Instruct-GGUF` → `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` (5.15 GB) | 同左 |
| VAE | `unsloth/Qwen-Image-2.1-FP8` → `vae/qwen_image_2.1_vae_bf16.safetensors` (0.68 GB) | 同左 |

合计 **≈10 GB（Q4_K_M）**，走 hf-mirror 约 30~60 分钟（此前实测 mirror 2.9~6 MB/s）。
建议目录 `~/models/qwen-image-2.1/`（home 是持久盘）。

## 8. 分阶段执行计划

| 阶段 | 动作 | 碰在线服务？ |
| --- | --- | --- |
| P0 | ✅ **已完成**：`sd-cli` CUDA/sm_89 编译通过、认到 3 张卡 | 否 |
| P1 | 你定版本 + 下权重（我给带 SHA256 校验的脚本，走 hf-mirror） | 否 |
| P2 | **CLI 冒烟**：卡2 上 `sd-cli` 直接出一张 512×512 PNG，实测峰值显存/耗时，验证预算表 | 否（只用卡2） |
| P3 | 路线 A：旁挂薄 HTTP 服务 + `/v1/images/generations`，内部端口自测 | 否 |
| P4 | 是否经 8080 网关对外暴露（含鉴权/计费/审核链路） | **是，需你批准** |
| P5 | 若要走路线 B（并进生产 serve），重启两条 lane | **是，需你批准** |

## 9. 必须先定的三件事

1. **版本**：Turbo（8 步 CFG 1，上游现成配方，快）还是完整版（要改 `sd_cli_args` 的 cfg-scale 一行，慢 3~6 倍，质量上限更高）？
   我建议 **先 Turbo 跑通链路**，再拿同一张卡换完整版做质量对比——两条路的显存预算几乎相同，但只有 Turbo 是"零改动可跑"。
2. **路线**：A（旁挂，不停服）还是 B（并进生产，要重启）。我建议 **A**。
3. **暴露范围**：只走内部端口给前端，还是经 8080 对外。这直接决定第 10 节要不要做。

## 10. 关于"越狱版模型"——直接答复

技术上，`sd-cli` 只按路径加载权重，不校验模型是否被改过；换权重这件事本身没有门槛。
但**我不会帮你把解除安全对齐的模型接到这个服务上**，理由不是原则洁癖而是这台机器的具体形状：

- 这是**对外、多用户**的服务（`ai.ssemarket.cn`），任何人都能调；图像模型一旦去掉过滤，
  产出不可控（真人换脸、涉未成年人内容），而**服务提供方担责**。
- 国内对面向公众的生成式 AI 服务有内容安全与备案义务，去掉安全过滤与这些义务直接冲突。
- 许可本身也已经收紧：Qwen-Image 系权重是 **Qwen Research License**（非 Apache 2.0，**商用受限**），
  对外服务前你得先读它的 license。社区"无审查"衍生品多数没交代底座许可，来源不可信（GGUF/safetensors 也是解析器输入的第三方数据）。

如果真实需求是**评估我们的审核链路能不能拦住**，那是合理的安全工作，我可以照这个做：
在**不对外**的隔离端点上、带访问控制与日志、拿常规对抗性 prompt 做红队测试，并且事先取得老师/管理员授权。
这条路我可以帮你搭；"把无审查模型上线给公众"这条不行。

## 11. 相关文件

- 上游源码（本地归档）：`archive/incoming/strata-upstream/v026/Strata-0.2.6/`（`serve/images.py`、`tools/image/{install,qimage}.py`、`docs/IMAGES.md`）
- 我这次新克隆的对照：`/tmp/qimg-probe/strata-clone/`（与归档一致；**`/tmp` 是临时盘，别只依赖它**）
- sd.cpp 源码与构建目录：`~/sd-build/stable-diffusion.cpp-2988060a…/`，编译日志 `~/logs/sdcli-build.log`
- 问答留档：`docs/notes/agent-qa.md`
