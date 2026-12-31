# MiniCPM-o 5.5 上游合并指南（2026-12-31）

本文给上游仓库维护者用：说明本项目的三个分支分别在哪里、如何合并/移植、冲突点与验收命令。
**先看结论，再按对应仓库执行。**

## 0. 分支总览

| 仓库 / 远端 | 分支 | 基线 | 内容 | 合并方式 |
| --- | --- | --- | --- | --- |
| SysuMirror/MaaS-Infra (`origin`) | `feat/minicpmo55-prod` | `origin/main` `20144aaf` | `engine/` 子树：MiniCPM 多模态主干 + q36 引擎 + `strata-omni-plugin` worker + 测试（41 文件） | **直接 PR / merge 到 `main`**（干净基线） |
| SysuMirror/MaaS-Infra (`origin`) | `feat/minicpmo55-plugins` | `master` `ee358e08`（与 `origin/main` **无共同祖先**） | MaaS Python：模型/协议插件、`server.py`/`frontend.py`/`engine_ipc.py` 钩子、profile、测试、文档、skill | **不要直接 merge 到 `main`**；在 `origin/main` 新分支上 cherry-pick/移植 |
| Sakjijdidji55/Strata (`sakjijdidji55`) | `feat/minicpmo55-adapt` | 内部基线 `c9db8e20e`（不是 `upstream/main`） | Strata 引擎树 `src/`/`include/`/`tests/`：MiniCPM 主干/插件/worker/q36 改造（6 个提交） | **不要整分支 merge 到 Niko1221/Strata `upstream/main`**；按 §2 移植到 `engine/` 布局 |

已推送的提交范围（本次 skill/文档提交之后再追加 1 个 docs 提交）：
- 外层 `feat/minicpmo55-prod`：`c6d57423` → `179c01c5` → `e0d89af4` → `1898ef96` → `ec1f550f`（另有 `e6648db4` docs）
- 主树 `feat/minicpmo55-plugins`：`5c7ec933` → `e21b72e5` → `6da3b249` → `8dc9bb75` → `3c69449e` → `24e88be4`
- 内层 `feat/minicpmo55-adapt`：`73c427e8f` → `c721902b8` → `1b6353135` → `914958bec` → `1efd79edd` → `363b19a03`

---

## 1. SysuMirror/MaaS-Infra（推荐的正式上游）

### 1.1 PR #1：`feat/minicpmo55-prod` → `main`（引擎/worker，必须先合）

这个分支基于 `origin/main` (`20144aaf`)，**只改 `engine/` 子树**，可直接 merge：

```bash
git clone git@github.com:SysuMirror/MaaS-Infra.git maas-infra-upstream
cd maas-infra-upstream
git fetch origin main feat/minicpmo55-prod
git checkout -b minicpmo55/engine origin/main
git merge --no-ff origin/feat/minicpmo55-prod
# 或者直接在 GitHub 上发 PR：feat/minicpmo55-prod -> main
```

包含内容：
- `engine/include/strata/core/{multimodal_prompt,modality_plugin,hidden_stream}.hpp`：通用 MME1/SVE1 prompt planner、ModalityPluginRegistry、HID1；
- `engine/include/strata/models/minicpmo/plugin.hpp`：MiniCPM-o 5.5 prompt/canvas M-RoPE/能力识别；
- `engine/src/models/minicpmo/plugin/**`：原生 `strata-omni-plugin`（vision/audio/TTS talker/Token2Wav）；
- `engine/src/models/qwen35/q36_engine.cu`：多模态 planner、HID1、通用 `ban_ids`/`allow_ids`、peer-GPU 专家层（`--peer-device`）、`--sessions`、`--batch` hidden_out/统计、peer xq 异步重叠 + CPU 冷专家层；
- `engine/src/vision/CMakeLists.txt`、`engine/CMakeLists.txt` 接入；
- 测试：`engine/tests/core/{model_family_test,multimodal_prompt_test}.cpp`、`engine/tests/unit/models/qwen35/sampling_test.cpp`、`engine/tests/integration/minicpmo_{strata,omni}_harness.py`。

构建/验收建议（CUDA 机器）：
```bash
# 复用/新建 out-of-tree build；具体 target 名以 engine/CMakeLists.txt 为准
cmake -S engine -B /tmp/maas-engine-build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C /tmp/maas-engine-build strata strata-q36 strata-vision strata-omni-plugin
ninja -C /tmp/maas-engine-build model_family_test multimodal_prompt_test qwen35_sampling_test
ctest --test-dir /tmp/maas-engine-build -R 'multimodal|sampling|model_family' --output-on-failure
./build/strata-q36 --model /path/MiniCPM-o-5_5-Q8_0.gguf --max-context 8192 --vision \
  --peer-device 1 --hybrid-rows 512 --batch 8 --expert-slots 80 --peer-slots 156 --bench-tg 64
```
（Q8 单流期望 ~138–146 tok/s，见 release e 实测；Q4_K_M 单卡 ~243 tok/s。）

### 1.2 PR #2：`feat/minicpmo55-plugins` → `main`（MaaS Python 插件，基于 `master` 旧线）

**重要**：主树分支从 `master` (`ee358e08`) 切出，`master` 与 `origin/main` (`20144aaf`) **无 merge-base**（历史不同、文件差异很大）。
直接 `git merge` 会带入大量无关历史/冲突；必须**从 `origin/main` 新建分支后 cherry-pick / 移植**：

```bash
cd maas-infra-upstream
git fetch origin main feat/minicpmo55-plugins
git checkout -b minicpmo55/plugins origin/main

# 方案 A：逐个 cherry-pick（推荐，保留提交说明；冲突逐个解）
git cherry-pick -x 5c7ec933 e21b72e5 6da3b249 8dc9bb75 3c69449e 24e88be4
# 本指南/skill 的 docs 提交也一并 cherry-pick（见 feat/minicpmo55-plugins 最新 HEAD）

# 方案 B：cherry-pick 冲突太多时，按路径取本分支内容，再手工合入 4 个共享文件的 MiniCPM hunks
git checkout origin/feat/minicpmo55-plugins -- \
  maas/llm/plugins maas/llm/profiles/minicpmo-o55.example.json \
  docs/reports docs/plans/MINICPMO55-UPSTREAM-MERGE-20261231.md
```

**必须保留 `origin/main` 版本、只人工合入 MiniCPM hunks 的共享文件**（不要整文件 `--theirs` 覆盖，否则会丢 `origin/main` 的 Qwen4/调度修复）：

| 文件 | 本分支改了什么（只移植这些） |
| --- | --- |
| `maas/llm/adapters/strata_serve/engine_ipc.py` | `hidden_out`/`embeddings` 控制行、`ban_ids`/`allow_ids` 透传、`generate_batched(..., hidden_out=...)`、批槽统计；保留 `origin/main` 原有 `--batch-groups`/KV/调度逻辑 |
| `maas/llm/adapters/strata_serve/env_helpers.py` | `--peer-device` 存在时不再自动追加 `--layer-split` 等参数兼容 |
| `maas/llm/runtime/serve/server.py` | `model_plugin`/`protocol_plugins` 加载、`Service.prepare`/`generate_raw` 钩子、OpenAI 音频输出、视频/音频/图像 content part、WS/HTTP 协议插件路由、`requires_single_request` 逻辑；保留 `origin/main` 现有 Qwen4 推理/流式/鉴权代码 |
| `maas/llm/runtime/serve/frontend.py` | 保留 audio/image/video content part 的原样透传字段 |

新增文件（可直接从分支取）：
- `maas/llm/plugins/**`（模型插件 `minicpmo`、协议插件 `omni_http`/`realtime`、MME1、测试 harness/soak）
- `maas/llm/profiles/minicpmo-o55.example.json`
- `docs/reports/MiniCPM-o-5.5-主干插件化-2026-12-30.md`
- `docs/plans/MINICPMO55-UPSTREAM-MERGE-20261231.md`、`maas/llm/plugins/skills/minicpmo-computer-use/SKILL.md`

合并顺序：**先 PR #1（engine/worker），再 PR #2（MaaS 插件）**；PR #2 的 profile 会调用 PR #1 的 `strata-q36`/`strata-omni-plugin`/`strata-vision`。

PR #2 验收：
```bash
PYTHONPATH=/home/cloud/maas/llm:/home/cloud/maas/llm/runtime:/home/cloud \
  python3 -m unittest plugins.tests.test_minicpmo_plugins plugins.tests.test_minicpmo_stress
PYTHONPATH=/home/cloud:/home/cloud/maas/llm:/home/cloud/maas/llm/runtime \
  python3 -m unittest adapters.strata_serve.test_strata_serve
# 起 Q8 测试服务后用 harness 验证（22 项：OpenAI/Anthropic/Realtime/omni/WS/全双工/FC/TTS/视频）
PYTHONPATH=/home/cloud/maas/llm:/home/cloud/maas/llm/runtime:/home/cloud \
  python3 plugins/tests/minicpmo_maas_harness.py --port 18093 --config <q8-config> --report /tmp/h.json
```

### 1.3 发布产物（不在 git 内，上游发布时需生成）

- 不可变 release 示例：`/home/cloud/maas/llm/releases/qwen4-minicpmo-20261230e/`
  - `strata`、`strata-q36`（sha256 `7669a2e1...`）、`strata-vision`、`strata-omni-plugin`、`tokenizer/`、`profiles/minicpmo-o55.json`、`BUILD.json`/`RELEASE.json`
- profile 关键参数（Q8 3-GPU 推荐）：
  ```json
  "args": ["--model", "/shared/weights/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q8_0.gguf",
           "--max-context", "8192", "--chunk", "512", "--vision",
           "--peer-device", "1", "--hybrid-rows", "512",
           "--batch", "8", "--expert-slots", "80", "--peer-slots", "156"]
  ```
  GPU0 80 专家 + GPU1 156 专家 + CPU 20 冷专家/层，GPU2 放可选的 `worker_gpu:2` 模态 worker。
- 生产切换门禁：停 `health-watchdog` → 切 `releases/current` → 启 `strata-a` → `/usr/bin/python3 /home/cloud/tools/verify_contract.py` 20/20 → 启 watchdog。

---

## 2. Niko1221/Strata（`upstream`，引擎上游）：**禁止整分支 merge**

`feat/minicpmo55-adapt` 是从内部裁剪/重构基线 `c9db8e20e` 切出的，树布局为：

- 本分支：根目录 `src/models/qwen35/q36_engine.cu`、`include/strata/...`、`tests/...`（已 prune 上游旧树）
- `upstream/main`（`69332f62`）：`engine/src/qwen35/q36_engine.cu`、`engine/include/strata/...`、`engine/tests/...`（约 1422 个 engine 源文件，旧布局）

两个树布局/基线不同，整分支 merge 会显示 ~1.1 万文件变更并删除大量上游文件；**上游应新建分支后按路径移植 6 个 MiniCPM 提交**：

```bash
git clone https://github.com/Niko1221/Strata.git strata-upstream
cd strata-upstream
git checkout -b feat/minicpmo55-adapt-upstream upstream/main
# 取本分支的新增文件并重映射路径（例子，按实际文件清单执行）
git fetch git@github.com:Sakjijdidji55/Strata.git feat/minicpmo55-adapt
git show FETCH_HEAD:include/strata/core/multimodal_prompt.hpp > engine/include/strata/core/multimodal_prompt.hpp
# 目录级搬运：include/ -> engine/include/，src/models/minicpmo/ -> engine/src/models/minicpmo/，
# tests/ -> engine/tests/；CMake 路径按 engine/CMakeLists.txt 体系调整
```

需要移植的提交及内容：

1. `73c427e8f`（40 文件，主体）
   - 通用主干：`multimodal_prompt.hpp`（MME1/SVE1 + `MediaRecord`/`PromptPlan`）、`modality_plugin.hpp`（`ModalityPluginRegistry`）、`hidden_stream.hpp`（HID1）；
   - 模型：`models/minicpmo/plugin.hpp`（O5 prompt + canvas M-RoPE + 能力识别）；
   - 原生 worker：`models/minicpmo/plugin/{vision,audition,tts_engine,omni_plugin,omni_plugin_main}.cpp/.h` + `token2wav/**`（独立 `strata-omni-plugin`，ggml CUDA/CPU）；
   - `qwen35/q36_engine.cu`：`build_images` 接入 `plan_prompt_from_file()` + MiniCPM planner；`GEN hidden_out` HID1（逐条 flush）；采样 `ban_ids`/`allow_ids`；`gguf_reader` 可选 nextn（无 MTP 兼容）；`sampling.hpp` 约束；
   - 测试：`model_family_test.cpp`、`multimodal_prompt_test.cpp`、`sampling_test.cpp`、`tests/integration/minicpmo_{strata,omni}_harness.py`。
2. `c721902b8`：streaming TTS worker 命令文档（README）。
3. `1b6353135`：sampling 约束单测（282 checks）。
4. `914958bec`：q36 `--peer-device` 专家层（Q8 2-GPU）+ TTS talker KV 满 reset。
5. `1efd79edd`：`--sessions` 多会话缓存 + `--batch` hidden_out/HID1 + 批槽统计日志。
6. `363b19a03`：peer xq 异步暂存（GPU0/GPU1 专家并行）+ CPU 冷专家层 + `STRATA_Q36_PROFILE` 诊断。

移植注意：
- 这几笔提交都基于内部 `c9db8e20e` 的 `q36_engine.cu`（与 `upstream/main` 的 `engine/src/qwen35/q36_engine.cu` 内容不同），**不要把整个 `q36_engine.cu` 覆盖到上游**；应按功能在 `upstream/main` 的 q36 上手工落点（planner/HID1/约束/peer/sessions/batch/overlap）。
- CMake：上游根 `engine/CMakeLists.txt` 与 `engine/src/vision/CMakeLists.txt` 需接 `strata_qwen35`/`strata-omni-plugin`/`strata-vision` 目标（可参考 `feat/minicpmo55-prod` 中已适配 `engine/` 子树的 CMake 改动；该分支就是按 MaaS-Infra 的 `engine/` 布局移植好的版本）。
- 验收：`model_family_test --real`（MiniCPM Q4/Q8）、`multimodal_prompt_test`、`sampling_test` 全 PASS；CUDA 构建 `strata-q36` 与 `strata-omni-plugin`；用 `minicpmo_strata_harness.py` / `minicpmo_omni_harness.py` 做文本/图/音频/TTS/全双工/FC 烟测（Q8 参考：单流 ~140 tok/s，8 路聚合 ~343–375 tok/s）。

---

## 3. 冲突排障速查

| 现象 | 处理 |
| --- | --- |
| `feat/minicpmo55-plugins` cherry-pick 到 `origin/main` 时 `server.py`/`engine_ipc.py` 大量冲突 | 以 `origin/main` 为底，只手工合入 §1.2 表格中列出的 MiniCPM hunks；不要 `--theirs` 覆盖整文件 |
| 内层分支合并到 `upstream/main` 出现 1 万+ 文件删除/重命名 | 停止 merge；按 §2 新分支 + path remap 移植，不要带入内部裁剪/重构历史 |
| Q8 起服务报显存不足/OOM | 检查 `--expert-slots 80 --peer-slots 156 --batch 8` 与 GPU 空闲；GPU2 留给 worker；不要在 Qwen4 生产占卡时启动 MiniCPM |
| 全双工/FC 报 `invalid_init` | `fc_duplex` 必须配 `mode:"full_duplex"`；检查 payload 字段 |
| 测试客户端 WS 握手漏 `session.created` | 旧版 WSClient 未保留 101 响应同包的首帧；用本分支修复后的 `minicpmo_maas_harness.WSClient` |
