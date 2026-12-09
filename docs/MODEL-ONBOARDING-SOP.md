# 新模型接入与推理加速标准作业手册（MODEL-ONBOARDING-SOP）

> 目标：既能让任意新模型在 **Day-1 半小时内快速接入上线**，又能在 **Day-N 按需下沉到底层算子做极致加速**，且全程不破坏现有对外接口和线上稳定性。

---

## 一、选型决策树：按模态与显存形态选择 MaaS 层

| 模型类型 | 归属域 | 推荐推理后端 | 接入周期 |
|---|---|---|---|
| **标准 LLM / VLM（显存可整装）** | `maas/llm/` | **vLLM / SGLang**（OpenAI 兼容后端，独立端口如 `:8096`） | **Day-1（< 30 分钟）** |
| **超大 MoE / 1M 长上下文（需 RAM 卸载/Paged KV）** | `maas/llm/` | **Strata 自研引擎**（`maas/llm/releases/<ver>/`） | Day-1 通用算子跑通 → Day-N 融合算子加速 |
| **视觉/人脸/OCR/Embedding/Rerank（非自回归）** | `maas/vision/` | ONNX Runtime / TensorRT（独立 `.venv` + supervisor `deploy/programs/*.conf`） | Day-1 |
| **语音合成 / 识别（TTS / ASR）** | `maas/tts/` | 独立 Worker（GPT-SoVITS 等，通过 `maas/tts/client.py` 接入） | Day-1 |

---

## 二、路径 A：Day-1 快速接入新 LLM（vLLM / SGLang / 外部集群）

无需改一行 C++ 代码，也不影响现产 `strata-a`（`:8093`）：
1. **起独立推理实例**：在空闲卡（或外部节点）启动 OpenAI 兼容服务端，例如 `127.0.0.1:8096`，并以独立配置文件挂入 `deploy/programs/<model>.conf`。
2. **注册到网关路由**：在 `rag-proxy/config.json` 中追加：
   - `"model_routes": { "<new-model-id>": "http://127.0.0.1:8096" }`
   - 可选声明 `"backend_kinds": { "http://127.0.0.1:8096": "vllm" }`（见 `maas/llm/backends/registry.py`）
   - **注意**：非 Strata 后端不要放进 Strata 专属的 `upstreams` 列表，网关 `route_upstream()` 会自动跳过 Strata `/v1/status` 探活并原样透传。
3. **旁路验绿再切流**：
   - 先用旁路端口 `:8081` 起影子网关跑 `/usr/bin/python3 /home/cloud/tools/verify_contract.py --gateway-port 8081`；
   - 再平滑 `supervisorctl restart rag-proxy`（断服 2s），复跑 `:8080` 20/20 契约测试 + 新模型实测。

---

## 三、路径 B：Day-N 在 Strata 引擎内为新模型做深度加速（一般性 vs 特殊性）

严禁在生产目录 `/home/cloud/engines/work/qwen4-bf16-20261204` 原地改代码！一切开发在独立 worktree `/home/cloud/engine-decouple-dev` 进行：

1. **不动通用 Core**：调度（`ServeEngine`）、Paged Host/Device KV Pool（`core/kv_host_pool`）、前缀缓存 APC（`core/kv_share`）、会话停车（`program/conv_checkpoint`）、自动切层（`serve/startup/split_{sizing,search}`）均与模型无关。
2. **实现 Model Plugin**（遵循 `include/strata/core/model_plugin.hpp` 契约）：
   - 声明 `ModelSpec`（层数、头数、MoE 专家数、是否含 PLE/GDN/MLA/QSA 等特征位）；
   - 实现权重映射与前向编排，**先走通用兜底算子跑通正确性**。
3. **注册专用加速算子**（遵循 `include/strata/core/kernel_registry.hpp` 契约）：
   - Profile 定位热点后，针对该模型/架构（如 4090D `sm_89`）编写融合 CUDA kernel，注册为 Fast-Path 覆盖通用兜底；
   - **硬门禁**：每个专用算子必须附带与 Reference 兜底路径对比的 **Parity 数值校验单测**。
4. **三级验收门禁**：
   - **编译绿**：`/home/cloud/Strata/.venv/bin/ninja -C build/cuda-compile-q4lite strata`（已开启 `-Werror=return-type`）；
   - **单测 + 隔离 GPU 烟测绿**：`prefix_share_test` + 新增插件/算子单测 + `/usr/bin/python3 /home/cloud/tools/smoke_engine.py --exe <new-strata> --gpu 2 --port 8099`；
   - **不可变发布切换**：打包进 `/home/cloud/maas/llm/releases/<new-ver>/`（`chmod 555` + `BUILD.json` + `RELEASE.json`）→ 停看门狗 → `ln -sfn <new-ver> releases/current` → 重启 `strata-a` → 跑 `verify_contract.py` 20/20 全绿 → 恢复看门狗。
