# MaaS-LLM 推理层规范（maas/llm/AGENTS.md）
- 继承 `/home/cloud/PROJECT-AGENTS.md`。
- **多后端注册与路由（已接入 `rag_proxy.py`）**：
  - `maas/llm/backends/registry.py`（`BackendSpec` / `BackendRegistry`）：统一管理 `strata` + 声明式 `vllm` / `sglang` / `openai_compat` 后端，支持对外模型别名到 `upstream_model` 透明映射、独立后端 Bearer Key，并向非 Strata 后端自动跳过 Strata 专用参数注入与 `count_tokens`。
  - 必跑验证：`maas/llm/backends/test_registry.py` + 端到端多后端集成测试 `maas/llm/backends/test_e2e_multibackend.py`（在影子端口实测 mock vLLM 与现产 Strata 同网关共存）。
- **不可变发布与回滚**：
  - 生产唯一二进制来源：`maas/llm/releases/current -> qwen4-<sha>/`（目录 `chmod 555`，内含 `strata`、`strata-vision`、`BUILD.json`、`RELEASE.json`）。
  - 生产配置：`maas/llm/profiles/qwen4-iq3-2gpu.json`（`chmod 600`，gitignored；模板见 `*.example.json`），由 `deploy/engines/active-a.env` 引用。
  - 切版前必须先过 `tools/smoke_engine.py --exe <bin> --gpu 2 --port 8099`，切版期间先停 `health-watchdog`，切后过 `tools/verify_contract.py` 20/20 再重启 `health-watchdog`。

- **引擎源码统一收口与三层 CMake 硬边界**：
  - 冻结生产基线：`/home/cloud/maas/llm/engines/strata/baseline`（`e393e3bbf`，只读基线）
  - 解耦开发 worktree：`/home/cloud/maas/llm/engines/strata/dev`（分支 `feat/layer-split-concurrent-admit`）
  - 三层静态库边界：`strata_core_generic`（模型无关通用内核）→ `strata_kernels`（量化与算子注册层）→ `strata_model_qwen4`（Qwen4 专有模型插件）+ `strata_serve_runtime`（27 个已抽 serve 模块）；`strata_engine` 保持 `INTERFACE` 兼容伞目标。

## Stage 1–4 Architecture & Acceleration (2026-12-10, Release `qwen4-feb79b860`)
- **KV Host Pool & Snapshot (`libstrata_core_generic.a`)**:
  - Host-side page-table shadow mirror + O(frontier) `qsa_kv_paged_free` (zero D2H) + `PagedBlockLRU` cold eviction (`kv_host_pool_lru_test`).
  - Incremental paged park (`unchanged_tokens` block reuse + accurate `reused_kv_bytes`) & paged `conversation_kv_restore_prefix` (`kv_paged_incremental_test`).
  - 1-pass direct paged copy (`qsa_kv_paged_direct_copy`) & direct D2D MTP drafter copy (`STRATA_SLOT_COPY_DIRECT=1`).
- **Multi-Stage `HybridPrefixTree` (`include/strata/core/hybrid_prefix_tree.hpp`)**:
  - Pairs QSA KV prefix + GDN recurrent state checkpoint + MTP draft KV (guarded by `next_token` at boundary `P`) across 1..N GPU stages with O(1) LRU budget (`STRATA_HYBRID_PREFIX_MIB=2048`, `STRATA_HYBRID_PREFIX_MIN=256`).
  - Fixed Qwen4 `root_at` scan to skip short preamble turns (`Reasoning effort`) and enabled multi-stage `ConversationCache::borrows`.
- **Modular Serve Adapter & Batched IPC (`maas/llm/adapters/strata_serve/`)**:
  - Extracted `detok.py`, `protocol.py`, `security.py`, `env_helpers.py`, and `engine_ipc.py` out of `Strata/serve/server.py` (3,851 → 2,000 lines, -48.1%) with 100% re-export compatibility.
  - Added backward-compatible batched token IPC frames (`TB <slot> t1,t2,...` / `TT t1,t2,...`, opt-in `STRATA_IPC_BATCH_TOKENS=1`) via `serve/engine/ipc_emit.{hpp,cpp}`.
- **ServeEngine & Live `KernelRegistry` (`libstrata_serve_runtime.a` / `libstrata_model_qwen4.a`)**:
  - Extracted `serve/engine/{ipc_emit,slot_manager,scheduler}.{hpp,cpp}` (`serve_engine_test`) and bound live compiled Qwen4 CUDA layer function pointers in `KernelRegistry` (`bound_fns=4`, verified by `strata --plugins`).
