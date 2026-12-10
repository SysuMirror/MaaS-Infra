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
  - 引擎主仓库（已独立化，不再依赖 worktree）：`/home/cloud/maas/llm/engines/strata/dev/`（内置基线 tag `prod-20261209-e393e3b` @ `e393e3bbf`；旧 `baseline/` 已归档至 `/home/cloud/archive/strata-baseline-20261210/`）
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
  - Extracted `detok.py`, `protocol.py`, `security.py`, `env_helpers.py`, and `engine_ipc.py` out of `maas/llm/runtime/serve/server.py` (3,851 → 2,000 lines, -48.1%) with 100% re-export compatibility.
  - Added backward-compatible batched token IPC frames (`TB <slot> t1,t2,...` / `TT t1,t2,...`, opt-in `STRATA_IPC_BATCH_TOKENS=1`) via `serve/engine/ipc_emit.{hpp,cpp}`.
- **ServeEngine & Live `KernelRegistry` (`libstrata_serve_runtime.a` / `libstrata_model_qwen4.a`)**:
  - Extracted `serve/engine/{ipc_emit,slot_manager,scheduler}.{hpp,cpp}` (`serve_engine_test`) and bound live compiled Qwen4 CUDA layer function pointers in `KernelRegistry` (`bound_fns=4`, verified by `strata --plugins`).

## 1M Long-Context, Admission Queueing & Stress-Test Hardening (2026-12-10, Release `qwen4-1b9de87c7`)
- **Lazy Virtual Host KV Pool (`profiles/qwen4-iq3-2gpu.json`)**:
  - Qwen4 has 10 QSA layers (`page_size=4`, 4,224 B/block) → 1M tokens = **2,621,440 blocks** (~10.3 GiB); `copy_to_slot` transiently holds 2× (`5.24M` blocks).
  - Enabled `STRATA_KV_POOL_LAZY=1`, `STRATA_KV_POOL_RELEASE=1`, `STRATA_KV_POOL_CHUNK=4096`, `STRATA_KV_POOL_BLOCKS=8000000` (31.47 GiB virtual, ~0 GiB idle RAM, `madvise(MADV_DONTNEED)` immediate OS reclamation), `STRATA_KV_FREE_IDLE=1`. Dual-4090D cold load dropped to **7–8s** and freed **+20.5 GiB** idle RAM.
  - Scoped `HybridPrefixTree` capture strictly to shared `root_at` with `to <= 65536` (`3163945d7`) so 1M prompts and private multi-turn chats never stall prefix capture.
- **Serve-Layer KV-Budget Admission Queueing & SJF Control Lock (`maas/llm/adapters/strata_serve/engine_ipc.py`)**:
  - **Atomic KV Reservation Ledger (`_kv_reserved`)**: derives safe token budget `kv_budget_tokens = int(pool_blocks / 2.5 * 0.90)` = **2,880,000** tokens for 8M blocks (override via `STRATA_MAX_INFLIGHT_KV_TOKENS`). Oversubscribed huge prompts queue cleanly BEFORE acquiring `ctl` (emitting 10s SSE heartbeats, never holding `ctl`), while short concurrent requests bypass with zero head-of-line blocking. Exposed via `/v1/status` (`concurrency.kv_budget_tokens`, `kv_inflight_tokens`, `kv_queued`).
  - **`_CtlPriorityLock` (SJF + Anti-Starvation Aging)**: replaces raw `threading.Lock` on the control line with priority score `prompt_tokens - waited_s * STRATA_CTL_AGING_TOK_S` (default `16384 tok/s`, FIFO tie-break, `<0.1ms` wakeup). Eliminates the 300s+ short-request starvation observed under back-to-back 1M prefills while guaranteeing long requests never starve.
- **Parallel Paged Direct Copy (`src/core/kv_share/kv_share.cpp`, `1b9de87c7`)**:
  - Stress testing exposed single-threaded `qsa_kv_paged_direct_copy` taking **8.2–10.7s** for 981K `copy_to_slot` (10.3 GiB across 10 QSA layers). Parallelized across up to 8 CPU threads when `nb >= 4096` (>=16K tok), verified bit-exact across 106 GPU checks in `kv_paged_incremental_test`.
  - **Phase B Next-Step Roadmap**: True refcounted **Copy-on-Write (CoW) physical block table sharing** between `main_ss` and `slot_ss` to reduce 1M `copy_to_slot` to `<1ms` and transient pool peak from `2×` to `1×` (doubling concurrent 1M capacity).
- **Verified Dual-4090D 1M + Concurrency + Queueing Stress Benchmarks (`tools/bench_1m_concurrent.py`)**:
  - `78.7K` + decode probe + 3 conc: **13,220.6 tok/s** prefill (TTFT `5.95s`), Needle **PASS**, concurrent decode **86.3 tok/s**, 3/3 conc **PASS**.
  - `325.2K` + decode probe + 3 conc: **12,496.2 tok/s** prefill (TTFT `26.02s`), Needle **PASS**, concurrent decode **33.4 tok/s**, 3/3 conc **PASS**.
  - `650.3K` + decode probe + 3 conc: **10,303.8 tok/s** prefill (TTFT `63.11s`), Needle **PASS**, concurrent decode **26.6 tok/s** (1,406 rows decoded concurrently), 3/3 conc **PASS**, `+14.34 GiB` RAM reclaimed.
  - `981.7K (~1M)` + decode probe + 3 conc: **8,354.8 tok/s** prefill (TTFT `117.50s`), Needle **PASS** (at 490K depth), concurrent decode **254.8 tok/s**, 3/3 conc **PASS**, `+19.91 GiB` RAM reclaimed.
  - **Oversubscribed `2× 981.7K` + `2× short` + live user traffic (all 8 slots active)**: `max_kv_queued=1` triggered cleanly (`inflight=986,677 / 2,880,000`), short requests bypassed in `9.1–9.9s`, BOTH 981.7K requests **PASS** distinct Needles with zero cross-slot contamination, **0 `host pool exhausted`**, **0 crashes**, **0 watchdog restarts**.

## 2026-12-10 引擎仓库方案 B 彻底瘦身与模块化重组 (`ae301267f`)
- **顶层裁剪**：`maas/llm/engines/strata/dev` 移除 5,200+ 上游非 CUDA/冗余文件（`metal/`、`sycl/`、`apps/`、`bench/`、`serve/`、`docs/`、`*.bat`、`setup.py` 等），仅保留 `cmake/`、`include/`、`src/`、`tests/`、`third_party/` 5 个核心目录；编译目录外置到 `maas/llm/engines/strata/build/cuda-compile-q4lite/`。
- **`src/` 纯生产代码分层（零 `*_test`/`*_bench`/`*_parity` 混排）**：按 `kv/`、`models/{plugin,qwen4,qwen35}/`、`speculative/`、`core/`、`kernels/`、`prefill/`、`program/`、`quant/`、`artifact/`、`plan/`、`platform/`、`vision/` 分层；全部 180+ 单元/对拍/微基准测试统一迁入 `tests/unit/`。
- **双卡惰性 KV 池并发竞态修复 (`fb7e89a98`, Release `qwen4-fb7e89a98`)**：高并发断流压测中发现 `STRATA_KV_POOL_RELEASE=1` 在释放锁后未重检 `chunk_used[c]==0` 且仅同步单卡，会导致跨卡 DMA 与 `cudaHostUnregister+madvise` 竞态并引发短请求 850ms 抖动；已修复为全卡 `sync_all_cuda_devices()` + 锁内重检 `chunk_used[c]==0` + 最低 8 个 chunk（~132 MiB，`STRATA_KV_POOL_WARM_CHUNKS=8`）常驻温区，压测后 100% 精度无损且短请求零抖动。

## Paged Host KV CoW & Dual-GPU Pipeline Policy (2026-12-10, Release `qwen4-2210001d3`)
- **True Refcounted CoW Block-Table Sharing (`STRATA_KV_PAGED_COW=1`, default ON; `=0` rollback)**:
  - `qsa_kv_paged_cow_clone()` shares all full prompt blocks `[0 .. upto/ps)` via `++ref[pb]` + single H2D `host_block[]` upload, allocating ONLY 1 private tail block if `upto % ps != 0`.
  - `qsa_kv_paged_ensure(..., for_write=true)` tracks `QsaState::paged_shared_hi` (zero-lock decode fast-path) and CoW-breaks shared blocks only inside the write range `[pos_lo/ps .. pos_hi/ps]`; read-only paths (`qsa_kv_resolve`, `qsa_kv_paged_gather`) pass `for_write=false`.
  - Pipelined batch decode (`generate.cpp`) passes exact write range `sl.p .. sl.p + spec + 2` and gates dual-GPU `cudaStreamSynchronize` on `any_paged_alloc` (removing 75% of decode sync bubbles -> C2 `n=16` aggregate `192.2 -> 265.6 tok/s`, `+38.2%`).
  - Live 1M verification: `copy_to_slot` for `925K` tokens dropped from `8,000–10,732 ms` -> **`23.8–47.5 ms`** (`~226x–450x` faster), and `engine_ipc.py` CoW multiplier (`1.05x` vs `2.0x`) enables **`2x ~1M` simultaneous in-flight** in the same 8M host pool (100% Needle PASS, 0 exhaustion).
- **Dual-GPU `STRATA_PIPED_MTP` Policy**: Keep `STRATA_PIPED_MTP: "0"` on 2× RTX 4090 D (`qwen4-iq3-2gpu.json`). A/B verified: `STRATA_PIPED_MTP=1` drops stage busy to `34–37%` (gap `11.4ms` from per-slot draft chains & combinatorial graph captures), regresses `n=4` (`245.8 -> 233.4 tok/s`), and stalls/503s at `n=8`.
