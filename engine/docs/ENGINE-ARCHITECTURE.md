# Strata Qwen4 engine architecture (decoupled view)

This is the working map of the engine after the 2026-12-15/16 decoupling pass (branch
`feat/decouple-serve-engine`).  It supplements the source comments; module boundaries are
enforced by CMake targets, not only by folders.

## 1. Layered layout

```
model plugin / geometry        include/strata/core/{model_plugin,kernel_registry,geometry,...}.hpp
        │                      src/models/qwen4/{plugin.cpp,layer.cpp}, src/models/qwen35/plugin.cpp
        ▼
kernels + model layer graphs   src/kernels/**, src/models/qwen4/layer.cpp, src/core/{verify,graph,...}
        │
        ▼
prefill / speculative / KV     src/prefill/prefill.cpp, src/spec/**, src/kv/**
        │
        ▼
serve program modules          src/program/<module>/ and src/program/serve/{startup,runtime,engine}/
        │                      (each is its own STATIC library in CMake; see §2)
        ▼
serve orchestration            src/program/generate.cpp (engine_main: request loop + coordinators)
        │                      stdin/stdout protocol (GEN/BGEN/BCO/SAVE/RESTORE/PSTAT/…)
        ▼
Python serve adapter/gateway   /home/cloud/maas/llm/adapters/strata_serve/engine_ipc.py,
                               /home/cloud/platform/gateway/runtime/rag_proxy.py
```

Model-agnostic pieces live in `include/strata/core`, `src/core`, `src/kv`, `src/prefill`,
`src/spec`.  Qwen4-specific kernels/shape rules live in `src/models/qwen4`; Qwen3.5 has its own
plugin/engine path.  Geometry is compiled (`q4_lite`, 40 layers, 2048 hidden, 256 experts, 8 top-k,
QSA interval 4 → 10 QSA layers, indexer block 4; the authoritative values are in
`geometries/q4_lite.hpp` and `/health` reports the loaded geometry).

## 2. Serve modules and standalone build targets

`cmake/strata_gpu_engine.cmake` builds one `strata_rt_<name>` STATIC library per module and
aggregates them in the `strata_serve_runtime` INTERFACE target (linker rescan group).  Each module
also has a whole-archive smoke executable `strata-mod-<name>` (target `strata-serve-modules`) that
links every object of that module and its dependency closure without `generate.cpp`, proving the
module can be built/linked on its own.

| module | sources | responsibility |
|---|---|---|
| `conv_checkpoint` | `src/program/conv_checkpoint/checkpoint.cpp` | conversation checkpoint save/restore wrappers, `CheckpointPool`, `ParkPoolsBudget` |
| `options` | `src/program/options/{usage,parse}.cpp` | CLI/options parsing and usage |
| `serve_env` | `src/program/serve_env/serve_env.cpp` | serve environment/pose helpers |
| `kfdq_exit` | `src/platform/kfdq_exit/kfdq_exit.cpp` | quiet signal exit |
| `expert_drive` | `src/program/expert_drive/expert_drive.cpp` | expert pool drive/split drive |
| `adapt_policy` | `src/program/adapt_policy/adapt_policy.cpp` | adaptive expert-tier policy |
| `residency_check` | `src/program/residency_check/residency_check.cpp` | residency validation |
| `job_thread` | `src/program/job_thread/job_thread.cpp` | threaded job helpers |
| `control_vectors` | `src/program/control_vectors/control_vectors.cpp` | control-vector load/scale |
| `pcie_auto` | `src/program/pcie_auto/pcie_auto.cpp` | auto PCIe split fraction |
| `nibble_cache` | `src/program/nibble_cache/nibble_cache.cpp` | 4-bit expert slot cache |
| `preflight` | `src/program/preflight/{hw_prime,gated_draft,fatal_exit}.cpp` | preflight checks/timing |
| `serve_telemetry` | `src/program/serve_telemetry/serve_telemetry.cpp` | RAM/VRAM/stall telemetry, `ram_note` |
| `startup_cli_parse` | `src/program/serve/startup/cli_parse.cpp` | CLI → serve options |
| `startup_gpu_benchmarks` | `src/program/serve/startup/gpu_benchmarks.cpp` | device benchmarks |
| `startup_resident_ram` | `src/program/serve/startup/resident_ram.cpp` | RAM residency planning |
| `startup_expert_tier_fill` | `src/program/serve/startup/expert_tier_fill.cpp` | expert tier sizing/fill |
| `startup_ple` | `src/program/serve/startup/ple.cpp` | PLE table setup |
| `startup_rope_plan` | `src/program/serve/startup/rope_plan.cpp` | geometry + rope plan |
| `startup_split_sizing` | `src/program/serve/startup/split_sizing.cpp` | layer-split size estimates |
| `startup_split_search` | `src/program/serve/startup/split_search.cpp` | layer-split search/verify |
| `runtime_pure_helpers` | `src/program/serve/runtime/pure_helpers.cpp` | pure helpers |
| `runtime_adaptive_tier` | `src/program/serve/runtime/adaptive_tier.cpp` | VRAM tier adaptation |
| `runtime_elastic_kv` | `src/program/serve/runtime/elastic_kv.cpp` | `--kv-grow` elastic K/V |
| `runtime_vram_elastic` | `src/program/serve/runtime/vram_elastic.cpp` | `--vram-elastic` command |
| `runtime_spec_decode` | `src/program/serve/runtime/spec_decode.cpp` | piped draft poll/settle (`PmtpPollDraft/Verdict/Settle`) |
| `runtime_parking` | `src/program/serve/runtime/parking.cpp` | idle-slot release, `ParkConversation` (park_source), `ParkSlot` |
| `runtime_session_io` | `src/program/serve/runtime/session_io.cpp` | session identity + SAVE/RESTORE handler |
| `runtime_checkpoints` | `src/program/serve/runtime/checkpoints.cpp` | `CheckpointAt` (checkpoint capture, layer-split parts, LRU eviction) |
| `runtime_prefill_windows` | `src/program/serve/runtime/prefill_windows.cpp` | `ReadWindowsPipelined`/`ReadWindows` prompt verify-window reads |
| `runtime_single_shot` | `src/program/serve/runtime/single_shot.cpp` | non-serve single-shot path |
| `engine_ipc_emit` | `src/program/serve/engine/ipc_emit.cpp` | token/control IPC emission helpers |
| `engine_slot_manager` | `src/program/serve/engine/slot_manager.cpp` | slot state copy / slot restore helpers |
| `engine_scheduler` | `src/program/serve/engine/scheduler.cpp` | request scheduling helpers |

Other engine libraries already separate: `strata_core`, `strata_kernels`, `strata_kernels_cpu`,
`strata_prefill`, `strata_spec`, `strata_model_qwen4`, `strata_core_generic`, `strata_engine`
(INTERFACE), `strata_qwen35` (model plugin + path), `strata_artifact`, `strata_plan`.  The main
subsystem libraries also have whole-archive smoke binaries `strata-mod-engine_<name>` (core,
kernels, kernels_cpu, prefill, spec, model_qwen4, artifact, plan; target
`strata-engine-modules`).  Together with the 34 serve module targets there are 42 standalone
module binaries.

Build:

```bash
/home/cloud/maas/llm/runtime/.venv/bin/ninja -C /home/cloud/wt/decouple-serve-engine-build -j 20 strata
# one module binary / all module smoke binaries:
/home/cloud/maas/llm/runtime/.venv/bin/ninja -C /home/cloud/wt/decouple-serve-engine-build strata-mod-runtime_parking
/home/cloud/maas/llm/runtime/.venv/bin/ninja -C /home/cloud/wt/decouple-serve-engine-build strata-serve-modules
```

## 3. Request flow (serve)

1. Adapter (`engine_ipc.py`) sends `GEN` (solo) or `BGEN <slot>` (+ optional `BCO` for co-reads)
   on the control line; the engine reads the prompt into the main session / slot session.
2. `read_part` (still in `generate.cpp`) orchestrates prompt reading: conversation cache
   restore/borrow, checkpoints (`CheckpointAt`), short prompt verify windows
   (`ReadWindows`/`ReadWindowsPipelined`), batched prefill (`Prefill::run`), layer-major
   (`Prefill::run_multi` / `lm_run`), DFlash2 prompt taps, and BYIELD/checkpoint resume.
3. Decode: pipelined batch groups (`--batch-groups 2`, GS=4 slots/group) run
   `batch_step` / `pump` with no batch DFlash2 drafts (`STRATA_PIPED_DF2=0`) and self-commit
   (`STRATA_BATCH_SELF_COMMIT=1`).  Solo (`GEN`) requests keep DFlash2 drafting.
4. Conversation cache (`ConversationCache`) stores parked images; `ParkConversation` captures
   checkpoints/K/V with RAM admission; `ParkSlot` saves idle slots before overwrite; `SAVE`/
   `RESTORE` (`HandleSessionFileCommand`) handles disk session files.

## 4. Still monolithic (next decoupling targets)

`src/program/generate.cpp` remains the engine coordinator (~16k lines).  Large remaining lambdas
are `batch_step` (~570 lines), `pump` (~330), `read_part` (~770), `adapt`/`refill`/`lend` cluster,
and request admission/restore glue.  They share many locals; extract them with explicit context
structs the same way as `checkpoints`/`parking`/`prefill_windows` (move one module at a time,
compile, run contract/golden before deploy).

## 5. Benchmarks and records

- Stage data + rejected experiments: `prod-bench-20261215/decode_opt_20261216/STAGES.md`
  (also copied to `docs/reports/engine-bench/decode_opt_20261216/` and MinIO
  `qwen-3.8-flash/engine-bench-20261216-decode-opt/`).
- Reports: `/home/cloud/docs/reports/OPT-CONCURRENT-DECODE-2026-12-16.md`,
  `/home/cloud/docs/reports/DEC-ENGINE-DECOUPLE-2026-12-15.md`.
- Production verification: `/home/cloud/tools/verify_contract.py` (20/20) and
  `prod_bench.py --mode quality` (golden 6 prompts).
