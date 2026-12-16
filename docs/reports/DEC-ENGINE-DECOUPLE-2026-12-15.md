# Strata 通用引擎解耦进展（DEC-1..DEC-7，2026-12-15）

> 分支：`feat/decouple-serve-engine`（worktree `/home/cloud/wt/decouple-serve-engine`，基点 `c9db8e20e`，基线 tag
> `dec-baseline-20261215`；构建目录 `/home/cloud/wt/decouple-serve-engine-build`）。
> 纪律：每步可编译、行为不变、不上线、不重启生产；验证结果见 §6（随构建/测试更新）。

## 1. DEC-4 Model Plugin 接口实体化 + Qwen4 插件

- `include/strata/core/model_plugin.hpp` 升级为四段式插件契约：
  - **ModelSpec**（原 `ModelPluginSpec` 的别名，兼容旧调用）：`id` / `family` / `capabilities` /
    `default_eos_ids` / `default_geometry` / `architecture`；
  - **WeightLoaderHooks**：`read_geometry`（GGUF 元数据 → 运行时 `ModelGeometry` + top-k）、
    `unsupported_geometry`（本构建编译内核兼容性检查）、`layer_tensors` / `global_tensors`（布局表）、
    `layout_complete`；
  - **ForwardGraphHooks**：`layer_kind`（Gdn/Attention/Mtp）与逐层前向入口
    `gdn_layer / qsa_layer / moe_layer / block_layer_pre / block_layer_post`（类型化 `std::function`）；
  - **ModelOpsHooks**：`validate_options`（插件选项校验）、`run_cli`（独立引擎路径的 CLI runner）。
- `ModelPluginRegistry` 持有完整 `ModelPlugin{spec, weights, forward, ops}`；支持 `set_hooks()` 升级、
  `find_by_architecture()`（按 GGUF `general.architecture` 唯一解析）、`ModelSpec` 架构字段。
- 新增 `src/models/qwen4/plugin.cpp`：`register_qwen4_plugin()` 安装 Qwen4 的完整 hooks：
  - `weights.read_geometry` → `geometry_from_gguf` + 家族守卫；`unsupported_geometry` →
    `compiled_geometry_mismatch`；张量布局委托 `family_layout` 表；
  - `forward` hooks 绑定 `src/models/qwen4/layer.cpp` 的组合层实现；
  - `ops.validate_options` → 通用能力校验（`validate_plugin_capabilities` 从 `cli_parse.cpp` 上移到
    `builtin_plugins.cpp` 共享）；`register_qwen4_cuda_kernels()` 现转调 `register_qwen4_plugin()`。
- `ValidateOptionsForPlugin` 改为接收 `ModelPlugin&` 并通过 `plugin.ops.validate_options` 分派（未安装
  ops 的 spec-only 插件回退到通用能力校验，行为与旧版一致）。

## 2. DEC-5 KernelRegistry 接通执行路径

- `include/strata/core/kernel_registry.hpp`：新增 `OpKind::{kMoERoute,kMoECombine,kMoEFinish}`（追加枚举），
  以及类型化 `resolve_as<Fn>()`（返回已绑定函数指针或 nullptr）。
- `builtin_plugins.cpp` 注册参考兜底 + sm_89 fast-path 描述符：
  `ref_gdn_recurrence / qwen4_sm89_fused_gdn`、`ref_attn_decode / qwen4_sm89_fast_attn`、
  `ref_moe_route / qwen4_sm89_moe_route`、`ref_moe_combine / qwen4_sm89_moe_combine`、
  `ref_moe_finish / qwen4_sm89_moe_finish`。
- `src/models/qwen4/layer.cpp` 的 `block_layer_pre/post` 执行路径改为经
  `KernelRegistry::resolve_as<>()` 按（op, quant, 运行时 compute capability, active plugin id）解析分派；
  未注册/未绑定（例如直接调层的单测）透明回退到原组合实现，行为不变。
- 新增 `tests/unit/models/qwen4_plugin_test.cpp`：验证 Qwen4 插件契约、hooks 绑定、合成 GGUF 的
  read_geometry/布局/层分类、`resolve_as` 在 sm89 选 fast-path、在 sm86/未绑定路径回落，以及
  `ModelOpsHooks::validate_options`。

## 3. DEC-7 收编 qwen35（第一阶段：插件注册 + 家族路由）

- `src/models/qwen35/plugin.cpp`：`register_qwen35_plugin()` 安装 `qwen3.6-35b-a3b` 插件 hooks
  （`read_geometry` 走共享 `geometry_from_gguf` 的 qwen35moe 表；`layer_tensors/global_tensors/layout_complete`
  复用 `family_layout`；`ops.run_cli` 指向 `strata::qwen35::run`）。
- `generate.cpp` 家族切换改为先 `register_qwen35_plugin()`，再经 `ModelPluginRegistry::find_by_architecture("qwen35moe")`
  的 `ops.run_cli` 分派（插件缺失时仍回退直接入口，保持旧行为）。
- 尚未完成（诚实边界）：`q36_engine.cu` 仍未复用通用 serve runtime / paged KV / 通用调度，只完成了插件契约
  注册与路由收编；后续等 DEC-1/3 接口面稳定后逐步替换。

## 4. DEC-6 解除编译期几何（宿主侧第一步）

- `include/strata/kernels/qsa.hpp` 新增 `qsa_real_shapes(const ModelGeometry&)` 重载（保留无参版为编译几何默认）；
  `layout.hpp` / `conversation_state.cpp` / `conversation_snapshot.cpp` / `prefill.cpp` / `generate.cpp`
  的 QSA 形状来源全部改为运行时 `g`。
- `core/verify.cpp`：`ss.k` 校验从 `kCompiledGeometry.n_expert_used` 改为运行时 `g.n_expert_used`。
- `RemoteExperts`：新增 `n_expert_used_`（默认编译值，`set_n_expert_used` 由 `generate.cpp` 在 open 前用运行时
  `g.n_expert_used` 设置），`begin()` 的 routing 宽度校验改用它。
- `Drive` / `SuperstepDrive`：新增运行时 `n_layers` / `n_embd` 字段（默认编译值），`generate.cpp` 以加载模型的
  `g.n_layers` / `g.n_embd` 赋值；`expert_drive.cpp` 路由 trace 边界与 `ExtraRows.N` 改读运行时字段；
  `expert_source.cpp` 宽度错误文案改为实际编译宽度 `H`。
- 尚未完成：CUDA 内核的编译期几何 `kCompiledGeometry` + `STRATA_GEOMETRY` 选择机制仍在（`geometry.hpp` /
  `geometry_checks.hpp` / `geometries/*.hpp` 与内核 static_assert），`expert_nibble.hpp` 的 2560 字面量、
  `dflash2.hpp` 默认几何、`generate.cpp` 预读默认几何（`kv-resident auto` / `draft_geometry` / `expert_layout_load`）
  与 `read_geometry` 的编译几何默认值仍待后续步骤替换为插件 `ModelSpec::default_geometry` 与多几何实例化。

## 5. DEC-1 ServeEngine / 状态收编 + DEC-2 / DEC-3 模块抽取

- **DEC-1**：新增 `include/strata/program/serve/engine/{request_state,engine_state,serve_engine}.hpp`：
  `RequestState` 收编原 `engine_main` 中请求/会话/检查点状态簇（`request_state/request_draft/cur/live/
  live_imgs/req_imgs/live_ok/nan_flush/nf_prompt_windows/short_read_off_once/checks/kva_floors/ckpt_pool/
  check_clock/tail_ckpt_len/seg_plan/cvec_cached`），成员顺序与原局部声明**逐项一致**；`ServeEngine` 在
  `engine_main` 原声明点构造（RAII 构造/析构顺序不变），`EngineState` 持有 `RequestState`，并提供
  `has_live_session()`（已接线 SAVE 判断）与 `advance_checkpoint_clock()`。
  （后续步骤继续把其余状态簇与运行段 lambda 迁入 ServeEngine 方法。）
- **DEC-2**：新增 `serve/startup/ple.{hpp,cpp}`：`PleState`（`PleTable`/`lock_by_policy`/`emb_host`/`emb_dev`/
  `scratch`，声明顺序不变）+ `PleCtx` + `WirePle()` / `SetupPle()`（原 PLE 接线与 table/buffer 构造块逐字迁移，
  含 residency/auto-ram/keep-alive/rotational 警告/wire 校验/缓冲区分配与错误返回）。`generate.cpp` 只保留
  别名与 ctx 构造。
  另新增 `serve/startup/rope_plan.{hpp,cpp}`：`GeometryRopeCtx` + `LoadGeometryAndPlanRope()`（原 geometry/rope
  解析块 123 行迁移）；原生模型几何改走 **active Model Plugin 的 `weights.read_geometry` /
  `weights.unsupported_geometry` hooks**（插件缺失时回退原 `geometry_from_gguf` / `compiled_geometry_mismatch`，
  行为一致），首次把 DEC-4 WeightLoader 契约接入真实启动路径。
- **DEC-3**：新增 `serve/runtime/slot_state.hpp`（`BSlot`/`PGroup` 结构移出 `engine_main`）与
  `serve/runtime/spec_decode.{hpp,cpp}`：`PmtpVerdictCtx` + `PmtpVerdict()`（原 `pmtp_verdict` lambda 160 行逐字
  迁移，`slot_mtp_rows` 通过 ctx getter 访问）；追加 `PmtpPollDraftCtx`/`PmtpPollDraft()` 与
  `PmtpSettleCtx`/`PmtpSettle()`（原 `pmtp_poll_draft`/`pmtp_settle` lambda 逐字迁移）。`generate.cpp` 中三个
  lambda 变薄包装，调用点不变。新增 `serve/runtime/parking.{hpp,cpp}`：`FreeIdleSlotCtx` + `FreeIdleSlot()`
  （原 `free_idle_slot` lambda 逐字迁移，static env 局部量留在函数内）。

## 6. 验证

构建（专用目录 `/home/cloud/wt/decouple-serve-engine-build`，Release / CUDA / `STRATA_GEOMETRY=q4_lite` /
`86-real;89-real;89-virtual`）：

- `ninja -j 20 strata strata-q36` → **EXIT 0**（增量构建，`strata` 132,003,920 B）。
- CLI 冒烟（不碰 GPU）：`strata --version` → `strata 0.1.61`；`--geometry` → `q4_lite`；
  `--families` → `qwen4exp qwen35moe`；`--plugins` → 4 个插件全部 `registered=yes`，
  `bound_fns=11`，Qwen4 解析出 `moe=sm89_moe_fused_iq4nl, gdn=qwen4_sm89_fused_gdn, hc=qwen4_sm89_hc_staged,
  attn=qwen4_sm89_fast_attn`。

单元测试（本构建目录直接运行）：

- `plugin_kernel_registry_test`：**ALL PASS**（插件/内核注册、架构查找、`set_hooks`、typed `resolve_as`、优先级/兜底）。
- `qwen4_plugin_test`（新增）：**ALL PASS**（四段插件契约、合成 GGUF `read_geometry`/布局/层分类、
  运行时几何兼容拒绝、`resolve_as` sm89 fast-path 与 sm86 回落、ModelOps capability 校验）。
- `cli_parse_plugin_test`：**ALL PASS**（CLI 解析与插件能力门控行为不变）。
- `prefix_share_test`：**ALL OK**。
- `kv_paged_incremental_test`（paged host pool 环境变量开启）：**ALL 193 CHECKS PASS**。
- `model_family_test`：20/24 通过；4 项失败为**既有**测试假设（测试内固定 `Flash-Next 48层/2560` 元数据，
  而本构建 `STRATA_GEOMETRY=q4_lite` 编译几何为 40层/2048，`check_architecture/geometry_unsupported` 按编译
  几何拒绝 48/2560 属预期；与本次改动无关，未修改该测试）。

运行时隔离烟测（GPU2、独立端口、低显存配置，不碰生产 GPU0/1 与 `:8093`/`:8080`）：

- 新二进制 `dec_regress.py --exe wt/decouple-serve-engine-build/strata --gpu 2 --port 8098 --batch 2
  --max-context 4096`：加载成功（约 110 s，与基线同配置一致），四项中
  **算术+确定性 PASS（1.51s）**、**短 needle PASS（1.69s）**、**2 路并发 PASS（0.99s，两项算术均正确）**；
  多轮项 “FAIL” 原因已查明为脚本首版未关 thinking 且 `max_tokens=64`：模型 reasoning 文本在 64 token 处截断、
  答案尚未输出（`completion_tokens=64`，reasoning 片段含 "I should reply with just the code word"），
  非引擎/状态重构回归。已将 `dec_regress.py` 加入 `chat_template_kwargs.enable_thinking=false`（对齐
  `verify_opt_p1.py` 的 golden 口径）。
- 修正脚本后同一新二进制复跑（GPU2、`:8097`、`--batch 2`）：**4/4 PASS**
  （`arith_determinism 0.75s` / `multiturn 0.63s` / `needle_short 1.32s` / `concurrency 0.78s`），
  `EXIT=0`；报告 `docs/reports/artifacts/dec-baseline-20261215/dec_regress_new_batch2.json`
  （首跑 thinking-on 报告另存 `..._run1_thinking_on.json`）。烟测退出后 GPU2 显存完整回收。
- 提交 `ac2206a4f`（poll/settle/parking）与 `f34f29117`（geometry/rope 模块 + 插件 WeightLoader hooks）
  后再次增量构建 `ninja strata` EXIT 0、三个插件单测仍全 PASS。复跑 GPU2 烟测时邻居 TTS 进程使 GPU2
  仅余 4186 MiB（低于此前满通过时的 4674 MiB）：引擎成功走到 `session is up`，启动日志出现
  `plugin=qwen4-35b-a3b registered=yes bound_fns=11 ... kernels[...gdn=qwen4_sm89_fused_gdn,
  attn=qwen4_sm89_fast_attn]`（证明 DEC-4/5 插件注册/绑定与 geometry/rope 的 WeightLoader hook 启动路径
  工作正常），算术+确定性一项通过；其后显存仅余 6–42 MiB，`verify: instantiate: out of memory` /
  `prefill gemm: cublasGemmEx: cuBLAS status 14` 导致后续请求失败（非代码回归，属共享 GPU2 显存不足；
  此前 4674 MiB 余量下同一二进制链路 4/4 通过）。证据日志：
  `artifacts/dec-baseline-20261215/dec_regress_final_lowvram_engine.log` /
  `dec_regress_final_gpu2_low_vram*.log`。建议在 GPU2 余量 ≥4.6 GiB 时复跑 `tools/dec_regress.py` 获取
  commit `f34f29117` 的全量 4/4 记录。

## 6b. 提交列表

- `672fa3178` feat(engine): DEC decoupling batch — model plugin contract, kernel registry dispatch, serve state & modules
- `ac2206a4f` refactor(serve): DEC-3 extract pipelined draft poll/settle and idle-slot parking
- `f34f29117` refactor(serve): DEC-2 extract geometry/rope planning and route through plugin WeightLoader hooks
- 基线：`c9db8e20e` / tag `dec-baseline-20261215`（未改生产 release `qwen4-opt-p7`）。


## 7. 回退点与后续

- 所有改动都在 worktree `/home/cloud/wt/decouple-serve-engine` 分支 `feat/decouple-serve-engine` 的独立提交中；
  基线 tag `dec-baseline-20261215`（`c9db8e20e`）。生产 `releases/qwen4-opt-p7` 未改。
- 后续候选：DEC-1 继续收编其余状态簇与 lambda；DEC-2 抽取 expert_pool/model_load/capture/plan；
  DEC-3 抽取 batch_window/admit/request_loop；DEC-6 多几何内核实例化与去掉 `-DSTRATA_GEOMETRY` 硬约束；
  DEC-7 qwen35 复用通用 serve runtime。
