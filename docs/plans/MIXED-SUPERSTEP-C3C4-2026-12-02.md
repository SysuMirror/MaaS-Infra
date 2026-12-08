# C3/C4：MoE 行合流（superstep）实施蓝图 — 0.1.61

> 日期：2026-12-02（北京）
> 前置：`docs/plans/PREFILL-CONCURRENCY-PLAN-2026-10-21.md` §4（E1）、
> `docs/reports/PREFILL-MIXED-PORT-2026-12-01.md`（C1/C2 已移植、A/B 主判据通过）。
> 工作副本：`~/engines/work/prefill-mixed-20261201`。

## 1. 目标

把 decode 行并入 prefill 同一层的 MoE 计算，**消掉 decode 关键路径上的 CPU 专家段**（每窗 6–15 ms），
让并发聚合吞吐抬升。attention 仍分开算（SARATHI 形态）。

当前 C1/C2 只是“时间维交错”：prefill 每 8 层停一次，serve 跑 2 个**完整**解码窗口（48 层、含 CPU 专家）。
C3/C4 要把这个粒度变成**层对层**：

```
for l in 0..47:
    prefill: 本 chunk 的 T 行进第 l 层 attention + router  -> ids_p (T×K), X_p
    decode : 本窗的 S 行同样只到 router                     -> ids_d (S×K), X_d
    合流   : fused::group([ids_p; ids_d]) + experts_native(T+S 行)
    散射   : X_p 的行回 prefill；X_d 的行回 verifier 的 MoE 输出，跳过该层 pool()
```

## 2. 0.1.61 的落点（已核实）

| 主题 | 位置 |
|---|---|
| prefill 层循环 + 门 | `src/prefill/prefill.cpp:4770`（`gate_boundary()` 顶部）、`:4761` 层循环、`:5537` `fused::group(m.ids, T*K, …)`、`:5589-5598` `experts_native/experts` |
| prefill 行缓冲 | `Impl::ids`（routed ids, T×K）、`Impl::Xs`/`mixed`（行隐藏态）、`Impl::GU`/`Dm`（MoE 输出） |
| decode 的 CPU 专家 | `src/core/verify.cpp:3631`、`:4946`、`:5256`、`:5608` 的 `pool(user, h_x_, h_ids_, S, k, h_ymiss_, l)` |
| decode 行 | `Verifier` 的 `h_x_`（S×N）、`h_ids_`（S×K）、`h_ymiss_`（S×N） |
| 现有门/交错 | `Prefill::gate_*`、`generate.cpp` 的 `run_gate`、`ExpertCache::set_reserve_tail` |

## 3. 分阶段实现

### C3a — 行合流的纯数据层（先做，不改行为）✅ 2026-12-02 已完成

- 代码：`include/strata/prefill/mixed_rows.hpp`（`MixedRowTable` + `scatter_decode_rows`），
  单测 `tests/mixed_rows_test.cpp`（g++ 直编，OK）；引擎接线留给 C3b。

- 在 `strata::prefill` 增加 `MixedRows`：`append(ids, rows, n, k)` 把 decode 的 ids/行接到 prefill 尾部，
  记录 `rows_p/rows_d` 偏移；`scatter(out, dst_d)` 把尾部行拷回 verifier 缓冲。
- 复用 `fused::group` 的 ids 布局（它只认 `T*K` 的 int32 数组与行表），**不需要新 kernel 形状**。
- 单测：构造 T=8、S=2、K=10 的 ids/行，验证分组、偏移、散射与逐行独立（纯 CPU/头文件）。

### C3b — 单层原型（`--mixed-batch=superstep`，默认 off）

- **Verifier 侧**：把“跑一个完整窗口”拆出可重入的 `step_layer(l)`（attention+router 到 `h_ids_`），
  门控下与 prefill 的层 l 对齐；该层 MoE 由 prefill 合流结果填充，`pool()` 跳过。
  ——这是最大改动点：0.1.61 的窗口有门铃/多流/图捕获，必须逐层同步，不能简单包一层。
- **Prefill 侧**：在 `gate_boundary()` 停驻点接收 `MixedRows`（decode 的 ids/行），在 `fused::group`
  之前拼接、之后散射；prefill 的 `T` 变成 `T+S`，行预算与 `--max-rows` 要重新核。
- **开关**：`--mixed-batch=superstep`；`off/interleave` 不变；任何失败回退 interleave。

### C3c — 全部层 + 调优

- 每层都合流；decode 的 `pool` 只在“该层没有合流”（如无 prefill、图片、co-read）时保留。
- 专家缓存：合流后同一层只取一次并集；`set_reserve_tail` 防止新准入进入借出区（C1 已验证）。
- 调优：合流的窗口行数 S、chunk、`--mixed-seg`（此时应为 1 层）。

## 4. 数值与验收

- **数值**：合流后每行的专家计算与原来相同（同 id、同行、同 kernel），预期逐行 bit-exact；
  但 12-02 已证明当前引擎在并发/缓存分层下 greedy 本身非确定，验收需**受控静态缓存 + 无并发**的
  token 对照，或分布级检查。
- **性能**（A 道安静窗口）：
  - decode 的 CPU 专家段 ≤15%（日志 `strata batch` 的 per-window 分解）；
  - 4 路聚合 ≥ 纯解码的 60%；prefill 墙钟 ≤ +10%；
  - 长 prefill 期间解码 TBT ≤1 s（C1/C2 已到 0.73 s，C3 不应变差）。
- **回滚**：`--mixed-batch=interleave` / `off` 一键；二进制回滚到当前工作副本。

## 5. 风险

1. **verifier 窗口的可重入化**是硬骨头：门铃/多流/图捕获都在 `Verifier::run` 内部；逐层停车若同步不当，
   会出现两线程同时碰同一流/门铃——C1 的 gate 只保证 prefill 与**完整窗口**串行，C3 要保证**层**串行。
2. 行预算：`kVerifyMaxT`/`GMAX` 的“8 行”假设在合流后变成 T+S 行，需重新审计 6 处上限（P2 已挖过）。
3. 专家缓存：合流改变命中集合，需盯命中率与自适应换出（`in_prompt_read` 期间 adapt 不启动，已复核）。
4. 工程量：按原计划 C3/C4 为 8–12 人日；本蓝图把 C3a 拆成 1 人日内的可交付件，C3b 是主要风险。

## 5.5 0.1.61 底图补充（2026-12-02 工作流，5 个只读 agent）

- **Verifier**：整窗是一张捕获图，但 `batch_serve`/`batch_poll`（`verify.hpp:277-306`）已是**逐层游标**，
  `set_external_serve(true)` 允许门铃由另一线程服务。最低风险形态：门铃图 + 自定义 `PoolMultiFn`
  外部写 `m_ymiss` 且**不发布计划** → 现有 “pool did not publish” 路径（`verify.cpp:4955-4963`）
  发布空计划并抬 flagA/flagB/m_flag，`post(l)` 从 `m_ymiss` 拷行（2576/2601-2607）。
  **不需要拆图**，除非外部生产者必须在 pre/post 之间独占线程。
- **Prefill**：MoE 缓冲按 T 精确 carve（`prefill.cpp:2673/2712/2263`）；router 在 5366、`fused::group`
  在 5537。**避免重 carve 的办法**：C3b 武装时把 prefill 的工作 chunk 限制为 `chunk - S`（S≤8），
  现有按 chunk 精确 carve 的缓冲就天然多出 S 行余量；代价只是 chunk 从 8192 降到 8184，可忽略。
  如果走这条路，`fuse_extra` 只需把 extra ids/行写进缓冲尾部，不需要重排布局。
- **调度**：`batch_step` 一次启动整窗；`run_gate` 只在整窗之间插。superstep 需改成逐层 `batch_serve`。
- **缓存**：`reserve_tail` 仅在 `p.lent` 非空时设置；`admit` 的已驻留短路绕过它
  （`expert_cache.cpp:789`）——C3b 的合并 MoE 若用 admit 判命中，会踩借出区。
- **测试**：0.1.61 没有 gate_test；`tests/` 需手动 add_executable/add_test；现有 verify 测试是 kernel parity。
- **已落地（12-02）**：`MoeGate`（`include/strata/prefill/moe_gate.hpp` + `tests/moe_gate_test.cpp`，OK），
  接到 prefill 的 MoE 入口（router 之后、`fused::group` 之前，默认关）；
  `ExternalRows` / `copy_external_rows`（`include/strata/program/external_pool.hpp` + 单测）与 verifier 的
  `PoolMultiFn` 适配器（仅 `STRATA_EXTERNAL_POOL=1` 且该层就绪时启用，否则回落正常 CPU 池）——C3b-2 的接缝已就位。
- **C3b-1 已落地（12-02，离线）**：门协议扩到 `fuse_extra`——`ExtraRows`（host：verifier 的映射门铃
  `h_x_`/`h_ids_`/`h_ymiss_`）、`offer_extra`/`take_extra`/`extra_result`/`wait_extra`，
  单测 `tests/moe_gate_extra_test.cpp` 覆盖接受/拒绝/读提前结束三条路径；prefill 在 MoE 入口取行
  （H2D 拷进 `m.mixed`/`m.ids` 尾部，按 `T_eff = T + s` 量化、分组、跑专家，最后 D2H 散射回 `out`，
  `moe_extra_ev` 事件通知）；布防时 `run_impl` 把工作 chunk 缩到 `m.T - slots_max`（S≤8），
  精确 carve 的缓冲天然有余量；非 fused 层、P1A、形状不符一律拒绝（生产方回落自己的池）。
- **数值口径（重要，已核清）**：池的契约是“命中行留零、只写 CPU 行”——verifier 按计划里的 GPU 行列表
  （`copy_rows_from_mapped(dst, src, rows, width, hit_rows, count)` 的 `hit_rows`/`count`）把所有行从
  `h_ymiss_` 拷进 parts，唯独计划中的 GPU 行写零，再由 `moe_hit_add` 加上 GPU 自己算的命中行。
  **不发布计划**时（batch_serve 的 “pool did not publish” 路径把 counts 清零、抬 flagA/B），
  `count=0` → **所有行都从 `h_ymiss_` 取、GPU 不计算任何命中行**。所以 superstep 的生产方让 prompt
  写满全部 n×k 行即可，无需清命中行、也不会双算；代价是命中行放弃 GPU 驻留路径，全部走 prompt 的专家计算
  （原型阶段可接受，C3c 再按计划恢复命中分流）。

## 6. 下一步

- 先做 **C3a**（纯数据层 + 单测，已完成）与 **MoeGate**（协议 + 单测，已完成）；
- **C3b-1**（已完成，离线）：prefill 的 `fuse_extra` API + chunk−S 余量（本层 MoE 接受 S 行并散射回两个宿主）；
- **C3b-2**：verifier 自定义 `PoolMultiFn`（外部填 `h_ymiss`、不发布计划）+ `set_external_serve(true)`，
  在 A 道用受控静态缓存验证逐行数值；命中行清零在适配器里做（见 §5.5 的数值口径）；
- **C3b-3**（12-02 已实现，离线编译；待 A 道窗口验证）：调度器 superstep，默认 off，A 道 A/B。落点已核清：
  `batch_serve`（`verify.cpp:5232`）按层调用池回调且逐层推进 `b_k_`，**池回调就是天然的汇合点**——
  新增 `superstep_pool_adapter`（`generate.cpp`）在回调里 `wait_paused` 确认读线程停在本层、`offer_extra`、
  `resume`、`wait_extra` 并 `cudaEventSynchronize(moe_extra_ev)`，**不发布计划**，返回时 `h_ymiss` 已是
  合流结果；不匹配/拒绝/读取结束则回落原 CPU 池，窗口仍然正确。门的“**步进模式**”
  （`begin_stepping`）让每个 MoE 边界自动停，由回调逐层放行，避免“请求暂停赶不上边界”的竞态；
  `run_gate` 在 `--mixed-batch=superstep` 下：步进布防（`extra_max=kVerifyMaxT`）→ 读线程 →
  `batch_step` 循环（一个窗口推进 48 层）→ 读未完成则 `step_off` 放行剩余层；无解码窗口时不布防；
- 若 C3b 两周内无法在一台机器上稳定，按计划决策点转 W1/W3（采样链已由上游支持，W3 的命中率/PCIe 分流已在生产验证过上限）。