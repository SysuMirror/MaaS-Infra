# C3b（MoE 行合流）实现报告 — 2026-12-02（北京）

> 工作副本：`~/engines/work/prefill-mixed-20261201`（0.1.61 隔离树；生产 A 道仍跑灰度二进制
> `0.1.61-sha.4c84f84d`）。
> 蓝图：`~/docs/plans/MIXED-SUPERSTEP-C3C4-2026-12-02.md`。
> 状态：**代码完成、离线编译与头文件单测通过；未在 GPU 上运行过**（需停/切 lane 的用户授权窗口）。

## 1. 做了什么（按依赖顺序）

1. **C3a 行表/散射数据层**（12-02 早）：`include/strata/prefill/mixed_rows.hpp`，单测 OK。
2. **MoeGate 协议**（12-02）：`include/strata/prefill/moe_gate.hpp`，prefill 在 router 之后、`fused::group`
   之前调用 `boundary(layer, can_fuse)`；默认关（一次原子读）。
3. **C3b-1 `fuse_extra`**（本报告新增）：
   - 门协议扩为四段：`offer_extra` → `resume` → prompt 拷行/算专家/散射 → `extra_result`，
     生产方 `wait_extra()` 取 1/2/-1（融合成功/拒绝/读提前结束）。
   - 数据契约 `ExtraRows`：verifier 的**映射门铃 host 指针** `h_x_`/`h_ids_`/`h_ymiss_`（`mapped(...)`），
     prefill 用 H2D 拷进 `m.mixed`/`m.ids` 尾部，按 `T_eff = T + s` 量化、分组、跑专家，再用 D2H
     把 `m.Dm` 尾部 `s×K` 行散射回 `out`；`moe_extra_ev` 事件标记散射完成。
   - 缓冲余量：布防时 `run_impl` 把工作 chunk 缩到 `m.T - slots_max`（S≤8），精确 carve 的
     GU/H/Xq/Dm/mixed 天然多出 S 行；强制 chunk（planned 重读的 piece）不缩，超限即拒绝。
   - 可融合条件：该层走 fused int8 专家路径、非 P1A、形状匹配、`T+s ≤ m.T`；否则拒绝并回落 CPU 池。
4. **C3b-3 调度器**（本报告新增）：
   - 门新增**步进模式** `begin_stepping(extra_max, true)`：每个 MoE 边界自动停，由生产方逐层放行，
     消除“请求暂停赶不上边界”的竞态；`resume` 用 park/left 代际计数，步进下可立刻再停而不误等。
   - `superstep_pool_adapter`（`generate.cpp`）：batch_serve 的**池回调就是汇合点**——`wait_paused`
     确认读线程停在本层 → `offer_extra` → `resume` → `wait_extra` → `cudaEventSynchronize(moe_extra_ev)`，
     **不发布计划**直接返回；不匹配/拒绝/读结束则回落原 CPU 池。适配器不计算行、不发布计划。
   - `run_gate` 的 `--mixed-batch=superstep` 分支：步进布防（`extra_max=kVerifyMaxT`）→ 读线程 →
     `batch_step` 循环（一个窗口推进 48 个层边界）→ 读未完成则 `step_off` 放行；全部驻留图
     （不产生池回调）或窗口失败时立即停止驱动，避免读线程停在边界无人放行。
   - 新档位：`~/deploy/engines/profiles/unified-061-a-superstep/strata-a.json`（clone mixed，gpu=0、
     port=8091、`--mixed-batch superstep`，去掉 seg/windows；**未激活**）。

## 2. 关键语义（这次核清的）

- **“池不发布计划”路径**：`batch_serve` 在池未抬 flagA 时把 counts 清零并抬 flagA/B；
  `copy_rows_from_mapped(dst, src, rows, width, hit_rows, count)` 的 `count` 是 **GPU 行（命中行）数**，
  这些行写零、其余行从 `h_ymiss_` 拷贝。`count=0` ⇒ **所有 n×K 行都从 `h_ymiss_` 取，GPU 不算任何命中行**。
  所以 superstep 里 prompt 写满全部行即可，**不会双算、也不用清命中行**；代价是放弃命中行的 GPU 驻留路径
  （原型可接受，C3c 再恢复分流）。
- **跨流可见性**：prefill 的 D2H 散射完成后记录 `moe_extra_ev`；serve 线程在回调内
  `cudaEventSynchronize` 之后才返回，batch_serve 随后的空计划发布（抬 flag）发生在写可见之后。
- **层对齐**：0.1.61 的层循环是 `for half in {0,1}`：half0=attention、half1=MoE，每个 MoE 层各一次
  `boundary(l)`；`run()` 的 layer-major 路径默认关闭（本机 sm_89，非 sm120；profile 未设
  `STRATA_PREFILL_LAYER_MAJOR`/`STRATA_DEFAULTS`），KVA moe-skip 也是 opt-in 且未启用——两者都会绕过
  MoE 半层，superstep 前必须保持关闭。

## 3. 验证状态

- 头文件单测：`moe_gate_test`、`moe_gate_extra_test`（接受/拒绝/读提前结束/步进/step_off 五组）、
  `mixed_rows_test`、`external_pool_test` 全过。
- 引擎：`cmake --build build/cuda-compile --target strata -j 16` 通过，无新增编译错误；
  新二进制 sha256 `94a8f6d7…82af92`（增量构建，产物含 C3b-1 与 C3b-3）。
- **未做**：GPU 上的功能/数值验证（两个 lane 都在服务，另起引擎会 OOM；停/切 lane 必须先经用户同意）。

## 4. 下一步（需要授权窗口）

1. 低峰窗口执行 `bash ~/tools/ab-mixed-switch.sh superstep`（已支持该档；切到
   `unified-061-a-superstep` 的固定版本二进制），再跑 `tools/ab-mixed-smoke.py`：先确认无死锁/无错误日志，
   `strata superstep:` 行出现且 fused 层数随窗口推进；回 mixed 用 `bash ~/tools/ab-mixed-switch.sh mixed`。
2. 数值：固定一个并发槽 + 受控静态缓存（关 MTP/采样），对比同 prompt 在 base 与 superstep 下的 greedy
   输出/专家行偏差；当前引擎本身非确定，需用受控条件或分布级检查（见 12-02 的 A/B 结论）。
3. 性能：长 prefill 期间解码 TBT、prefill 墙钟、4 路聚合；与 interleave 的 0.73 s/2.35 s 对照；
   若 prefill 墙钟 >+10% 或 fused 层数不升，按决策点回滚（切回 mixed profile 即回滚）。
4. 已知风险：
   - 命中行全部改走 prompt 专家（放弃 GPU 驻留路径；需在验证时对照命中率与 CPU/PCIe 收益）。
   - 概率窗口（MTP + `--spec-prob`）本该用 window-invariant 池；superstep 跳过池后行来自 prompt 的
     fused 算术（Default），不再保证跨窗口不变——影响的是投机接受率/分布级一致性，不是采样合法性；
     验证时需把概率窗口单独看。
   - fallback 层与 verifier 的命中计划会并发（预填的专家缓存读取 vs 图的命中行读取）；mismatch 才发生，
     验证时观察缓存命中率与错误。
   - 批处理 `batch_poll` 的 20 s 超时假设单层 prompt 合流 <20 s（8K chunk 实测约 50 ms/层，余量足够）。

## 5. 回滚

- 运行档位：`active-a.env` 指回 `unified-061-a-mixed`（或 `bash ~/tools/ab-mixed-switch.sh rollback`）。
- 代码：本报告与计划文档记录了改动点；工作副本仍可编译旧行为（`--mixed-batch=off/interleave`
  不经 MoE 门，行为同旧版）。

---
生成时间：2026-12-02（北京时间） · 数据来源：`~/engines/work/prefill-mixed-20261201` 源码与构建输出、
`tests/moe_gate*_test.cpp`、`~/docs/plans/MIXED-SUPERSTEP-C3C4-2026-12-02.md`。