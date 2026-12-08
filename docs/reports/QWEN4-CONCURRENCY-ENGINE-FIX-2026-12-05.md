# Qwen4-35B IQ3 并发改造报告（2026-12-05）

## 目标（用户）
参考主流引擎（vLLM/SGLang）改造 Strata 引擎本体，解决并发掉速、卡只 ~30% 利用率、大请求/多请求不稳定；
KV 尽量进显存；GPU2 做弹性资源池（空闲借用、负载回落释放）；并发上升后卡满载、负载均衡。

## 根因（两路只读源码审查 + 引擎日志实证）
1. **卡不均衡真因**：`--expert-cache-per-layer` 把 CUDA0 专家缓存配额按全 40 层均分，但 CUDA0 只拥有层 0–19
   → 每自有层仅 157/256（61%）驻留 → `all_resident_=false` → stage0 走**门铃图**：每窗口 60 个 `<<<1,1>>>`
   自旋等待 + 20 次主机池调用 + ~6% 专家落 CPU。**nvidia-smi 把 1 线程自旋核读成 94–100% 假利用率**；
   stage1 全驻留零门铃 → 空转等 stage0（33–77%）。
2. **流式 KV 打断批量注意力**：`--kv-resident 20480 < 1M` → 每槽 kv_mode==1 → `verify.cpp` 关掉融合多行注意力，
   退回逐行串行 scores→topk→resolve→copy→attend（~200 次发射/步/卡），每行注意力阻塞在自己的 PCIe 零拷贝读。
3. **SELF_COMMIT 幻影门**：`arch_defaults.cpp` 在 main() 里 setenv（Windows gfx1151 并行栈无条件套到 Linux CUDA），
   关掉 piped MTP 但 batch_mtp 未重新 gate → 8 草稿器占 VRAM 却不跑（420→214 tok/s）。
4. **piped 整段读冻结解码** + 每次 BGEN 准入排空整条流水线。
5. **piped MTP 接受率仅 20.7%**，draft[0] 不受 spec-min-p gate → 带宽受限 MoE 净亏。
6. **KV“进显存”杠杆不是调大 --kv-resident**：QSA 稀疏注意力每 token 只读 ≤2051 cell，20480 窗口已 10× 冗余；
   每槽 1.02GiB 会话 ~896MiB 是 1M 尺寸 indexer(fp32)+RoPE 元数据，RoPE 每会话重复（~2GiB/卡浪费）。
7. **GPU2 不能运行时热插**：设备拓扑启动固定 → 弹性只能在 lane 级。

## 引擎源码改造（fork engines/work/qwen4-bf16-20261204，4 处，已编译上线）
1. `src/core/arch_defaults.cpp`：请求 STRATA_PIPED_MTP 时不再默认 SELF_COMMIT=1。
2. `src/core/verify.cpp`：流式 KV 批量路径改融合 scores→融合 topk→逐槽 resolve→融合 attention（行核读各自 page_table，流式安全）。
3. `src/program/generate.cpp`：piped 组默认分块预填充（有解码槽时 8192-token 片 + 片间解码预算，仿 vLLM chunked prefill）。
4. `src/program/generate.cpp`：piped MTP 不可用时重新 gate 掉 batch_mtp，释放草稿器 VRAM。

配置层：去 `--expert-cache-per-layer`（两阶段全驻留零门铃）、去 `--batch-mtp`；`STRATA_PIPED_CONCURRENT=1`
（读线程独立、解码不停摆）、`STRATA_P4_TIMING=1`。

## 弹性 GPU2 资源池（新代码 deploy/engines/pool/pool_manager.py）
- dispatcher 8093：最少活跃路由 + SSE 转发 + /pool/status。
- primary 8094：双卡 layer-split lane（常驻）。
- gpu2 8096：单卡 overflow lane（batch2，1M），弹性。
- 控制器：GPU2 free≥21000MiB 持续 45s 且活跃≥6 → 借用；活跃≤2 持续 90s 或邻居 reclaim（free<16000）→ 排空→释放。
- 健康检查用开放 /health（loaded）；密钥不入库（Authorization 原样转发）。

## 实测（改造后）
| 场景 | 改造前 | 改造后 |
|---|---|---|
| GPU 利用率（负载下） | GPU0 假 99% 自旋 / GPU1 33–77% | **GPU0 94% / GPU1 100% 真满载** |
| 专家驻留 | CUDA0 61%（门铃图） | **两阶段 100% 零门铃，5120/5120** |
| 8 并发聚合 | 420（含假利用率） | **480 tok/s**（经池） |
| 16 并发聚合 | — | **598 tok/s**，worst-gap 109–141ms |
| 准入停顿（4 解码+4 新长 prompt） | wave1 最大间隔 **2319ms** | **259–267ms**（解码不停摆） |
| 预填充期间解码 | ~20 rows/s | **91–218 rows/s** |

权衡：并发读绕过合流，8 条 simultaneous 长 prompt 突发 TTFT 10–14s（串行共读 5.6–7s 但冻结解码 2.3s）；
真实错峰流量下并发读更稳。突发合流与并发读统一需 run_multi 支持分块（深层调度，未做）。

## 未完成 / 后续
- RoPE 跨会话共享（省 ~2GiB/卡）、INT8 indexer（省 ~480MiB/槽，需 selection-flip 验证）→ 可在 1M 下加更多槽。
- 准入免排空（#3）、设备侧 hand-off（#4）→ 进一步降突发 TTFT。
- GPU2 借用需邻居释放显存（或协调停 TTS）；当前邻居占 ~7.6GiB（util 0% 仍占）→ 控制器安全等待。
- 公网网关切换到 8093 池需用户定（生产 lane 仍停，空窗已批准）。

出处：~/docs/notes/agent-qa.md（2026-12-05 两条）、引擎日志 Strata-data/models/Qwen4-35B-A3B/logs/qwen4-iq3-2gpu.log。
