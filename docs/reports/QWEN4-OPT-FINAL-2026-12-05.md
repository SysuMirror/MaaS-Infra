# Qwen4-35B IQ3 推理优化最终报告（2026-12-05）

## 已落地（feat/sharedkv-radix，提交链 d262dc7→0b20f31→64d2edf）
| 优化 | 效果 | 状态 |
|---|---|---|
| 并发 4 修复（融合批量QSA/分块预填充/SELF_COMMIT门/batch_mtp重gate） | 准入冻结 2319→267ms；双卡假99%自旋→真满载 | 验证 |
| 专家缓存去 per-layer（自有层全驻留） | 两阶段 100% 驻留零门铃，负载均衡 | 验证 |
| Q8_0 原生 MTP 草稿（native_expert_grouped） | 接受率 36→63%，单流 112→152（解码181-228） | 验证 |
| RoPE 跨会话共享 | 省 ~2GiB/卡 | 验证 |
| 多量化 MTP（Q4_0/Q4_K/IQ/BF16 按 manifest） | Q4 接受率 62-63%≈Q8，VRAM 432MiB（半） | 验证 |
| 自适应显存 --kv-resident auto | 按稀疏选择宽度推导窗口(20520)，专家auto填满 | 验证 |
| SharedKV 零拷贝前缀共享（host_delta+COW+donor-lock） | 顺序复用parity过；并发未确认（引擎非确定） | 实验 opt-in OFF |

## 最终实测（Q4草稿+auto KV，双卡1M）
单流 141–152 tok/s（纯解码 175–228）；8 并发 362–438；16 并发 497–557；双卡专家 100% 驻留。

## KV 技术对照（用户问）
- MSA2 稀疏注意力：Qwen4 QSA 同家族已用；MSA2 的 4×KV 是 MQA 架构红利，改不了。
- MFlashKV：SSD offload；我们 RAM offload 更快，不需要。
- SharedKV：零拷贝 radix 是真缺口，已做实验版（opt-in），并发正确性待进一步验证。

## 公网
保持停（用户边界）。本地 8093 验证正常（1M）。恢复：supervisorctl start rag-proxy（config 已指 8093）。

## 未完成/后续
- SharedKV 并发正确性：需确定性测试床（消除 GPU/CPU 专家舍入非确定）再验证，方可默认开。
- 设备侧 hand-off（双卡交接去 host 气泡）可 further 提单流。
