# 生产切 paged 方案（待停服窗口执行）—— Qwen4-35B :8093（2026-12-08）

前提：paged batch 串块已修（见 `docs/reports/QWEN4-PAGED-BATCH-FIX-2026-12-08.md`），二进制已含三修（paged 门控）。
生产现态 contiguous int8 稳定（decode~178、prefill8192、1M、视觉CPU、layer-split[0,1]、piped）。**切 paged = 改 env + 重启 strata-a（停服，须用户当场同意）**。

## 1. 必须同时改的两点（不只是开 paged）

1. **开 paged**：env 加 `STRATA_KV_PAGED_HOST=1`、`STRATA_KV_POOL_BLOCKS=<N>`（见 §2 定标）。
2. **关 SharedKV**：env `STRATA_KV_SHARE_PREFIX` 由 `1` 改 `0`。
   原因：SharedKV 用 `host.k_q` 当 donor 键、`host_delta=donor.k_q-borrower.k_q` 做零拷贝前缀共享；
   paged 下所有态 `host.k_q` 都 = 同一 `g_host_pool.base` → delta 恒 0、donor 键全撞 → 共享失效且
   `g_kv_donors[pool_base]` 把所有态混为一谈。**paged 与 SharedKV 互斥**（调试 lane 正是关了 SharedKV 才复现/修对）。
   代价：失去跨会话前缀零拷贝复用（多轮同前缀会各搬一份）；paged 省下的内存远大于此损失。

## 2. 池容量定标（关键，决定省多少内存 / 会不会 exhausted）

实测几何：**每池块 4224 B**，page_size=4 → 1M ctx = 262144 逻辑块/层；QSA 层 10（layer-split 每 stage 5）。
**一个 1M 会话 = 262144 × 10 = 2.62M 池块**。池是 init 即 `host_alloc_guarded + memset` 全量预分配（**非逐块惰性物理增长**），
大小 = N × 4224 B。

| N（块） | 池内存 | 可容 1M 会话数 | 说明 |
|---|---|---|---|
| 2M（默认） | 7.87 GiB | **0.76（装不下一个 1M！）** | 默认值对 1M 不够，必须调大 |
| 3M | 11.8 GiB | ~1.14 | 勉强 1 个 1M |
| **4M（建议起步）** | **15.7 GiB** | ~1.5 | 保 1 个 1M + 大量短上下文；较 95GB 省 ~80GB |
| 6M | 23.6 GiB | ~2.3 | 保 2 个并发 1M |
| 23.6M | 99.6 GiB | 9（=contiguous 最坏） | 无省内存意义 |

- contiguous 现态 host KV ≈ **95 GiB**（9 会话×1M×10 层×262144 块×4224B 全量 pin，RssShmem 实测 99.56GB）。
- **建议起步 N=4M（15.7GiB）**：保住「1M 必保」（单个 1M 会话 2.62M < 4M），短上下文并发绰绰有余；较 contiguous 省 ~80GB。
  若产品要 ≥2 个并发 1M，用 6M。**N 按真实并发长上下文负载定，窗口内实测后再定终值。**
- **exhaustion 行为**：`qsa_kv_paged_ensure` 池满返回 false → 请求报 "host pool exhausted"。窗口内要压测确认
  在目标并发下不触发；若触发，调大 N 或加准入控制（后续工作）。

## 3. 窗口内验证清单（生产卡 GPU0/1，layer-split + piped/pump 路径）

GPU2 单卡装不下 1M 会话元数据，以下只能在生产卡验：
1. **冷启动**：池 init 日志 `host block pool N blocks x 4224 B = X GiB`；引擎 ready、公网 200。
2. **1M needle**：~1M token 文档埋码检索命中（验修②的 >16MiB run gather/scatter 路径）。
3. **并发算术/代码保真**：4/8 并发唯一代码复述全对（验修①准入 + 修③ ensure 在 pump 路径）。
4. **多模态**：图像读码 solo + 图文并发（视觉 CPU，不占 GPU2）。
5. **多轮上下文连续**：同会话多轮 + 并发多会话。
6. **长上下文停车/恢复**：conversation-cache 停车快照 gather/scatter（>16MiB run）正确。
7. **内存实测**：`/proc/<pid>/status` RssShmem 应从 ~99GB 降到 ~池大小+权重；cgroup memory.current 下降。
8. **decode/prefill 速率**：solo decode ~178、prefill8192 ~11500+ 不回归（paged 解析多一层表，留意 ITL）。
9. **piped 并发读**：PIPED_CONCURRENT=1（≥256 token 读与解码并行）下 paged 准入/ensure 无串块。

## 4. 执行步骤（窗口内，每步可回滚）

```bash
# 0) 备份 profile
cp ~/deploy/engines/profiles/qwen4-iq3-2gpu/strata.json{,.bak-pre-paged-$(TZ=Asia/Shanghai date +%Y%m%d-%H%M)}
# 1) 改 env：STRATA_KV_PAGED_HOST=1, STRATA_KV_POOL_BLOCKS=4000000, STRATA_KV_SHARE_PREFIX=0
#    （用 python json 改，保留其余 args/env 不动；--pack 仍 iq4nl-down）
# 2) 重启引擎（停服 ~110s，须用户当场同意）
supervisorctl -c ~/deploy/supervisord.conf restart strata-a
# 3) 跑 §3 清单；公网 200 + 17*23=391 + 1M needle + 并发保真
# 4) 实测内存/速率，记录
```

## 5. 回滚（任一验证不过）

```bash
cp ~/deploy/engines/profiles/qwen4-iq3-2gpu/strata.json.bak-pre-paged-* ~/deploy/engines/profiles/qwen4-iq3-2gpu/strata.json
supervisorctl -c ~/deploy/supervisord.conf restart strata-a   # 回 contiguous（停服 ~110s）
```
二进制无需回退（三修 paged 门控，contiguous 行为已对照验证 80/80 不变）。

## 6. 风险与未决

- **池 exhaustion**：极端并发长上下文超 N → 请求失败。需按负载定 N + 后续准入控制。
- **SharedKV 关闭**：多轮同前缀复用消失，长系统提示的多会话各搬一份（内存/带宽略增，但 paged 净省）。
- **pump 路径 paged**：修①对准入生效、pump 已有 ensure；但双卡 piped + mtp-varlen + batch-mtp 的 paged 组合尚未实测（窗口验）。
- **drafter(mtp) KV**：ring 态（非 mode1）走 contiguous 拷贝，paged 不介入；窗口验 spec4 接受率不回归。
- 收益数字（host RSS 降多少）待窗口实测，不预设。