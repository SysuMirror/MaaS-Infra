# Qwen4-35B PagedAttention batch(≥2 并发) KV 跨请求串块 —— 根因定论与修复（2026-12-08）

状态：**已修复并在 GPU2 调试 lane 全量回归通过**。生产仍跑 contiguous（未动），切 paged 需用户同意的停服窗口 + 1M/视觉/layer-split 复验。

## 0. 一句话

paged 在 batch≥2 并发下把 `A*B` 读成 `A*A` 的根因**不是**共享池分配竞争（free_list 有 mutex，实测 0 次双分配），
而是**准入拷贝 `conversation_kv_copy` 对 paged 态做了「池基址→同一池基址」的恒等自拷贝**：既没搬字节、也没给目标槽
填 `host_block` 表（留 -1），解码 resolve 读 -1 跳过 host→VRAM，注意力读到错误 prompt KV。contiguous 每态私有 host
缓冲，同一恒等拷贝是对的 —— 所以只有 paged 坏。另修两处 paged 专属缺陷（大上下文 gather/scatter 偏移、batch_step 解码位 ensure 缺失）。

## 1. 根因定位（实证，推翻旧假设）

旧交接（HANDOFF-PAGED-2026-12-08）把根因收敛到「共享 host 池跨线程/跨 stream 无原子性」，推荐方案②每槽子池。
本次用受控 dump + 日志重建证明该假设不成立，真因如下：

- **分配器是健全的**：解析 19685 条 ensure / 989 条 free（b8dbg 日志）与 861/191（GPU2 复现日志），
  重建每态 host_block 表头，**两个活跃态同时持有同一物理块 = 0 次**。free_list 在 `g_host_pool.mu` 下串行，无双分配。
- **决定性证据**（GPU2 单卡 batch8 paged lane，`STRATA_PAGED_DEBUG=1`）：
  - 解码侧槽态 `resolve_dbg … hb0_before=-1 frontier=-1`，且该态 **ensure 次数 = 0**（表从未被填）。
  - 准入侧 `cts_top … direct=1`：`STRATA_SLOT_COPY_DIRECT` 由 `src/core/arch_defaults.cpp:232` 设为架构默认 `1`，
    故准入走 `direct_slot_copy → conversation_kv_copy`，**不走** save/restore。
  - `conversation_kv_copy` 把 `pools(from)→pools(to)` 按恒等布局拷 `sizes[i]` 字节；paged 下 from/to 的
    `st.host.k_q` 都 = `g_host_pool.base[0]`（同一指针）→ **自拷贝（no-op）**，且**不写目标 host_block 表**。
    随后 `refresh_residency` 清目标 VRAM 驻留 → 槽里 prompt KV 既不在 host 表也不在 VRAM。
- **为什么 solo 对、并发错**：solo GEN 直接在主会话解码，不经准入拷贝；BGEN 并发才经 `copy_to_slot`。
- **为什么 contiguous 对**：contiguous 每态 `kv_host_alloc` 私有缓冲，`pools(from)!=pools(to)`，恒等拷贝搬对字节。
- **症状签名**：`28*83→28*28`、`19*43→19*19`、`21*57→21*21`（第二操作数读到第一操作数的 KV）；修复后签名消失。

## 2. 修复（三处，全部 paged 门控，contiguous 零影响）

1. **`src/core/conversation_snapshot.cpp` `conversation_kv_copy`**（主修）：
   paged 态（`qsa_kv_paged_on() && from/to.kv_mode==1 && kv_int8`）改为经表搬运 ——
   `conversation_kv_save(from)`（gather 源映射块→逻辑 image）+ `cudaDeviceSynchronize` + `conversation_kv_restore(to)`
   （scatter image→目标自有块、填表、刷驻留）。复用已正确的 paged save/restore 路径。
2. **`src/core/layer.cpp` `qsa_kv_paged_move`**（大上下文修）：gather/scatter 的 `visit` 回调原忽略绝对偏移 `at`，
   跨 16 MiB 段的 run 每段都从 run 起点重拷 → 大上下文（>16 MiB/run，约 >3970 块）损坏。改为按 `pool + (at - run0)` 推进。
   单段 run `at==run0`，行为不变（短上下文无回归）。**1M 必需**。
3. **`src/program/generate.cpp` `batch_step`**（解码位 ensure 修）：非流水批路径 `batch_step` 原缺少 pump 那样的
   launch 前 paged ensure → 解码位 host 镜像被跳过（hb=-1），长生成长生成漂移（并发算术偶发 slip、短代码拷贝不变）。
   补 `qsa_kv_paged_ensure(…, 0, pos[t]+o.spec+2, nullptr)`（阻塞写表，launch 前落地），与 pump 对齐。

> 保留别的会话在 `layer.cpp/prefill.cpp/layer.hpp` 的未提交 `qsa_kv_paged_dump` 调试改动（未回退）。
> 临时诊断 print（cts_top/copy_to_slot_dbg/restore_dbg/batch_step_dbg）已移除，最终 diff 仅含上述三修。

## 3. 验证（GPU2 单卡 batch8 paged lane，profile `qwen4-gpu2-paged-b8`，ctx 32K，IQ3_XXS，spec2）

修复前：2 并发算术 **0/4**（A*A 串块）。修复后（clean 二进制）：

| 测试 | 结果 |
|---|---|
| 4 并发唯一算术 ×20 波（80 请求） | **80/80** |
| 8 并发唯一代码复述 ×5 波（40 请求，KV 保真，免算术） | **40/40** |
| 2 并发多轮上下文连续（8352→×2=16704；ORANGE→6 字母） | 全对 |
| 长上下文 needle 20K / 30K（21054 / 31054 prompt tokens） | 全中 |
| 多模态：图像读码 solo（CODE7391）+ 图文 4 并发（2 图+2 算术） | **4/4** |
| solo 算术对照 | 4/4 |
| **contiguous 对照**（同负载，paged=0，clean 二进制） | 算术 80/80、代码 24/24（**未受影响**） |

- 修复中途曾见 paged 并发算术 36/40 而 contiguous 80/80：失败全为**正确操作数下的算术 slip**（如「2240+84=232」），
  **0 次操作数串块**；补 batch_step ensure（修③）后升到 80/80。证明那是解码位 host 镜像缺失致长生成漂移，非 KV 串块。
- 探针/脚本：`~/tools/paged-fix/probe.py`（运行时从 profile 读 key，不硬编码）、`analyze_log.py`（表头重建/双分配检测）。
- 复现/验证日志：`~/logs/paged-debug-1206/qwen4-gpu2-paged-b8.log`、`~/logs/paged-fix-*-serve.out`。

## 4. 尚未验证 / 切生产前提（需用户同意的停服窗口）

GPU2 单卡装不下 1M 会话元数据（须 layer-split 双卡），故以下只能在生产卡（GPU0/1）窗口验：
- **1M 上下文** paged（修②的 >16 MiB run 路径需在 1M gather/scatter 实测）。
- **layer-split + piped（pump 路径）** paged（生产 `qwen4-iq3-2gpu` 是 2 stage、batch_groups>1 → 走 pump，pump 已有 ensure；
  修①准入对两路径都生效，但需双卡复验）。
- **池容量定标**：1M=262144 块/会话，8 并发+主会话最坏 ~2.36M 块 > b8dbg 的 2M 池；按真实并发负载定 `STRATA_KV_POOL_BLOCKS`，
  避免 pool exhausted。paged 池预分配 ~数 GiB（远小于 contiguous 95GB），但**非逐块惰性物理增长**（init 即 memset 全池）。
- 切生产 = 改 `qwen4-iq3-2gpu` env（`STRATA_KV_PAGED_HOST=1` + 池块数）+ 重启引擎（**停服，须用户同意**）。
- 预期收益：host KV 从 ~95GB 预分配降到池大小（数 GiB 级）；**具体数字待生产配置实测**。

## 5. 附带发现：公网 502（先前存在，非本次改动引起）

- 现象：`https://ai.ssemarket.cn/` 与本地 `:8080/v1/chat/completions` → 502「upstream failed: Connection refused」。
- 根因：`rag-proxy/config.json` 的 `upstreams=[8091,8092]`（旧 Flash 快/普道）**两条都已停**（会话开始即未监听），
  而生产 Qwen4 在 **8093 健康**（pid 1290847 未变、chat 直连 17*23=391）。`default_upstream=8093` 只被 Agent 路径
  `_agent_upstream` 用，主 chat 代理走 `pick_upstream(upstreams)` → 8091/8092 拒连；`failover_upstream` 也只在 upstreams 内找 → 无活道。
- 这是**配置陈旧**（生产切 Qwen4 后 upstreams 未更新），proxy 于 12-08 07:15 UTC 重启加载该配置后暴露。**与 paged 修复无关**。
- **已修（用户同意，17:30 北京时间）**：`config.json` `upstreams`/`upstream` 改为 `["http://127.0.0.1:8093"]`
  （与 default_upstream/lane_labels 一致），备份 `config.json.bak-pre8093-*`，`supervisorctl restart rag-proxy`。
  验证：本地 `:8080/`→200、代理 chat 17*23=391、公网 `https://ai.ssemarket.cn/`→200（×3）。proxy 无热加载，改配置须重启。

## 5b. 生产切换窗口实测（17:44–17:48 北京时间，用户同意停服）—— 失败已回滚

- 改 `qwen4-iq3-2gpu` env：paged on / SharedKV off / 池 4M，重启 strata-a（~90s ready）。
- **内存收益确认**：RssShmem **99.56GB → 18.7GB**、cgroup **167.3 → 90.4 GiB**（池 4M=15.74GiB + 权重）。paged 省内存成立。
- **但生产路径仍串块**：proxy 17*23→**323**、8 并发代码复述 **0/24**（码被截断/混叠 PD41578WX→PD2651WX 等）。
  GPU2 单卡 non-piped 修复**不覆盖**生产的 layer-split 双卡 + piped + spec4 + mtp-varlen + batch-mtp 路径。
- **立即回滚**（还原 profile + 重启 strata-a）：公网 200、17*23=391、8 并发代码 16/16 恢复；RssShmem 回 99.56GB。

### 生产路径根因（代码定位）+ 第④修

- **pump 的 paged ensure 跨 stage 未设 OnDevice**（`generate.cpp:17163` 原用 `stage_verifier(k=0).stream()` 遍历所有 kk）：
  layer-split 的 stage-1 `host_block` 表是 **device-1 内存**，其 H2D 却发在 device-0 的 stream/上下文；
  **RTX 4090D 无 P2P peer access**（`cudaDeviceCanAccessPeer` 否）→ 该 `cudaMemcpyAsync` 静默失败（返回值被忽略）
  → stage-1 表留 -1 → 末 stage 的 QSA 层 resolve 跳过 → 输出串块。单卡只有 kk=0 故 GPU2 测不出。
- **第④修**：pump ensure 循环按 kk 设 `OnDevice(kk==0?0:stages[kk-1]->dev)` 并用 `stage_verifier(kk).stream()`，
  sync 也逐 stage；debug dump 同样设 OnDevice。`batch_step` 的 ensure（修③） likewise 补 OnDevice（nullptr 阻塞 H2D 也认当前设备）。
  全 paged 门控，contiguous 零影响。GPU2 复测 conc 16/16、代码 16/16 无回归。
- **状态**：第④修已编译进二进制，**双卡路径尚未实测**（GPU2 单卡测不到）。需再一个停服窗口复验生产路径，
  或先在 GPU0/1 跑 paged debug lane（STRATA_PAGED_DEBUG=1）全量诊断 piped/varlen 是否还有其它跨设备/并发缺口。

### 第 2 次窗口（19:06–19:09，含第④修）—— 仍失败，已回滚

- 重切 paged（池 4M）重启：**仍串块**，17*23→323、8 并发代码 **0/32**（FX91445CD→FX1CD 等截断/混叠）。立即回滚，391/公网 200 恢复。
- **缺口收窄**：GPU2 单卡复刻生产 MTP 配置（`--spec 4 --batch-mtp --mtp-varlen --prefill 8192 --kv-resident auto`，profile `qwen4-gpu2-paged-mtpv`）
  8 并发代码 **24/24 全对** → **MTP/varlen/spec4/prefill8192/kv-resident-auto 都不是元凶**；缺口锁定在 **layer-split 双卡 + piped(n_pipe>1)** 路径，
  GPU2 单卡（n_pipe=1，非 piped）测不到。第④修（pump ensure 跨设备）正确但**不充分**。
- **结论**：生产双卡 piped paged 还有未定位的缺口（疑跨 stage 的池基址/表可见性、piped 流水交接、或 admission 在双卡的另一路径）。
  **必须在 GPU0/1 跑 STRATA_PAGED_DEBUG=1 的双卡 paged debug lane 看表才能定位**，不能再盲切生产。
- 现态：四修均在二进制（paged 门控），**生产 contiguous 稳定**（公网 200、算术/代码全对）。内存收益已确认（99.56→18.7GB），待双卡缺口修好再切。

### 双卡 debug 窗口定位真因 + 第⑤修 + 生产切换成功（19:31–19:55）

- 停 health-watchdog（否则它自动重启 strata-a 抢回 GPU0/1）+ strata-a，在 GPU0/1 跑双卡 paged debug lane
  （profile `qwen4-dualcard-paged-dbg`，生产同配置 + `STRATA_PAGED_DEBUG=1`，:8094）。
- **诊断**：加 `[XDEV-ENSURE]`（ensure 时 `cudaGetDevice` vs `cudaPointerGetAttributes(host_block).device`）→ **280 条 `curdev=0 ptrdev=1`**；
  `[kvcmp]`（admission 后逐块比对 from/to host K 字节）mismatch=0 但 **stage1 池 block0 `hostk=0,0,0,0`**（stage0 非零）。
- **真因（第⑤修）**：layer-split 的**主会话 QsaState 跨两卡**，`Prefill::run` 入口 ensure（prefill.cpp:9194）在 device0 遍历所有 stage 的态；
  stage1 的 `host_block` 表是 **device1 内存**，其 H2D 在 device0 当前、无 P2P 的 4090D 上**滞后/失败**（返回值被忽略）→
  prefill append 读表时仍 -1 → **host 镜像写被 hb<0 守卫跳过** → stage1 host 池保持 init 的零 → admission 把零拷给槽（from==to==0 故 kvcmp mismatch=0）→
  解码 resolve 读零 → 末 stage 注意力空 KV → 双卡串块。第④修只修了 pump 的 decode ensure，**没修 prefill 入口 ensure**，故前两次切换仍失败。
- **第⑤修（根治，所有调用方通用）**：`qsa_kv_paged_ensure` 与 `qsa_kv_paged_free` 内部用 `cudaPointerGetAttributes` 取表所属设备，
  `cudaSetDevice` 切到该设备再做**阻塞** H2D/D2H（完成后切回），保证表在 append/resolve 读之前落地、且在正确设备上。
  不再依赖调用方设 OnDevice（prefill/pump/batch_step/gather/scatter 全部受益）。全 paged 门控。
- **双卡 debug 全量回归（生产同配置 1M/spec4/varlen/batch-mtp/piped）**：并发算术 **40/40**、8 并发代码 **24/24**、
  多轮（8352→16704 / ORANGE→6）、图文 4 并发 **4/4**、needle **200K（200069 tok）+ ~1M（950069 tok）全中**。
- **生产切换成功（19:52，池 4M=15.74GiB，SharedKV 关）**：公网 200、proxy 17*23=391、8 并发代码 **32/32**、并发算术 **24/24**、
  图文 4 并发 **4/4**、needle 200K（210052 tok）中。**cgroup 169→88.6 GiB（省 ~80GB）、RssShmem 99.56→18.7GB、VmRSS 135.8→49.2GB**。
  health-watchdog 已恢复。生产现跑 **paged**。
- 池容量：4M 块保住单个 1M 会话（2.375M 块）+ 大量短上下文；极端并发多 1M 会 exhausted（ensure 返回 false→请求报错），
  按真实负载可上调（6M=23.6GiB 保 ~2.5 个并发 1M，仍省 ~72GB）。`[kvcmp]` 逐块字节比对作为 STRATA_PAGED_DEBUG 门控的常驻诊断保留。

## 6. 出处

- 源码：`engines/work/qwen4-bf16-20261204`（分支 feat/layer-split-concurrent-admit），三修见 §2。
- 旧诊断（被本次推翻/细化）：`docs/notes/HANDOFF-PAGED-2026-12-08.md`、`docs/notes/PAGED-BATCH-CORRUPTION-2026-12-07.md`。
- 架构默认直拷：`src/core/arch_defaults.cpp:232`。
- 问答汇总：`docs/notes/agent-qa.md`（2026-12-08 条）。