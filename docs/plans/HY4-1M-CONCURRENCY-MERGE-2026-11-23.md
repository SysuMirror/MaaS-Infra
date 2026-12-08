# Hy4-Flash 上线改造：1M 上下文 + 并发（2026-11-23）

> 作业书 `~/docs/deployment/hy4-deploy-brief.md` 要的是 128K 两路；**用户要求改成 1M 上下文 + 并发**，
> 并且"和当前引擎一样改造，合并进去"。本文是这次改造的决定版记录：改了什么、为什么、
> 验证到哪一步、还差什么才能真跑。
>
> **现网未动**：qwen 两路（8091/8092）与网关全程在线，本文所有改动都在新目录/未激活文件里。

---

## 1. 结论先说

| 项 | 结论 |
|---|---|
| 新引擎要不要我们写 hy4 适配 | **不要**。control 0.1.66 原生支持：`serve/hy4_kind.py`、`serve/hy4_dialect.py`、`strata_control/hy4_family.py`、`hy4_fit.py`、`tools/hy4_tokenizer.py` |
| 引擎级批槽并发能不能合并 | **不能**。`strata-hy4` 是闭源二进制（两个引擎包共 0 个 `.cpp/.cu/.h`），协议只有 `GEN`/`STOP`，**没有我们 fork 的 `BGEN/BT/BDONE`**，flag 里没有 `--batch/--slots/--parallel`；serve 层自己写明 hy4 是 `one request at a time`（`serve/server.py:764`） |
| 那并发怎么做 | **一卡一路 × 2 + 网关选道**（用户 2026-11-23 选定方案 A）。hy4 单路容量 1，`lane_has_room` 满即溢出兄弟道，天然两路并发 |
| 1M 能不能装下 | **能，但必须 `--kv q8`**。fp16 的 1M KV 溢出到锁页主机内存 22 GB/路，两路直接爆 pod；q8 的 1M KV+IndexPool 15.5 GB 全在显存内 |
| 现在能不能真跑 | **不能**：权重还在下（SQ-96 65%、Engram 80%），且 Engram 下在 pod 看不见的 `/srv/hy4`；GPU0/1 被现网占满 |

---

## 2. 新引擎的真实能力边界（静态核实，非猜测）

二进制 flag 全清单（`strings` dump，权威）：

```
--native/--model --engram --vision --max-context --ctx --kv(fp16|q8|auto) --draft(off|dfly2|auto)
--gpus --devices --gpu --layer-split --vram-experts-gb --ram-experts-gb --ssd-experts
--engram-cache-mib --conversation-cache-dir --conversation-cache-gib --conversation-cache-min-tokens
--session-reuse --chunk --gen --tokens --image --image-max-pixels --index-topk --mla-blocks
--temperature --top-p --top-k --min-p --seed --spec-* --serve --info --version --dump --load-only ...
```

- **不认**：`--threads --pool-workers --batch* --spec --mtp --prefill --kv-resident --vram-reserve-mib --expert-profile --ple-io`
  （作业书 §7-1 的清单核实无误；`serve/hy4_kind.py:114` 那段把 `--pool-workers` 翻成 `--threads` 的逻辑对本版本是错的，配置里绝不能出现 `--pool-workers`）。
- 可用 env 旋钮（比作业书多）：`HY4_KV_Q8 / HY4_KV_DEVPOS / HY4_KV_INIT_SLOTS / HY4_KV_STEP_SLOTS / HY4_KV_NO_GROW /
  HY4_CPU_THREADS / HY4_CPU_EXPERTS / HY4_ENGRAM_CACHE_MIB / HY4_VCACHE_* / HY4_EMBED_VRAM / HY4_RAM_GB / HY4_VRAM_GB ...`
  **语义无文档，本次一律不用**（少一个未知数少一个起不来的理由）；限核仍靠已验证的 `taskset`。
- 协议事实：`READY <ctx> stop`、`INFO engine=hy4-serve-0 arch=hy4flash backend=hip ... drafter=%s images=%d conversation_cache=%d`、
  `ERR prompt exceeds context (%d of %d)`（超窗直接拒，从不截断，与现网同口径）。
- **没有 YaRN / rope scaling 痕迹**：1M 是否超模型原生窗口、召回会不会塌，**必须实测**，本文不预先承诺。

---

## 3. 1M 的内存账（用包内权威公式 `strata_control/hy4_fit.py` 算）

单卡 4090D = 24564 MiB = **25.76 GB**；SQ-96 `dense_gb=6.50`、`bodies_gb=82.93`；pod `memory.max=231.9 GB`。

每位置字节数：`12 层 MLA KV 行 + IndexPool`
- fp16：`12×1152 + 12×512 + 12×64 = 20736 B/pos` → 1M = **21.7 GB**
- q8：`12×656 + 12×512 + 12×64 = 14784 B/pos` → 1M = **15.5 GB**

`engine_plan(23.99 GiB, ctx, dense=6.50, kv_q8)` 实算：

| ctx | kv | trunk | work(chunk 4096) | KV+Index | 显存合计 | 主机锁页 KV | 结论 |
|---|---|---|---|---|---|---|---|
| 128K | fp16 | 6.24 | 1.71 | 2.72 | ~11.2 | 0 | 宽裕（作业书档） |
| 1M | fp16 | 6.24 | 1.71 | 21.7 | 装不下 | **22.06 GB/路** | 两路 ~216 GB + 基线 → **爆** |
| **1M** | **q8** | 6.24 | 1.71 | **15.5** | **~24.0 / 25.76** | **0** | **可行**，显存只剩 ~1.2 GB 给专家 |

落地数字（`profiles/hy4/strata-{a,b}.json`）：

```
--max-context 1048576 --kv q8 --vram-experts-gb 1.0 --ram-experts-gb 83
```

- `1.0 + 83 = 84 ≥ 82.93` → **专家全驻留，一个字节不从机械盘流式读**（`/shared` 是 HDD，流式读会打穿速度）。
- 每路 RAM ≈ 83（专家）+ 0.9（Engram 热缓存）+ 0.93（Vision）+ 0.38（embed 主机）≈ **85 GB**；
  两路 ≈ **170 GB** + 基线 ~11 GB ≈ **181 GB < 231.9 GB**，余 ~50 GB。
- KV 是**可增长**的（`HY4_KV_INIT_SLOTS` 起步 16K，靠回收自适应专家 slab 长大）：短上下文时显存里专家多、跑得快；
  真到 1M 时专家被挤到 RAM。这是引擎自己的机制，不是我们配的。
- **降级阶梯**（起不来/超内存时按序退）：`--ram-experts-gb 78` + `--ssd-experts` → `--max-context 524288`（KV 7.75 GB，显存宽裕）→ 回 `hy4-smoke`（128K）。

### 已知风险：mlock 硬限 8 MB
本 pod `ulimit -l` 软硬限都是 **8192 KB**、无 `CAP_SYS_RESOURCE`（现网 qwen 因此走页缓存 touch）。
hy4 在 <48 GiB 卡上把 `embed_tokens`（0.38 GB）放**锁页映射主机内存**，prefill bounce 缓冲也可能要锁页。
q8 方案下 `host_need_gb=0`（KV 不溢出）已经避开最大那块，但**小锁页分配会不会失败、失败后引擎是否降级，只能实测**。
这是第一次启动（`hy4-smoke` 128K）要重点看的日志项。

---

## 4. 合并清单（改了什么，逐条可核）

工作树：**`~/engines/source/strata-control-0.1.66-sse/`**（`cp -a` 自 pristine `strata-control-0.1.66`，原树留作 diff 对照）。

| # | 文件 | 改动 | 为什么（现网契约） |
|---|---|---|---|
| 1 | `serve/server.py` `Service.engine_identity()/engine_version()` | 新增；INFO 有就用 INFO（我们 fork），没有就读二进制旁 `BUILD.json`/`engine-component.json` | hy4 只报 version，不报 build → 切换是否生效看不见。输出 `strata-hy4-0.1.66-sha.cf7634be` |
| 2 | `serve/server.py` `/health`、`/v1/status` | 补 `engine_version`、`engine_build` | 与现网 fork 同字段名，客户端不用改 |
| 3 | `serve/server.py` `live_view()`（从 `metrics()` 抽出）+ `/v1/status` 带 `live` | 重构 + 新增字段 | **网关 `_lane_load` 读 `status.live`**；上游不给 → 两条道永远"看起来空闲"，最小负载选道退化成哈希。hy4 单请求，选道就是并发的全部 |
| 4 | `serve/server.py` `/v1/status` `machine.gpus[]` + `gpu.power_limit_w` | 新增逐卡数组（带卡号） | 网关 `/concurrency lanes[].gpus` → 前端监控页按卡显示；上游只给合计值 |
| 5 | `serve/telemetry.py` `sample()` | **单卡也上报 `gpus[]`**（原来只在 >1 卡层切分时给） | hy4 一卡一路，不补则前端两张同款卡分不清、显示"未上报" |
| 6 | `serve/hy4_dialect.py` `calibrate()` + `normalize_effort`；`server.py` 启动时探测一次 | 权重包模板只认 `no_think/high`，把客户端的 `max/xhigh` 降为 `high` | **实测踩到**：0.1.66 的 dialect 把 xhigh/max 映射成 `max`，而权重包里的 `chat_template.jinja` 抛 `reasoning_effort error : max, should be no_think/high` → 客户端要"更多思考"反而吃 400 |
| 7 | `serve/server.py` `_count_tokens(req, dialect)` + 路由 `/v1/chat/completions/count_tokens` | 新增 OpenAI 方言计数 | 网关 `count_tokens()` 按方言选路；中转把 Claude Code 转成 OpenAI，上游只有 Anthropic 路由 → 精确计数 404、窗口预检瞎掉 |

网关（我们自己的代码，`~/rag-proxy/rag_proxy.py`）：

| # | 改动 | 为什么 |
|---|---|---|
| 8 | 新增 `lane_window(up)`：窗口按道取（`/health.max_context` 优先，退 `/v1/status`，再退 `CFG`）；`clamp_max_tokens`/`log_ctx` 加 `window` 参数；no_rag 预检、文档预算、RAG 组装、降级守卫全部改用它 | 原来全局 `max_context: 262144`。**不改则 hy4 开了 1M 也会被网关自己在 256K 拦掉**；混跑期取大又会让超窗请求打到小窗道吃 400。窗口是道的属性 |

> 网关**配置不用改**：`hy4-flash-sq-96` 未登记在 `model_routes` → 走 `preferred_upstream`（普道优先、满了溢出快道），
> 正好是我们要的两路并发；窗口现在问道自己，`max_context` 只当兜底。

新增文件：
- `serve/test_sse_merge.py`（19 例，见 §5）
- `tests/data/hy4/{chat_template.jinja,tokenizer.json}`（从 `/shared` 权重包拷出的测试夹具；release 包不带 `tests/`）
- `~/bench/hy4_verify.py`（上线验收台：窗口/埋针召回/并发串味/资源账，默认只打普道）
- `~/deploy/engines/profiles/hy4/`（1M 目标）、`hy4-smoke/`（128K 首启诊断），各含 `profile.json` + `strata-{a,b}.json`
- `~/hy4/tokenizer/`（可写目录，serve 会往里生成 vocab；`/shared` 只读不能放）

---

## 5. 验证到哪一步（全部已跑，数字如实）

| 验证 | 结果 |
|---|---|
| `serve.test_sse_merge`（本次合并的契约测试） | **19/19 OK**：身份/逐卡/live/1M 窗口算术（`max_tokens 1048576→1048322` 压缩、900K 提示词真答、>1M 提示词 400 不截断）/两种方言计数/effort 降级 |
| 上游回归（monitor、monitored_gpu、helper_gpus、context_overflow、prometheus、totals、request_accounting、slots、parallel、replicas、queue_keepalive、hy4_dialect、sse_merge） | **208 例，2 错**，均为 `test_hy4_dialect` 断言模板支持 `max`——**权重包模板比 0.1.66 dialect 旧**，非本次改动引入；已用 §4-6 的 calibrate 适配，并新增自己的测试覆盖 |
| **真二进制 + 真 tokenizer 冒烟**（merged serve，`--port 8099`，不碰现网端口） | serve 正常起、自动生成 vocab、拼出正确命令行：`--serve --native ... --engram ... --max-context 1048576 --kv q8 --vram-experts-gb 1.0 --ram-experts-gb 83 --session-reuse 1`。**所有 flag 被接受**（无 unknown arg），引擎走到 HIP 初始化才因 **GPU0 被现网占满** 报 `HIP error 2 (out of memory)`。即：Python 侧全链路通，只差显存与权重 |
| 网关 `test_least_load` | 8 例 1 失败（`test_unregistered_model_least_load`）。**已证实为预先存在**：把本次网关改动逐条反向还原后同样失败。根因是 2026-11-02 起未登记模型改走 `preferred_upstream`（普道优先），测试还停在旧"最小负载"语义。**本次不顺手改**，单独记一条待办 |
| 现网影响 | `strata-a`/`strata-b`/`rag-proxy` 全程 RUNNING，8092 `/health` 正常；无残留 `strata-hy4` 进程，8099 已释放 |

---

## 6. 还差什么才能真跑（阻塞项，按先后）

1. **权重下完**：22:56 实测 SQ-96 **65%**（ETA 2h27m）、Engram **80%**（ETA 1h23m）。
   `--info` 现在报 `Section 0 manifest is not valid ZSTD`（文件头还没下全），所以 drafter/images/原生窗口都还问不到。
2. **Engram 要挪进 pod 看得见的 SSD 路径**：宿主把它下在 **`/srv/hy4/`**，pod 里**没有这个挂载**。
   pod 内可用的 SSD 宿主路径只有 `/var/log/nvidia-mps`（`/dev/sda4`）与 `/tmp/nvidia-mps`。
   → 请宿主侧下完后放到 **`/var/log/nvidia-mps/hy4/Hy4-Flash-Engram-Q8.strata`**（67.58 GB，SSD 内拷贝）。
   现在那里只有 Vision（934 MB，已就位）。**这是作业书 §3-P2 的硬前置，pod 内 agent 做不了。**
3. **停机窗口**（红线：必须先经用户同意）：GPU0/1 各被现网占 24 GB，起 hy4 必须先停 qwen 两路。
4. **首启诊断**：先用 `hy4-smoke`（128K）起**一条**道，确认 mlock/锁页、Engram 随机读、drafter/images 探测都正常，
   再切 `hy4`（1M q8）。不要一上来就 1M 两路。

### 窗口内执行顺序（每步都可回滚）

```sh
# 0) 前置：权重 sha256 全 OK、Engram 在 SSD、free 余量 > 190 GB
cd /shared/weights/Hy4-Flash-Strata && sha256sum -c SHA256SUMS.txt
ls -l /var/log/nvidia-mps/hy4/

# 1) 停现网（= 对外断服，已获同意后）
supervisorctl -c ~/deploy/supervisord.conf stop strata-a strata-b

# 2) 先只起 A 道 128K 诊断
python3 ~/SSEStraBed/deploy/switch_engine.py switch hy4-smoke --lanes a --yes
#    看日志：[plan] growable KV ... / HIP error / mlock / drafter / images
tail -f ~/logs/strata-hy4-a.log

# 3) 诊断通过 → 切 1M，A 道先起，看 RSS 与 cgroup 余量再起 B
python3 ~/SSEStraBed/deploy/switch_engine.py switch hy4 --lanes a --yes
cat /sys/fs/cgroup/memory.current   # 距 231.9 GB 至少留 50 GB 再起 B
python3 ~/SSEStraBed/deploy/switch_engine.py switch hy4 --lanes b --yes

# 4) 验收（默认只打普道；跨道并发要在窗口内显式 --yes）
python3 ~/bench/hy4_verify.py --ctx-tokens 200000
python3 ~/bench/hy4_verify.py --ctx-tokens 1000000
python3 ~/bench/hy4_verify.py --lanes a,b --conc 2 --yes

# 回滚（任何一步出问题）
python3 ~/SSEStraBed/deploy/switch_engine.py rollback --lanes a,b --yes
```

`switch_engine.py switch hy4 --lanes a --dry-run` 已演练通过（工具认我们的 profile，计划正确）。

---

## 7. 待实测清单（跑起来才有答案，别提前写进对外口径）

- 1M 是否超模型原生窗口；~1M 埋针召回命中率（`hy4_verify.py` 的 `needle_hit`）。
- 1M prefill 时长与 TTFT（现网 qwen 254K 是 81–91 s；hy4 1M 可能分钟级）。
- 单路 / 两路并发各自 tok/s；两路同时跑时 cgroup 余量与每卡显存。
- 每路真实 RSS（预期 ~85 GB）与 `--ram-experts-gb 83` 是否真的零 SSD 流式读。
- mlock 8 MB 下 embed/bounce 锁页是否失败、引擎是否降级。
- `--kv q8` 对答案质量的影响（与 fp16 短上下文 A/B）。

---

## 8. 首次上机实测（2026-11-24 11:30–11:45，滚动切换 lane A）

权重就位：`/shared/weights/Hy4-Flash-Strata/Hy4-Flash-SQ-96.strata`（89,577,742,336 B）、
Engram/Vision 由宿主下到 `/data`，pod 内拷到 SSD `/var/log/nvidia-mps/hy4/` 并复核 sha256
（Vision `ef09…`、Engram `ab0cf9…` 与清单一致）。

**启动（hy4 1M/q8，GPU0）**

```
[strata] ... --native .../Hy4-Flash-SQ-96.strata --engram .../Hy4-Flash-Engram-Q8.strata
         --vision .../Hy4-Flash-Vision.strata --max-context 1048576 --kv q8
         --vram-experts-gb 1.0 --ram-experts-gb 83 --session-reuse 1 --draft dfly2
[gpu]   sm_89 free 23.1 / 23.5 GiB
[plan]  ctx 1048576 (init 16384, kv=q8) chunk 4096: buffers ~1.71 GB, KV+idx 0.24 GB
        (128K full 15.50 GB), dfly 0.28 GB, floor 0.50 GB, trunk 6.20 GB (embed in RAM)
        on 24.8/25.3 GB -> host mask 0; reserve 3.45 GiB
[load]  embed_tokens (0.38 GB) in pinned mapped host RAM -> trunk VRAM 6.20 GB
[load]  experts 4-tier: 0 static VRAM + 219 adaptive VRAM slots (1.07 GB) = 1.07 GB VRAM,
        20992 in RAM (CPU) (82.93 GB), 0 on SSD, 0.1 s（plan）
[cpuexp] 20992 experts resident, 82.93 GB in 435.2 s (0.19 GB/s), mlock=no, isa=scalar,
        kernel=fast(avx512-vbmi), act=q8
[hybrid] prefill streaming on (pinned bounce ring): 2 buffer(s) of 384 MiB, cpu_frac=0.20
ready: http://127.0.0.1:8091/v1  (context 1048576 tokens, images on)
```

- **1M 成立**：`host mask 0`（KV 不溢出主机）、1M KV+IndexPool 15.50 GB 与公式一致、专家 0 字节落盘。
- **mlock 8 MB 不是问题**：embed 与 prefill bounce ring 的锁页映射都成功（`mlock=no` 只针对 CPU 专家）。
- 到 ready 约 **8 分钟**：trunk 37.9 s + CPU 专家驻留 435 s（机械盘 0.19 GB/s）。
- `/v1/models` 报 `max_model_len 1048576`；`/v1/status` 带 `machine.gpus[0].index=0` 与 `live`（合并契约生效）。
- **decode 6.3–6.6 tok/s**（思考开/关相同；prefill 自报 82.8 tok/s）。原因：1M KV 吃掉 15.5 GB 显存后只剩
  219/20992 ≈ 1% 专家在显存，99% 由 30 个 CPU 线程算。对照现网 qwen 70–95 tok/s。
- **生产影响与处置**：hy4 A 上线后网关把真实流量溢出过来（engine_in_flight 20、排队 19），按 6 tok/s
  队列只会涨，已立即 `switch_engine.py rollback --lanes a` 把 8091 恢复 qwen；B 道全程未动。
- 遗留小问题：`engine_version` 曾显示 `strata-hy4-hy4-serve-0-sha…`（INFO 的 `engine=` 是程序标签不是发布版本）
  —— 已在 `engine_identity()` 改为优先 BUILD.json 版本、标签另存 `engine_tag`，19 例测试仍绿；下次重启生效。

**续测方式（建议，未执行）**：把 hy4 起在 **8093**（网关不认识的端口），8091 保持停止或回 qwen，
这样生产流量全部走 8092，直连 8093 跑 200K/1M 埋针与两路并发，不碰真实用户。可调项：`HY4_CPU_THREADS`
（现在 30 线程挤 16 核）、`--max-context 524288`（KV 7.75 GB，换 ~8 GB 显存给专家）。

## 9. 最终部署（2026-11-24 13:50，两卡单引擎）

**形态**：一个 `strata-hy4` 进程占 **GPU0+GPU1**（`--gpus 1,0 --layer-split auto`），对外 8091；
`strata-b`（qwen，GPU1）停止（第二张卡被 hy4 占用）。网关 `upstreams=[8091,8092]` 不变，8092 不可达自动 failover 到 8091。

| 项 | 值 |
|---|---|
| profile | `deploy/engines/profiles/hy4-prod/strata-a.json`（port 8091） |
| 引擎参数 | `--native SQ-96 --engram SSD/Engram-Q8 --vision SSD/Vision --max-context 1048576 --kv q8 --vram-experts-gb 19 --ram-experts-gb 61 --chunk 8192 --draft dfly2 --gpus 1,0 --layer-split auto` |
| taskset | `0-15,38-53`（两个 NUMA 各 16 核 = 32 核配额） |
| 分层 | GPU1（主）= 1 层 + KV 15.5 GB；GPU0（副）= 41 层 + **4171 专家 / 20.4 GB**；RAM 16821 专家 / 62.5 GB；SSD 0 |
| 自愈 | `layout.mode=hy4`；`Strata/layout-restore.sh` 只拉起 `strata-a`（**绝不再走 dual 拉起 qwen B 抢 GPU1**） |
| 网关 | `first_byte_timeout_s 300 → 1200`（1M prefill ≈ 13 min），rag-proxy 已重启 |

**实测（同机同权重）**

| 配置 | decode | 200K prefill | 说明 |
|---|---|---|---|
| 单卡 1M，`--vram-experts-gb 1.0` | **6.3 tok/s** | — | 我按最坏情况配的 cap，短上下文也只有 1 GB 专家在显存，投机窗口退化成逐 token |
| 两卡 1M，chunk 2048 | **27.6 tok/s** | 352 s（554 tok/s） | 专家流每遍 68.94 GB，PCIe bounce 受限 |
| **两卡 1M，chunk 8192（落地）** | **27.6 tok/s** | **144 s（1,332 tok/s）** | 每遍只流 59–63 GB（VRAM 专家不重复搬），cpu_frac=0.00 |

`200K 埋针两轮都命中`。1M prefill 按 1,332 tok/s 外推 ≈ **13 分钟**。

**与上游口径对照**（模型卡 Speed 一节，`strata-hy4 0.1.64` + DFly2）：RTX 5080 16GB+64GB RAM **44 tok/s（4K）**、
2×V100 **41.8（4K）**、RTX 5090 90–111（**128K**）、PRO 6000 102.8–240（4K–104K）。我们 27.6 是 **1M** 口径，
且两卡无 P2P（`p2p=0/1, bounce=1`）、跨 NUMA；上游测速基本在 4K–128K。**引擎版本 0.1.66 已是最新**
（0.2.20 release notes：三个引擎族与 Control 都更新到 0.1.66）。

**已知限制（必须知道）**
1. **并发 = 1**：hy4 单序列，同一时刻只服务一条请求；1M + 高并发在这台 2×24G 机器上不可兼得（双道各一卡只有 6.3 tok/s×2）。
2. **8092 无兜底**：qwen B 被 GPU1 占用而停止；hy4 进程挂掉时网关无处 failover（只剩 8091 自己）。
3. **网关 `/v1/models` 仍列 qwen3.8-flash / -fast**，实际由 hy4 作答——产品命名待定。
4. 1M prompt 端到端 TTFT ≈ 13 min（客户端自己的超时可能更短）。
5. `--vram-experts-gb` 是**跨卡总预算**，不是单卡上限（`cap applied across 2 GPU(s)`）。

## 10. 回滚（2026-11-24 15:00，用户决定）

**原因**：hy4 在这台机器上的真实体验太慢——单序列 **1 并发**、短答 **27–34 tok/s**、**1M prompt prefill ≈ 13 分钟**；
用户决定回到原 qwen 双道生产。

**做了什么**
1. 停 `strata-a`（hy4），**手工重写** `active-a.env` 为 unified（`profiles/unified/strata-a.json`，CWD `strata-unified-0.1.59`，taskset `0-15`）。
   ⚠️ **坑**：`switch_engine.py` 每次切换都会覆盖 `active-a.env.prev`，多次 hy4 切换后 `.prev` 里已经不是 qwen，
   `rollback` 会把 hy4 拉回来。回滚前必须核对 env 内容。hy4 的 env 备份在 `active-a.env.hy4-prod-*`。
2. 启 `strata-b`（unified-061，8092，GPU1，未改动过）。
3. `layout.mode` 改回 `dual`（`layout-restore.sh` 的 hy4 分支保留，但 dual 分支生效）。
4. 网关 `first_byte_timeout_s` 恢复 300，`rag-proxy` 已重启。
5. 保留：合并工作树 `strata-control-0.1.66-sse`、`profiles/hy4*`、网关 `lane_window` 改动、hy4 权重（SSD）、上游源码 `strata-upstream-20261124`。

**留下的可复用结论**：1M 可用（host mask 0、埋针命中）、两卡 27.6 tok/s、chunk 8192 把 200K prefill 从 352 s 降到 144 s、
`--vram-experts-gb` 是跨卡总预算、hy4 无并发实现（源码已核实）。要再试，`profiles/hy4-prod` 一条命令可复原。

## 11. 出处

- 作业书：`~/docs/deployment/hy4-deploy-brief.md`
- 权威内存公式：`~/engines/source/strata-control-0.1.66/strata_control/hy4_fit.py`（`engine_plan`/`compute`）
- hy4 能力边界：`serve/hy4_kind.py`、`serve/server.py:764`、二进制 `strings`
- 现网契约：`~/rag-proxy/rag_proxy.py`（`_lane_load`/`lane_slots`/`concurrency`/`count_tokens`）、
  `~/Strata/serve/webapp/src/views/MonitorView.vue`（按卡显示）、`~/Strata/serve/server.py`（fork 的 `engine_identity`/`v1_status`）
- 本次改动：`~/engines/source/strata-control-0.1.66-sse/`（与 pristine 树 `diff -u` 可逐行核）
- 相关历史结论：`docs/项目背景与问题总览.md`、memory `kv-capacity-max-context`、`strata-concurrency-limits`、`strata-deployment`（mlock 8 MB）
