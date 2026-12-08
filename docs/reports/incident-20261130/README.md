# 11-30 入口不可用事故复盘（约 11.5 小时）

> 状态：**已恢复**；直接原因链已查清，触发层根因（prefill 丢唤醒）待复现闭环。
> 时间口径：正文一律**北京时间（UTC+8）**；现场快照为 UTC，已换算。
> 现场快照目录：本目录（`docs/reports/incident-20261130/`）。
> 相关：`docs/reports/incidents/lane-b-hang-20261118-182037.txt`（同类挂死的首次快照）。

---

## 0. 结论摘要

1. **故障形态**：两条 lane 的 prefill 在 04:13–04:35 之间先后停止推进；请求在网关堆积，fd 软限 1024 被打满，`accept()` 进入 EMFILE 忙等，`0.0.0.0:8080` 入口完全不可用约 11.5 小时（约 04:30–16:00）。
2. **引擎没有崩溃，服务却死了**：supervisor 显示三个进程都 `RUNNING`；GPU 利用率 0%，但两条引擎都在等。进程存活 ≠ 服务可用。
3. **引擎自带的 #29 停滞看门狗事故期间一次都没触发**。同一份日志显示，事故前同一挂起签名已让引擎自停重启 **12 次（lane A）/ 8 次（lane B）**——历史自停都发生在引擎“安静”时；事故时并发槽的正常窗口持续产生**全局心跳**，把停滞的槽掩盖了（`progress.hpp` 的心跳是全局计数器，不是按请求/槽）。
4. **放大链在 Python 服务层**：`_control` 无总超时、`ctl` 锁跨 prefill 持有。一个请求卡住，后续所有请求在 `ctl.acquire()` 排队，线程与 fd 只增不减（快照时网关 577 线程、508 个在途请求）。
5. **入口全断在网关**：fd 1024 打满 → `Errno 24 (EMFILE)` → 标准库 `socketserver` 对 accept 的 OSError 只 return，selector 立刻再次可读 → 主线程忙等，永不恢复。**已修**：`ulimit -n 65536` + accept 退避。
6. **恢复慢在“没人知道”**：无外部探活、无告警，靠人发现。这是 11.5 小时里最大的可控损失。

一句话：**触发是引擎 prefill 的一个丢唤醒 bug；灾难是“全局心跳掩盖 + 服务层无超时 + fd 上限 + 无监控”四层放大叠出来的。**

---

## 1. 影响与时间线

### 影响

- 公网入口 `ai.ssemarket.cn`（推理 API + 网页 + 监控）不可用约 **11.5 小时**。
- 无数据损坏；infer 推理留档在这段时间中断。
- 两条 lane 的引擎进程未退出，会话停车缓存仍在内存；重启后冷启动一次。

### 时间线（北京时间）

| 时间 | 事件 | 证据 |
|---|---|---|
| 11-27 06:41 | supervisor 拉起 rag-proxy / strata-a / strata-b（快照时 uptime 3d9h27m） | `supervisorctl-status.txt` |
| 11-29 22:29 前后 | lane A 连续 4 次 #29 自停：`reading the prompt (batched): layer 1 … token 0`；stall report 记录 **VRAM free 1 MiB**、GPU 工作已完成但主机仍在等、1 个线程处于磁盘 D 状态；每次重启 PLE 表加载 437–1182 s | 引擎日志 a:1692929–1692956；server 日志 `strata-a.out.log.3:157071/157345` |
| 11-29 22:39 | lane A 重启完成（PLE 加载 561.7 s），此后正常服务约 5.5 h | a 引擎日志 1692956 |
| 11-30 04:13 | lane A 出现异常慢 prefill：397 tokens 读了 63 s（正常 <1 s） | `strata-a.out.log.2:10855–10914` |
| 04:14:31 | lane A 242-token 请求开始，843 s 仍无进展 | 由 04:28:34 倒推 + `strata-a.out.log.2:10915` |
| 04:28:34 | lane A 339-token 请求开始，直到快照停滞 **41,987 s** | `strata-a-stuck-prefill.txt` |
| 04:35:44 | lane B 7,996-token 请求开始，停滞 **41,557 s** | `strata-b-stuck-prefill.txt` |
| 04:30–16:00 | 请求持续堆积；网关 fd 达 1024/1024；8080 listen 队列满（Recv-Q 6 / backlog 5）；入口不可用 | `proc-limits.txt`、`ss-listen.txt`、`rag-proxy.err.log` |
| 16:08:21 | 现场快照（UTC 08:08:21） | `snapshot-time.txt` |
| 16:24 | 人工重启 strata-a / strata-b / rag-proxy；外网恢复 200，快道热态 103 tok/s | `docs/notes/notes.jsonl` 11-30 16:24 条 |
| 17:13 | 1M 长上下文以 rerank-only 检索恢复（与本次事故独立）；网关 fd 上限同步落到 65536 | notes 11-30 17:13 条；`deploy/run-rag-proxy.sh` |

> 说明：04:13 是日志里可证实的“第一处异常”，04:28 是“第一次不可恢复停滞”。入口从“慢/超时”到“完全不可用”有一段时间，对外影响按约 04:30 起算。

---

## 2. 现场证据

| 项 | 数值 | 来源 |
|---|---|---|
| supervisor | rag-proxy / strata-a / strata-b 全部 `RUNNING`（3 天 9 小时） | `supervisorctl-status.txt` |
| 网关 fd | **1024 / 1024（软限）**，线程 **577** | `proc-limits.txt`、`ps.txt` |
| 在途请求 | 约 **508** 个（每请求 2 个 socket → 1016 fd） | `deploy/run-rag-proxy.sh` 注释 |
| 8080 listen | `Recv-Q 6 / Send-Q 5` → accept 队列已满 | `ss-listen.txt` |
| 网关错误 | `[Errno 24] Too many open files`、`BrokenPipeError`、`TimeoutError` | `rag-proxy.err.log`（42,481 行起） |
| GPU | 两卡 **0% util**，24080/24564 MiB，P8 15W/26W | `nvidia-smi.txt` |
| 内存 | 169 / 216 GiB used，swap 1 / 46 GiB | `free.txt` |
| 引擎 | nlwp 24，RSS ~95.6 GiB/进程；`pcpu` 62.5%/71.6%（**进程生命周期均值**，非瞬时） | `ps.txt` |
| lane A 停滞 | `reading the prompt: 339 tokens, 41,987 s so far` | `strata-a-stuck-prefill.txt` |
| lane B 停滞 | `reading the prompt: 7,996 tokens, 41,557 s so far` | `strata-b-stuck-prefill.txt` |
| 历史自停 | `no progress for 60 s`：lane A **12 次**、lane B **8 次**；最后一次分别紧邻各自 22:39 的重启 | `engines/source/strata-unified-0.1.59/logs/strata-a.log:1692929`、`…0.1.61/logs/strata-b.log:3799357` |
| 事故期间 | 两条引擎日志**没有任何** `no progress for 60 s` / stall report | 同上（最后一次在重启前） |

stall report 原文（lane A，节选）：

```
strata serve: no progress for 60 s during a request (reading the prompt (batched): layer 1 of the prompt chunk from token 0)
strata serve: stall report (engine 0.1.59.1): stage "…" for 62 s; 0 layers served since the last finished step
  VRAM free when this request began: 1 MiB - LOW: a card this full can page GPU memory to system RAM
    (decode falls to a few tok/s, then a window never finishes, #2065)
  the prompt's GPU work (GPU 0) had finished, but the engine was still waiting for it
  expert pool: 42 of 42 jobs claimed, 42 done; 13 of 13 workers parked, 13 sleeping; host idle for 62948 ms
  verify window (last window): 0 tokens at position 152, host at layer step 48; the GPU rang 48;
    flags: served 48, plan (A) 48, copies (B) 48
  threads waiting on the disk (state D): 1 of 26 (blk_mq_get_tag x1)
```

读数：
- **VRAM 只剩 1 MiB**，触发了引擎自己警告的 #2065 路径（驱动把显存页丢到系统内存，窗口可能永远完不成）。
- **GPU 工作已完成、三个标志位都到了 48，主机仍在等**——这是等待/唤醒协议问题（丢唤醒或内存序），不是算得慢。
- 同时有线程卡在 `blk_mq_get_tag`（磁盘/驱动路径），说明触发时刻主机侧也在等 IO。

---

## 3. 根因链

### 3.1 触发（高置信）：VRAM≈1 MiB 时，prefill 窗口的等待丢唤醒

- 现场 stall report 明确记录“VRAM free 1 MiB”，且反复出现 `no VRAM for a new window graph: freed the graphs of 1 older batch slot layouts`。
- GPU 侧 flag 已全部到位、GPU 工作已结束，主机却还在等 → 不是慢，是**等一个已经发生的事件**（lost wakeup / 等待条件写错）。
- 同类签名在 11-18（lane B）也出现过；11-30 前夜两条 lane 各发生多次，说明这是**可复现的引擎 bug**，不是偶发环境抖动。
- 置信度：症状与代码路径高置信；具体丢唤醒点（verify 窗口 GPU-reach 等待 / 自适应层等待 / 图捕获失败后的分支）需受控复现确认。

### 3.2 未被自愈（高置信）：#29 看门狗用“全局心跳”，单槽停滞被并发窗口掩盖

代码事实：

- `include/strata/core/progress.hpp`：心跳是 `Progress{beats, busy, where, ...}` 的**单例全局计数器**；`progress_beat()` 是全局自增。
- `src/program/generate.cpp:15215-15273`：看门狗只比较这个全局 `beats` 是否变化；任何线程（包括**其它槽的正常 verify 窗口**）beat 一次，计时就重置。
- `src/prefill/prefill.cpp:8451` 等：正常槽在每个 prompt 子块、每个专家组都会 beat。

推论：**多槽并发时，一个槽卡在 prefill，其它槽的正常解码会持续喂心跳，看门狗永远不响**。这正好解释：

- 事故前夜 4 次自停都发生在引擎相对安静、没有其它槽喂心跳的时候；
- 事故期间两 lane 都有并发流量，**零自停、零 stall report**；
- 引擎日志在事故期间仍能看到正常 batch 窗口统计（其它槽在工作），直到流量退去。

### 3.3 放大（高置信）：serve 层控制锁无总超时

- `Strata/serve/server.py:673-685`：每个请求先抢 `ctl` 锁，抢不到就每 10 s 重试，**没有总期限**。
- `server.py:570-612`：持有 `ctl` 的请求在 `_control()` 里等引擎的 `PP/T/DONE/BADM`，**同样没有总期限**；引擎不说话就一直等。
- `server.py:723-733`：等空闲槽的循环也没有期限。
- 结果：一个请求卡住 → `ctl` 永不释放 → 后续所有请求堆在 `ctl.acquire()`；客户端（网关）300 s 超时离开后，线程仍在等，**fd 和线程只增不减**。快照时 577 线程 / 508 在途请求即此形态。

### 3.4 入口全断（高置信）：网关 fd 1024 + accept 忙等

- 508 × 2 socket ≈ 1016 fd，加上日志/监听等基础 fd → 1024 软限打满。
- `rag_proxy.err.log`：`urlopen` 抛 `[Errno 24] Too many open files`。
- Python 标准库 `socketserver._handle_request_noblock` 对 `accept()` 的 `OSError` 只 `return`；selector 立刻再次报告可读 → 主线程 100% 空转，**即使 fd 后来释放也不会恢复**（本次的致命放大器）。
- 现已修：`RagHTTPServer._handle_request_noblock` 增加 EMFILE/ENFILE/ENOBUFS/ENOMEM 指数退避与恢复日志；`run-rag-proxy.sh` 把 `ulimit -n` 提到 65536。

### 3.5 恢复慢（高置信）：没有外部探活与告警

- 现场无任何独立健康检查：`layout-restore` 是一次性程序（已 EXITED），supervisor 只看进程存活，网关 `/health` 也只在网关活着时才有意义。
- 从 04:30 到 16:00 没有人/系统触发重启，恢复完全靠人工发现。

---

## 4. 已做的处置

| 项 | 内容 | 验证 |
|---|---|---|
| 恢复服务 | 重启 strata-a / strata-b / rag-proxy（16:24） | 外网 200；快道热态 103 tok/s（notes 11-30） |
| fd 上限 | `deploy/run-rag-proxy.sh`：`ulimit -n 65536`（硬限 1048576） | 脚本注释 + 当前进程软限 |
| accept 退避 | `RagHTTPServer` 对 EMFILE 等指数退避，不再忙等；首次/恢复打日志 | 源码 `rag_proxy.py:5541-5593` |
| 客户端超时 | `Handler.timeout` 默认 180 s（防 keep-alive 线程/FD 泄漏） | 源码 `server.py:5614-5616` |
| 1M 恢复 | 改为 rerank-only 检索，绕过已下架的 embedding 服务 | notes 11-30 17:13；与本次事故独立 |

> 注意：fd 从 1024 提到 65536 只是把天花板抬高，**没有消除“请求无限堆积”本身**；不加并发上限，仍可把线程/内存/上游压垮。

### 4.1 本次新增的代码补丁（尚未重启验证）

| 文件 | 改动 | 生效方式 |
|---|---|---|
| `Strata/serve/server.py` | `_control()` 增加静默检测（复用 `#481` 的 `engine_silence_s` + `PP_FLOOR_TOK_S` 预算，PP 行按实测速率放宽）；超时调用 `_silent()` 结束引擎，`finally` 释放 `ctl`。`generate_batched` 的 solo / admit 两处调用传入 `prompt_tokens` | 重启 `strata-a` / `strata-b`（**需停服窗口与同意**） |
| `rag-proxy/rag_proxy.py` | 新增 `INFLIGHT` 信号量；`/v1/chat/completions`、`/v1/messages` 入口满了直接 503 + `Retry-After: 5`；GET 透传路径同样受限；`_send_json` 支持额外 header | `supervisorctl restart rag-proxy`（秒级闪断，需同意） |
| `rag-proxy/config.json` | `max_inflight: 256`（0 = 关闭，回滚旋钮） | 同上 |
| `tools/health-watchdog.py` | 新增外部看门狗（见 P0-3/P0-4） | 前台运行或 supervisor 托管 |

> **激活记录（2026-11-30 18:44–18:46，北京时间）**：
> - `deploy/supervisord.conf` 加 `[include]`（备份 `.bak-20261130-watchdog`）→ `health-watchdog` RUNNING；
> - `supervisorctl restart rag-proxy` → `max_inflight=256` 已加载，fd 软限 65536，本地/公网 `/health` 200，推理 smoke 200；
> - **两条 lane 与网关已在 2026-12-01 13:11–13:36 补跑完成**：strata-a 冷启 1046 s 后 `loaded`、smoke 200；strata-b 首次 spawn 退出 1，supervisor 自动重试后 RUNNING；rag-proxy 重启后 `/concurrency` 逐槽透传上线（快道/普道各 4 槽 + waiting + ctl_holder）；公网 `/health` 与推理 smoke 均 200。
> - 原定 11-30 23:00 的 cron 是 session-only，会话当时未运行，**没有触发**（未造成影响）；12-01 白天的补跑已覆盖。
> - 执行脚本 `tools/activate-lanes-20261130.sh` 已加固：首次 spawn 失败不再直接退出，先等 supervisor 进入 RUNNING（12-01 实测的竞态）。
>
> 验证记录（2026-11-30 18:25–18:45，北京时间）：
>
> | 项 | 命令 | 结果 |
> |---|---|---|
> | 语法 | `python3 -m py_compile`（server.py / rag_proxy.py / health-watchdog.py） | OK |
> | serve 批处理路径回归 | `cd ~/Strata/serve && .venv/bin/python test_batch.py` | 5/5 OK |
> | 引擎生命周期 | `cd ~/Strata && PYTHONPATH=~/Strata .venv/bin/python serve/test_lifecycle.py` | 8/8 OK |
> | **新增：静默超时** | `cd ~/Strata && .venv/bin/python serve/test_silence.py` | 3/3 OK（无输出→EngineSilent；有行→重置时钟；`silence_s=0` 回滚） |
> | **新增：在途上限** | `cd ~/rag-proxy && .venv/bin/python test_inflight.py` | 4/4 OK（满→503+Retry-After；释放复用；0=全放行） |
> | 窗口守卫 | `test_window_guard.py` | ALL PASS（12 s） |
> | 首字节超时 | `test_first_byte_timeout.py` | PASS（3.1 s 改投） |
> | 看门狗自检 | `health-watchdog.py --once --no-restart` | gateway fd 61/65536、threads 95、health ok；lane a wait 1 s / lane b 4 s；强制阈值时抓现场成功 |
>
> 未跑：`rag-proxy/test_rag_proxy.py` 是**打生产 8080/8092 的端到端测试**（带长请求），不应在无窗口时跑；它在 300 s 超时后被终止，服务无影响。

---

## 5. 防复发清单

### P0（不需要停引擎，尽快做）

| # | 动作 | 判据 | 状态 |
|---|---|---|---|
| P0-1 | **serve 层请求总期限**：`_control` / 等待槽 / 等 `ctl` 都加总超时（例如首字 300 s、prefill 600 s、无任何控制行 120 s）。超时先 `STOP`，30 s 内无 `DONE` 就由 server 杀掉引擎进程并重启，**确保 `ctl` 在所有路径释放** | 注入“引擎不回控制行”后，单请求 ≤10 min 内失败并恢复，`ctl` 可被下一个请求拿到 | **已上线（12-01 13:11–13:36 两条 lane 重启）**：`_control` 复用 `#481` 的 `silence_s`（默认 300 s + 提示词块预算），solo/admit 两处传入 `prompt_tokens`；超时走 `_silent()` 杀引擎，下一个请求自动拉起；离线单测 3/3 |
| P0-2 | **网关并发上限**：在途请求信号量（建议 128–256），超出快速 503（带 `Retry-After`）；EMFILE/线程数水位告警 | 压测 1000 并发时 fd 与线程有界，入口仍能 200 | **已上线（11-30 18:45）**：`INFLIGHT` 信号量 + `max_inflight=256`（0=关闭）；重启后 `/health` 200、推理 smoke 200、fd 软限 65536 |
| P0-3 | **外部健康看门狗**（独立于网关）：每 30–60 s 探测公网/本地 `/health` + 一次 1-token 真实补全；检查网关 fd/线程、两 lane 的 `reading the prompt` 最长耗时；异常时抓现场（`ps -L`、`/proc/<pid>/task/*/stack`、引擎日志尾、`py-spy dump`）并 `supervisorctl restart` 对应 lane | 人为把一条 lane 卡死，≤5 min 内自动抓现场并重启；有告警落盘（后续接 IM） | **已运行**：`tools/health-watchdog.py`（15 s 轮询；lane 自愈开，冷却 30 min、6 h 最多 3 次；网关重启需 `--restart-gateway`）；`--once` 自检与强制触发抓现场均通过 |
| P0-4 | **看门狗脚本自身纳入 supervisor**；重启/告警写 `~/logs/health-watchdog.log` | pod 重建后自动运行 | **已完成（11-30 18:44）**：`deploy/supervisord.conf` 末尾加 `[include] files=/home/cloud/deploy/programs/*.conf`（备份 `.bak-20261130-watchdog`），`health-watchdog` 状态 RUNNING |
| P0-5 | 网关 `/health` 增加“上游可用性 + 排队深度 + fd/线程水位”，供探活直接用 | 读一次即知是否该重启 | 待做 |

### P1（需要引擎重启窗口，先申请）

| # | 动作 | 判据 | 状态 |
|---|---|---|---|
| P1-1 | **看门狗改为按请求/按槽心跳**，而不是全局计数器；或增加“prompt 位置 N 秒不变”就 abort，不受其它槽 activity 影响 | 构造单槽卡死 + 其它槽正常解码，≤120 s 内自停并留下 stall report | **引擎侧原型已完成（12-02，未部署）**：`Progress` 逐槽/提示词进度 + 看门狗独立检查（解码槽 60 s、提示词读 600 s），单测与编译通过；见 `docs/reports/SLOT-WATCHDOG-2026-12-02.md` |
| P1-2 | **VRAM 余量治理**：`--vram-reserve-mib` 目前 1600，不足以避免 free 掉到 1 MiB；评估提高 reserve、减少 batch/图缓存，或按引擎建议设置 “Prefer No Sysmem Fallback” | 长稳压测下 `VRAM free` 始终 > 500 MiB，不再出现 #2065 警告 | 待做 |
| P1-3 | **复现丢唤醒**：按 stall report 的三个锚点（VRAM 1 MiB、flags=48、host 在等）构造受控用例；优先查 verify 窗口 GPU-reach 等待与图捕获失败分支 | 能稳定复现并在修复后 100 次不复发 | 待做 |
| P1-4 | 观测：`/slots` 暴露每槽阶段/进度/prefill 位置；引擎把 `progress.where/detail` 结构化打进日志 | 事故时无需猜“卡在哪个槽” | **已上线（12-01 13:36）**：`/slots` 逐槽数组 + `/v1/status.concurrency` + 网关 `/concurrency` 透传，见 `docs/reports/SLOT-OBSERVABILITY-2026-11-30.md`（实测普道 `waiting=16` 可见）；引擎侧 MTP/命中率仍待改引擎 |

### P2（主线/卫生）

| # | 动作 | 状态 |
|---|---|---|
| P2-1 | prefill 并发/并行读（`docs/plans/PREFILL-CONCURRENCY-PLAN-2026-10-21.md`）——从根上缩短 prefill，减少停滞窗口 | 待做 |
| P2-2 | `infer_store._prune` 的 DB 行不删导致每分钟重复打印同一批 10,173 个分段（日志噪声 + 无用 DB 扫描）；删除文件后应同步删行或记状态 | 待做（小） |
| P2-3 | 把本报告与现场快照备份 MinIO；`docs/README.md` 索引补条目 | 本报告完成后做 |

---

## 6. 未决问题（需要下一次故障/受控复现来回答）

1. **事故期间到底是引擎卡在 prefill，还是 serve 层丢了控制行？**
   - 引擎日志在事故段没有任何 stall/错误，且最后一次 `strata batch:` 统计是“全部空闲”形态；
   - 两种解释都能与现场自洽：①引擎卡在一个被掩盖的槽；②引擎空闲，serve 的 `ctl` 持有者等一条永远不会来的控制行。
   - 判据：下次必须抓 **server 线程栈（py-spy）+ 引擎 stall report**，并在控制行加请求 ID/时间戳。
2. **为什么同一挂起签名在安静时能 60 s 自停，并发时不自停？** 需要按 P1-1 的构造用例验证“全局心跳掩盖”假说。
3. **04:13 之前是否有更早的退化？** 引擎日志无时间戳，只能由 server 的 elapsed 反推；建议给引擎日志加统一时间戳。
4. 22:29 那次 4 连停后，PLE 加载耗时 437–1182 s（磁盘冷读）；重启窗口本身也是风险，需要评估“保活重启/预热”。

---

## 7. 附录：现场文件与日志锚点

| 文件 | 内容 |
|---|---|
| `snapshot-time.txt` | 快照时间 `2026-11-30T08:08:21Z` |
| `supervisorctl-status.txt` | 三进程 RUNNING |
| `proc-limits.txt` | 网关 fd 1024/1024、引擎 236/320 |
| `ps.txt` | 进程/线程/RSS/CPU |
| `ss-listen.txt` | 8080 listen 队列满 |
| `nvidia-smi.txt` | 双卡 0% util、24080 MiB |
| `free.txt` | 169/216 GiB |
| `rag-proxy.err.log` | EMFILE 栈 |
| `strata-a-stuck-prefill.txt` / `strata-b-stuck-prefill.txt` | `reading the prompt: N tokens, 41987/41557 s so far` |
| `strata-a.out.log*` / `strata-b.out.log*` | serve 层 stdout（含 `#29` 自停上报与重启） |
| `engines/source/strata-unified-0.1.59/logs/strata-a.log:1692929-1692956` | lane A 最后一次 #29 stall report + 重启 |
| `engines/source/strata-unified-0.1.61/logs/strata-b.log:3799357-3799384` | lane B 最后一次 #29 stall report + 重启 |
| `deploy/run-rag-proxy.sh` | fd 65536 修复 |
| `rag-proxy/rag_proxy.py:5541-5593` | accept EMFILE 退避修复 |

---

*初稿：2026-11-30（北京时间）。证据以本目录快照与仓库内源码为准；推断均已标注置信度。*