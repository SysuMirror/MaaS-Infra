# 交给「解耦 Agent」的提示词（复制给新会话用）

> 目标：先合并分支**保留全部功能**，再做**模块解耦**，**一直跑直到引擎成功编译**；**全程不上线、不碰生产**。
> 你（新 agent）拥有这台 Pod 的全部代码上下文；以下是你必须遵守与完成的事。

---

## 0. 背景（30 秒）
- 这是团队实训项目：在一个固定 GPU 容器（2× RTX 4090D 24G）上提供对外多用户并发、1M 上下文的推理服务。
- **引擎代码**在 `/home/cloud/engines/work/qwen4-bf16-20261204`（独立 git 仓库，Strata 的 SSE fork）。
- **服务层**（网关 / serve / 前端）在 `/home/cloud`（另一个仓库，分支 master）。
- 生产在跑：supervisor `strata-a` → 引擎 `:8093`（paged、1M、多模态、`--prefill auto`），网关 `rag-proxy :8080` → 公网 `https://ai.ssemarket.cn`。**生产是活的，外部用户在用的。**

## 1. 硬约束（违反即失败）
1. **绝不上线 / 不碰生产**：
   - **不要** `supervisorctl restart/start/stop` 任何程序（strata-a / rag-proxy / health-watchdog 等）。
   - **不要** kill 任何生产进程，**不要**改 `deploy/engines/profiles/**` 里**运行中**的配置。
   - **不要**动别的 claude 会话/进程。
   - 编译产物替换磁盘二进制是安全的（生产进程跑旧 inode，不受影响），但**不要重启让它加载**。
2. **只在必要时改代码**；每次改动后**增量编译**保持绿。
3. **保留全部现有功能**（合并分支时尤其）。
4. 结论要带**证据**（命令输出、编译日志）。

## 2. 第一步：合并分支，保留全部功能（先做，别先解耦）
引擎仓库 `/home/cloud/engines/work/qwen4-bf16-20261204` 的 4 个分支是**线性链，一个套一个**：
```
master (b44d674 baseline)
  └─ feat/qwen4-bf16 (d262dc7)                 +1  Qwen4 并发/MTP/RoPE
       └─ feat/sharedkv-radix (7189d22)        +15 SharedKV/paged 后端/paged 诊断修复
            └─ feat/layer-split-concurrent-admit (e393e3b) +4  ← 当前 HEAD，最全
```
- **唯一目标基线 = `feat/layer-split-concurrent-admit`**（它包含全部 20 个提交）。
- **关键坑（务必核对）**：**paged 生产 5 修在提交 `b694d61`，只存在于 `feat/layer-split-concurrent-admit`**；`feat/sharedkv-radix`、`feat/qwen4-bf16`、`master` **都没有**。这 5 修是 paged 生产正确性的根因修复（准入 kv_copy 恒等自拷贝经表、move 补 at 偏移、batch_step 补 ensure、pump 跨 stage OnDevice、ensure/free 按表所属设备阻塞 H2D）。**若合并时丢它们 → 生产 paged 串块回归**。
- 正确做法：
  1. 确认线性关系：`git merge-base --is-ancestor master feat/layer-split-concurrent-admit` 等应全 ✓。
  2. 校验 `feat/layer-split-concurrent-admit` 含全部：`git log --oneline master..feat/layer-split-concurrent-admit | wc -l` 应为 20；`git log --all --oneline | grep -i paged` 确认 12-08 的 paged 修（b694d61）在 tip 祖先里。
  3. **不要**把其它分支的树反向 checkout/覆盖到 tip。
  4. 若有其它未纳入的分支/工作树/远端提交，先 `git log --all` 审一遍，把有用提交 cherry-pick 到 tip，别丢。
  5. 合并思路：让所有分支都指向/合入 `feat/layer-split-concurrent-admit`（fast-forward 或 merge），最终**单一完整基线**。
  6. 合并后**能编译**（见 §5 的编译命令）。
- 自动化校验：`grep -n "OnDevice\|kv_copy\|FREE_IDLE" src/program/generate.cpp src/core/conversation_snapshot.cpp` 应能看到 paged 5 修的代码；`git log --oneline --all | grep -i "prefix-share"` 应看到 S1/S2（6625067/e393e3b，opt-in 未接线）。

## 3. 第一步半：先把「已部署但未提交」的改动提交（防丢）
服务仓库 `/home/cloud`（master）当前有 **~50 个修改 + ~330 个未跟踪**，很多**生产在用但没提交**：
- `Strata/serve/server.py`（sched 计时日志 / Vision 重试 / 卡死修复）
- `rag-proxy/infer_store.py`（`_prune` 行泄漏修复）
- **`tools/health-watchdog.py`（整个文件是未跟踪 `??`，从没进过 git）**
- 前端 `Strata/serve/webapp/**`、`Strata/serve/web/**`、`rag-proxy/**` …
- 解耦会动这些目录，**先 `git add` 提交**（分合理批次），避免解耦/切换时丢失。
- `deploy/engines/profiles/**` 是 **gitignore**（含 api_key）；git 带不走 → 单独 `cp -a` 备份到 `~/archive/`。

## 4. 第二步：模块解耦（行为不变的重构）
- **目标**：降低引擎内部耦合，让后续「paged 块级前缀共享 S3」能干净接入；**运行行为必须完全不变**（除非用户另有明确说明）。
- **必须保住这些接口（`docs/plans/PREFIX-CACHE-IMPLEMENTATION-PLAN-2026-12-08.md` §7）**，解耦改名/改签名要保留等价能力：
  1. admit 处能拿到**每 slot 每 stage 的 `QsaState`** 句柄；
  2. 新 prompt 读入口能拿到 **tokens 指针 + 总长 n + 能设读起点 q0**（不是强制从 0 读；推荐把「读后缀」做成显式参数）；
  3. 读块 b 完成时有**封口回调**能拿到 (b, tokens) 用于登记；
  4. **会话结束能拿到 tokens**；
  5. 池 `g_host_pool.ref` + `free_list` 的 **block 级 refcount 语义不变**；
  6. append 写块的入口能拿到 `host_block[b]`（COW 判断用）。
- 建议的**安全解耦节奏**（每步都编译）：
  1. 先把「paged host 池 + ensure/free + 前缀共享索引」从 `src/core/layer.cpp` 抽成独立单元（它已经相对内聚，含 `HostBlockPool`、`qsa_kv_paged_*`、`prefix_share.hpp` 的 `qsa_kv_prefix_*`）。
  2. 再把「prefill 调度 / batch admit / checkpoint」从 `src/program/generate.cpp`（~2万行）抽成可调用的调度模块；**不改变调用语义**，只搬代码 + 明确接口。
  3. 每次只动一个内聚边界，先编译绿，再下一步。**不要大爆炸式重写**。
- **编译失败就回退该步**，小步前进；不要为了「解耦好看」改变行为。

## 5. 编译（成功判据）
```bash
cd /home/cloud/engines/work/qwen4-bf16-20261204/build/cuda-compile-q4lite
export PATH=/home/cloud/Strata/.venv/bin:/usr/local/cuda/bin:$PATH
ninja strata          # 退出码 0 且生成 strata 即可
```
- 可选：`ninja`（全量，含测试）/ 跑 CPU 单测（如 `prefix_share_test`）。至少 **`ninja strata` 绿**。
- 兼容基线：`CMAKE_CUDA_ARCHITECTURES=86-real;89-real;89-virtual`（Ada sm_89 原生）。

## 6. 停止条件（一直跑到满足）
- **成功退出**：`feat/layer-split-concurrent-admit` 上所有功能已合并、服务层改动已提交、模块解耦完成，且 **`ninja strata` 退出码 0**。
- 未满足就**继续迭代**（修编译错误→再编），不要停在半路、不要部署。
- 若某步解耦导致无法短期修好 → **回退该步**（`git checkout`/`git revert` 该步），保留上一编译绿的状态，继续别的小步。

## 7. 完成时交付（不要上线）
- 报告：① 合并了哪些分支/提交（确认 b694d61 paged 5 修在 tip）；② 提交了哪些服务层未提交改动；③ 解耦了哪些模块、接口契约是否保住；④ **`ninja strata` 成功日志**；⑤ 回退点/备份路径。
- 记一条工作日志：`~/bin/note --agent "一句话：合并分支(含paged 5修)+解耦X模块+引擎编译绿，未上线"`。
- 重要结论汇总到 `~/docs/notes/agent-qa.md`。
- **再次强调：不要 supervisorctl、不要重启生产、不要改运行中 profile。**

---
## 附：相关文档
- `docs/plans/PREFIX-CACHE-IMPLEMENTATION-PLAN-2026-12-08.md`（S3–S5 完整计划 + §7 接口契约）
- `docs/plans/PREFIX-CACHE-SHARED-BLOCKS-2026-12-08.md`（设计初版）
- `docs/reports/QWEN4-40SERIES-OPT-2026-12-07.md`（TTFT/缓存实测数字）
- memory `qwen4-paged-batch-fix`（paged 5 修与串块史）、`qwen4-35b-deployment`