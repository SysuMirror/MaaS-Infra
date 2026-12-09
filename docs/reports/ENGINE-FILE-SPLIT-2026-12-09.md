# 引擎文件拆分 / 模块解耦（一个文件夹 = 一个模块）—— 完成报告（2026-12-09）

> 目标（用户澄清）：**把大文件拆成小文件，耦合的模块拆分；默认一个文件夹为一个模块。**
> 约束不变：行为不变、只搬代码、每步编译绿、绝不上线。北京时间 2026-12-09 10:47 完成。
> 前序报告：`ENGINE-DECOUPLE-2026-12-09.md`（分支合并 + 服务层入库 + 首轮解耦）。

---

## 1. 结果总览

| 文件 | 拆分前 | 拆分后 | 变化 |
|---|---|---|---|
| `src/program/generate.cpp` | 24,122 行 | **21,066 行** | −3,056（−12.7%） |
| `src/core/layer.cpp` | 2,263 行 | **1,297 行** | −966（−42.7%） |

**16 个模块文件夹、20 个小 cpp 文件（合计 3,398 行，平均 ~170 行/文件）**，每个文件夹一个模块、
一个模块头文件（`include/strata/<area>/<module>.hpp`）。引擎仓库 e393e3b 之上 **11 个提交**，每步编译绿。

## 2. 模块清单（文件夹 = 模块）

| 模块文件夹 | 内容 | 来源 |
|---|---|---|
| `src/program/options/` | usage.cpp（--help + lookup_size_mask）、parse.cpp（token 解析/draft 源）；头文件含 Options 结构体 | generate.cpp 811 行 |
| `src/program/serve_env/` | env 开关读取、ckpt pool env、pin_blobs 页锁工具、rss_probe、adapt_copy_h2d、Clock、SwapHome + resident 拷贝回模板、spill_discrete_gpu | generate.cpp ~370 行 |
| `src/platform/kfdq_exit/` | KFD-quiet 信号退出命名空间（g_stop/g_pipe/handler/install） | generate.cpp 76 行 |
| `src/program/expert_drive/` | Drive/SuperstepDrive/SplitDrive CPU 专家池适配器 + superstep/external-rows 接缝（g_superstep/g_external_rows 以 extern 导出） | generate.cpp ~206 行 |
| `src/program/serve_telemetry/` | RAM/VRAM/磁盘读数、MemSample/PlDiag、stall_stacks(Windows)+stall_report、UMA 探针、mem_mark；请求遥测全局 extern 导出 | generate.cpp 488 行 |
| `src/program/adapt_policy/` | 自适应层 env 开关 + draft_costs_key | generate.cpp 99 行 |
| `src/program/residency_check/` | res_check/res_patch_pairs/print_startup_gpu_report/res_pairs_alloc | generate.cpp ~96 行 |
| `src/program/job_thread/` | JobThread（--adapt-async 后台作业线程，头文件内联） | generate.cpp 79 行 |
| `src/program/control_vectors/` | load_control_vectors（cvec GGUF 路径） | generate.cpp 86 行 |
| `src/program/pcie_auto/` | PCIe 自动拆分门、平台默认、H2D 探测、pool-affinity 测量、share 规则 + PcieAuto | generate.cpp ~300 行 |
| `src/program/nibble_cache/` | STRATA_EXPERT_NIBBLE 槽位尺寸、NibbleCache（两种构建变体）、拒绝文本 | generate.cpp ~290 行 |
| `src/program/preflight/` | hw_prime.cpp（PLE 探测 + HIP 队列 priming）、gated_draft.cpp（SPEC_PROB 门控）、fatal_exit.cpp（致命 GPU 错误退出 + 注入钩子） | generate.cpp 213 行 |
| `src/program/conv_checkpoint/` | checkpoint.cpp（save/restore/fnv1a/conv_state_sizes）；头文件含 CheckpointPool/ParkPoolsBudget/StageThreads | 首轮解耦归位 |
| `src/core/kv_host_pool/` | paged host 池 + ensure/free（含 paged 5 修）+ prefix-share S2 | 首轮解耦归位 |
| `src/core/kv_share/` | SharedKV byte-delta 共享 + paged gather/scatter/dump 快照助手 | layer.cpp 214 行 |
| `src/core/qsa_state/` | QsaState 生命周期：KV plan、elastic VMM 池、state bytes/init；align_up16/Cursor 导出 | layer.cpp 433 行 |

## 3. 方法（保证行为不变）

1. **程序化按内容标记抽取**：python 脚本按函数/注释标记定位区域，逐字搬入新文件（杜绝手抄转录错误）。
2. **逐字校验**：每步比对 `git diff` 删除行 ⊆ 新单元文本；差异只允许「static 移除（链接性）」「默认参数移到声明」「全局→getter 改名」三类，逐一列出核实。
3. **调用点零改动**：导出名以 `using strata::program::X;` 在原定义位置引入（可见性范围不变）；全局以 extern 导出，engine_main 代码字节不动。
4. **每步一编译**：`ninja strata` exit 0 才提交；编译暴露的问题（缺 include、藏函数、条件块截断）当步修复。
5. **metal/sycl 构建列表同步对等**（新模块文件同样列入）。

**编译发现并修复的问题**（全部当步解决，无回退）：
- options.hpp 缺 coupled_draft.hpp / kernels/cpu/pool.hpp（Options 成员默认值/类型）
- serve_env 漏声明 ckpt_pool_ready_env / ckpt_pool_cap_env / park_segpool_env_mib（藏在注释块间）
- kfdq_exit 缺 fcntl.h（O_CLOEXEC）/ thread_name.hpp；pipe_dbg_env static 冲突
- expert_drive 缺 verify.hpp（PoolMultiFn）
- serve_telemetry 缺 <filesystem>/<fstream>；residency_check 缺 <unistd.h>/<atomic>
- nibble_cache 缺 expert_cache.hpp + nib 命名空间别名
- preflight 的 prime_hw_queues 有 `#if HIP/#else 桩/#endif` 包装，首次抽取截断 → 从 HEAD 取完整条件块重建
- qsa_state：qsa_state_zero 漏网 g_pools 引用 → 新增明确访问器 `qsa_elastic_mapped_slots()`；9 处 KV 格式全局直读改为 getter（新增 `qsa_kv_int8_rotate()`）；缺 <filesystem>/<sys/mman.h>/rope/mrope 头

## 4. 明确不拆的部分（及理由）

- **`engine_main`（~20,400 行）**：generate.cpp 剩余主体是**一个函数**，内部是深嵌套 lambda
  （run/run_conc/co_run/batch admit 等），捕获 bs/bslot_ss/sp/o/stages 等大量局部状态。抽走必须把捕获
  改显式参数 = **语义重写**，违背「只搬代码、行为不变」约束。它需要一次**带行为测试的专项重构**
  （隔离 lane 算术 parity + needle + 并发压测背书），不属于本次机械拆分范围。
- **engine_main 内的局部 struct（BSlot/PGroup/CoReq 等）**：评估过可机械外移，但单个收益 ≤70 行、
  且存在同名局部类型（PreLaunchOff 出现两次）与作用域查找风险，收益/风险比不划算，保留原位。
- **layer.cpp 剩余 1,297 行**：层数学（block_layer_pre/post）+ 层缓冲尺寸 + resolve + 逐阶段计时，
  是内聚的「层执行」单元，不再强拆。

## 5. §7 接口契约复核（拆分后锚点）

| # | 契约 | 锚点 |
|---|---|---|
| 1 | admit 处每 slot 每 stage QsaState | generate.cpp:4571 `bslot_ss[k][slot]->qsa_states[...]` ✓ |
| 2 | 读入口 tokens+n+q0 | generate.cpp:16381 `sp.run(ids.data()+q, r-q, q, e)`（显式形状）✓ |
| 3 | 读块封口 (b,tokens) | kv_stream.cu:176 host-mirror 写块 + layer.cpp:639 resolve ensure ✓ |
| 4 | 会话末 tokens | ConversationCheckpoint.ids（conversation_snapshot.hpp:117）✓ |
| 5 | 池 ref/free_list 语义 | kv_host_pool 模块逐字保留 ✓ |
| 6 | append 拿 host_block[b] | kv_stream.cu:176 ✓ |

S2 borrow/register/release 正式声明在 `include/strata/core/kv_host_pool.hpp:71-75`，S3 可直接接线。

## 6. 编译与验证

- 11 个提交每步 `ninja strata` **exit 0**；终态 `ninja: no work to do` **FINAL_EXIT=0**
- strata 二进制 130,754,832 B（inode 342360592）
- S1 `prefix_share_test` 独立编译运行 **ALL OK（18 项）**（拆分前后各跑一次）
- GPU 单测未跑：当时 `level.gpu/gpu_mem == high`，按降级手册不与生产抢卡

## 7. 生产未动证据

- strata PID **1692819** 连续运行 **12h51m** 未重启，`/proc/exe → strata (deleted)` = 跑旧 inode；
  serve(1692777)/vision(1692789)/rag_proxy(1692967) 启动时间均未变。
- 未执行任何 supervisorctl / kill / profile 修改。

## 8. 回退点

- 引擎 git：基线 `e393e3b`；11 个拆分提交各自可 revert；整体回退 `git checkout e393e3b -- src include cmake metal sycl`。
- 源码保险副本：`~/archive/engine-decouple-backup-20261209/`（首轮解耦前）。
- 服务仓库：报告提交前 HEAD 可查；profiles 备份 `~/archive/profiles-backup-20261209/`。

## 9. 下一步建议

1. **S3 APC 接线**（按 PREFIX-CACHE-IMPLEMENTATION-PLAN §5）：接口面已就绪。
2. **engine_main 专项重构**（若要进一步拆小）：先补批槽级可观测性与隔离 lane 行为测试，再按
   「admit 编排 / 读路径 / 解码窗口 / 请求生命周期」四个边界逐步显式化捕获——那是另一个带验证矩阵的任务。