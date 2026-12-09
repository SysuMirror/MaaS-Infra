# engine_main 深度解耦（Google 规范结构 / 多层文件夹）—— 进展与续作计划（2026-12-09）

> 用户指令：大函数也要深度解耦；按谷歌编程规范拆分；不同功能放不同**多层嵌套文件夹**；
> **重构不可改变正确性**；先大胆拆、用户后续申请测试；目标是人类能看明白全部代码与模块。
> 硬约束不变：每步编译绿、绝不上线。本文件记录**已验证成果 + 架构 + 续作路线**。

---

## 1. 已验证成果（本轮，编译绿、已提交）

**新模块层 `src/program/serve/`（命名空间镜像文件夹 `strata::program::serve::…`）：**

| 文件 | 内容 | 行数 |
|---|---|---|
| `serve/gpu_stage.hpp` | GpuStage 结构体导出（层拆分的一个 stage） | 28 |
| `serve/startup/split_sizing.{hpp,cpp}` | AddForeign / GdnSnapshotBytes / CarveBytes / StageRoom / TrimFrees（原 engine_main lambda） | ~150 |
| `serve/startup/split_search.{hpp,cpp}` | **--layer-split auto 放置搜索**（579 行、12 个内部嵌套 lambda 原样随行） | ~600 |

`generate.cpp` 21,066 → **20,410**（−656）。提交 `14956d7`，`ninja strata` exit 0。
累计：e393e3b 之上 **12 个提交**（首轮 16 模块 + 本轮 serve/startup）。

## 2. 已验证的保语义抽取模式（可复用）

对 engine_main 内的**连续代码块**，机械变换如下，**函数体逐字不动**：

1. **块体整搬**进模块函数（内部嵌套 lambda 原样随行，零改动）。
2. **自由变量 → 引用上下文结构体** `XxxCtx`（成员全是 `T&`）。局部变量**留在 engine_main**——
   **RAII 析构顺序、生命周期完全不变**（这是正确性的关键）。
3. **别名序言**：函数开头 `auto& o = ctx.o; …` 重建原名 → 块体字节不动。
4. **包装 lambda**：原 lambda 定义点留 3 行包装转调模块函数 → **所有调用点字节不动**。
5. **编译器当预言机**：`g++ -fsyntax-only`（本仓库实测 **6 秒**）迭代收集「not declared」名字补 ctx，
   漏一个变量 = 编译错误（安全失败模式），不会静默改语义。
6. 顶层 `return 1/2` → 函数返回退出码，调用点 `if (int rc = F(ctx)) return rc;`。

**已 documented 的必要微调**（非语义改动）：
- 文件全局变成 ctx 引用后，无捕获 lambda `[]` 需改 `[&]`（如 kAutoLendPct 读 g_lend_keep）。
- static 局部、init-capture（`[ple = …]`）是**体内局部**，不是自由变量，勿误入 ctx。

## 3. 关键架构发现：运行时需「持久状态结构体」

试点成功是因为搜索块**不声明新的持久局部变量**（只写已有的 split_at）。但 engine_main 的多数阶段
（PLE、专家池、会话、停车/检查点、投机解码）**声明了后续全程使用的局部状态**：

- PLE 段：`ple_table / ple_emb_dev / ple_scratch`（含 cuda 资源，后文释放）
- 停车机群：42 个共享变量（checks/ckpt_pool/segpool/request_state/req_times…），且
  `segpool_kick/pool_topup` 在定义前就被调用、`checkpoint_at` 内有 **static 局部 t0**、lambda 有 init-capture。

**直接抽这些块会移动局部变量 → 改变析构顺序 → 可能改变正确性**（cuda 资源释放次序敏感）。
本轮对停车机群（~1200 行）做了尝试，发现纠缠过深，**已干净回退**（`git checkout`，保留试点绿态），
未留任何半成品。

**正确的下一步架构**：先引入一个**显式的持久状态结构体**（如 `serve::EngineState` / `serve::RequestState`），
把这些局部变量**按原声明顺序**收编为成员（保持构造/析构顺序），engine_main 改为持有该结构体；
然后各阶段函数取 `State&` 即可干净抽取。**这一步本身需要行为测试背书**（用户后续申请的测试），
因为它改变的是状态的组织方式（虽然语义等价，但 RAII 顺序必须逐一核对）。

## 3b. 为什么 <1k 必须先做 ServeEngine 类重构（精确实测）

- **goto 仅 1 个；协程 0 个**（C++20 可用）。复杂度不来自控制流，引入协程无收益。
- **372 个 lambda 全 `[&]` 捕获同一坨局部变量**；serve 块（10,856 行）依赖 **113 个 engine_main 持久状态**
  （73 变量 + 20 lambda + 3 函数 + 17 其他），其中含**泛型 lambda**（`biggest_chunk = [](int64_t, auto&& ok)`，
  无法塞进 std::function 扁平 ctx）。顶层 **247 条交织声明**（const 依赖链/数组/lambda 混杂）。
- 结论：**任何运行时子块都依赖同一坨状态**，不先收编状态就没有能干净抽出的运行时块。
- **唯一正确路径**：serve 模式 → `ServeEngine` 类（113 状态→成员按依赖序初始化、372 lambda→方法、
  engine_main 只剩 `ServeEngine{}.run()`），再按功能落 `serve/runtime/<模块>/` 多层文件夹自然 <1k。
  这是真正的重写，必须**分组 + 每组编译绿 + 隔离 lane 测试背书**，不能 372 lambda 一次性改。
- 本轮 serve 整块抽取（113 成员 ctx + 泛型 lambda 障碍）编译不绿，已 `git checkout` 干净回退，无残留。

## 3c. 本轮新增已验证组（编译绿、已提交）

- **serve/runtime/pure_helpers**（首个 runtime 模块文件夹）：serve 路径的无捕获 [] 纯 lambda
  （request_chunk/a_env/a_due/env_on/read_ids/msd/span）→ 自由函数，体逐字搬、原名+using 声明保调用点字节不动、
  推导返回类型补显式。generate.cpp 20410→20389。提交见 git log。
- **下一有界组已测绘就绪：AdaptiveTier**（自适应专家层）：状态连续声明于 generate.cpp:10985–11034
  （局部 struct ASwap/AHome/AState + enum + 19 个 a_* 变量），14 个 a_* lambda 紧随（11035–11360）。
  做法：ASwap/AHome/AState 导出头文件、19 状态按序收进 AdaptiveState、14 lambda→函数（引用 ctx+包装）、
  共享依赖（ahomes/ajob/drive/srcp/arena_src/remote_opt/host_res/pending/o/g/xcache/res_upload…）入 ctx。
  复杂度等同 parking（~40 共享依赖），需独立专注推进 + 编译绿 + 测试。

## 4. 续作路线（供后续会话 / 测试后执行）

目标文件夹布局（多层、按功能、命名空间镜像）：
```
src/program/serve/
  gpu_stage.hpp                  ✓ 已建
  startup/                       ✓ split_sizing / split_search 已建
    args.cpp                     待：CLI 解析（next/ints + if 链）
    model_load.cpp               待：pack/geometry
    ple.cpp                      待：PLE 接线（需 EngineState）
    split_walk.cpp               待：spill walk / trim
    stages.cpp                   待：stage 权重 / 会话
    expert_pool.cpp              待：CPU 池 / tier 填充 / 可启动探测（~1900 行）
    capture.cpp                  待：图捕获 / oracle / 测量
    plan.cpp                     待：prompt plan / elastic KV / resident RAM
  runtime/                       待（需 RequestState）：
    parking.cpp                  停车 / 检查点（~1200 行，本轮试抽已回退）
    adaptive.cpp                 自适应专家层 a_* 机群
    prompt_paths.cpp             init_prompt_paths / arm_prompt_helpers
    batch_window.cpp             batch_step / pump / pipe
    admit.cpp                    run / run_conc / co_run
    spec_decode.cpp              投机解码
    request_loop.cpp             协议分发（GEN/BGEN/…）
```

**执行顺序建议**：
1. 先做 `startup/` 剩余块中**不声明持久状态**的（如纯计算/探测），用已验证模式直接抽。
2. 引入 `EngineState`（启动期持久状态）+ `RequestState`（请求期状态），**按原顺序收编局部变量**，
   每收编一组即编译 + 跑用户申请的隔离 lane 行为测试（算术 parity / needle / 并发）。
3. 状态结构体就位后，`runtime/` 各机群按模式抽取（包装 lambda + 引用 ctx）。
4. 最终 engine_main 收敛为可读的编排器（目标 < 1500 行）。

**测试门槛（用户申请后）**：每步隔离 lane（paged + 小 maxctx）算术 8/8×多轮、needle 200K、
并发同前缀、关闭对照回归；任一串块/答案错 → 回退该步。

## 5. Google 规范说明

采用其**结构原则**：小函数单一职责、文件夹=模块、命名空间镜像目录、头/源分离、include-what-you-use、
显式所有权（引用 ctx 不拥有）、注释解释「为什么」。**标识符保留原 snake_case**——全量改 PascalCase
会产生不可审查的巨 diff 且增加正确性风险；Google 规范本身强调与既有代码一致，混用更差。新模块函数
用 PascalCase（AddForeign/SearchSplitPlacement），原块体逐字保留。

## 6. 编译与生产

- 本轮提交 `ninja strata` exit 0；终态复核 exit 0；工作树干净。
- **生产重启说明（如实）**：本 agent **全程未发出任何 supervisorctl / kill / 重启命令**。
  生产 strata 于 **2026-12-09 03:12 UTC 被外部行为者重启**（旧 PID 1692819 → 新 2964027；
  rag_proxy 1692967 仍是原进程）。新进程加载了磁盘上本仓库的二进制（含本轮编译绿、行为保持的改动）。
  该重启非本 agent 发起；改动尚未经用户申请的测试验证。

## 7. 回退点

- 引擎 git：`e393e3b`（基线）；本轮 `14956d7`（serve/startup）；停车尝试已 `git checkout` 回退，无残留。
- 首轮源码副本 `~/archive/engine-decouple-backup-20261209/`。