# Qwen4-35B paged 生产压力测试（2k/20k/200k/1M 并发）—— 2026-12-08

生产 :8093（paged，池 4M=15.74GiB，SharedKV 关，layer-split[0,1]，spec4，batch8，1M ctx）。
压测直打本地引擎 8093（流式测 TTFT/decode），后台采样 cgroup 内存。harness `~/tools/paged-fix/stress.py`。
每档 max_tokens=200，prompt=填充长文+续写问题。基线 cgroup ~94GiB，pressure 全 low。

## 结果（TTFT 秒 / decode tok/s/流 / 聚合 tok/s / cgroup 峰值 GiB）

| ctx | conc | ok | TTFT min/p50/max | decode/流 min/avg/max | 聚合 | cgroup峰 | 错误 |
|---|---|---|---|---|---|---|---|
| 2k | 1 | 1/1 | 0.55/0.55/0.55 | 179/179/179 | 120 | 94.0 | 0 |
| 2k | 2 | 2/2 | 0.19/0.47/0.47 | 101/108/116 | 182 | 93.8 | 0 |
| 2k | 4 | 4/4 | 0.29/0.82/1.09 | 64/74/85 | 231 | 93.9 | 0 |
| 2k | 8 | 8/8 | 0.76/1.85/2.66 | 32/38/45 | 225 | 93.7 | 0 |
| 20k | 1 | 1/1 | 2.18/2.18/2.18 | 179/179/179 | 61 | 93.7 | 0 |
| 20k | 2 | 2/2 | 0.32/2.75/2.75 | 34/45/56 | 64 | 93.7 | 0 |
| 20k | 4 | 4/4 | 0.44/5.33/7.02 | 21/37/60 | 77 | 93.7 | 0 |
| 20k | 8 | 8/8 | 3.11/9.31/13.81 | 13/21/36 | 83 | 93.7 | 0 |
| 200k | 1 | 1/1 | 13.54/13.54/13.54 | 16/16/16 | 8 | 92.8 | 0 |
| 200k | 2 | 2/2 | 5.95/12.03/12.03 | 14/18/23 | 19 | 93.0 | 0 |
| 200k | 4 | 4/4 | 3.78/17.49/23.64 | 7/12/20 | 24 | 93.1 | 0 |
| 1M | 1 | — | **池 exhausted，请求未完成（220s 超时）** | — | — | 90.1 | pool exhausted |

## 结论

1. **宿主 OOM 风险：无。** paged 池 init 即固定 15.74GiB，并发不增长；全程 cgroup 88–94GiB（上限 216），
   较 contiguous 基线 169GiB 省 ~80GB。压测期间内存平稳，无 swap 压力（psi.mem=0）。
2. **TTFT**：随并发线性增长（prefill 全局串行，第 N 条≈N×单条 prefill）。2k conc8 max 2.66s；20k conc8 max 13.8s（≈8×20k/11500）；
   200k conc4 max 23.6s。solo TTFT≈ctx/prefill速率（2k 0.55s、20k 2.18s、200k 13.5s）。
3. **decode**：solo 短上下文 ~179 tok/s（与 contiguous 持平）；长上下文显著下降（200k solo 仅 16 tok/s，QSA 索引+resolve 开销）；
   并发分摊 GPU，每流下降（2k conc8 ~38、20k conc8 ~21），聚合先升后平（2k ~225–231）。
4. **1M 的 OOM 风险 = 池容量耗尽（非宿主 OOM）**：`host pool exhausted`。
   - 几何：每池块 4224B，page_size4，1M=262144 块/层×10 QSA 层=**2.62M 块/会话**；池 4M 仅容 ~1.5 个 1M 会话。
   - **空闲槽保留块**：槽请求结束 `sl.active=false` 但**不 session_zero**（仅 co-read 路径 19360 才 zero），
     块为下一轮连续性保留 → 8 槽各留上一个会话。200k×4 压测后槽留 ~2M 块，剩 <2.62M → 1M prefill ensure 失败。
   - 1M 经 BGEN 准入还需 ss+slot 双份（gather/scatter），峰值 ~5.24M 块 > 4M。
   - fresh 池上 1M solo（GEN，仅 ss）可跑（早前 950K needle 通过）；但并发/保留块后即耗尽。

## 建议（待用户决定）

- **要稳定支持 1M 并发**：池需按「保留槽工作集 + 活跃 ss/slot」定标。1M conc4 + 保留 ≈ 12M 块=47GiB（仍省 ~48GB）；
  1M conc2 ≈ 8M=31.5GiB。改 `STRATA_KV_POOL_BLOCKS` + 重启 strata-a（停服 ~60s，须同意）。
- **更优（引擎改造，后续）**：空闲槽停车后释放池块（KV 已在 conversation-cache 镜像里），下一轮从镜像 scatter 恢复 →
  paged 真正惰性，池只需容活跃会话。可大幅降池需求；需改 park/复用路径并验证连续性。
- 当前 4M 池：2k/20k/200k 并发稳定；1M 仅 fresh 池 solo 可用，并发/混合负载会 exhausted（请求报错，不崩服务）。

## 用户纠偏（2026-12-08 晚）+ decode 长度依赖隔离

用户两点：① 内存目标不是「固定省一块」而是**用时才占、不用就释放**（真惰性）；② decode 不该随 prompt 长度大幅变化（QSA 稀疏）。

**decode 隔离实验（GPU2 单卡，同配置对照，200k solo decode tok/s）：**
| 配置 | 2k | 200k | 200k VRAM命中 |
|---|---|---|---|
| contiguous 220k ctx spec2 | 106.6 | **108.6（平）** | 91.4% |
| paged 220k ctx spec2 | 109.0 | **107.2（平）** | 91.4% |
| paged 220k ctx spec4+batch-mtp+varlen | ~109 | **101.6（平）** | 91.7% |
| **生产 paged 1M ctx 双卡 spec4** | 179 | **21.9（崩）** | 38.8% |

**结论：paged 本身不引起 decode 长度依赖**——220k ctx 下 paged 与 contiguous 完全一致（平），spec4+varlen 也平。
生产 200k 崩到 21.9 是 **1M ctx + 双卡 layer-split 配置**所致（非 paged）：
- kv-resident auto 窗口两者同为 20520 cell（`min(sel*10,max_context)`），窗口不是差异。
- 差异在 1M 的 indexer `max_blocks_=max_cells/idx_block`（constant grid，qsa.cu:613 grid=max_blocks）+ 双卡流水交接
  （生产 p4：cycle 20.4ms / gap 14ms / launch 6.7ms / busy 31%，大量等待）→ 长上下文每窗更重 + 流水 stalls。
- 待证：生产 contiguous 1M 200k 是否同样崩（需停服窗口对照）；若同样崩则确证配置固有、与 paged 无关。

**内存真惰性方向（待做，引擎改造）：**
- 现 paged 池 init 即 `cudaHostAllocMapped+memset` 固定 15.74GiB（空闲也占）；空闲槽不 session_zero（保留块）→ 非真惰性。
- 目标：空闲释放。两步：① 空闲槽停车后释放池块（KV 已在 conversation-cache 镜像，下一轮 scatter 恢复）；
  ② 池物理可回收（pinned 不能 madvise；改分块 cudaHostRegister/Unregister 或 VMM 按块 map/unmap）→ 空闲物理降。
- 这是比「调小固定池」更对的方向，工作量较大，需用户排期。

## 真惰性尝试结果（2026-12-08 晚）—— mmap+register 方案不安全，已回退

实现了「保留连续虚拟地址 + 按块 chunk 动态 commit/release」的惰性池（`STRATA_KV_POOL_LAZY`）：
- commit：mmap 连续虚拟范围（base 不变，graph 有效），按 chunk `memset`+`cudaHostRegister`；
- release：chunk 空时 `cudaHostUnregister`+`MADV_DONTNEED`（去掉 mprotect 后仍崩）。
- **实测崩溃**：无论 release 还是仅 grow-only commit，动态 `cudaHostRegister/Unregister` 池子范围都会毒化 CUDA 上下文
  （`kv_stream: reset: invalid argument` → 引擎 exit 1，serve 反复重启）。单卡 GPU2 即复现，与双卡无关。
- **结论**：在引擎运行中动态注册/注销 GPU 映射 host 子范围这条路不安全。**已把 lazy 默认关闭**（`STRATA_KV_POOL_LAZY=1` 才开，实验性），
  生产仍用安全的固定 `cudaHostAlloc` 池（5 修二进制，稳定，8 并发 23/24、0 重启）。
- **真惰性可行的后续方向**（需 redesign，未做）：
  ① 每 chunk 独立 `cudaHostAlloc`/`cudaFreeHost`（安全 API）+ 内核寻址改 chunk 间接（不再 base+pb*bb 连续）；
  ② 或全池 quiesce（停所有 GPU 工作）后整体注销/释放、按需重注册（base 变 → 需重捕获 graph）；
  ③ 实用折中（安全、近期可做）：**空闲槽停车后释放池块回 free_list 复用** + 池按活跃工作集定标 → 解决 1M exhaustion、
     大幅降固定池需求（虽非 idle→0，但远小于 95GB）。
- 代码留在 layer.cpp（lazy/release 均 opt-in 默认关），含 `[pool_phys]` commit/release 诊断与 unregister 错误检查。

## 实用折中落地：空闲释块（STRATA_KV_FREE_IDLE，opt-in）—— 已实现并验证

`generate.cpp free_idle_slot(b)`：槽请求结束（`sl.active=false`）时，若 `STRATA_KV_FREE_IDLE=1` 且 paged：
先 `park_slot(b)` 把会话停进 conversation-cache 镜像，再对每 stage 槽态 `qsa_kv_paged_free`（池块回 free_list 复用），
并 `sl.cached=false` → 下一轮 `slot_source` 跳过已释放槽、从 cache 镜像恢复（`idle_source=!active&&cached`）。
三处 finish 都接（batch_step + 两处 piped）。默认关，保留旧保留槽路径。

**GPU2 验证（profile qwen4-gpu2-paged-freeidle）**：
- 8 并发短代码复述 **8/8**；多轮并发连续性 **正确**（A 8352→8452、B 4271→4471，释块后从 cache 恢复无误）；
  变化词 20K 代码复述 **OK**；**8×20K 并发 ×3 波零 exhaustion**（无释块时第 2 波即耗尽：8 槽留 400K 块、再需 400K>500K 池）；0 崩溃。
- 干扰排除：极重复 20K（fox×2000）在 GPU2 退化输出，**关掉 idle-free 同样退化** → 是 GPU2 配置+极重复 prompt 的模型行为，非 idle-free；生产 1M/spec4 同 prompt 正常。
- **效果**：空闲槽不再钉住池容量 → 解决「混合负载后 1M exhausted」；池可按活跃工作集定标（当前 4M=15.74GiB 即可，无需为保留槽放大）。
- **待生产部署**：opt-in 已就绪，生产启用需 `STRATA_KV_FREE_IDLE=1` + 重启 strata-a（停服，须同意）+ 双卡 piped 路径复验（GPU2 单卡已验）。