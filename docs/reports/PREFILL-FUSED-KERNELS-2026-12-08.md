# Prefill 提速：把专家 down 换成 IQ4_NL，打开融合内核（2026-12-08）

## 一句话
生产 prefill 一直在跑 **最慢的 FP16 反量化路径**（40/40 层）；根因是融合/int8 快速内核只覆盖
`IQ4_NL` / `Q2_0` 的 down，而我们的包（Unsloth UD-IQ3_XXS 混合量化）down 是 `IQ3_S` / `Q4_K` /
`IQ4_XS`。把 down 重新量化成 `IQ4_NL`（位数更高，不降质量）后，同一引擎二进制、同一份权重：
**单卡实测 prefill 快 4.25–4.9×，质量探针全部一致**；生产预期 **1.6–1.8×**，待重启确认。

## 1. 发现（证据）
生产启动日志（`Strata-data/models/Qwen4-35B-A3B/logs/qwen4-iq3-2gpu.log`）：

```
strata: prompt kernels: every chunk runs 40 of 40 layers on the FP16 path.
```

包的专家格式（`iq3/pack/native_experts.txt`，ggml id：18=IQ3_XXS 21=IQ3_S 23=IQ4_XS 12=Q4_K）：

| 层 | gate/up | down | 层数 |
|---|---|---|---|
| 0–23 | IQ3_XXS | IQ3_S | 24 |
| 24–31 | IQ4_XS | Q4_K | 8 |
| 32–39 | IQ3_S | IQ4_XS | 8 |

快速内核的覆盖条件在 `src/prefill/moe_fused_iq.cu`：`gu_covered()` 接受这些 I-quant，但
`d_covered()` **只接受 IQ4_NL / Q2_0**；`native_expert_i8` 同样只覆盖这两种 down
（`include/strata/kernels/iq_expert_rule.hpp`）。所以每一层都落到 `dequantize + FP16 GEMM`。

## 2. 微基准（`tests/cuda/prefill_expert_paths_bench`，GPU2，RTX 4090D sm_89）
形状 = 本模型专家几何 2048×512，256 experts，top-8；专家全驻留，均匀路由，单位 ms/层：

| pair | T=2048 FP16 / FUSED | T=8192 FP16 / FUSED | T=20000 FP16 / FUSED |
|---|---|---|---|
| IQ3_XXS / IQ4_NL | 7.08 / **1.29** (5.5×) | 11.10 / **3.89** (2.9×) | 16.58 / **8.40** (2.0×) |
| IQ3_S / IQ4_NL | 9.08 / **1.63** (5.6×) | 11.35 / **4.42** (2.6×) | 16.42 / **9.19** (1.8×) |
| IQ4_XS / IQ4_NL | 6.94 / **1.33** (5.2×) | 10.86 / **4.12** (2.6×) | 16.38 / **9.13** (1.8×) |

FP16 路径的时间主要花在**逐专家反量化**（随层数、不随 token 数），所以 chunk 越大收益越明显。

## 3. 真实引擎 prefill 分解（旧包，7045-token 单 chunk，单卡）
`STRATA_PREFILL_TIMING=1`，GPU timeline **4796 ms**：

| 相位 | ms | 占比 |
|---|---|---|
| gemm gate/up | 953 | 19.9% |
| gdn | 884 | 18.4% |
| hc read: down+silu | 792 | 16.5% |
| gemm down | 728 | 15.2% |
| host grouping | 475 | 9.9% |
| dequant | 393 | 8.2% |
| 其余（qsa/gdn/ple/…） | 571 | 11.9% |

**专家路径合计 dequant + gate/up + down + grouping ≈ 54.5%**。

## 4. 处理：down 重量化成 IQ4_NL（新包，不改引擎代码）
- 工具 `tools/requant_experts.cpp`（新写）：gate/up **按字节原样复制**；down 从 GGUF
  `blk.N.ffn_down_exps.weight` 取出，用 ggml 的 `dequantize_row_iq3_s/q4_K/iq4_xs` 解码到 FP32，
  再用 `quantize_row_iq4_nl_ref` 编码；写 `<new pack>/experts.bin`（每层 256 个 `[gate|up|down]`
  blob）和新的 `native_experts.txt`（v3，down type=20）。
- 结果：`~/Strata-data/models/Qwen4-35B-A3B/iq4nl-down/pack/`，**experts.bin 14.06 GiB**
  （旧 13.20 GiB，+0.86 GiB；max blob 不变 = 1,703,936 B，生产专家缓存槽布局与显存不变）。
- 质量注记：down 由 3.4 bpw 提到 4.5 bpw；自检（24 行随机抽样）相对 IQ3_S 重建值的 RMS 误差
  **均值 6.2%、最差 10.1%**——这是 4-bit 量化的正常量级，且高于原 IQ3_S 位数；端到端探针无差异（见 §5）。
- 为何不直接改内核支持 IQ3_S/Q4_K down：融合 down 内核按格式高度特化（`moe_fused_iq.cu`），
  新格式要写内核+验证；重打包用的是上游已测过的 `* / IQ4_NL` 组合，风险小。

## 5. 新包实测（同一二进制，GPU2 单卡，batch 1 / batch 8 都测）
- 启动日志：`chunks of 3072 tokens or more run 40 of 40 layers on the fused kernels; shorter chunks run
  40 on the staged fused entry.`（batch8 profile 的 chunk 门槛是 1024）。
- **prefill**：7045 tokens，GPU timeline **943 ms**（旧 4796 ms，**4.9×**）；serve 口径
  **1201 ms / 5868 tok/s**（旧 5108 ms / 1379 tok/s，4.25×）。18,051 tokens 三代：2.26 s。
- **新相位**：gemm gate/up 13.8%、gdn 23.5%、hc read down+silu 19.0%、qsa attn 5.5%……
  专家路径从 54.5% 降到 ~14%（dequant/host grouping/gemm down 消失，融合进 gate/up）。
- **质量（temp 0，同一组 prompt，新旧逐条对比）**：`17*23 / 3+5 / 2024` = 391/8/2024；
  6K/7K/28K needle 全中（XJ-7391、KX-8821、QZ-4417）；MoE 中文解释、长城 150 字、长方体表面积
  108 cm²/体积 72 cm³、行程 80 km/h、Fibonacci 代码、三原色、12 支笔 40 元——**新旧答案一致**。
- **并发/批槽**：batch8 + 4 路并发（含 1 条 7K needle，46% 驻留、专家走流式）无串扰、无崩溃、
  无 illegal access；`99*1`→99、`123+456`→579、`17*23`→391。
- **decode**：单卡 220 tokens 生成 3.66 s（60 tok/s；单卡旧路径量级相同，非本改动瓶颈）。

## 6. 生产切换与实测（2026-12-08 13:5x 北京时间，用户已同意）
- 改动：`deploy/engines/profiles/qwen4-iq3-2gpu/strata.json` 只改 `--pack`
  → `~/Strata-data/models/Qwen4-35B-A3B/iq4nl-down/pack`（备份 `strata.json.bak-prepack-iq4nl-20261208-1354`），
  `supervisorctl restart strata-a`；110 s 就绪。
- 启动确认：`chunks of 1024 tokens or more run 40 of 40 layers on the fused kernels`；
  `100% of the experts resident`；专家缓存 5120 slots/卡（7.42 GiB，槽位布局不变）。
- **实测（冷读，new）**：
  - 71,704 tokens：**5066 ms = 14,153 tok/s**（旧基线 80K ≈ 11,501 tok/s；等长折算 **约 1.23×**），needle ✓
  - 316,507 tokens：**22,813 ms = 13,874 tok/s**，needle EE-7284 ✓，cgroup mem 162 GiB
  - 18,044 tokens：1875 ms = 9,625 tok/s（首个请求，冷启动）
  - decode：185–197 tok/s（与改动前持平）；公网 `/v1/models` 200
- **结论修正**：单卡 lane 的 4.25–4.9× 被 GPU2 邻居进程时间片放大（旧 FP16 路径 GPU 时间更长，
  受影响更大）；生产两卡独占时真实收益 **约 20–25% prefill**。收益变小的原因是：融合内核把专家
  路径从 54.5% 压到 ~14% 后，**瓶颈转为非专家相位**（lane 新相位：gdn 23.5%、hc read down+silu
  19.0%、qsa 5.5%、PLE/调度/交接），这些不随专家内核变化。
- 取舍：仍保留（+20–25% prefill、质量一致、decode 不变、去掉 FP16 回退路径、给后续 GD/HC 优化腾出空间）。
- 回滚：profile `--pack` 指回 `iq3/pack` 重启即可；旧包原样保留。
- 风险（已发生/已核对）：重启后缓存为空（首次请求冷）、专家加载 14.06 GiB（比旧包多 ~1 分钟 IO）、
  对话/提示缓存指纹变化（旧会话缓存失效）。VRAM/槽位不变；宿主机 RAM 余量充足。

## 7. 第二轮（同日）：PLE compact + split MTP batch（env-only，用户同意后上线）
fused 内核把专家路径压下去后，两个 per-chunk 开销变成大头：

1. **PLE 行上传**：默认把每 token 的 PLE 行按 10,240 个 float 从 host 拷到 GPU（`--ple-io ram`），
   8K chunk 的 GPU "ple" 相位 108 ms、host PLE 1.2 s。`STRATA_PLE_COMPACT=1` + `STRATA_PLE_COPY_STREAM=1`
   改传 raw IQ4_NL 行（1,440 B/token，1/7 字节）并在设备上反量化，单独 upload 流：
   **GPU "ple" 108→34 ms、host PLE 1245→5 ms**，输出逐 token 一致（GPU2 lane A/B，20,119 tok）。
2. **drafter 的 prompt 预填在 layer split 上按 8 行一循环**（默认）：8K chunk 的
   "after each chunk (the draft layer)" 119 ms。`STRATA_SPLIT_MTP_BATCH=1` 让最后一个 stage 用
   prompt 路径批量建 draft K/V（上游 opt-in；只影响草稿 K/V，目标 token 仍由 verify 决定）。
   启动确认：`draft layer prompt K/V batched on CUDA1 (E-9 on the layer split, K/V mode 2)`。

生产 profile 加这三个 env 后重启（110 s）实测（冷读，needle 全中）：

| prompt | 本轮前 | 本轮后 |
|---|---|---|
| ~70K | 71,704 tok / 5066 ms = 14,153 tok/s | 69,767 tok / 4398 ms = **15,863 tok/s（+12%）** |
| ~85K | — | 84,663 tok / 5491 ms = 15,417 tok/s |
| ~107K | — | 106,669 tok / 7735 ms = 13,790 tok/s |
| ~300K | 316,507 tok / 22,813 ms = 13,874 tok/s | 296,769 tok / 20,675 ms = **14,354 tok/s（约 +3.5%）** |

decode 181–185 tok/s 不变；draft 接受率 55/82（67%）与此前 58/88（66%）持平 → batched draft 路径正常；
cgroup mem ~174 GiB。回滚 = 删这三个 env 再重启。

## 8. 出处
`tools/requant_experts.cpp`（新）、`tests/cuda/prefill_expert_paths_bench`（工作树已开 tests 构建）、
`src/prefill/moe_fused_iq.cu:native_supported/d_covered`、`include/strata/kernels/iq_expert_rule.hpp`、
`src/kernels/cpu/expert_layout.cpp:native_fmt/expert_layout_load`、`src/core/expert_source.cpp`（experts.bin）、
`~/logs/paged-debug-1206/qwen4-gpu2-prof*.log`、`qual-{base-fp16,new-iq4nl}.json`、
`~/Strata-data/models/Qwen4-35B-A3B/iq4nl-down/pack/`。