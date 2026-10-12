# Qwen3.8-Flash-Next（GSQ-RCO）下载指南

> 用于**可写 `/shared` 的机器**：给 Strata（llama.cpp 系推理引擎）准备模型文件，下完放 `/shared/weights/` 下供 pod 使用。
> **已选定尺寸：IQ3_XXS**（速度与质量均衡：官方实测 62 tok/s，质量 great）。
> 配套脚本：`download-qwen3.8-flash-next.sh`（同一目录下）。

## 1. 尺寸怎么选

官方实测（RTX 5070 12GB + 64GB RAM；本 pod 是 3×RTX 4090D + 100GB RAM，实际会更快）：

| 尺寸 | 写答案 tok/s | 128K 上下文 | 读提示 tok/s | 质量 | 下载量 |
|---|---:|---:|---:|---|---:|
| Q2_0 | 94（最快） | 76 | 2,650 | good | 67.3 GB |
| IQ2_XS | 79 | 63 | 2,090 | better | 68.9 GB |
| **IQ3_XXS** ← 本次选定 | **62** | **49** | **1,750** | **great** | **76.7 GB** |
| IQ3_S | 53（最慢） | 46 | 1,620 | best | 84.5 GB |

想换尺寸：跑脚本时加 `SIZE=Q2_0`（或 `IQ2_XS` / `IQ3_S`）。**各尺寸的分片 2 内容完全相同**（大小和 SHA-256 一致，仅文件名带各自量化名），换尺寸只需补分片 1，脚本会自动跳过已完整的文件。
另一个提速方向：**Swift 1.5** 微调版（`ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF`，有 Q2_0/IQ2_XS/IQ3_XXS）——同尺寸 tok/s 相同，但思考短 63%，答案出现快 1.8 倍。

## 2. 下载内容（IQ3_XXS）

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 47,039,860,096 B (43.8 GiB) | `219ea929900dfa9ef091f3aa473fdba6874b65fcb36526d7d851ac9e95856d15` |
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` | 28,800,138,432 B (26.8 GiB) | `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |
| `mmproj-Qwen3.8-Flash-Next-BF16.gguf`（视觉编码器，可选） | 907,543,008 B (866 MiB) | `b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0` |

- 合计 **~76.7 GB**，磁盘预留 **≥85 GB**。
- 来源仓库：`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`
- 固定 revision：`ed59f92082b1e93c0e96d60a8b11aab089b52f09`（2026-09-29）
- 注意这是 **GGUF** 格式（推理引擎用），不是原版仓库的 safetensors 布局。

## 3. 下载到哪

平铺到一个独立目录：

```
/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS/
├── Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
├── Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
└── mmproj-Qwen3.8-Flash-Next-BF16.gguf
```

目录名可自定；**文件名不要改**（引擎按文件名识别分片与量化）。pod 里 Strata 可直接
`--gguf-dir /shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS` 使用。

## 4. 怎么下

### 方式 A：脚本（推荐）

```bash
chmod +x download-qwen3.8-flash-next.sh

# 默认就是 IQ3_XXS、默认目标 /shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS、走 hf-mirror
nohup ./download-qwen3.8-flash-next.sh > download.log 2>&1 &

# 直连 huggingface.co：   HF_ENDPOINT=https://huggingface.co ./download-qwen3.8-flash-next.sh
# 换尺寸：                SIZE=Q2_0 ./download-qwen3.8-flash-next.sh
# 目标目录作为第 1 个参数：./download-qwen3.8-flash-next.sh /mnt/other/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS
```

可选环境变量：`SKIP_MMPROJ=1` 不下视觉编码器；`SKIP_VERIFY=1` 跳过校验。
断点续传（中断后重跑同一命令即可），下完自动核对字节数 + SHA-256，空间不足会提前拒绝。

### 方式 B：手动（不用脚本）

```bash
BASE="https://hf-mirror.com/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09"
DEST="/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS"
mkdir -p "$DEST" && cd "$DEST"

wget -c "$BASE/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
wget -c "$BASE/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
wget -c "$BASE/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
```

（直连官网就把域名换成 `https://huggingface.co`。文件会 302 跳转到 CDN；`wget -c` / `curl -L -C -` 都能续传。）

### 校验（两种方式下完后都建议跑）

```bash
cd /shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS
sha256sum -c --quiet - <<'EOF'
219ea929900dfa9ef091f3aa473fdba6874b65fcb36526d7d851ac9e95856d15  Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113  Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0  mmproj-Qwen3.8-Flash-Next-BF16.gguf
EOF
echo 校验通过
```

## 5. 用时参考

实测从本平台环境到 hf-mirror 约 **6.3 MB/s → 全量约 3.5 小时**；链路更快则更短。多连接并行无提升（已验证）。

## 6. 下完之后

- **pod 侧部署**：Strata 安装时用 `--gguf-dir /shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS`（直接用现成 GGUF），或把文件拷进 pod 数据目录（`--data-dir` / `--models-dir`）。
- 首次启动还需要 **~5.2 GB 的 MTP draft 层**（投机解码草稿层，来自 `Qwen/Qwen3.8-Flash-Next` 原仓库）：**推荐按第 9 节一并预取到 /shared**；未预取时 pod 内会自动拉（需 `HF_ENDPOINT=https://hf-mirror.com`，约 13-15 分钟）。
- 换尺寸只补分片 1（分片 2 各尺寸内容相同），脚本会跳过已完整文件。

## 7. 其他说明

- `/shared/weights/` 是共享盘的公共权重目录：只新增自己的目录，别动别人的文件。
- 当前 pod 内 `/shared` 是只读挂载（平台设计），所以这一步必须在宿主机/可写侧完成。

## 8. 附：脚本说明（它替你做了什么）

**环境变量**

| 变量 | 默认 | 作用 |
|---|---|---|
| `SIZE` | `IQ3_XXS` | 选尺寸：`Q2_0` / `IQ2_XS` / `IQ3_XXS` / `IQ3_S`，未知值直接报错退出 |
| `HF_ENDPOINT` | `https://hf-mirror.com` | 下载源；能直连官网就设为 `https://huggingface.co` |
| `SKIP_MMPROJ` | `0` | `=1` 不下视觉编码器（少 866 MB） |
| `SKIP_VERIFY` | `0` | `=1` 跳过 SHA-256 校验（省几分钟） |

**执行流程**

1. 按 `SIZE` 选定 3 个文件的 URL、字节数、SHA-256（固定 revision，写死在脚本里）；
2. **空间预检**：目标目录可用空间 < 文件总和 + 8 GB 余量 → 直接报错退出，不会下到一半撑爆盘；
3. 逐个下载：本地已有且字节数一致的文件**自动跳过**；否则 `wget -c` 断点续传（系统没有 wget 时自动改用 `curl -L -C -`）；
4. 每个文件下完立即**核对字节数**，不符即退出（重跑即续传）；
5. 全部下完统一做 **SHA-256 校验**（与官方发布值比对，不符即退出）；
6. 打印 `== 全部完成: <目录>`。

**退出码**：`0` = 成功；`1` = 失败（未知尺寸 / 空间不足 / 大小不符 / 校验不符 / 网络失败）。任何一步失败都可以直接重跑同一条命令。

**注意**：脚本只新增文件，不会删除或覆盖任何已有内容；目标目录里其他文件它不碰。

## 9. MTP draft 层预取（~5.2 GB，建议一并放进 /shared）

Strata 的 GGUF 里**不含 MTP 头**（投机解码草稿层，文档称让输出约 2x 快）。配套脚本 `download-mtp-draft.sh`
会从 Qwen 原始 BF16 checkpoint（360GB、131 分片）用 HTTP Range **只抠出 31 个 `mtp.*` 张量（5.214 GB）**，
逐张量对照发布方固定 SHA-256 校验，可断点续传。

```bash
chmod +x download-mtp-draft.sh

# 先看清单（几 KB 网络流量）：31 个张量 / 5.214 GB / 28 个分片
INVENTORY_ONLY=1 ./download-mtp-draft.sh

# 正式预取（默认目标 /shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS/mtp）
nohup ./download-mtp-draft.sh > download-mtp.log 2>&1 &
```

- 依赖：python3（**仅标准库**，无需 pip）+ 同目录的 `mtp_fetch.py`（本包自带）
- 用时（hf-mirror 实测）：约 14 分钟 @6.3MB/s；已实测清单/下载/校验全流程通过
- 来源：repo `Qwen/Qwen3.8-Flash-Next`，固定 revision `de4b8e4d43b917e7706784d8bb445c9af86a3540`（`STRATA_MTP_REVISION` 可覆盖）
- 产物：`mtp/tensors/*.bin`（31 个张量）+ `mtp-inventory.{json,md}` + `mtp-manifest.json`
- **部署复用**：把整个 `mtp/` 目录放进 pod 数据目录（`Strata-data/mtp/`），setup 会自动跳过网络下载，
  在 pod 内本地完成打包（mtp_pack + mtp_rt）。不预置的话 pod 部署时自己联网拉（同上 ~14 分钟）。
