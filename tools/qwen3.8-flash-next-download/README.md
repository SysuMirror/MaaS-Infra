# Qwen3.8-Flash-Next（GSQ-RCO，IQ3_XXS）下载包

给**可写 `/shared` 的机器**用：下载 Strata（llama.cpp 系推理引擎）所需的模型文件与 MTP draft 层，
放进 `/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS/` 下供 pod 部署使用。

## 包内容

| 文件 | 说明 |
|---|---|
| `download-qwen3.8-flash-next.sh` | 模型下载脚本（默认 IQ3_XXS、可 `SIZE=` 切换；断点续传；字节数 + 官方 SHA-256 校验） |
| `download-mtp-draft.sh` | MTP draft 层预取脚本（31 个张量 / 5.214 GB；逐张量 SHA-256；`INVENTORY_ONLY=1` 可只列清单） |
| `mtp_fetch.py` | MTP 预取工具（Strata 仓库自带，纯标准库；由上面脚本调用，勿单独移动） |
| `download-guide-qwen3.8-flash-next.md` | 完整指南：尺寸选择（速度对比）、手动下载、校验、部署衔接、脚本说明、MTP 预取 |
| `SHA256SUMS` | 三个模型文件的官方校验值（与模型文件同目录时 `sha256sum -c SHA256SUMS`） |

## 快速开始

```bash
chmod +x download-qwen3.8-flash-next.sh download-mtp-draft.sh

# 1) 模型（~76.7 GB，实测 6.3MB/s 约 3.5 小时）
nohup ./download-qwen3.8-flash-next.sh > download.log 2>&1 &

# 2) MTP draft 层（~5.2 GB，约 14 分钟；不预置则 pod 部署时自己拉）
nohup ./download-mtp-draft.sh > download-mtp.log 2>&1 &
```

- 默认目标：`/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS/`（模型 3 个文件平铺 + `mtp/` 子目录）。
- 两个脚本都可**断点续传**（中断后重跑同一命令）、都做 SHA-256 校验、空间不足会提前拒绝。
- 换尺寸（`SIZE=Q2_0` 最快 / `IQ2_XS` / `IQ3_S`）、换源（`HF_ENDPOINT`）、只列 MTP 清单
  （`INVENTORY_ONLY=1`）等，见指南第 1、8、9 节。
- 两个脚本只新增文件，不删除、不覆盖已有内容。
