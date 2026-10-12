#!/usr/bin/env bash
# download-mtp-draft.sh —— 预取 Strata 的 MTP draft 层（~5GB）到 /shared
#
# 背景：Strata 用的 GSQ-RCO GGUF 里不含 MTP 头（投机解码的草稿层，文档称让输出约 2x 快）。
# 它由 mtp_fetch.py 从 Qwen/Qwen3.8-Flash-Next 原始 BF16 checkpoint（360GB、131 分片）用
# HTTP Range 只抠出 31 个 mtp.* 张量（约 5GB），逐张量 SHA256 校验（发布方固定值）。
# 本脚本把这一步预取到 /shared，部署时 pod 直接复用：省 13-15 分钟下载，不依赖部署时网络。
#
# 依赖：python3（仅标准库，无需 pip）、网络可达 hf-mirror（或 HF_ENDPOINT 指定的镜像/官网）
# 用法：
#   ./download-mtp-draft.sh [目标目录]
#     默认目标目录：/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS/mtp
#   INVENTORY_ONLY=1 ./download-mtp-draft.sh     # 只拉清单（几 KB），看要下多少、不下载
#   HF_ENDPOINT=https://huggingface.co ./download-mtp-draft.sh    # 直连官网
#   STRATA_MTP_REVISION=<sha> ...                # 换 revision（默认固定 de4b8e4d…）
# 中断后重跑同一命令即续传（逐张量、逐 64MB 块续传）；已完整的张量只做本地哈希校验不再下载。
#
# 产物（目标目录下）：
#   mtp-inventory.json / mtp-inventory.md   31 个张量的清单（含字节数），inventory 步骤生成
#   tensors/*.bin                           31 个原始张量文件（每个都校验过 SHA256）
#   mtp-manifest.json                       清单 + 文件路径 + SHA256
# 部署时把整个 mtp/ 目录放进 pod 的数据目录（Strata-data/mtp/），setup 会自动复用并
# 在 pod 内完成打包（mtp_pack + mtp_rt），无需再联网。

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${1:-/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS/mtp}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

command -v python3 >/dev/null 2>&1 || { echo "!! 需要 python3（仅标准库）" >&2; exit 1; }
[[ -f "$HERE/mtp_fetch.py" ]] || { echo "!! 本脚本同目录缺少 mtp_fetch.py" >&2; exit 1; }

echo "== 下载源: $HF_ENDPOINT"
echo "== 目标目录: $DEST"
mkdir -p "$DEST"

echo "== 1/3 读取张量清单（只读各分片的 JSON 头，网络流量几 KB）"
python3 "$HERE/mtp_fetch.py" inventory --out "$DEST"

if [[ "${INVENTORY_ONLY:-0}" == "1" ]]; then
  echo "== INVENTORY_ONLY=1：只列清单，到此为止"
  exit 0
fi

total_gb=$(python3 -c 'import json,sys;print(round(json.load(open(sys.argv[1]))["total_bytes"]/1e9,2))' "$DEST/mtp-inventory.json")
need_gb=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["total_bytes"]//1000000000 + 2)' "$DEST/mtp-inventory.json")
avail_gb=$(( $(df -Pk "$DEST" | awk 'NR==2{print $4}') / 1024 / 1024 ))
echo "== 2/3 下载 ${total_gb} GB（需要 ≥ ${need_gb} GB 可用，现有 ${avail_gb} GB）"
if (( avail_gb < need_gb )); then
  echo "!! 可用空间不足：需要 ${need_gb} GB，现有 ${avail_gb} GB" >&2
  exit 1
fi
python3 "$HERE/mtp_fetch.py" fetch --out "$DEST"

echo "== 3/3 校验全部张量的 SHA-256"
python3 "$HERE/mtp_fetch.py" verify --out "$DEST"
echo "== 全部完成: $DEST"
