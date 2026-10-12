#!/usr/bin/env bash
# download-qwen3.8-flash-next.sh
# 用途：在「可写 /shared 的机器」上下载 Strata 所需的 Qwen3.8-Flash-Next GSQ-RCO 模型（速度优先）。
#
# 尺寸（SIZE 环境变量，默认 IQ3_XXS，本次部署选定）——tok/s 为官方在 RTX 5070 12GB + 64GB RAM
# 上的实测，作相对参考：
#   Q2_0     最快：94 tok/s，提示读取 2,650 tok/s，质量 good，  分片1 35.0 GiB
#   IQ2_XS   79 tok/s，提示读取 2,090 tok/s，质量 better，分片1 36.5 GiB
#   IQ3_XXS  62 tok/s，提示读取 1,750 tok/s，质量 great， 分片1 43.8 GiB   ← 默认
#   IQ3_S    53 tok/s，提示读取 1,620 tok/s，质量 best，  分片1 51.1 GiB
# 每个尺寸下载 3 个文件（平铺到目标目录）：
#   分片 1（尺寸专属）+ 分片 2（所有尺寸共用同一文件，28.8 GB）+ mmproj 视觉编码器（866 MB，可选）
#
# 来源：Hugging Face 仓库 ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF
#       固定 revision ed59f92082b1e93c0e96d60a8b11aab089b52f09 (2026-09-29)
# 默认走 hf-mirror.com 镜像；直连官网：HF_ENDPOINT=https://huggingface.co
#
# 用法：
#   ./download-qwen3.8-flash-next.sh [目标目录]
#     SIZE=Q2_0 ./download-qwen3.8-flash-next.sh          # 切最快档
#     SKIP_MMPROJ=1 ./download-qwen3.8-flash-next.sh      # 不下视觉编码器
#     SKIP_VERIFY=1 ./download-qwen3.8-flash-next.sh      # 跳过 SHA-256 校验
#   默认目标目录：/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-$SIZE
#   建议后台跑：nohup ./download-qwen3.8-flash-next.sh > download.log 2>&1 &
#
# 特性：断点续传（中断后重跑即续，已完整文件自动跳过）、字节数 + 官方 SHA-256 校验。
# 实测 6.3 MB/s：IQ3_XXS 全量约 3.5 小时。pod 侧 Strata 可直接 --gguf-dir <目标目录>。

set -euo pipefail

SIZE="${SIZE:-IQ3_XXS}"
REV="ed59f92082b1e93c0e96d60a8b11aab089b52f09"
REPO="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
HOST="${HF_ENDPOINT:-https://hf-mirror.com}"
BASE="$HOST/$REPO/resolve/$REV"
DEST="${1:-/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-$SIZE}"

# 各尺寸「分片 1」的 字节数 + SHA-256（来自 HF API tree/<rev>）
declare -A SHARD1=(
  ["Q2_0"]="37623740192 69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720"
  ["IQ2_XS"]="39225954592 92cee27ae5bbadcd732416a0f7a7f0acc092399dbbe8f5a5efa707c2ec0a49d7"
  ["IQ3_XXS"]="47039860096 219ea929900dfa9ef091f3aa473fdba6874b65fcb36526d7d851ac9e95856d15"
  ["IQ3_S"]="54817524224 4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3"
)
if [[ -z "${SHARD1[$SIZE]:-}" ]]; then
  echo "!! 未知 SIZE: $SIZE（可选: ${!SHARD1[*]}）" >&2
  exit 1
fi

# 本地文件名 -> "仓库内路径 字节数 sha256"
declare -A FILES=(
  ["Qwen3.8-Flash-Next-GSQ-RCO-${SIZE}-00001-of-00002.gguf"]="$SIZE/Qwen3.8-Flash-Next-GSQ-RCO-${SIZE}-00001-of-00002.gguf ${SHARD1[$SIZE]}"
  ["Qwen3.8-Flash-Next-GSQ-RCO-${SIZE}-00002-of-00002.gguf"]="$SIZE/Qwen3.8-Flash-Next-GSQ-RCO-${SIZE}-00002-of-00002.gguf 28800138432 316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"
)
[[ "${SKIP_MMPROJ:-0}" == "1" ]] || \
  FILES["mmproj-Qwen3.8-Flash-Next-BF16.gguf"]="mmproj-Qwen3.8-Flash-Next-BF16.gguf 907543008 b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0"

# 空间预检：文件总和 + 8 GB 余量
total=0
for v in "${FILES[@]}"; do
  read -r _p b _s <<< "$v"
  total=$(( total + b ))
done
need_gb=$(( (total + 8 * 1000000000 + 999999999) / 1000000000 ))

echo "== 尺寸: $SIZE   下载源: $HOST"
echo "== 目标目录: $DEST（需要约 ${need_gb} GB 可用空间）"
mkdir -p "$DEST"
avail_gb=$(( $(df -Pk "$DEST" | awk 'NR==2{print $4}') / 1024 / 1024 ))
if (( avail_gb < need_gb )); then
  echo "!! 可用空间仅 ${avail_gb} GB，需要 >= ${need_gb} GB；请清理或换目标目录" >&2
  exit 1
fi
echo "== 可用空间 ${avail_gb} GB，开始下载"

for f in "${!FILES[@]}"; do
  read -r path want sha <<< "${FILES[$f]}"
  if [[ -f "$DEST/$f" && "$(stat -c %s "$DEST/$f")" == "$want" ]]; then
    echo "== $f 已完整（$want 字节），跳过"
    continue
  fi
  echo "== $f（期望 $want 字节）"
  if command -v wget >/dev/null 2>&1; then
    wget -c --tries=30 --timeout=60 --waitretry=15 --progress=dot:giga -O "$DEST/$f" "$BASE/$path"
  else
    curl -L -C - --retry 30 --retry-delay 15 --connect-timeout 60 -o "$DEST/$f" "$BASE/$path"
  fi
  got=$(stat -c %s "$DEST/$f")
  if [[ "$got" != "$want" ]]; then
    echo "!! 大小不符: $got != $want（重跑本脚本可续传）" >&2
    exit 1
  fi
done

if [[ "${SKIP_VERIFY:-0}" != "1" ]]; then
  echo "== 校验 SHA-256（约 2-5 分钟）"
  for f in "${!FILES[@]}"; do
    read -r path want sha <<< "${FILES[$f]}"
    got=$(sha256sum "$DEST/$f" | awk '{print $1}')
    if [[ "$got" != "$sha" ]]; then
      echo "!! SHA-256 不符: $f" >&2
      echo "   期望 $sha" >&2
      echo "   实际 $got" >&2
      exit 1
    fi
    echo "   OK  $f"
  done
fi

echo "== 全部完成: $DEST"
