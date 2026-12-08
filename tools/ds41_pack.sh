#!/bin/bash
# ds41_pack.sh - DeepSeek-V4.1 引擎 pack 制作（阶段0，不停服）。幂等：重复执行安全。
# 前置：Engram/DSpark 下载完成且 sha 通过（~/logs/ds41-download.log 有 OK 行）。
set -e
SHARED=/shared/weights/deepseek-v4.1-flash-1017
MIS=~/models/deepseek-v4.1-flash-1017-shared
PACK=~/models/deepseek-v4.1-flash-1017/pack
A=/home/cloud/SSEStraBed
LOG=/home/cloud/logs/ds41-pack.log
say(){ echo "[$(TZ=Asia/Shanghai date '+%T')] $*" | tee -a "$LOG"; }

say "等待下载完成（最多 60 分钟）"
for i in $(seq 1 120); do
  grep -q "^OK DeepSeek-V4.1-Flash-Engram" ~/logs/ds41-download.log && break
  grep -q "Engram.*FAILED\|ENGRAM DOWNLOAD FAIL" ~/logs/ds41-download.log && { say "Engram 下载失败，中止"; exit 1; }
  sleep 30
done
grep -q "^OK DeepSeek-V4.1-Flash-Engram" ~/logs/ds41-download.log || { say "超时：下载未 OK"; exit 1; }
say "三个文件 sha 均 OK：$(grep -c '^OK' ~/logs/ds41-download.log) 条 OK"

if [ -f "$PACK/ds4.txt" ]; then say "pack 已存在，跳过打包（幂等）"; else
  mkdir -p "$(dirname "$PACK")"
  say "打包中（不复制权重，只写索引/tokenizer/engram.bin，几分钟）"
  ~/Strata/.venv/bin/python "$A/tools/dsv41/pack_gguf.py" \
    --model "$SHARED" \
    --shards "$SHARED"/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-0000{1,2,3,4}-of-00004.gguf \
    --engram "$MIS/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf" \
    --engram-meta "$MIS/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf" \
    --dspark-gguf "$MIS/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf" \
    --out "$PACK" >> "$LOG" 2>&1
fi
say "放置热专家 profile（2.00 集）"
cp -f "$A/data/dsv41/profile-2.00.bin" "$PACK/expert-profile.bin"
say "引擎 pack-info 自检"
"$A/build-dsv41/strata-dsv41" --pack-info --pack "$PACK" 2>&1 | tee -a "$LOG"
say "PACK READY: $PACK"
