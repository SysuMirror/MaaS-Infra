#!/bin/bash
# 标准长上下文数据集 · 经真实出口（https://ssemarket.cn:23034 → 8080 RAG 网关 → 8090 引擎）跑。
# NIAH（Kamradt 原版方法，Paul Graham 语料）+ BABILong 1M（HF RMT-team/babilong 官方口径）。
# 结果落 runs/datasets-exit/。
set -u
cd /home/cloud/bench
OUT=runs/datasets-exit
mkdir -p "$OUT"
STAMP=$(date +%m%d-%H%M)
U=https://ssemarket.cn:23034

echo "=== NIAH（经出口） ===" | tee "$OUT/niah-$STAMP.log"
./venv/bin/python -u niah_run.py --url "$U" --lengths 128000,262144,1000000 --depths 5,50,95 2>&1 | tee -a "$OUT/niah-$STAMP.log"

echo "=== BABILong 1M（经出口） ===" | tee "$OUT/babilong-$STAMP.log"
./venv/bin/python -u babilong_run.py --url "$U" --tasks qa2,qa3,qa4,qa5 --n 3 2>&1 | tee -a "$OUT/babilong-$STAMP.log"

echo "=== 完成 $STAMP ==="
