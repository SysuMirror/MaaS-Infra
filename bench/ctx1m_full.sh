#!/usr/bin/env bash
# 1M 上下文精度全量测试驱动：按序跑全部上下文精度套件（串行，避免互相污染计时）。
# 日志落 bench/runs/ctx1m-full-<stamp>/；完成后 echo 目录到 bench/runs/ctx1m-full-latest。
set -u
BENCH=/home/cloud/bench
PY=$BENCH/venv/bin/python
RUN=$BENCH/runs/ctx1m-full-$(date +%m%d-%H%M%S)
mkdir -p "$RUN"
GATE=http://127.0.0.1:8080

log(){ echo "[$(date '+%F %T')] $*"; }
run(){ name=$1; shift; log "▶ $name"; "$@" >"$RUN/$name.log" 2>&1; rc=$?; log "◀ $name rc=$rc"; sleep 15; }

log "run dir: $RUN"

# 全部走 strata-b（普道 8092）；不碰 strata-a（快道 8091，留给真实用户）。
# B) 标准 NIAH 全网格：128k / 262k(原生窗) / 1M(组装) × 深度 5/25/50/75/95
run B_niah_grid  $PY $BENCH/niah_run.py --url $GATE --model strata-b --lengths 128000,262144,1000000 --depths 5,25,50,75,95
# C) BABILong 1M 全量：qa1..qa5 各 3 样本（散落事实，最严档）
run C_babilong   $PY $BENCH/babilong_run.py --url $GATE --model strata-b --tasks qa1,qa2,qa3,qa4,qa5 --n 3
# A) 生产形态 1M 多轮（300 轮 × ~3300 tok，6 事实 + 1 无中生有对照）——"strata" 默认路由即普道 8092
run A_rag1m      $PY /home/cloud/rag-proxy/rag_1m_test.py --turns 300 --tok-per-turn 3300 --base $GATE
# D) 中文真实文档 1M 埋针（交付报告整篇重复到 1M，针在 5/50/95% 深度）
run D_cn_needle  $PY $BENCH/longctx_test.py --url $GATE --model strata-b --file /home/cloud/bench/data/corpus/DELIVERY-REPORT-2026-10-06.md \
    --needle "保险箱密码是 ZEBRA-7734" --expect ZEBRA-7734 --lengths 1000000 --depths 5,50,95
# E) 一次性灌入 1M 多轮历史（事实在第 1 轮，查询在末尾——agent 重放形态）
run E_turns1m    $PY $BENCH/channel_test.py turns --model strata-b --total-k 1000
# F) 单条巨粘贴 1M 随机噪声（已知边界档，预期失败，作对照）
run F_noise1m    $PY $BENCH/channel_test.py needle --model strata-b --n 1000000 --depth 0.5
# H) 外部出口一致性：经 https://ssemarket.cn:23034、外网模型名 qwen3.8-flash（路由同样是普道 8092）
run H_external   $PY $BENCH/niah_run.py --url https://ssemarket.cn:23034 --model qwen3.8-flash --lengths 1000000 --depths 5,50,95

log "ALL DONE → $RUN"
echo "$RUN" > $BENCH/runs/ctx1m-full-latest
