#!/bin/bash
# ds41_rollback.sh - 回到 Qwen 双通道（DS 试验失败/要恢复对外能力时）。需要显式 YES。
set -e
CTL="/home/cloud/.local/bin/supervisorctl -c /home/cloud/deploy/supervisord.conf"
LOG=/home/cloud/logs/ds41-switch.log
say(){ echo "[$(TZ=Asia/Shanghai date '+%T')] $*" | tee -a "$LOG"; }
[ "${1:-}" = "--yes" ] || { read -r -p "确认回滚：停 DeepSeek、恢复 Qwen 双通道？输入 YES: " a; [ "$a" = "YES" ] || exit 1; }
say "停 strata-ds41"
$CTL stop strata-ds41 || true
sleep 5
say "起 Qwen 通道（strata 8090 legacy 是 stopped，不恢复；与现网一致）"
$CTL start strata-a strata-b
for i in $(seq 1 90); do
  sleep 10
  ok=0
  for p in 8091 8092; do
    curl -s -m 4 "http://127.0.0.1:$p/health" >/dev/null 2>&1 && ok=$((ok+1)) || true
    curl -s -m 4 http://127.0.0.1:$p/health -H "Authorization: Bearer x" 2>/dev/null | grep -qiE "ok|ready|alive" && ok=$((ok+1)); true
  done
  [ $ok -ge 1 ] && { say "通道回来了（$ok 个探测命中）"; break; }
done
$CTL start rag-proxy
say "网关已恢复。注意：8092 上现在是 Qwen legacy 引擎（switch_engine active-b.env 机制），不是 DS。"
