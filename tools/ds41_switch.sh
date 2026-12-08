#!/bin/bash
# ds41_switch.sh - Qwen lanes -> DeepSeek-V4.1 lane (卡0+1, 8092)。需要显式 YES 确认。
# 顺序：停 rag-proxy(对外) -> 停 Qwen 通道(释放 RAM) -> 起 strata-ds41 -> 等 READY -> 冒烟。
set -e
CTL="/home/cloud/.local/bin/supervisorctl -c /home/cloud/deploy/supervisord.conf"
LOG=/home/cloud/logs/ds41-switch.log
say(){ echo "[$(TZ=Asia/Shanghai date '+%T')] $*" | tee -a "$LOG"; }
[ "${1:-}" = "--yes" ] || { read -r -p "确认停 Qwen 双通道并上 DeepSeek？输入 YES: " a; [ "$a" = "YES" ] || exit 1; }
say "1/5 停网关 rag-proxy（对外中断开始）"
$CTL stop rag-proxy || true
say "2/5 停 Qwen 通道 strata-a strata-b (legacy strata 若运行)"
$CTL stop strata-a strata-b strata || true
say "3/5 等 RAM 释放（进程完全退出）"
sleep 10; free -g | head -2 | tee -a "$LOG"
say "4/5 启动 strata-ds41（模型加载需几分钟，就绪预算等待最长 50 分钟）"
$CTL start strata-ds41
for i in $(seq 1 150); do
  sleep 20
  if curl -s -m 5 -H "Authorization: Bearer $(/usr/bin/python3 -c "import json;print(json.load(open('/home/cloud/Strata/strata-ds41.json'))['api_key'])")" http://127.0.0.1:8092/v1/models 2>/dev/null | grep -q deepseek; then
    say "READY: /v1/models 已能列出 deepseek（第 $((i*20)) 秒）"; break
  fi
  [ "$i" = 150 ] && { say "超时未 READY，查 /home/cloud/Strata/strata-ds41.log 与 ds41.err.log；回滚跑 ds41_rollback.sh"; exit 2; }
done
say "5/5 冒烟：16-token 问答（Paris 应出现在答案里）"
K=$(/usr/bin/python3 -c "import json;print(json.load(open('/home/cloud/Strata/strata-ds41.json'))['api_key'])")
curl -s -m 120 -H "Authorization: Bearer $K" -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"法国首都？只回答城市名。"}],"max_tokens":16,"reasoning_effort":"none"}' \
  http://127.0.0.1:8092/v1/chat/completions | tee -a "$LOG"
say "冒烟完成。网关要不要现在指回并恢复对外？跑: $CTL start rag-proxy（config 的 upstreams 已是 8092 侧则直接起）"
