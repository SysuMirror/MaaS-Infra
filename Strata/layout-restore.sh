#!/bin/bash
# 开机按上次布局自动恢复(dual 的 a/b 是 autostart=false,不恢复就断链)
MODE=$(cat /home/cloud/deploy/layout.mode 2>/dev/null || echo split)
KEY=$(cat /home/cloud/logs/strata-api-key.txt 2>/dev/null)
health8091() { curl -sf --max-time 5 -H "Authorization: Bearer $KEY" http://127.0.0.1:8091/health >/dev/null; }
if [ "$MODE" = dual ] && ! health8091; then
  /home/cloud/Strata/layout.sh dual
fi
# [hy4 2026-11-24] 两卡单引擎布局：strata-a 跑 hy4-prod（GPU0+**GPU1**），只恢复 A 道。
# 绝不能走 dual——那会把 strata-b（qwen，GPU1）拉起来和 hy4 抢第二张卡。
# 网关 config 的 upstreams 仍是 [8091, 8092]，8092 起不来会自动 failover 到 8091，无需改配置。
if [ "$MODE" = hy4 ] && ! health8091; then
  supervisorctl -c /home/cloud/deploy/supervisord.conf start strata-a
fi
exit 0