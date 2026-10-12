#!/bin/bash
# 开机按上次布局自动恢复(dual 的 a/b 是 autostart=false,不恢复就断链)
MODE=$(cat /home/cloud/deploy/layout.mode 2>/dev/null || echo split)
if [ "$MODE" = dual ] && ! curl -sf --max-time 5 -H "Authorization: Bearer $(cat /home/cloud/logs/strata-api-key.txt)" http://127.0.0.1:8091/health >/dev/null; then
  /home/cloud/Strata/layout.sh dual
fi
