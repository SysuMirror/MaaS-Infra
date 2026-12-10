#!/bin/bash
# Pod 重建后自动恢复推理通道（2026-12-10 修复：不再写死探测 8091 或覆写 rag-proxy/config.json）
set -u
SC="/home/cloud/.local/bin/supervisorctl -c /home/cloud/deploy/supervisord.conf"
[ -x /home/cloud/.local/bin/supervisorctl ] || SC="supervisorctl -c /home/cloud/deploy/supervisord.conf"
MODE=$(cat /home/cloud/deploy/layout.mode 2>/dev/null || echo qwen4-2gpu)
KEY=$(cat /home/cloud/logs/strata-api-key.txt 2>/dev/null || true)

# 从 active-a.env 读取当前真实监听端口（当前 Qwen4 为 8093，不再假设 8091）
PORT=8093
if [ -f /home/cloud/deploy/engines/active-a.env ]; then
  P=$(grep -E '^PORT=' /home/cloud/deploy/engines/active-a.env | tail -n 1 | cut -d= -f2 | tr -d '[:space:]')
  [ -n "$P" ] && PORT="$P"
fi

health_port() {
  local p="$1"
  if [ -n "$KEY" ]; then
    curl -sf --max-time 5 -H "Authorization: Bearer $KEY" "http://127.0.0.1:${p}/health" >/dev/null
  else
    curl -sf --max-time 5 "http://127.0.0.1:${p}/health" >/dev/null
  fi
}

if health_port "$PORT"; then
  echo "layout-restore: port ${PORT} already healthy (mode=${MODE}), no-op."
  exit 0
fi

# 仅拉起 supervisor 托管程序，绝不调用旧 layout.sh 覆写 rag-proxy/config.json
case "$MODE" in
  qwen4-2gpu|dual|hy4)
    echo "layout-restore: port ${PORT} not ready (mode=${MODE}), starting strata-a (and strata-b placeholder if dual)..."
    $SC stop strata || true
    $SC start strata-a || true
    [ "$MODE" = "dual" ] && ($SC start strata-b || true)
    ;;
  split)
    echo "layout-restore: mode=split, starting strata..."
    $SC start strata || true
    ;;
  *)
    echo "layout-restore: unknown mode=${MODE}, starting strata-a as safe default..."
    $SC start strata-a || true
    ;;
esac
exit 0
