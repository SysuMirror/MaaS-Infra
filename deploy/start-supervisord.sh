#!/bin/sh
# 兜底启动器（2026-10-06 备，用于 pod 重建场景）
# 正常情况：PID1 会自动拉起 supervisord → [program:strata] autostart → 引擎加载。
# 万一 5 分钟后 supervisord 仍未起来，以 cloud 用户执行本脚本一次：
#     su -l cloud -c 'bash ~/deploy/start-supervisord.sh'
# 幂等：若已在运行，只打印状态，不做任何变更。
CTL="$HOME/.local/bin/supervisorctl"
SUP="$HOME/.local/bin/supervisord"
CONF="$HOME/deploy/supervisord.conf"
SOCK="$HOME/deploy/supervisor.sock"
PIDF="$HOME/deploy/supervisord.pid"

if "$CTL" -s "unix://$SOCK" status >/dev/null 2>&1; then
    echo "supervisord 已在运行："
    "$CTL" -s "unix://$SOCK" status
    exit 0
fi

# 进程真的在跑吗？（与 PID1 相同的 /proc/<pid>/cmdline 校验，防陈旧 pidfile 误判）
SUP_PID=$(cat "$PIDF" 2>/dev/null || true)
if [ -n "$SUP_PID" ] && [ -r "/proc/$SUP_PID/cmdline" ] && \
   tr '\0' ' ' < "/proc/$SUP_PID/cmdline" | grep -q "bin/supervisord"; then
    echo "supervisord 进程在（pid $SUP_PID）但 socket 不通；等 10 秒重试。"
    sleep 10
    if "$CTL" -s "unix://$SOCK" status >/dev/null 2>&1; then
        "$CTL" -s "unix://$SOCK" status
        exit 0
    fi
fi

echo "启动 supervisord…"
rm -f "$PIDF" "$SOCK"
[ -x "$SUP" ] || pip install --user --break-system-packages -q supervisor
"$SUP" -c "$CONF"
sleep 2
"$CTL" -s "unix://$SOCK" status
echo
echo "strata 会由 autostart 拉起；模型加载约 7–13 分钟，之后 /health 才 ready："
echo "  curl -s http://127.0.0.1:8080/health        # 外部唯一入口 = RAG 代理（转发到引擎回环 8090）"
echo "  curl -s http://127.0.0.1:8090/health        # 引擎本体（仅本机可访问，排障用）"
