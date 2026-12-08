#!/bin/bash
# 2026-11-30 23:00 窗口：重启两条 lane，激活 serve 静默超时补丁（P0-1）。
# 顺序：暂停看门狗 → 重启 A 并等 loaded → 网关 smoke → 重启 B 并等 loaded → smoke → 恢复看门狗。
# 只用 supervisorctl；不碰引擎配置/权重。任何一步失败即停止，trap 保证看门狗恢复。
set -uo pipefail

SUP=/home/cloud/.local/bin/supervisorctl
CONF=/home/cloud/deploy/supervisord.conf
KEYFILE=/home/cloud/logs/strata-api-key.txt
log() { echo "[$(TZ=Asia/Shanghai date '+%F %T')] $*"; }

wd_running=0
$SUP -c "$CONF" status health-watchdog 2>/dev/null | grep -q RUNNING && wd_running=1
restore() {
    if [ "$wd_running" = 1 ]; then
        log "restoring health-watchdog"
        $SUP -c "$CONF" start health-watchdog >/dev/null 2>&1 || true
    fi
}
trap restore EXIT

if [ "$wd_running" = 1 ]; then
    log "pausing health-watchdog (so it cannot restart a lane mid-window)"
    $SUP -c "$CONF" stop health-watchdog >/dev/null 2>&1 || true
fi

for lane in a b; do
    port=8091
    [ "$lane" = b ] && port=8092
    log "restarting strata-$lane (port $port)"
    if ! $SUP -c "$CONF" restart "strata-$lane"; then
        # 12-01 实测：首次 spawn 退出 1（旧进程还没释放资源），supervisor 2s 后自动重试成功。
        # 不能把这一下当成整体失败——先等 supervisor 进入 RUNNING，再等引擎 loaded。
        log "WARN: restart strata-$lane returned nonzero (first spawn may have failed; supervisor retries)"
    fi
    ok=0
    start=$(date +%s)
    while [ $(( $(date +%s) - start )) -lt 180 ]; do
        if $SUP -c "$CONF" status "strata-$lane" 2>/dev/null | grep -q RUNNING; then ok=1; break; fi
        sleep 2
    done
    if [ "$ok" != 1 ]; then
        log "ERROR: strata-$lane did not reach RUNNING in 180s"
        $SUP -c "$CONF" status "strata-$lane" 2>&1 || true
        exit 1
    fi
    start=$(date +%s)
    ok=0
    while [ $(( $(date +%s) - start )) -lt 2400 ]; do
        body=$(curl -s -m 3 "http://127.0.0.1:$port/health" 2>/dev/null || true)
        if printf '%s' "$body" | grep -q '"loaded": true'; then ok=1; break; fi
        sleep 5
    done
    if [ "$ok" != 1 ]; then
        log "ERROR: lane $lane not ready after 40 min; last health: ${body:-<empty>}"
        tail -20 "/home/cloud/deploy/logs/strata-$lane.out.log" 2>/dev/null
        exit 1
    fi
    log "lane $lane ready in $(( $(date +%s) - start ))s"

    key=$(cat "$KEYFILE")
    code=$(curl -s -m 120 -o "/tmp/activate-smoke-$lane.json" -w '%{http_code}' \
        http://127.0.0.1:8080/v1/chat/completions \
        -H "Authorization: Bearer $key" -H 'Content-Type: application/json' \
        -d '{"model":"qwen3.8-flash","messages":[{"role":"user","content":"只回复：好"}],"max_tokens":4,"stream":false}')
    log "gateway smoke after lane $lane: HTTP $code"
    if [ "$code" != 200 ]; then
        log "ERROR: gateway smoke failed after lane $lane"; exit 1
    fi
done

log "both lanes restarted and smoke-tested OK"

# 网关也重启一次：带上 /concurrency 的 slots/waiting/ctl_holder 透传（秒级闪断）
log "restarting rag-proxy for the /concurrency slots pass-through"
if ! $SUP -c "$CONF" restart rag-proxy; then
    log "ERROR: rag-proxy restart failed"; exit 1
fi
sleep 3
code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' https://ai.ssemarket.cn/health 2>/dev/null || true)
log "public health after rag-proxy restart: HTTP $code"
if [ "$code" != 200 ]; then
    log "ERROR: public health not 200 after rag-proxy restart"; exit 1
fi
key=$(cat "$KEYFILE")
code=$(curl -s -m 120 -o /tmp/activate-smoke-proxy.json -w '%{http_code}' \
    http://127.0.0.1:8080/v1/chat/completions \
    -H "Authorization: Bearer $key" -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.8-flash","messages":[{"role":"user","content":"只回复：好"}],"max_tokens":4,"stream":false}')
log "gateway smoke after rag-proxy restart: HTTP $code"
if [ "$code" != 200 ]; then
    log "ERROR: gateway smoke failed after rag-proxy restart"; exit 1
fi