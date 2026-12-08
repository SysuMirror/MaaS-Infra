#!/bin/bash
# A 道 prefill 交错实验的切换/回滚（2026-12-01；12-02 加 superstep）
#   base      : 同一个工作二进制，--mixed-batch off（对照组）
#   mixed     : 同一二进制 + --mixed-batch=interleave --mixed-seg 8 --mixed-windows 2
#   superstep : C3b 行合流档（unified-061-a-superstep 的固定版本二进制，--mixed-batch superstep）
#   rollback  : 恢复实验前的 active-a.env（回到 0.1.59 生产）
# 先备份 active-a.env；每次切换重启 strata-a 并等到 /health 出现 "loaded": true。
set -uo pipefail

SUP=/home/cloud/.local/bin/supervisorctl
CONF=/home/cloud/deploy/supervisord.conf
ENVF=/home/cloud/deploy/engines/active-a.env
BAK=/home/cloud/deploy/engines/active-a.env.bak-mixed-20261201
WORK=/home/cloud/engines/work/prefill-mixed-20261201
MODE=${1:?usage: ab-mixed-switch.sh base|mixed|rollback}

log() { echo "[$(TZ=Asia/Shanghai date '+%F %T')] $*"; }

case "$MODE" in
    base|mixed|superstep|rollback) ;;
    *) echo "usage: $0 base|mixed|superstep|rollback" >&2; exit 2 ;;
esac

if [ "$MODE" = rollback ]; then
    [ -f "$BAK" ] || { log "ERROR: no backup at $BAK"; exit 1; }
    cp -a "$BAK" "$ENVF"
    log "restored active-a.env from $BAK"
else
    [ -f "$BAK" ] || cp -a "$ENVF" "$BAK"
    cfg="/home/cloud/deploy/engines/profiles/unified-061-a-$MODE/strata-a.json"
    [ -f "$cfg" ] || { log "ERROR: missing $cfg"; exit 1; }
    # 12-01 教训：克隆 B 道 profile 会带 gpu=1 / port=8092 / B 的日志路径——A 道的 vision
    # 会被指到已占满的 GPU1 而启动失败。切换前硬校验一遍。
    python3 - "$cfg" "$WORK" <<'PY' || { log "ERROR: profile lane mismatch (gpu/port/cwd)"; exit 1; }
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("gpu") == 0, f"gpu={d.get('gpu')} (lane A must be 0)"
assert int(d.get("port", 0)) == 8091, f"port={d.get('port')} (lane A must be 8091)"
assert d.get("cwd") == sys.argv[2], f"cwd={d.get('cwd')}"
PY
    cat > "$ENVF" <<EOF
# written by ab-mixed-switch.sh at $(TZ=Asia/Shanghai date '+%F %T') ($MODE)
ENGINE_NAME=unified-061-a-$MODE
PYTHON=/home/cloud/Strata/.venv/bin/python
SERVER_PY=/home/cloud/Strata/serve/server.py
CONFIG=$cfg
CWD=$WORK
TASKSET=0-15
PORT=8091
EOF
    log "active-a.env -> $MODE ($cfg)"
fi

mkdir -p "$WORK/logs"
$SUP -c "$CONF" restart strata-a || log "WARN: restart returned nonzero (supervisor may retry)"
for _ in $(seq 1 90); do
    $SUP -c "$CONF" status strata-a 2>/dev/null | grep -q RUNNING && break
    sleep 2
done
start=$(date +%s); ok=0
while [ $(( $(date +%s) - start )) -lt 2400 ]; do
    body=$(curl -s -m 3 http://127.0.0.1:8091/health 2>/dev/null || true)
    if printf '%s' "$body" | grep -q '"loaded": true'; then ok=1; break; fi
    sleep 5
done
if [ "$ok" != 1 ]; then
    log "ERROR: lane A not loaded within 40 min"
    tail -20 /home/cloud/deploy/logs/strata-a.out.log 2>/dev/null
    exit 1
fi
log "lane A ready in $(( $(date +%s) - start ))s"

if [ "$MODE" = mixed ]; then
    grep -h 'mixed-batch interleave' "$WORK/logs/strata-a.log" 2>/dev/null | tail -1 || \
        log "WARN: mixed-batch startup line not found (check the engine log path)"
fi
if [ "$MODE" = superstep ]; then
    # 短 smoke 可能没有并发解码窗口（batch_on 为假时不布防），所以这里只提示、不判失败；
    # 真正的判据在 ab-mixed-smoke.py 跑完后的 `strata superstep:` 行。
    grep -h 'strata superstep:' "$WORK/logs/strata-a.log" 2>/dev/null | tail -1 || \
        log "NOTE: no 'strata superstep:' line yet (normal until a prompt read overlaps a decode window)"
fi

KEY=$(cat /home/cloud/logs/strata-api-key.txt)
code=$(curl -s -m 180 -o "/tmp/ab-smoke-$MODE.json" -w '%{http_code}' http://127.0.0.1:8091/v1/chat/completions \
    -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.8-flash","messages":[{"role":"user","content":"只回复：好"}],"max_tokens":4,"stream":false}')
log "lane A direct smoke: HTTP $code"
if [ "$code" != 200 ]; then
    log "ERROR: lane A smoke failed"
    head -c 400 "/tmp/ab-smoke-$MODE.json" 2>/dev/null; echo
    exit 1
fi
log "done ($MODE)"