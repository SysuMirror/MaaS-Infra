#!/bin/sh
# Stage B 窗口（批槽 MTP 链）：
#   停服务 → 新引擎（build/strata）跑"链式解码 vs solo"逐 token 测试
#   → 通过：部署新二进制 + 打开 --batch-mtp → 起服务 → 压测对比
#   → 失败：恢复旧二进制/配置 → 起服务（无论哪条路，服务最终都会拉起）
# 用法：bash tools/stageB-window.sh
CTL="supervisorctl -s unix:///home/cloud/deploy/supervisor.sock"
cd /home/cloud/Strata || exit 1
CFG=strata-iq3_xxs.json
DEPLOYED=0

wait_vram() {
    for i in $(seq 1 60); do
        set -- $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -2)
        [ "$1" -lt 500 ] && [ "$2" -lt 500 ] && { echo "VRAM 已释放($1/$2 MiB)"; return 0; }
        sleep 2
    done
    echo "⚠ VRAM 未释放完全"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
}
restore() {
    echo "== 拉起服务 =="
    if [ "$DEPLOYED" = "1" ]; then echo "(新引擎已部署，配置已开 --batch-mtp)"; fi
    wait_vram
    $CTL start strata
    sleep 3
    $CTL status
}
trap restore EXIT INT TERM

echo "== 0. 备份 =="
cp -a engine/strata engine/strata.pre-chains
cp -a $CFG $CFG.pre-chains
ls -la engine/strata.pre-chains $CFG.pre-chains

echo "== 1. 停服务 =="
$CTL stop strata
wait_vram

echo "== 2. 正确性：链式解码 vs solo（组大小 1/2/3/4 各一轮，48 token，精确档）=="
timeout 1800 ./.venv/bin/python tools/batch_chain_live_test.py --exe build/strata --config $CFG --phases 1,2,3,4 --max-new 48
R=$?
echo "== 正确性结果 rc=$R =="
if [ "$R" != "0" ]; then
    echo "== 未通过：不部署，直接恢复 =="
    exit 1
fi

echo "== 3. 部署新引擎 + 打开 --batch-mtp =="
cp -a build/strata engine/strata
./.venv/bin/python - <<'PY'
import json
p = "/home/cloud/Strata/strata-iq3_xxs.json"
c = json.load(open(p))
a = c["args"]
if "--batch-mtp" not in a:
    a.append("--batch-mtp")
json.dump(c, open(p, "w"), indent=1)
print("--batch-mtp in args:", "--batch-mtp" in a)
PY
DEPLOYED=1

echo "== 4. 起服务（新引擎，等 READY）=="
wait_vram
$CTL start strata
READY=0
for i in $(seq 1 60); do
    h=$(curl -s -m 3 http://127.0.0.1:8090/health 2>/dev/null)   # 引擎回环（8080 是 RAG 代理，无 loaded 字段）
    case "$h" in *'"loaded": true'*|*'"loaded":true'*) READY=1; echo "服务 ready"; break;; esac
    sleep 10
done
if [ "$READY" != "1" ]; then
    echo "== 新引擎起不来：回滚二进制与配置 =="
    $CTL stop strata
    wait_vram
    cp -a engine/strata.pre-chains engine/strata
    cp -a $CFG.pre-chains $CFG
    DEPLOYED=0
    $CTL start strata
    exit 1
fi
curl -s -m 3 http://127.0.0.1:8090/health | head -c 120; echo
curl -s -m 3 http://127.0.0.1:8080/health | head -c 120; echo

echo "== 5. 压测对比（conc 1/2/4/8）=="
cd /home/cloud/bench && ./venv/bin/python run.py conc --cases conc-1,conc-2,conc-4,conc-8 --out runs/conc-chains-1006 2>&1 | tail -30
echo "== 完成 =="
