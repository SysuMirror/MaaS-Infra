#!/bin/bash
# 宽窗崩溃定位：lane B 以 floor=5 + max-rows=20 + CUDA_LAUNCH_BLOCKING=1 起跑，
# 发一轮 4 流请求把链深推过 8 行，让异步 illegal access 变成同步报错、点名具体 kernel。
set -u
SCTL=/home/cloud/.local/bin/supervisorctl; CONF=/home/cloud/deploy/supervisord.conf
PROF=/home/cloud/deploy/engines/profiles/ssebed/strata-b.json
LOG=/home/cloud/SSEStraBed/logs/strata-iq3_xxs-b.log
BEFORE=$(wc -l < "$LOG")
python3 - "$PROF" <<'PY'
import json,sys
p=sys.argv[1]; d=json.load(open(p)); a=d["args"]
def set_arg(n,v):
    if n in a:
        i=a.index(n)
        if i+1<len(a) and not str(a[i+1]).startswith("--"): a[i+1]=str(v)
        else: a.insert(i+1,str(v))
    else: a.extend([n,str(v)])
set_arg("--mtp-chain-floor",5); set_arg("--max-rows",20)
d.setdefault("env",{})["CUDA_LAUNCH_BLOCKING"]="1"
json.dump(d,open(p+".diag","w"),ensure_ascii=False,indent=2); import os; os.replace(p+".diag",p)
print("diag profile written")
PY
$SCTL -c "$CONF" restart strata-b
for i in $(seq 1 140); do sleep 5; curl -s --max-time 3 http://127.0.0.1:8092/health 2>/dev/null | grep -q '"loaded": *true' && break; done
echo "== ready, firing probes"
KEY=$(python3 -c "import json;print(json.load(open('$PROF'))['api_key'])")
for i in 1 2 3 4; do
  curl -s --max-time 300 -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d "{\"model\":\"qwen3.8-flash-next-iq3_xxs\",\"messages\":[{\"role\":\"user\",\"content\":\"[diag$i] 讲讲量子计算的历史与现状，尽量详细，末尾复述编号 $i\"}],\"max_tokens\":200,\"temperature\":0,\"seed\":$((7000+i))}" \
    http://127.0.0.1:8092/v1/chat/completions -o /tmp/diag$i.json &
done
wait
echo "== probes done; engine stderr since boot:"
tail -n +$BEFORE "$LOG" | grep -aE "chain window|illegal|CUDA|error|Error|launch|verify" | tail -12
curl -s --max-time 3 http://127.0.0.1:8092/health | head -c 120; echo
