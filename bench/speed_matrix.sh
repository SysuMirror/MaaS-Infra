#!/bin/sh
# 速度确定性数字：单卡 vs 双卡（当前构建）矩阵。用法：bash speed_matrix.sh <tag>
set -e
cd /home/cloud/bench
TAG="${1:-run}"
python3 - "$TAG" <<'PY'
import json, sys
tag = sys.argv[1]
p = "/home/cloud/Strata/strata-iq3_xxs.json"
c = json.load(open(p)); a = c["args"]

def strip(flags):
    for f in flags:
        while f in a:
            i = a.index(f)
            del a[i:(i + 2 if f in ("--batch-groups", "--layer-split", "--vram-reserve-mib") else i + 1)]

if tag == "1card":
    c["gpu"] = [0]; c["layer_split"] = ""
    strip(["--trim-stage-weights", "--batch-groups", "--layer-split"])
    if "--vram-reserve-mib" in a: a[a.index("--vram-reserve-mib") + 1] = "700"
elif tag.startswith("2card"):
    c["gpu"] = [1, 0]; c["layer_split"] = "24"
    strip(["--batch-groups", "--trim-stage-weights"])
    a += ["--batch-groups", "4" if tag == "2card-bg4" else "2", "--trim-stage-weights"]
    if "--vram-reserve-mib" in a: a[a.index("--vram-reserve-mib") + 1] = "1600"
if "--batch-mtp" not in a:
    a.append("--batch-mtp")
json.dump(c, open(p, "w"), indent=1)
print(f"[{tag}] gpu={c['gpu']} layer_split={c['layer_split']!r}")
print("args:", " ".join(a))
PY
supervisorctl -s unix:///home/cloud/deploy/supervisor.sock restart strata
sleep 2
for i in $(seq 1 90); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 -X POST http://127.0.0.1:8090/v1/chat/completions \
      -H "Authorization: Bearer $(cat /home/cloud/logs/strata-api-key.txt)" -H 'Content-Type: application/json' \
      -d '{"model":"strata","messages":[{"role":"user","content":"hi"}],"max_tokens":1}' 2>/dev/null)
  [ "$code" = "200" ] && break
  sleep 5
done
./venv/bin/python run.py conc --cases conc-1,conc-2,conc-4,conc-8 --out "runs/speed-$TAG"
./venv/bin/python analyze.py "runs/speed-$TAG" | sed -n '5,12p'
