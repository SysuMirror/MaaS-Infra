#!/bin/bash
# MTP 专项对照：切换引擎配置 → 重启 → 跑固定负载 → 存结果。
# 用法：./mtp_ab.sh <variant>    variant ∈ chain | nobatch | nomtp | restore
#   chain   ：当前生产配置（--mtp <dir> --spec 4 --batch-mtp）        = 链式批槽 MTP
#   nobatch ：去掉 --batch-mtp（solo 仍有 MTP，批槽退回单 token 窗口）= 今天改动前的状态
#   nomtp   ：去掉 --mtp（完全无投机解码）                            = 纯自回归基线
#   restore ：恢复 chain 配置
# 结果写入 runs/mtp-ab/<variant>-<时间>.log
set -u
CFG=/home/cloud/Strata/strata-iq3_xxs.json
SUP="supervisorctl -c /home/cloud/deploy/supervisord.conf"
V=$1
OUT=/home/cloud/bench/runs/mtp-ab
mkdir -p "$OUT"
[ -f "$CFG.orig" ] || cp "$CFG" "$CFG.orig"          # 只备份一次（原样）

python3 - "$V" <<'PY'
import json, sys
v = sys.argv[1]
cfg = json.load(open("/home/cloud/Strata/strata-iq3_xxs.json.orig"))   # 从原始配置派生，保证可重复
args = list(cfg["args"])
def strip(flag):
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if (flag == "--mtp" and i + 1 < len(args) and not args[i + 1].startswith("--")) else 1
            continue
        out.append(args[i]); i += 1
    return out
if v == "nobatch":
    args = strip("--batch-mtp")
elif v == "nomtp":
    args = strip("--batch-mtp"); args = strip("--mtp")
elif v == "tuned":
    # 链式 MTP 保持，prefill 块加大（默认 auto ≤8192）：看长 prompt 读入是否提速
    i = args.index("--prefill")
    args[i + 1] = "32768"
elif v in ("chain", "restore"):
    pass
else:
    sys.exit(f"unknown variant {v}")
cfg["args"] = args
json.dump(cfg, open("/home/cloud/Strata/strata-iq3_xxs.json", "w"), indent=1)
print("args:", " ".join(a for a in args if a.startswith("--")))
PY

echo "== 重启服务（$V） =="
$SUP restart strata >/dev/null
sleep 3
K=$(cat /home/cloud/logs/strata-api-key.txt)
for i in $(seq 1 60); do
  curl -sf --max-time 5 http://127.0.0.1:8090/health -H "Authorization: Bearer $K" >/dev/null && break
  sleep 3
done
echo "== 暖机（引擎首次请求要加载权重） =="
curl -sS --max-time 300 http://127.0.0.1:8090/v1/chat/completions -H "Authorization: Bearer $K" \
  -H "Content-Type: application/json" \
  -d '{"model":"strata","messages":[{"role":"user","content":"你好，请用一句话介绍你自己。"}],"max_tokens":32,"reasoning_effort":"none"}' \
  | head -c 200; echo
sleep 5
echo "== 负载（1K/8K × 1/2/4 路，长回答 256 token，贪心） =="
cd /home/cloud/bench
for C in ${CTXS:-1000 8000}; do
  for N in 1 2 4; do
    ./venv/bin/python -u speedtest.py --url http://127.0.0.1:8090 --context $C --concurrency $N \
        --max-tokens 256 --ask long 2>&1 | tail -1 | tee -a "$OUT/$V-$(date +%m%d-%H%M).log"
  done
done
echo "== 完成（$V） =="
