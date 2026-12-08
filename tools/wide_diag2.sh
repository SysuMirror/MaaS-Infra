#!/bin/bash
# A3 配置（floor3/rows12/max-t3，无 LB）复现 prefill 挂起，抓 stall 报告全文。
set -u
SCTL=/home/cloud/.local/bin/supervisorctl; CONF=/home/cloud/deploy/supervisord.conf
PROF=/home/cloud/deploy/engines/profiles/ssebed/strata-b.json
LOG=/home/cloud/SSEStraBed/logs/strata-iq3_xxs-b.log
python3 - "$PROF" <<'PY'
import json,sys,os
p=sys.argv[1]; d=json.load(open(p)); a=d["args"]
def set_arg(n,v):
    if n in a:
        i=a.index(n)
        if v is None:
            del a[i]
            if i<len(a) and not str(a[i]).startswith("--"): del a[i]
            return
        if i+1<len(a) and not str(a[i+1]).startswith("--"): a[i+1]=str(v)
        else: a.insert(i+1,str(v))
    elif v is not None: a.extend([n,str(v)])
set_arg("--mtp-chain-floor",3); set_arg("--max-rows",12); set_arg("--mtp-max-t",3)
tmp=p+".d2"; json.dump(d,open(tmp,"w"),ensure_ascii=False,indent=2); os.replace(tmp,p); print("A3 profile set")
PY
BEFORE=$(wc -l < "$LOG")
$SCTL -c "$CONF" restart strata-b
for i in $(seq 1 160); do sleep 5; curl -s --max-time 3 http://127.0.0.1:8092/health 2>/dev/null | grep -q '"loaded": *true' && break; done
echo "== ready; fire 2-stream probe + one bigger prompt (1500 token)"
KEY=$(python3 -c "import json;print(json.load(open('$PROF'))['api_key'])")
python3 - "$KEY" <<'PY' &
import json,sys,threading,urllib.request,time
key=sys.argv[1]
def fire(content,seed,n=300):
    b=json.dumps({"model":"qwen3.8-flash-next-iq3_xxs","messages":[{"role":"user","content":content}],"max_tokens":n,"temperature":0,"seed":seed}).encode()
    r=urllib.request.Request("http://127.0.0.1:8092/v1/chat/completions",data=b,headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    t0=time.time()
    try:
        d=json.loads(urllib.request.urlopen(r,timeout=600).read()); print("ok",seed,int(d["usage"]["completion_tokens"]),f"{time.time()-t0:.1f}s")
    except Exception as e: print("fail",seed,repr(e)[:80],f"{time.time()-t0:.1f}s")
big=("请逐段介绍计算机历史，从算盘到量子计算机。"+"内容要详尽，涵盖硬件、软件、网络与人工智能四条线。"*40)
for t in [threading.Thread(target=fire,args=(f"[d2x{i}] 讲讲操作系统内存管理，末尾复述编号 {i}",900+i)) for i in (1,2)]+[threading.Thread(target=fire,args=(f"[d2big] {big} 末尾复述 d2big。",910))]:
    t.start()
PY
PROBES=$!
for i in $(seq 1 36); do
  sleep 10
  if tail -n +$BEFORE "$LOG" | grep -aq "no progress for 60"; then break; fi
  if ! kill -0 $PROBES 2>/dev/null; then break; fi
done
wait $PROBES 2>/dev/null
echo "== engine log since boot (非例行):"
tail -n +$BEFORE "$LOG" | grep -aE "no progress|stall report|chain window|verify window|flags:|captured|expert pool|illegal" | head -14 | cut -c1-190
curl -s --max-time 3 http://127.0.0.1:8092/health | head -c 80; echo
