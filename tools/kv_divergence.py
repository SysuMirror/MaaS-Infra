#!/usr/bin/env python3
"""Capture full replies of a fixed concurrent multi-turn workload to a JSON file (arg1).
Run OFF twice + ON once; compare divergence to separate engine FP-noise from share bugs."""
import json, urllib.request, concurrent.futures as cf, sys

KEY = open('/home/cloud/logs/strata-api-key.txt').read().strip()
URL = 'http://127.0.0.1:8093/v1/chat/completions'
N = 8
def ask(msgs):
    body = json.dumps({"model":"qwen3.8-flash","messages":msgs,"max_tokens":48,"temperature":0}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type":"application/json","x-api-key":KEY})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read())
    m = d['choices'][0]['message']
    return (m.get('content') or '') + '|' + (m.get('reasoning_content') or '')

hist = [[{"role":"system","content":f"你是助手{i}。资料：{'要点%d。'%i*150} 基于此回答。"}] for i in range(N)]
out = {}
for turn in range(4):
    def one(i):
        msgs = hist[i] + [{"role":"user","content":f"第{turn}问：一句话说明要点{turn}。"}]
        return i, ask(msgs), msgs
    with cf.ThreadPoolExecutor(max_workers=N) as ex:
        for i, rep, msgs in ex.map(one, range(N)):
            hist[i] = msgs + [{"role":"assistant","content":rep}]
            out[f"t{turn}c{i}"] = rep
json.dump(out, open(sys.argv[1],"w"), ensure_ascii=False)
print("captured", len(out), "replies ->", sys.argv[1])
