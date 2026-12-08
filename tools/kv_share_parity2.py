#!/usr/bin/env python3
"""SharedKV parity v2: CONCURRENT requests fill batch slots, then a second wave reuses those slots'
prefixes (hits copy_from_slot -> the zero-copy share path).  Greedy => deterministic; hash must match
STRATA_KV_SHARE_PREFIX=0 vs 1.
"""
import json, hashlib, urllib.request, concurrent.futures as cf

KEY = open('/home/cloud/logs/strata-api-key.txt').read().strip()
URL = 'http://127.0.0.1:8093/v1/chat/completions'
N = 8

def ask(msgs):
    body = json.dumps({"model": "qwen3.8-flash", "messages": msgs, "max_tokens": 48, "temperature": 0}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json", "x-api-key": KEY})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read())
    m = d['choices'][0]['message']
    return (m.get('content') or '') + '|' + (m.get('reasoning_content') or '')

# distinct long-ish prefix per conversation; keep growing history so each turn's prompt STARTS WITH
# the slot's cached ids (the condition for copy_from_slot reuse).
hist = [[{"role": "system", "content": f"你是助手{i}。资料：{'要点%d。'%i * 150} 基于此回答。"}] for i in range(N)]
h = hashlib.sha256()

def wave(turn):
    def one(i):
        msgs = hist[i] + [{"role": "user", "content": f"第{turn}问：一句话说明要点{turn}。"}]
        return i, ask(msgs), msgs
    with cf.ThreadPoolExecutor(max_workers=N) as ex:
        for i, rep, msgs in ex.map(one, range(N)):
            hist[i] = msgs + [{"role": "assistant", "content": rep}]
            h.update(f"t{turn}c{i}:{rep}\n".encode())
            print(f"t{turn}c{i} len={len(rep)}", flush=True)

for turn in range(4):
    wave(turn)
print("PARITY_HASH", h.hexdigest())
