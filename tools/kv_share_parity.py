#!/usr/bin/env python3
"""SharedKV parity workload: several distinct conversations, multi-turn, interleaved round-robin so
prefixes land in different batch slots and get reused via copy_from_slot.  Greedy (temp 0) => deterministic.
Prints a hash of all replies; run with STRATA_KV_SHARE_PREFIX=0 vs 1 and compare (must be identical).
"""
import json, hashlib, urllib.request, sys

KEY = open('/home/cloud/logs/strata-api-key.txt').read().strip()
URL = 'http://127.0.0.1:8093/v1/chat/completions'
NCONV = 6
TURNS = 3

def ask(messages):
    body = json.dumps({"model": "qwen3.8-flash", "messages": messages,
                       "max_tokens": 64, "temperature": 0}).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json", "x-api-key": KEY})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read())
    m = d['choices'][0]['message']
    return (m.get('content') or '') + '|' + (m.get('reasoning_content') or '')

convs = []
for c in range(NCONV):
    # distinct long-ish system prefix per conversation (forces different cached prefixes)
    sysp = f"你是助手{c}。背景：{'主题%d的要点。'%c * 120} 请基于此回答。"
    convs.append([{"role": "system", "content": sysp}])

h = hashlib.sha256()
for turn in range(TURNS):
    for c in range(NCONV):
        convs[c].append({"role": "user", "content": f"第{turn}问：用一句话说明要点{turn}。"})
        reply = ask(convs[c])
        convs[c].append({"role": "assistant", "content": reply})
        h.update(f"c{c}t{turn}:{reply}\n".encode())
        print(f"c{c}t{turn} len={len(reply)}", flush=True)
print("PARITY_HASH", h.hexdigest())
