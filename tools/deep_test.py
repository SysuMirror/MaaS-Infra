#!/usr/bin/env python3
"""Deep tests: speed matrix (context x concurrency -> TTFT/decode), agent prefix-reuse TTFT,
needle-in-haystack recall.  Usage: deep_test.py <profile> <mode>  mode=speed|reuse|recall
"""
import json, time, urllib.request, sys, concurrent.futures as cf, statistics

PROF = sys.argv[1] if len(sys.argv) > 1 else '/home/cloud/deploy/engines/profiles/qwen4-iq3-2gpu/strata.json'
MODE = sys.argv[2] if len(sys.argv) > 2 else 'speed'
CFG = json.load(open(PROF)); KEY = CFG['api_key']; URL = 'http://127.0.0.1:8093/v1/chat/completions'

def call(msgs, max_tokens, stream=True):
    body = json.dumps({"model":"qwen3.8-flash","messages":msgs,"max_tokens":max_tokens,"temperature":0,"stream":stream}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type":"application/json","x-api-key":KEY})
    t0=time.perf_counter(); ttft=None; n=0; last=t0; gaps=[]
    with urllib.request.urlopen(req, timeout=600) as r:
        if stream:
            for raw in r:
                line=raw.decode('utf-8','replace').strip()
                if not line.startswith('data:'): continue
                d=line[5:].strip()
                if d=='[DONE]': break
                try: j=json.loads(d)
                except: continue
                delta=j.get('choices',[{}])[0].get('delta',{})
                if delta.get('content') or delta.get('reasoning_content'):
                    now=time.perf_counter()
                    if ttft is None: ttft=now-t0
                    else: gaps.append(now-last)
                    last=now; n+=1
        else:
            j=json.loads(r.read()); n=j.get('usage',{}).get('completion_tokens',0)
    wall=time.perf_counter()-t0
    return {"ttft":ttft or wall, "wall":wall, "tokens":n, "decode":n/max(wall-(ttft or 0),1e-9), "maxgap":max(gaps) if gaps else 0}

def filler(ntok):
    # ~ntok tokens of neutral text
    unit="分布式推理服务通过连续批处理与分页注意力支撑高并发长上下文。"  # ~25 tokens
    return unit * max(1, ntok//25)

if MODE=='speed':
    print("=== 速度矩阵: context x concurrency (TTFT / decode tok/s) ===")
    for ctx in [64, 2000, 8000, 32000]:
        prompt = filler(ctx) + "\n问题：用一句话总结。"
        for conc in [1,4,8]:
            def one(_): return call([{"role":"user","content":prompt}], 128)
            with cf.ThreadPoolExecutor(max_workers=conc) as ex:
                rs=list(ex.map(one, range(conc)))
            ttft=statistics.median(r['ttft'] for r in rs)
            dec=statistics.median(r['decode'] for r in rs)
            agg=sum(r['tokens'] for r in rs)/max(r['wall'] for r in rs)
            print(f"ctx~{ctx:>6} conc={conc:>2}: TTFT={ttft:.2f}s decode={dec:.1f} tok/s agg={agg:.1f}")

elif MODE=='reuse':
    print("=== Agent 式前缀复用: 共享系统前缀, 多轮 TTFT ===")
    sysp = "你是助手。背景资料：" + filler(6000)   # ~6K shared prefix
    hist=[{"role":"system","content":sysp}]
    for turn in range(6):
        hist.append({"role":"user","content":f"第{turn}轮：一句话要点。"})
        r=call(hist, 64)
        hist.append({"role":"assistant","content":"要点回复。"})
        print(f"turn{turn}: TTFT={r['ttft']:.3f}s wall={r['wall']:.2f}s")

elif MODE=='recall':
    print("=== 上下文召回 (needle-in-haystack) ===")
    needle = "秘密代码是 XJ-7391。"
    for depth_pct in [10, 50, 90]:
        ctx = filler(16000)
        pos = int(len(ctx)*depth_pct/100)
        hay = ctx[:pos] + needle + ctx[pos:]
        msgs=[{"role":"user","content":hay+"\n\n问题：秘密代码是什么？只答代码。"}]
        body=json.dumps({"model":"qwen3.8-flash","messages":msgs,"max_tokens":200,"temperature":0,"stream":False}).encode()
        req=urllib.request.Request(URL,data=body,headers={"Content-Type":"application/json","x-api-key":KEY})
        t=time.perf_counter(); d=json.loads(urllib.request.urlopen(req,timeout=300).read()); dt=time.perf_counter()-t
        ans=d['choices'][0]['message'].get('content') or ''
        ok = 'XJ-7391' in ans or '7391' in ans
        print(f"depth{depth_pct}% (~16K ctx): recall={'OK' if ok else 'FAIL'} ttft+gen={dt:.1f}s ans={ans[:40]!r}")
