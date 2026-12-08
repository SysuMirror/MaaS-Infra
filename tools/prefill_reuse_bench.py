import json, time, urllib.request, sys
KEY=open('/home/cloud/logs/strata-api-key.txt').read().strip()
URL='http://127.0.0.1:8093/v1/chat/completions'
# long shared prefix (~24K tokens) + a question; send twice -> 2nd should reuse prefix KV
prefix = "背景资料：" + ("分布式推理服务通过连续批处理、分页注意力、前缀缓存与分块预填充支撑高并发长上下文。"*1200)
def ask(q):
    msgs=[{"role":"system","content":prefix},{"role":"user","content":q}]
    b=json.dumps({"model":"qwen3.8-flash","messages":msgs,"max_tokens":32,"temperature":0}).encode()
    r=urllib.request.Request(URL,data=b,headers={"Content-Type":"application/json","x-api-key":KEY})
    t=time.perf_counter()
    with urllib.request.urlopen(r,timeout=300) as resp:
        # stream to measure TTFT
        ttft=None
        for line in resp:
            if line.startswith(b'data:') and b'"content"' in line and ttft is None:
                ttft=time.perf_counter()-t
        d=None
    return ttft, time.perf_counter()-t
# non-stream simpler: measure total wall for short gen (prefill dominated)
def ask2(q):
    msgs=[{"role":"system","content":prefix},{"role":"user","content":q}]
    b=json.dumps({"model":"qwen3.8-flash","messages":msgs,"max_tokens":16,"temperature":0,"stream":False}).encode()
    r=urllib.request.Request(URL,data=b,headers={"Content-Type":"application/json","x-api-key":KEY})
    t=time.perf_counter(); d=json.loads(urllib.request.urlopen(r,timeout=300).read()); return time.perf_counter()-t, d.get('usage',{})
w1,u1=ask2("第一问：总结。"); print(f"cold prefill wall={w1*1000:.0f}ms usage={u1}")
w2,u2=ask2("第二问：再总结。"); print(f"warm reuse wall={w2*1000:.0f}ms usage={u2}")
print(f"prefill reuse speedup: {w1/max(w2,1e-9):.2f}x")
