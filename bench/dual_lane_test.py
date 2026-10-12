#!/usr/bin/env python3
"""dual_lane_test.py - 双实例（每卡一完整模型）车道测试

矩阵：
  solo-A / solo-B : 各引擎单独 1 路（基线）
  1+1             : 两引擎各 1 路同时（对比 split 的 2 路 47/47）
  2+2             : 各 2 路（对比 split 的 4 路 149 聚合）
  iso             : B 灌 60k 长 prefill 的同时测 A 的 TTFT（隔离性）

直连引擎端口（8091=A/GPU0, 8092=B/GPU1），绕过代理。每路 512 token 长回答、贪心、唯一前缀。
"""
import json, random, string, sys, threading, time, urllib.request

KEY = open('/home/cloud/logs/strata-api-key.txt').read().strip()
URL = {'A': 'http://127.0.0.1:8091', 'B': 'http://127.0.0.1:8092'}


def words(n, seed):
    rng = random.Random(seed)
    return ' '.join(''.join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9))) for _ in range(n))


def one_stream(tag, url, prompt_words, max_tokens, out, barrier=None):
    body = {"model": "qwen3.8-flash-next-iq3_xxs",
            "messages": [{"role": "user", "content": f"[{tag}-{random.randrange(1<<30)}] {words(prompt_words, hash(tag)&0xffff)}\n请从 1 数到 400，每行一个数字。"}],
            "max_tokens": max_tokens, "stream": True, "temperature": 0}
    req = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
    if barrier: barrier.wait()
    t0 = time.time(); first = None; n = 0
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode('utf-8', 'replace').strip()
                if not line.startswith('data:'): continue
                d = line[5:].strip()
                if d == '[DONE]': break
                try: j = json.loads(d)
                except Exception: continue
                ch = (j.get('choices') or [{}])[0].get('delta') or {}
                if ch.get('content') or ch.get('reasoning_content'):
                    if first is None: first = time.time()
                    n += 1
        out[tag] = {'ttft': (first or t0) - t0, 'tok': n, 'wall': time.time() - t0,
                    'dec': n / max(0.001, (time.time()) - (first or t0)), 'err': None}
    except Exception as e:
        out[tag] = {'ttft': None, 'tok': n, 'wall': time.time() - t0, 'dec': 0, 'err': str(e)}


def run_case(name, plan):
    """plan: list of (tag, engine, words, max_tokens)"""
    out = {}; threads = []; barrier = threading.Barrier(len(plan)) if len(plan) > 1 else None
    for tag, eng, w, mt in plan:
        threads.append(threading.Thread(target=one_stream, args=(tag, URL[eng], w, mt, out, barrier)))
    for t in threads: t.start()
    for t in threads: t.join()
    tot = sum(o['tok'] for o in out.values()); wall = max(o['wall'] for o in out.values())
    parts = [f"{tag}:{o['tok']}tok dec={o['dec']:.1f} ttft={o['ttft']:.1f}s{' ERR:'+o['err'] if o['err'] else ''}" for tag, o in out.items()]
    print(f"  {name:8s} 聚合 {tot/wall:6.1f} tok/s ({tot} tok / {wall:.1f}s) | " + " | ".join(parts))
    return tot / wall


def main():
    print("== 双实例车道测试（直连引擎，贪心，512 token） ==")
    run_case('solo-A', [('sA', 'A', 400, 512)])
    run_case('solo-B', [('sB', 'B', 400, 512)])
    run_case('1+1', [('a1', 'A', 400, 512), ('b1', 'B', 400, 512)])
    run_case('2+2', [('a1', 'A', 400, 512), ('a2', 'A', 500, 512),
                     ('b1', 'B', 400, 512), ('b2', 'B', 500, 512)])
    # 隔离性：B 灌 60k 全新长 prefill（约 18-20s 读取），同时 A 发短请求测 TTFT
    print("  -- 隔离测试：B 读 60k 长文档的同时，A 测短请求 TTFT --")
    out = {}; barrier = threading.Barrier(2)
    tb = threading.Thread(target=one_stream, args=('B-long', URL['B'], 45000, 64, out, barrier))
    ta = threading.Thread(target=one_stream, args=('A-short', URL['A'], 150, 256, out, barrier))
    ta.start(); tb.start(); ta.join(); tb.join()
    for tag in ('A-short', 'B-long'):
        o = out[tag]
        print(f"    {tag:8s} ttft={o['ttft']:.2f}s tok={o['tok']} dec={o['dec']:.1f}{(' ERR:'+o['err']) if o['err'] else ''}")


if __name__ == '__main__':
    main()
