#!/usr/bin/env python3
"""channel_test.py - 双通道（模型 ID 路由）测试台

走真实网关 :8080，用模型 ID 分道：
  strata-a = 快道（8091/GPU0/核0-15）  strata-b = 普道（8092/GPU1/核38-53）

用例：
  needle <model> <tokens>   长上下文 RAG 组装 + 针召回（超 262k 原生窗口走组装）
  conc  <model> <N>         N 路并发短请求（每路 256 token）
  ctxbatch <model> <N> <k>  N 路 × k-token 全新长提示词并发（prefill 串行化观察）
  mixed                     A 道测速的同时 B 道 4 路并发（隔离性，经网关）

长上下文的完整回答写入 ~/bench/answers/（不散落）。
"""
import argparse, json, os, random, string, sys, threading, time, urllib.request
from pathlib import Path

GATE = 'http://127.0.0.1:8080'
KEY = open('/home/cloud/logs/strata-api-key.txt').read().strip()
ANSWERS = Path('/home/cloud/bench/answers')
ANSWERS.mkdir(exist_ok=True)


def words(n, seed):
    rng = random.Random(seed)
    return ' '.join(''.join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9))) for _ in range(n))


def stream_once(model, prompt, max_tokens, tag, out, barrier=None):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "stream": True, "temperature": 0}
    req = urllib.request.Request(GATE + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
    if barrier:
        barrier.wait()
    t0 = time.time(); first = None; n = 0; text = ''
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode('utf-8', 'replace').strip()
                if not line.startswith('data:'):
                    continue
                d = line[5:].strip()
                if d == '[DONE]':
                    break
                try:
                    j = json.loads(d)
                except Exception:
                    continue
                ch = (j.get('choices') or [{}])[0].get('delta') or {}
                piece = ch.get('content') or ch.get('reasoning_content') or ''
                if piece:
                    if first is None:
                        first = time.time()
                    n += 1
                    if len(text) < 4000:
                        text += piece
        out[tag] = {'ttft': (first or t0) - t0, 'tok': n, 'wall': time.time() - t0,
                    'dec': n / max(0.001, time.time() - (first or t0)), 'text': text, 'err': None}
    except Exception as e:
        out[tag] = {'ttft': None, 'tok': n, 'wall': time.time() - t0, 'dec': 0, 'text': text, 'err': str(e)}


def show(name, out):
    tot = sum(o['tok'] for o in out.values()); wall = max(o['wall'] for o in out.values())
    parts = [f"{t}: {o['tok']}tok ttft={o['ttft']:.1f}s dec={o['dec']:.1f}{(' ERR:' + o['err']) if o['err'] else ''}"
             for t, o in sorted(out.items())]
    print(f"  {name}: 聚合 {tot / wall:.1f} tok/s | " + " | ".join(parts))
    return tot / wall


def t_needle(model, n_tokens, depth=0.5):
    """depth: 标记在文档中的深度比例（0.5=中间、0.95=接近末尾=落在 RAG 最近窗口内）"""
    marker = 'zxqv' + str(random.randrange(10**6, 10**7))
    words_total = int(n_tokens / 3.4)
    before = int(words_total * depth)
    after = words_total - before
    half = words(before, 7)
    tail = words(after, 9)
    prompt = (f"文档开始。\n{half}\n本段唯一的秘密代码是 {marker}，请记住。\n{tail}\n文档结束。\n"
              f"请只回复上面文档里的秘密代码。")
    out = {}
    print(f"== needle {model} ~{n_tokens} tok depth={depth}（经网关，标记 {marker}） ==")
    stream_once(model, prompt, 512, 'needle', out)
    o = out['needle']
    ok = marker in o['text']
    print(f"  TTFT {o['ttft']:.1f}s | 解码 {o['dec']:.1f} tok/s | 召回: {'✅ YES' if ok else '❌ NO'}"
          f"{(' ERR:' + o['err']) if o['err'] else ''}")
    (ANSWERS / f'needle-{model}-{int(n_tokens)}-d{depth}-{time.strftime("%H%M%S")}.md').write_text(
        f"# needle {model} ~{n_tokens} tok depth={depth}\n召回: {'YES' if ok else 'NO'} 标记: {marker}\nTTFT {o['ttft']:.1f}s\n\n{o['text']}\n",
        encoding='utf-8')
    return ok


def t_turns(model, total_k=290, turn_k=7):
    """多轮 agent 会话形态（真实场景）：第 1 轮埋事实，中间几十轮填充，最后一句短问题问第 1 轮的事。
    总 token 超原生窗口 → 走 RAG 组装；查询=最后一条短消息（干净的检索信号）。"""
    marker = 'AUD-' + str(random.randrange(10**6, 10**7))
    per_turn = words(int(turn_k * 1000 / 3.4), 1)
    msgs = [{"role": "user", "content": f"第1轮：年度财务审计工作已完成，合规报告的编号是 {marker}。"
                                        f"请记录这个编号。{per_turn}"},
            {"role": "assistant", "content": "已记录。"}]
    chars = len(per_turn)
    i = 2
    while chars / 3.4 < total_k * 1000:
        t = words(int(turn_k * 1000 / 3.4), i)
        msgs.append({"role": "user", "content": f"第{i}轮：{t}\n本轮无问题。"})
        msgs.append({"role": "assistant", "content": "收到。"})
        chars += len(t)
        i += 1
    msgs.append({"role": "user", "content": "第1轮里提到的年度财务审计合规报告编号是什么？请只回复编号。"})
    print(f"== turns {model}: {i} 轮 ≈{int(sum(len(m['content']) for m in msgs) / 3.4)} tok（标记 {marker}） ==")
    body = json.dumps({"model": model, "messages": msgs, "max_tokens": 512, "stream": True,
                       "temperature": 0}).encode()
    req = urllib.request.Request(GATE + '/v1/chat/completions', data=body,
                                 headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
    t0 = time.time(); first = None; text = ''; n = 0
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'):
                continue
            d = line[5:].strip()
            if d == '[DONE]':
                break
            try:
                j = json.loads(d)
            except Exception:
                continue
            ch = (j.get('choices') or [{}])[0].get('delta') or {}
            p = ch.get('content') or ch.get('reasoning_content') or ''
            if p:
                if first is None:
                    first = time.time()
                n += 1
                if len(text) < 4000:
                    text += p
    ok = marker in text
    print(f"  TTFT {(first or t0)-t0:.1f}s | 解码 {n/max(0.001, time.time()-(first or t0)):.1f} tok/s | "
          f"召回: {'✅ YES' if ok else '❌ NO'}")
    (ANSWERS / f'turns-{model}-{i}turns-{time.strftime("%H%M%S")}.md').write_text(
        f"# turns {model} {i} 轮 标记 {marker}\n召回: {'YES' if ok else 'NO'}\n\n{text}\n", encoding='utf-8')
    return ok


def t_conc(model, n):
    print(f"== conc {model} ×{n}（8 路并发能力，每路 256 tok，经网关） ==")
    out = {}; barrier = threading.Barrier(n)
    ts = [threading.Thread(target=stream_once,
                           args=(model, f"[{i}-{random.randrange(1<<30)}] {words(200, i)}\n请从 1 数到 200，每行一个。",
                                 256, f'c{i}', out, barrier)) for i in range(n)]
    t0 = time.time()
    for t in ts: t.start()
    for t in ts: t.join()
    ok = sum(1 for o in out.values() if not o['err'])
    print(f"  完成 {ok}/{n}，总时长 {time.time()-t0:.1f}s")
    return show('conc', out)


def t_ctxbatch(model, n, k):
    print(f"== ctxbatch {model} ×{n} 路 × {k} tok 全新提示词（prefill 串行化观察） ==")
    out = {}; barrier = threading.Barrier(n)
    ts = [threading.Thread(target=stream_once,
                           args=(model, f"[ctx{i}-{random.randrange(1<<30)}] {words(int(k/3.4), 100+i)}\n"
                                        "文末只回复：收到",
                                 200, f'x{i}', out, barrier)) for i in range(n)]
    t0 = time.time()
    for t in ts: t.start()
    for t in ts: t.join()
    ttfts = sorted(o['ttft'] for o in out.values() if o['ttft'])
    print(f"  TTFT 排队形态: min={ttfts[0]:.1f}s med={ttfts[len(ttfts)//2]:.1f}s max={ttfts[-1]:.1f}s "
          f"(间距 {(ttfts[-1]-ttfts[0])/max(1,len(ttfts)-1):.1f}s/个)")
    return show('ctxbatch', out)


def t_mixed():
    print("== mixed: B 道 4 路并发 × 16k 提示词 的同时 A 道测单路速度 ==")
    outA = {}; outB = {}
    b_barrier = threading.Barrier(4)
    tsB = [threading.Thread(target=stream_once,
                            args=('strata-b', f"[mx{i}-{random.randrange(1<<30)}] {words(int(16000/3.4), 300+i)}\n"
                                              "文末只回复：收到", 200, f'b{i}', outB, b_barrier)) for i in range(4)]
    for t in tsB: t.start()
    time.sleep(1.0)
    stream_once('strata-a', f"[fast-{random.randrange(1<<30)}] {words(300, 42)}\n请从 1 数到 300，每行一个。",
                300, 'fast-A', outA)
    for t in tsB: t.join()
    a = outA['fast-A']
    print(f"  快道 A（普道 4×16k prefill 期间）: dec={a['dec']:.1f} tok/s ttft={a['ttft']:.1f}s")
    show('普道 B', outB)
    return a['dec']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['needle', 'conc', 'ctxbatch', 'mixed', 'turns', 'all'])
    ap.add_argument('--model', default='strata-b')
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--k', type=int, default=16000)
    ap.add_argument('--depth', type=float, default=0.5)
    ap.add_argument('--total-k', type=int, default=290, help='turns：会话总 token（千）')
    ap.add_argument('--turn-k', type=int, default=7, help='turns：每轮大约 token（千）')
    a = ap.parse_args()
    if a.cmd == 'needle':
        t_needle(a.model, a.n, a.depth)
    if a.cmd == 'turns':
        t_turns(a.model, a.total_k, a.turn_k)
    elif a.cmd == 'all':
        t_needle('strata-a', 300000)
        t_needle('strata-b', 300000)
    if a.cmd in ('conc', 'all'):
        t_conc('strata-a', 8)
        t_conc('strata-b', 8)
    if a.cmd in ('ctxbatch', 'all'):
        t_ctxbatch(a.model, a.n, a.k)
    if a.cmd == 'mixed':
        t_mixed()


if __name__ == '__main__':
    main()
