#!/usr/bin/env python3
"""Curated quality benchmark: GSM8K-style math + reasoning + factual (known answers).
Greedy, extract the final answer, score accuracy. A practical LLM quality 跑分.
Usage: quality_bench.py <profile>
"""
import json, re, urllib.request, sys
PROF = sys.argv[1] if len(sys.argv)>1 else '/home/cloud/deploy/engines/profiles/qwen4-iq3-2gpu/strata.json'
CFG=json.load(open(PROF)); KEY=CFG['api_key']; URL='http://127.0.0.1:8093/v1/chat/completions'

# (question, expected_substring_match_list) — math answers numeric, factual keywords
Q = [
 ("小明有3个苹果，又买了5个，吃了2个，还剩几个？只答数字。", ["6"]),
 ("一个数乘以7等于63，这个数是多少？只答数字。", ["9"]),
 ("2的10次方是多少？只答数字。", ["1024"]),
 ("一本书200页，每天读25页，几天读完？只答数字。", ["8"]),
 ("直角三角形两直角边3和4，斜边是多少？只答数字。", ["5"]),
 ("1+2+3+...+100等于多少？只答数字。", ["5050"]),
 ("一个班40人，男生占60%，女生几人？只答数字。", ["16"]),
 ("汽车每小时60公里，2.5小时行多少公里？只答数字。", ["150"]),
 ("中国的首都是哪座城市？只答城市名。", ["北京"]),
 ("水的化学式是什么？只答化学式。", ["H2O","H₂O"]),
 ("光合作用主要发生在植物细胞的哪个结构？只答名称。", ["叶绿体"]),
 ("地球绕太阳一圈约多少天？只答整数。", ["365"]),
 ("《红楼梦》的作者是谁？只答姓名。", ["曹雪芹"]),
 ("三角形内角和多少度？只答数字。", ["180"]),
 ("1公里等于多少米？只答数字。", ["1000"]),
 ("如果所有猫都会飞，汤姆是猫，汤姆会飞吗？只答会或不会。", ["会"]),
 ("9.11和9.9哪个大？只答数字。", ["9.9"]),
 ("一个正方形边长5，面积多少？只答数字。", ["25"]),
 ("100减去37等于多少？只答数字。", ["63"]),
 ("一周有几天？只答数字。", ["7"]),
]
def ask(q):
    body=json.dumps({"model":"qwen3.8-flash","messages":[{"role":"user","content":q}],"max_tokens":800,"temperature":0,"stream":False}).encode()
    req=urllib.request.Request(URL,data=body,headers={"Content-Type":"application/json","x-api-key":KEY})
    d=json.loads(urllib.request.urlopen(req,timeout=120).read())
    return d['choices'][0]['message'].get('content') or ''
ok=0
for q,exp in Q:
    a=ask(q)
    hit=any(e in a for e in exp)
    ok+=hit
    print(f"{'OK ' if hit else 'FAIL'} {q[:22]} -> {a[:30]!r}")
print(f"\nQUALITY SCORE: {ok}/{len(Q)} = {100*ok/len(Q):.0f}%")
