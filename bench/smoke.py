#!/usr/bin/env python3
"""冒烟测试：确认 Strata 服务端工具调用 / 图像 / 流式 / 思考档的真实行为。"""
import base64
import json
import os
import time

import httpx

# 默认直连引擎（回环 8090）；STRATA_BASE=http://127.0.0.1:8080 可测经 RAG 代理的端到端
BASE = os.environ.get("STRATA_BASE", "http://127.0.0.1:8090")
KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()
H = {"Authorization": f"Bearer {KEY}"}
C = httpx.Client(base_url=BASE, headers=H, timeout=600)


def show(tag, tx, data):
    print(f"\n=== {tag} ({tx:.1f}s) ===")
    print(json.dumps(data, ensure_ascii=False)[:900])


# 1) 非流式基础 + timings
t0 = time.time()
r = C.post("/v1/chat/completions", json={
    "model": "strata", "max_tokens": 48, "reasoning_effort": "none",
    "messages": [{"role": "user", "content": "用一句话说明水的沸点。"}]})
d = r.json()
show("1 非流式", time.time() - t0,
     {"usage": d.get("usage"), "timings": d.get("timings"),
      "finish": d["choices"][0].get("finish_reason"),
      "msg_keys": list(d["choices"][0]["message"].keys()),
      "content": d["choices"][0]["message"].get("content", "")[:120]})

# 2) 流式：chunk 结构与 TTFT
t0 = time.time()
ttft = None
chunks = 0
kinds = set()
usage_chunk = None
with C.stream("POST", "/v1/chat/completions", json={
        "model": "strata", "max_tokens": 48, "reasoning_effort": "none",
        "stream": True, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": "用一句话说明水的凝固点。"}]}) as s:
    for line in s.iter_lines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        chunks += 1
        j = json.loads(payload)
        if ttft is None:
            ttft = time.time() - t0
        delta = (j.get("choices") or [{}])[0].get("delta", {})
        kinds.update(delta.keys())
        if j.get("usage"):
            usage_chunk = j["usage"]
show("2 流式", time.time() - t0,
     {"ttft": round(ttft, 2), "chunks": chunks, "delta_keys": sorted(kinds),
      "usage_in_stream": usage_chunk})

# 3) 工具调用（2 个工具，要求必须调用）
tools = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "查询指定城市的当前天气",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "城市名"},
            "unit": {"type": "string", "enum": ["c", "f"]}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "get_time", "description": "查询指定城市的当前时间",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}},
]
t0 = time.time()
r = C.post("/v1/chat/completions", json={
    "model": "strata", "max_tokens": 256, "reasoning_effort": "none", "tools": tools,
    "messages": [{"role": "user", "content": "杭州和北京现在的天气怎么样？顺便告诉我杭州现在几点。"}]})
d = r.json()
m = d["choices"][0]["message"]
show("3 工具调用", time.time() - t0,
     {"finish": d["choices"][0].get("finish_reason"), "tool_calls": m.get("tool_calls"),
      "content": (m.get("content") or "")[:100], "usage": d.get("usage")})

# 4) 图像（1 张真实截图）
img = sorted(__import__("pathlib").Path("/home/cloud/bench/data/real_imgs").glob("*.png"))[0]
b64 = base64.b64encode(img.read_bytes()).decode()
t0 = time.time()
r = C.post("/v1/chat/completions", json={
    "model": "strata", "max_tokens": 96, "reasoning_effort": "none",
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "这张图里大概是什么内容？一句话。"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]})
d = r.json()
show("4 图像", time.time() - t0,
     {"file": img.name, "kb": len(img.read_bytes()) // 1024, "usage": d.get("usage"),
      "content": (d["choices"][0]["message"].get("content") or "")[:120]})

# 5) 思考档 high
t0 = time.time()
r = C.post("/v1/chat/completions", json={
    "model": "strata", "max_tokens": 512, "reasoning_effort": "high",
    "messages": [{"role": "user", "content": "鸡兔同笼：35 个头，94 只脚，各几只？"}]})
d = r.json()
m = d["choices"][0]["message"]
rc = m.get("reasoning_content") or ""
show("5 思考 high", time.time() - t0,
     {"usage": d.get("usage"), "reasoning_len": len(rc),
      "content": (m.get("content") or "")[:120]})

# 6) 服务端 /metrics 最近请求记录
m = C.get("/metrics").json()
last = (m.get("requests") or [])[:6]
print("\n=== 6 /metrics 最近记录 ===")
for rec in last:
    print({k: rec.get(k) for k in ("duration_s", "finish", "prompt_tokens", "reused",
                                   "output_tokens", "prompt_ms", "decode_tok_s",
                                   "hit_rate", "drafts_offered", "drafts_accepted")})
print("\nlive:", json.dumps(m.get("live"), ensure_ascii=False))
