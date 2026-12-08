#!/usr/bin/env python3
"""A/B 的 greedy 一致性检查（2026-12-02）。

同一二进制、同一提示词、temperature=0：base 与 mixed 的输出应逐 token 一致。
打印 content / reasoning 的 sha256 与前 200 字，便于两档对比。
用法：python3 ~/tools/ab-greedy-check.py [tag]
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8091/v1/chat/completions"
KEY = Path("/home/cloud/logs/strata-api-key.txt").read_text().strip()
PROMPT = ("用三句话解释什么是 MoE 稀疏专家模型，不要用列表，不要用标题。"
          "然后再用一句话说明它为什么适合显存受限的推理。")
TAG = sys.argv[1] if len(sys.argv) > 1 else "run"

payload = {"model": "qwen3.8-flash", "max_tokens": 600, "temperature": 0,
           "messages": [{"role": "user", "content": PROMPT}]}
req = urllib.request.Request(URL, data=json.dumps(payload).encode(), method="POST")
req.add_header("Content-Type", "application/json")
req.add_header("Authorization", "Bearer " + KEY)
with urllib.request.urlopen(req, timeout=300) as r:
    d = json.loads(r.read())
msg = (d.get("choices") or [{}])[0].get("message") or {}
content = msg.get("content") or ""
reasoning = msg.get("reasoning_content") or ""
finish = (d.get("choices") or [{}])[0].get("finish_reason")
print(f"tag={TAG} finish={finish}")
print("content_sha256=", hashlib.sha256(content.encode()).hexdigest())
print("reasoning_sha256=", hashlib.sha256(reasoning.encode()).hexdigest())
print(f"content_chars={len(content)} reasoning_chars={len(reasoning)}")
print("content_head=", content[:200].replace("\n", " "))
print("reasoning_head=", reasoning[:120].replace("\n", " "))
Path(f"/tmp/ab-greedy-{TAG}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")