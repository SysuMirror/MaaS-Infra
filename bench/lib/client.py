"""异步流式客户端：精确记录 TTFT / 每 token 间隔 / 工具调用 / usage。"""
import asyncio
import json
import time

import httpx

CHAT = "/v1/chat/completions"


def _accumulate_tool_calls(acc, deltas):
    """SSE 增量 tool_calls → 完整列表（按 index 合并 arguments 分片）。"""
    for d in deltas:
        i = d.get("index", 0)
        while len(acc) <= i:
            acc.append({"id": None, "type": "function",
                        "function": {"name": None, "arguments": ""}})
        t = acc[i]
        if d.get("id"):
            t["id"] = d["id"]
        fn = d.get("function") or {}
        if fn.get("name"):
            t["function"]["name"] = fn["name"]
        if fn.get("arguments"):
            t["function"]["arguments"] += fn["arguments"]


async def one_request(client, body, tag="", meta=None):
    """发一个流式请求，返回逐请求记录 dict。绝不抛异常（错误进 rec.error）。"""
    rec = {"tag": tag, "wall0": time.time(), "meta": meta or {}}
    t0 = time.perf_counter()
    content, reasoning = [], []
    tool_calls = []
    tok_t, think_t, tool_t = [], [], []
    first_any = None
    usage = None
    finish = None
    n_chunks = 0
    try:
        async with client.stream("POST", CHAT, json=body,
                                 timeout=httpx.Timeout(1800, connect=10)) as r:
            rec["http_status"] = r.status_code
            rec["t_headers"] = time.perf_counter() - t0
            if r.status_code != 200:
                raw = (await r.aread())[:400].decode(errors="replace")
                rec["error"] = f"HTTP {r.status_code}: {raw}"
                rec["t_end"] = time.perf_counter() - t0
                return rec
            if "event-stream" not in (r.headers.get("content-type") or ""):
                # 服务端对某些请求会整包返回 JSON（非流式回退）
                raw = (await r.aread()).decode(errors="replace")
                rec["buffered"] = True
                try:
                    j = json.loads(raw)
                    ch = (j.get("choices") or [{}])[0]
                    m = ch.get("message") or {}
                    now = time.perf_counter() - t0
                    rec.update({"ttft": now, "ttft_content": now,
                                "content": m.get("content") or "",
                                "reasoning": m.get("reasoning_content") or "",
                                "tool_calls": m.get("tool_calls"),
                                "finish_reason": ch.get("finish_reason"),
                                "usage": j.get("usage"), "timings": j.get("timings"),
                                "n_chunks": 0})
                    rec["n_tok_streamed"] = len(rec["content"]) + len(rec["reasoning"])
                except Exception as e:
                    rec["error"] = f"buffered parse: {e!r}: {raw[:200]}"
                rec["t_end"] = time.perf_counter() - t0
                rec["wall1"] = time.time()
                if rec.get("usage") and rec["t_end"]:
                    rec["client_tok_s"] = rec["usage"].get(
                        "completion_tokens", 0) / rec["t_end"]
                return rec
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                n_chunks += 1
                j = json.loads(payload)
                if j.get("usage"):
                    usage = j["usage"]
                choices = j.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                d = ch.get("delta") or {}
                now = time.perf_counter() - t0
                if d.get("content"):
                    if first_any is None:
                        first_any = now
                    content.append(d["content"])
                    tok_t.append(now)
                if d.get("reasoning_content"):
                    if first_any is None:
                        first_any = now
                    reasoning.append(d["reasoning_content"])
                    tok_t.append(now)
                    think_t.append(now)
                if d.get("tool_calls"):
                    if first_any is None:
                        first_any = now
                    tool_t.append(now)
                    _accumulate_tool_calls(tool_calls, d["tool_calls"])
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    except Exception as e:  # 超时/断连都记录下来
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["t_end"] = time.perf_counter() - t0
    rec["wall1"] = time.time()
    rec.update({
        "ttft": first_any,                 # 首个内容/思考/工具 token
        "ttft_content": tok_t[0] if content or reasoning else (
            tool_t[0] if tool_t else None),
        "n_chunks": n_chunks,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": tool_calls or None,
        "finish_reason": finish,
        "usage": usage,
        "n_tok_streamed": len(tok_t),
        "token_times": [round(t, 3) for t in tok_t] if len(tok_t) <= 5000 else None,
    })
    if len(tok_t) >= 2:
        gaps = [b - a for a, b in zip(tok_t, tok_t[1:])]
        rec["tpot"] = (tok_t[-1] - tok_t[0]) / (len(tok_t) - 1)
        rec["gap_p50"] = sorted(gaps)[len(gaps) // 2]
        rec["gap_max"] = max(gaps)
    if len(think_t) >= 1 and len(tok_t) > len(think_t):
        rec["t_first_content_after_think"] = next(
            (t for t in tok_t if t > think_t[-1]), None)
    if usage and rec["t_end"]:
        # 客户端口径 tok/s：用 usage.completion_tokens / 总时长（近似）
        rec["client_tok_s"] = usage.get("completion_tokens", 0) / rec["t_end"]
    return rec


async def burst(specs, concurrency=None, base_url="http://127.0.0.1:8080",
                api_key=None):
    """并发发一批请求（同一批同时起跑），返回记录列表（与入参顺序一致）。"""
    limits = httpx.Limits(max_connections=max(64, len(specs) + 8),
                          max_keepalive_connections=32)
    sem = asyncio.Semaphore(concurrency or len(specs))
    gate = asyncio.Event()

    async with httpx.AsyncClient(base_url=base_url,
                                 headers={"Authorization": f"Bearer {api_key}"},
                                 limits=limits) as client:
        async def run_one(spec):
            async with sem:
                await gate.wait()
                return await one_request(client, spec["body"], spec.get("tag", ""),
                                         spec.get("meta"))
        tasks = [asyncio.create_task(run_one(s)) for s in specs]
        await asyncio.sleep(0.05)  # 让所有协程挂到 gate 上
        gate.set()
        return await asyncio.gather(*tasks)
