#!/usr/bin/env python3
"""Q8 MiniCPM-o 5.5 throughput + mixed-protocol concurrency benchmark.

Measures single-request OpenAI/Anthropic/Realtime latency/tok-s, full-duplex unit latency, and
mixed concurrency (full-duplex WS streaming concurrently with ordinary OpenAI/Anthropic/Realtime
API calls), plus engine log aggregates (fresh vs reused prompt tokens, generated tok/s).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from minicpmo_maas_harness import WSClient, b64_file, http_json, sse_post  # noqa: E402

_ENG_RE = re.compile(r"session \d+: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms "
                     r"\(([\d.]+) tok/s\), (\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\)")


def read_engine_since(path: str, off: int) -> dict:
    try:
        with open(path, "rb") as f:
            f.seek(off)
            txt = f.read().decode("utf-8", "replace")
    except OSError:
        return {}
    agg = {"requests": 0, "generated": 0, "gen_ms": 0.0, "fresh_read": 0, "reused": 0,
           "prompt_tokens": 0, "full_reset_requests": 0, "speeds": []}
    for m in _ENG_RE.finditer(txt):
        p, r, f, pms, prate, g, gms, grate = m.groups()
        agg["requests"] += 1
        agg["prompt_tokens"] += int(p)
        agg["reused"] += int(r)
        agg["fresh_read"] += int(f)
        agg["generated"] += int(g)
        agg["gen_ms"] += float(gms)
        agg["speeds"].append(float(grate))
        if int(p) >= 64 and int(r) == 0:
            agg["full_reset_requests"] += 1
    if agg["generated"]:
        agg["gen_tok_s"] = round(agg["generated"] / (agg["gen_ms"] / 1000.0), 1) if agg["gen_ms"] > 0 else None
        agg["prompt_read_tok_s"] = round(agg["fresh_read"] / (agg["gen_ms"] / 1000.0), 1) if False else None
    agg.pop("speeds", None)
    if agg["gen_ms"] > 0:
        agg["gen_tok_s"] = round(agg["generated"] / (agg["gen_ms"] / 1000.0), 1)
    else:
        agg["gen_tok_s"] = None
    return agg


def log_off(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def openai_stream(port: int, prompt: str, max_tokens: int = 64, timeout: float = 180.0) -> dict:
    base = f"http://127.0.0.1:{port}"
    body = {"model": "MiniCPM-o-5.5", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "stream": True}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    t_first = None
    text = ""
    usage = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            c = json.loads(p)
            chunks += 1
            d = c["choices"][0].get("delta") or {}
            if d.get("content"):
                if t_first is None:
                    t_first = time.time()
                text += d["content"]
            if c.get("usage"):
                usage = c["usage"]
    t_end = time.time()
    comp = (usage or {}).get("completion_tokens") or chunks
    ttft = (t_first - t0) if t_first else (t_end - t0)
    decode_s = max(1e-6, (t_end - (t_first or t0)))
    return {"ttft_s": round(ttft, 3), "total_s": round(t_end - t0, 3), "completion_tokens": comp,
            "chunks": chunks, "decode_tok_s": round(max(0, comp - 1) / decode_s, 1),
            "text": text[:60]}


def anthropic_nonstream(port: int, prompt: str, max_tokens: int = 64) -> dict:
    base = f"http://127.0.0.1:{port}"
    t0 = time.time()
    st, js = http_json("POST", base + "/v1/messages",
                       {"model": "MiniCPM-o-5.5", "max_tokens": max_tokens,
                        "messages": [{"role": "user", "content": prompt}]}, timeout=180)
    dt = time.time() - t0
    assert st == 200, (st, js)
    usage = js.get("usage") or {}
    out = usage.get("output_tokens") or 0
    return {"status": st, "total_s": round(dt, 3), "output_tokens": out,
            "tok_s": round(out / dt, 1) if dt > 0 else None,
            "text": "".join(b.get("text", "") for b in js.get("content", []))[:60]}


def realtime_text(port: int, prompt: str) -> dict:
    ws = WSClient("127.0.0.1", port, "/v1/realtime", timeout=120)
    try:
        t0 = time.time()
        ev = ws.recv_json(timeout=10)
        assert ev and ev["type"] == "session.created", ev
        ws.send_json({"type": "session.update", "session": {"instructions": "You are a helpful assistant.", "modalities": ["text"]}})
        ws.recv_json(timeout=10)
        ws.send_json({"type": "conversation.item.create", "item": {
            "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": prompt}]}})
        ws.recv_json(timeout=10)
        t_req = time.time()
        ws.send_json({"type": "response.create"})
        t_first = None
        text = ""
        while True:
            e = ws.recv_json(timeout=60)
            if e is None:
                raise RuntimeError("realtime ws closed")
            if e.get("type") == "error":
                raise RuntimeError(str(e))
            if e.get("type") == "response.output_text.delta":
                if t_first is None:
                    t_first = time.time()
                text += e.get("delta", "")
            if e.get("type") == "response.done":
                break
        t_end = time.time()
        return {"ttft_s": round((t_first or t_end) - t_req, 3), "total_s": round(t_end - t_req, 3),
                "chars": len(text), "text": text[:60]}
    finally:
        ws.close()


def omni_http_text(port: int, prompt: str) -> dict:
    base = f"http://127.0.0.1:{port}"
    http_json("POST", base + "/v1/stream/omni_init",
              {"media_type": 2,
               "voice_clone_prompt": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
               "assistant_prompt": ""})
    st, js = http_json("POST", base + "/v1/stream/prefill",
                       {"audio_path_prefix": "", "img_path_prefix": "", "text": prompt, "cnt": 1})
    assert st == 200, (st, js)
    t0 = time.time()
    req = urllib.request.Request(base + "/v1/stream/decode", data=json.dumps({"stream": True}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t_first = None
    text = ""
    evs = 0
    with urllib.request.urlopen(req, timeout=120) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            evs += 1
            e = json.loads(p)
            if e.get("content"):
                if t_first is None:
                    t_first = time.time()
                text += e["content"]
    t_end = time.time()
    return {"ttft_s": round((t_first or t_end) - t0, 3), "total_s": round(t_end - t0, 3),
            "events": evs, "text": text[:60]}


def duplex_session(port: int, units: int, use_tts: bool = False, timeout: float = 180.0,
                   stop: threading.Event | None = None) -> dict:
    wav = b64_file("/home/cloud/logs/omni-tts-test/out.wav")
    ws = WSClient("127.0.0.1", port, "/backend", timeout=timeout)
    stats = {"units": 0, "lat_s": [], "listen": 0, "text_events": 0, "audio_events": 0,
             "audio_bytes": 0, "errors": 0, "text": ""}
    try:
        ws.send_json({"type": "session.init", "payload": {
            "mode": "full_duplex", "use_tts": use_tts, "generate_audio": use_tts,
            "system_prompt": "You are a helpful assistant."}})
        ev = ws.recv_json(timeout=30)
        assert ev and ev.get("type") == "session.created", ev
        t0 = time.time()
        for i in range(units):
            if stop is not None and stop.is_set():
                break
            t = time.time()
            ws.send_json({"type": "input.append", "input": {"input_id": f"b{i}", "audio_base64": wav}})
            evs = []
            while True:
                e = ws.recv_json(timeout=timeout)
                if e is None:
                    stats["errors"] += 1
                    raise RuntimeError("duplex ws closed")
                evs.append(e)
                if e.get("type") in ("response.unit.committed", "session.closed", "error"):
                    break
            stats["lat_s"].append(time.time() - t)
            types = [e.get("type") for e in evs]
            if "response.unit.committed" not in types or "error" in types or "session.closed" in types:
                stats["errors"] += 1
                raise RuntimeError(f"duplex unit failed: {evs[-2:]}")
            stats["units"] += 1
            for e in evs:
                if e.get("type") == "response.output.delta":
                    if e.get("kind") == "listen":
                        stats["listen"] += 1
                    elif e.get("kind") == "text":
                        stats["text_events"] += 1
                        stats["text"] += e.get("text", "")
                    elif e.get("kind") == "audio":
                        stats["audio_events"] += 1
                        stats["audio_bytes"] += len(base64.b64decode(e.get("audio", "") or "")) if e.get("audio") else 0
        stats["elapsed_s"] = round(time.time() - t0, 2)
        lat = sorted(stats["lat_s"])
        if lat:
            stats["p50_s"] = round(lat[len(lat) // 2], 3)
            stats["p95_s"] = round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 3)
            stats["max_s"] = round(lat[-1], 3)
        stats.pop("lat_s", None)
        ws.send_json({"type": "session.close"})
        try:
            ws.recv_json(timeout=3)
        except Exception:
            pass
        return stats
    finally:
        ws.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--engine-log", default="/home/cloud/logs/minicpmo-server/engine.log")
    ap.add_argument("--out", default="/home/cloud/docs/reports/evidence-20261230/maas-plugins-q8-final/bench-mixed.json")
    args = ap.parse_args()
    port = args.port
    report = {"phases": {}}

    # A. single-request baselines
    off = log_off(args.engine_log)
    rows = []
    for i in range(3):
        rows.append(openai_stream(port, "请用中文写一段话介绍人工智能的发展历史，约一百字。", 96))
    report["phases"]["single_openai_stream_96"] = {
        "runs": rows,
        "ttft_s_median": round(statistics.median(r["ttft_s"] for r in rows), 3),
        "decode_tok_s_median": round(statistics.median(r["decode_tok_s"] for r in rows), 1),
        "engine": read_engine_since(args.engine_log, off),
    }
    print("A single_openai:", json.dumps(report["phases"]["single_openai_stream_96"], ensure_ascii=False), flush=True)

    off = log_off(args.engine_log)
    r_anth = anthropic_nonstream(port, "请用中文写一段话介绍人工智能的发展历史，约一百字。", 96)
    report["phases"]["single_anthropic_nonstream_96"] = {**r_anth, "engine": read_engine_since(args.engine_log, off)}
    print("A single_anthropic:", json.dumps(report["phases"]["single_anthropic_nonstream_96"], ensure_ascii=False), flush=True)

    off = log_off(args.engine_log)
    r_rt = realtime_text(port, "请用中文写一段话介绍人工智能的发展历史，约一百字。")
    report["phases"]["single_realtime_text"] = {**r_rt, "engine": read_engine_since(args.engine_log, off)}
    print("A single_realtime:", json.dumps(report["phases"]["single_realtime_text"], ensure_ascii=False), flush=True)

    off = log_off(args.engine_log)
    r_omni = omni_http_text(port, "请用中文写一段话介绍人工智能的发展历史，约一百字。")
    report["phases"]["single_omni_http"] = {**r_omni, "engine": read_engine_since(args.engine_log, off)}
    print("A single_omni_http:", json.dumps(report["phases"]["single_omni_http"], ensure_ascii=False), flush=True)

    off = log_off(args.engine_log)
    d_solo = duplex_session(port, 20, use_tts=False)
    report["phases"]["single_duplex_20_units"] = {**d_solo, "engine": read_engine_since(args.engine_log, off)}
    print("A single_duplex:", json.dumps(report["phases"]["single_duplex_20_units"], ensure_ascii=False), flush=True)

    # B. mixed: full-duplex streaming concurrently with ordinary OpenAI / Anthropic / Realtime
    off = log_off(args.engine_log)
    stop = threading.Event()
    res = {}
    errors = []

    def run_duplex():
        try:
            res["duplex"] = duplex_session(port, 40, use_tts=False, stop=stop)
        except Exception as exc:
            errors.append(f"duplex: {exc!r}")

    def run_openai(worker: int, n: int):
        vals = []
        for i in range(n):
            try:
                vals.append(openai_stream(port, "请用中文写一段约五十字短文，主题是春天。", 64))
            except Exception as exc:
                errors.append(f"openai{worker}-{i}: {exc!r}")
        res[f"openai{worker}"] = vals

    def run_anthropic():
        vals = []
        for i in range(3):
            try:
                vals.append(anthropic_nonstream(port, "请用中文写一段约五十字短文，主题是春天。", 64))
            except Exception as exc:
                errors.append(f"anthropic-{i}: {exc!r}")
        res["anthropic"] = vals

    def run_realtime():
        vals = []
        for i in range(3):
            try:
                vals.append(realtime_text(port, "请用中文写一段约五十字短文，主题是春天。"))
            except Exception as exc:
                errors.append(f"realtime-{i}: {exc!r}")
        res["realtime"] = vals

    threads = [threading.Thread(target=run_duplex)]
    threads += [threading.Thread(target=run_openai, args=(w, 4)) for w in range(1, 3)]
    threads += [threading.Thread(target=run_anthropic), threading.Thread(target=run_realtime)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    elapsed = time.time() - t0
    report["phases"]["mixed_duplex_plus_apis"] = {
        "elapsed_s": round(elapsed, 2), "errors": errors, **res,
        "engine": read_engine_since(args.engine_log, off),
    }
    print("B mixed_duplex_apis:", json.dumps(report["phases"]["mixed_duplex_plus_apis"], ensure_ascii=False), flush=True)

    # C. mixed with TTS audio deltas during full-duplex
    off = log_off(args.engine_log)
    stop = threading.Event()
    res2 = {}
    errors2 = []

    def run_duplex_tts():
        try:
            res2["duplex_tts"] = duplex_session(port, 20, use_tts=True, stop=stop)
        except Exception as exc:
            errors2.append(f"duplex_tts: {exc!r}")

    def run_openai_tts_mix():
        vals = []
        for i in range(4):
            try:
                vals.append(openai_stream(port, "请用中文写一段约五十字短文，主题是春天。", 64))
            except Exception as exc:
                errors2.append(f"openai-{i}: {exc!r}")
        res2["openai"] = vals

    th = [threading.Thread(target=run_duplex_tts), threading.Thread(target=run_openai_tts_mix)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join(timeout=300)
    report["phases"]["mixed_duplex_tts_plus_openai"] = {
        "elapsed_s": round(time.time() - t0, 2), "errors": errors2, **res2,
        "engine": read_engine_since(args.engine_log, off),
    }
    print("C mixed_duplex_tts_openai:", json.dumps(report["phases"]["mixed_duplex_tts_plus_openai"], ensure_ascii=False), flush=True)

    # D. two concurrent OpenAI streams only (single-engine serialization effect)
    off = log_off(args.engine_log)
    res3 = {}
    errors3 = []

    def run_pair(w):
        vals = []
        for i in range(3):
            try:
                vals.append(openai_stream(port, "请用中文写一段约五十字短文，主题是春天。", 64))
            except Exception as exc:
                errors3.append(f"pair{w}-{i}: {exc!r}")
        res3[f"w{w}"] = vals

    th = [threading.Thread(target=run_pair, args=(w,)) for w in range(2)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join(timeout=300)
    report["phases"]["concurrent_2x_openai_stream"] = {
        "elapsed_s": round(time.time() - t0, 2), "errors": errors3, **res3,
        "engine": read_engine_since(args.engine_log, off),
    }
    print("D 2x_openai:", json.dumps(report["phases"]["concurrent_2x_openai_stream"], ensure_ascii=False), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("report:", args.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
