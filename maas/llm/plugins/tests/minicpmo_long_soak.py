#!/usr/bin/env python3
"""Long-context / long-duration soak tests for the MiniCPM-o 5.5 service (GPU server).

Covers:
  * long full-duplex streaming (many units, with video acceleration, TTS + PCM delta)
  * long FC duplex streaming (many units, tools, context trimming)
  * long prompts on OpenAI / Anthropic / omni-http (+ over-context rejection)
  * resource drift (server RSS / fd / temp files) and server log trim counts
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from minicpmo_maas_harness import WSClient, b64_file, http_json, sse_post  # noqa: E402


def proc_stats(pid: int | None) -> dict:
    if not pid:
        return {}
    out = {}
    try:
        st = Path(f"/proc/{pid}/status").read_text()
        for line in st.splitlines():
            if line.startswith(("VmRSS:", "VmPeak:", "Threads:")):
                k, v = line.split(":", 1)
                out[k] = v.strip()
        out["fds"] = len(os.listdir(f"/proc/{pid}/fd"))
    except Exception:
        pass
    try:
        tmp = Path("/tmp")
        dirs = [p for p in tmp.glob("minicpmo-plugin-*") if p.is_dir()]
        out["tmp_plugin_dirs"] = len(dirs)
        out["tmp_plugin_files"] = sum(len(list(p.iterdir())) for p in dirs)
    except Exception:
        pass
    return out


def log_offset(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def log_since(path: str, off: int) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(off)
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def duplex_soak(a) -> dict:
    wav = b64_file(a.speech_wav)
    img = b64_file(a.image)
    ws = WSClient("127.0.0.1", a.port, "/backend", timeout=180)
    try:
        ws.send_json({"type": "session.init", "payload": {
            "mode": "full_duplex", "use_tts": a.tts, "generate_audio": a.tts,
            "system_prompt": "You are a helpful assistant."}})
        ev = ws.recv_json(timeout=30)
        assert ev and ev.get("type") == "session.created", ev
        stats = {"units": 0, "text_events": 0, "audio_events": 0, "text_chars": 0,
                 "audio_bytes": 0, "listen": 0, "lat_s": [], "errors": 0}
        t_start = time.time()
        for i in range(a.duplex_units):
            inp = {"input_id": f"soak-{i}", "audio_base64": wav}
            if a.video_every and i % a.video_every == 0:
                inp["video_frames"] = [img]
            t0 = time.time()
            ws.send_json({"type": "input.append", "input": inp})
            evs = []
            while True:
                e = ws.recv_json(timeout=180)
                if e is None:
                    stats["errors"] += 1
                    raise RuntimeError(f"connection closed at unit {i}")
                evs.append(e)
                if e.get("type") in ("response.unit.committed", "session.closed", "error"):
                    break
            stats["lat_s"].append(time.time() - t0)
            types = [e.get("type") for e in evs]
            if "response.unit.committed" not in types or "error" in types or "session.closed" in types:
                stats["errors"] += 1
                raise RuntimeError(f"unit {i} failed: {evs[-2:]}")
            stats["units"] += 1
            for e in evs:
                if e.get("type") == "response.output.delta":
                    k = e.get("kind")
                    if k == "text":
                        stats["text_events"] += 1
                        stats["text_chars"] += len(e.get("text") or "")
                    elif k == "audio":
                        stats["audio_events"] += 1
                        stats["audio_bytes"] += len(e.get("audio") or "") * 3 // 4
                    elif k == "listen":
                        stats["listen"] += 1
            if (i + 1) % a.report_every == 0 or i + 1 == a.duplex_units:
                lats = sorted(stats["lat_s"][-a.report_every:])
                print(f"[duplex] unit {i+1}/{a.duplex_units} elapsed={time.time()-t_start:.1f}s "
                      f"p50={lats[len(lats)//2]:.2f}s max={lats[-1]:.2f}s "
                      f"text={stats['text_chars']} audio={stats['audio_bytes']} "
                      f"listen={stats['listen']} {proc_stats(a.pid)}", flush=True)
        ws.send_json({"type": "session.close"})
        for _ in range(10):
            e = ws.recv_json(timeout=2)
            if e is None or e.get("type") == "session.closed":
                break
        stats["elapsed_s"] = round(time.time() - t_start, 1)
        return stats
    finally:
        ws.close()


def fc_soak(a) -> dict:
    wav = b64_file(a.speech_wav)
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Get current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]
    ws = WSClient("127.0.0.1", a.port, "/backend", timeout=180)
    try:
        ws.send_json({"type": "session.init", "payload": {
            "mode": "full_duplex", "fc_duplex": True, "input_mode": "audio",
            "use_tts": a.tts, "generate_audio": a.tts,
            "system": {"segments": [{"kind": "text",
                                     "text": "You are a helpful assistant. Use tools when asked."}],
                       "tools": tools},
            "config": {"max_spoken_tokens": 12}}})
        ev = ws.recv_json(timeout=30)
        assert ev and ev.get("type") == "session.created", ev
        stats = {"units": 0, "tool_calls": 0, "audio_events": 0, "lat_s": [], "errors": 0}
        t_start = time.time()
        for i in range(a.fc_units):
            t0 = time.time()
            ws.send_json({"type": "input.append", "input": {
                "input_id": f"fcsoak-{i}", "audio_base64": wav}})
            # collect until committed, but answer tool calls synchronously (re-sending input isn't needed:
            # tool_result queues for the NEXT unit by FC design)
            pending_results = []
            evs = []
            while True:
                e = ws.recv_json(timeout=180)
                if e is None:
                    stats["errors"] += 1
                    raise RuntimeError(f"connection closed at FC unit {i}")
                evs.append(e)
                if e.get("type") == "response.tool_call.done" and e.get("call"):
                    cid = e["tool_call_id"]
                    stats["tool_calls"] += 1
                    ws.send_json({"type": "tool_result", "tool_call_id": cid,
                                  "content": '{"weather":"sunny"}'})
                    ws.send_json({"type": "standalone_event", "content": "tick", "event_id": f"e{i}"})
                if e.get("type") == "response.spoken.delta" and e.get("audio"):
                    stats["audio_events"] += 1
                if e.get("type") in ("response.unit.committed", "session.closed", "error"):
                    break
            stats["lat_s"].append(time.time() - t0)
            types = [e.get("type") for e in evs]
            if "response.unit.committed" not in types or "error" in types or "session.closed" in types:
                stats["errors"] += 1
                raise RuntimeError(f"FC unit {i} failed: {evs[-2:]}")
            stats["units"] += 1
            if (i + 1) % a.report_every == 0 or i + 1 == a.fc_units:
                lats = sorted(stats["lat_s"][-a.report_every:])
                print(f"[fc] unit {i+1}/{a.fc_units} elapsed={time.time()-t_start:.1f}s "
                      f"p50={lats[len(lats)//2]:.2f}s max={lats[-1]:.2f}s tool_calls={stats['tool_calls']} "
                      f"audio={stats['audio_events']} {proc_stats(a.pid)}", flush=True)
        ws.send_json({"type": "session.close"})
        for _ in range(10):
            e = ws.recv_json(timeout=2)
            if e is None or e.get("type") == "session.closed":
                break
        stats["elapsed_s"] = round(time.time() - t_start, 1)
        return stats
    finally:
        ws.close()


def _long_text(tokens_hint: int) -> str:
    # rough: one Chinese char ~0.6-1 token; repeat a mixed phrase
    phrase = "这是用于长上下文测试的填充文本，包含数字123和英文abc。"
    n = max(1, tokens_hint // 20)
    return phrase * n


def long_prompts(a) -> dict:
    base = f"http://127.0.0.1:{a.port}"
    out = {}
    # near-context OpenAI request (~6000 tokens of prompt)
    long_txt = _long_text(6000)
    st, js = http_json("POST", base + "/v1/chat/completions", {
        "model": "MiniCPM-o-5.5", "max_tokens": 16,
        "messages": [{"role": "user", "content": "请只回答：收到。\n" + long_txt}]}, timeout=180)
    out["openai_long_status"] = st
    assert st == 200 and js.get("choices"), (st, str(js)[:300])
    out["openai_long_usage"] = js.get("usage")
    # over-context must degrade cleanly (400 / no crash)
    over_txt = _long_text(12000)
    st2, js2 = http_json("POST", base + "/v1/chat/completions", {
        "model": "MiniCPM-o-5.5", "max_tokens": 16,
        "messages": [{"role": "user", "content": over_txt}]}, timeout=120)
    out["openai_over_status"] = st2
    assert st2 in (400, 413, 422), (st2, str(js2)[:300])
    # Anthropic near-context
    st3, js3 = http_json("POST", base + "/v1/messages", {
        "model": "MiniCPM-o-5.5", "max_tokens": 16,
        "messages": [{"role": "user", "content": "请只回答：收到。\n" + _long_text(5000)}]}, timeout=180)
    out["anthropic_long_status"] = st3
    assert st3 == 200 and js3.get("content"), (st3, str(js3)[:300])
    # omni_http near-context + over-context prefill rejection
    http_json("POST", base + "/v1/stream/omni_init",
              {"media_type": 2,
               "voice_clone_prompt": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
               "assistant_prompt": ""})
    st4, js4 = http_json("POST", base + "/v1/stream/prefill", {
        "audio_path_prefix": "", "img_path_prefix": "", "text": _long_text(5000), "cnt": 1})
    out["omni_prefill_long_status"] = st4
    assert st4 == 200, (st4, str(js4)[:200])
    evs = sse_post(base + "/v1/stream/decode", {"stream": True}, timeout=180)
    out["omni_decode_events"] = len(evs)
    st5, js5 = http_json("POST", base + "/v1/stream/prefill", {
        "audio_path_prefix": "", "img_path_prefix": "", "text": _long_text(12000), "cnt": 1})
    out["omni_prefill_over_status"] = st5
    assert st5 in (400, 413, 422), (st5, str(js5)[:200])
    st6, _ = http_json("GET", base + "/health")
    assert st6 == 200
    out["health_after"] = st6
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--image", default="/home/cloud/logs/omni-test-inputs/test.png")
    ap.add_argument("--speech-wav", default="/home/cloud/logs/omni-tts-test/out.wav")
    ap.add_argument("--log", default="/home/cloud/logs/minicpmo-server/server.out.log")
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--duplex-units", type=int, default=0)
    ap.add_argument("--fc-units", type=int, default=0)
    ap.add_argument("--tts", action="store_true")
    ap.add_argument("--video-every", type=int, default=0)
    ap.add_argument("--report-every", type=int, default=20)
    ap.add_argument("--long-prompts", action="store_true")
    a = ap.parse_args()
    before = proc_stats(a.pid)
    print("start stats:", before, flush=True)
    off = log_offset(a.log)
    rc = 0
    try:
        if a.duplex_units > 0:
            print("=== duplex soak ===", flush=True)
            r = duplex_soak(a)
            print("DUPLEX_RESULT", json.dumps(r, ensure_ascii=False), flush=True)
        if a.fc_units > 0:
            print("=== fc soak ===", flush=True)
            r = fc_soak(a)
            print("FC_RESULT", json.dumps(r, ensure_ascii=False), flush=True)
        if a.long_prompts:
            print("=== long prompts ===", flush=True)
            r = long_prompts(a)
            print("LONG_PROMPTS_RESULT", json.dumps(r, ensure_ascii=False), flush=True)
    except Exception as exc:
        print("SOAK_FAILED", repr(exc), flush=True)
        rc = 1
    finally:
        after = proc_stats(a.pid)
        logtxt = log_since(a.log, off)
        trim_lines = [ln for ln in logtxt.splitlines() if "context trim" in ln]
        talker_resets = logtxt.count("talker KV full")
        print("end stats:", after, flush=True)
        print("context_trims:", len(trim_lines), flush=True)
        for ln in trim_lines[-10:]:
            print("  TRIM", ln, flush=True)
        print("talker_resets:", talker_resets, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
