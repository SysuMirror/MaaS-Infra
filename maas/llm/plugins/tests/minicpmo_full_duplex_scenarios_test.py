#!/usr/bin/env python3
"""Scenario tests for O5 full-duplex real-time usage: phone call barge-in, computer use tool loop,
online-class watching with video + TTS and interruption."""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

sys.path.insert(0, "/home/cloud/maas/llm/plugins/tests")
from minicpmo_maas_harness import WSClient, b64_file  # noqa: E402

FFMPEG = "/shared/opt/ffmpeg/7/bin/ffmpeg"


def make_caller_pcm(path: str, seconds: float = 1.0) -> tuple[bytes, int]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        pcm = w.readframes(w.getnframes())
    return pcm[: int(seconds * sr) * 2], sr


def make_video(with_audio: bool = True) -> str:
    d = tempfile.mkdtemp(prefix="minicpmo-scene-")
    out = os.path.join(d, "lesson.mp4")
    cmd = [FFMPEG, "-y", "-v", "error", "-loop", "1", "-i", "/home/cloud/logs/omni-test-inputs/test.png"]
    if with_audio:
        cmd += ["-i", "/home/cloud/logs/omni-tts-test/out.wav"]
    cmd += ["-t", "2", "-r", "4", "-pix_fmt", "yuv420p", "-c:v", "libx264"]
    if with_audio:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd += [out]
    subprocess.run(cmd, check=True, timeout=60)
    return out


class EventLog:
    def __init__(self):
        self.events: list[dict] = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.t0 = time.time()

    def start(self, ws):
        def reader():
            while not self.stop.is_set():
                try:
                    e = ws.recv_json(timeout=0.05)
                except Exception:
                    break
                if e is not None:
                    e["_t"] = round(time.time() - self.t0, 3)
                    with self.lock:
                        self.events.append(e)
        th = threading.Thread(target=reader, daemon=True)
        th.start()
        return th

    def snapshot(self):
        with self.lock:
            return list(self.events)

    def wait(self, pred, timeout=30.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                if any(pred(e) for e in self.events):
                    return True
            time.sleep(0.01)
        return False


def phone_call_scenario(port: int) -> dict:
    """Streaming PCM phone call: caller warms up the call, then interrupts the assistant with new speech."""
    pcm, sr = make_caller_pcm("/home/cloud/logs/omni-tts-test/out.wav", 1.0)
    silence = b"\x00\x00" * int(0.4 * sr)
    ws = WSClient("127.0.0.1", port, "/backend", timeout=120)
    log = EventLog()
    frame = int(sr * 0.02) * 2

    def send_pcm(data: bytes):
        for i in range(0, len(data), frame):
            ws.send_json({"type": "input.audio.append",
                          "audio": base64.b64encode(data[i:i + frame]).decode("ascii")})

    def wait_stream(n: int, timeout=20.0):
        return log.wait(lambda e: e.get("input_id") == f"stream_{n}" and
                        e.get("type") == "response.unit.committed", timeout)

    try:
        ws.send_json({"type": "session.init", "payload": {
            "mode": "full_duplex", "use_tts": True, "generate_audio": True,
            "system_prompt": "You are a helpful phone assistant. Answer briefly."}})
        assert ws.recv_json(timeout=30).get("type") == "session.created"
        log.start(ws)
        ws.send_json({"type": "input.audio.start", "sample_rate": sr, "vad": {
            "threshold_dbfs": -45, "silence_ms": 300, "min_speech_ms": 80,
            "pre_roll_ms": 200, "max_utterance_ms": 6000}})
        # two normal caller turns (warm-up; the assistant may start speaking)
        for n in (1, 2):
            send_pcm(pcm + silence)
            wait_stream(n, 15)
        # third caller turn; as soon as the assistant starts responding send a fourth turn (barge-in)
        send_pcm(pcm + silence)
        log.wait(lambda e: e.get("input_id") == "stream_3" and
                 e.get("type") in ("response.unit.started", "response.output.delta"), 15)
        barge_t = round(time.time() - log.t0, 3)
        send_pcm(pcm + silence)
        wait_stream(4, 20)
        time.sleep(0.2)
        snap = log.snapshot()
        interrupted = [e for e in snap if e.get("type") == "response.interrupted"]
        committed = sorted({e.get("input_id") for e in snap if e.get("type") == "response.unit.committed"})
        errors = [e for e in snap if e.get("type") in ("error", "session.closed")]
        late_audio = []
        for ie in interrupted:
            iid, it = ie.get("input_id"), ie["_t"]
            late_audio += [e for e in snap if e.get("input_id") == iid and e["_t"] > it
                           and e.get("type") == "response.output.delta" and e.get("kind") == "audio"]
        return {"ok": bool("stream_1" in committed and "stream_2" in committed and "stream_4" in committed
                           and interrupted and not errors and not late_audio),
                "barge_sent_at": barge_t, "committed_ids": committed,
                "interrupted": [(e.get("input_id"), e["_t"]) for e in interrupted],
                "errors": errors, "late_audio": len(late_audio),
                "audio_events": sum(1 for e in snap if e.get("type") == "response.output.delta"
                                    and e.get("kind") == "audio"),
                "text_events": sum(1 for e in snap if e.get("type") == "response.output.delta"
                                   and e.get("kind") == "text")}
    finally:
        log.stop.set()
        try:
            ws.send_json({"type": "session.close"})
            ws.close()
        except Exception:
            pass


def computer_use_scenario(port: int, image_b64: str) -> dict:
    tools = [{"type": "function", "function": {
        "name": "computer_action", "description": "Perform a mouse or keyboard action on the desktop.",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["click", "type", "wait", "done"]},
            "x": {"type": "integer"}, "y": {"type": "integer"}, "text": {"type": "string"}},
            "required": ["action"]}}}]
    ws = WSClient("127.0.0.1", port, "/backend", timeout=120)
    log = EventLog()
    try:
        ws.send_json({"type": "session.init", "payload": {
            "mode": "full_duplex", "fc_duplex": True, "input_mode": "audio",
            "use_tts": False, "generate_audio": False,
            "system": {"segments": [{"kind": "text", "text":
                        "You are a helpful assistant. Use tools when asked. You are a computer-use agent."}],
                       "tools": tools},
            "config": {"max_spoken_tokens": 8, "non_spoken_budgets_while_listening": [180]}}})
        assert ws.recv_json(timeout=30).get("type") == "session.created"
        log.start(ws)
        steps = []
        for i in range(3):
            iid = f"step{i}"
            ws.send_json({"type": "standalone_event", "event_id": f"task{i}",
                          "content": f"请点击红色方块。当前是第 {i + 1} 张截图，请调用 computer_action。"})
            ws.send_json({"type": "input.append", "input": {
                "input_id": iid, "video_frames": [image_b64],
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": f"任务：打开设置页面。当前是第 {i + 1} 张截图，请给出下一步动作。"},
                    {"type": "image", "data": "data:image/png;base64," + image_b64}]}]}})
            log.wait(lambda e, iid=iid: e.get("input_id") == iid and
                     e.get("type") == "response.unit.committed", 60)
            evs = [e for e in log.snapshot() if e.get("input_id") == iid]
            calls = [e.get("tool_call_id") for e in evs if e.get("type") == "response.tool_call.done"]
            steps.append({"input_id": iid,
                          "committed": any(e.get("type") == "response.unit.committed" for e in evs),
                          "tool_calls": calls})
            for cid in calls:
                ws.send_json({"type": "tool_result", "tool_call_id": cid,
                              "content": json.dumps({"ok": True, "action": "click", "x": 10, "y": 20})})
        # live same-session preemption while an FC unit is busy
        ws.send_json({"type": "standalone_event", "event_id": "tlong",
                      "content": "请调用 computer_action 工具。"})
        ws.send_json({"type": "input.append", "input": {
            "input_id": "long0", "video_frames": [image_b64]}})
        time.sleep(0.08)
        ws.send_json({"type": "input.append", "input": {
            "input_id": "next1", "video_frames": [image_b64]}})
        log.wait(lambda e: e.get("input_id") == "preempt_next1" and
                 e.get("type") == "response.unit.committed", 60)
        time.sleep(0.2)
        snap = log.snapshot()
        errors = [e for e in snap if e.get("type") in ("error", "session.closed")]
        pre = [e for e in snap if e.get("input_id") == "preempt_next1"]
        any_tool = any(s["tool_calls"] for s in steps)
        return {"ok": bool(all(s["committed"] for s in steps) and any_tool and not errors
                           and pre and any(e.get("type") == "response.unit.committed" for e in pre)),
                "steps": steps, "tools_used": any_tool, "errors": errors,
                "preempt_types": sorted(set(e.get("type") for e in pre)),
                "preempt_committed": any(e.get("type") == "response.unit.committed" for e in pre),
                "main_committed": any(e.get("input_id") == "long0" and
                                      e.get("type") == "response.unit.committed" for e in snap)}
    finally:
        log.stop.set()
        try:
            ws.send_json({"type": "session.close"})
            ws.close()
        except Exception:
            pass


def watch_class_scenario(port: int) -> dict:
    mp4 = make_video(True)
    b64 = base64.b64encode(Path(mp4).read_bytes()).decode()
    ws = WSClient("127.0.0.1", port, "/backend", timeout=120)
    log = EventLog()
    try:
        ws.send_json({"type": "session.init", "payload": {
            "mode": "full_duplex", "use_tts": True, "generate_audio": True,
            "system_prompt": "You are a helpful online-class assistant. Answer in one short sentence."}})
        assert ws.recv_json(timeout=30).get("type") == "session.created"
        log.start(ws)
        ws.send_json({"type": "input.append", "input": {
            "input_id": "lesson0",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "画面里有什么形状和颜色？回答简短。"},
                {"type": "video", "data": "data:video/mp4;base64," + b64}]}],
            "video_options": {"fps": 2, "max_frames": 4, "max_side": 320, "extract_audio": True},
            "generation": {"max_new_tokens": 64}}})
        log.wait(lambda e: e.get("input_id") == "lesson0" and
                 e.get("type") == "response.unit.committed", 40)
        # next question, then interrupt it while answering with a newer one
        ws.send_json({"type": "input.append", "input": {
            "input_id": "lesson1",
            "messages": [{"role": "user", "content": "蓝色的是什么？回答简短。"}],
            "generation": {"max_new_tokens": 64}}})
        log.wait(lambda e: e.get("input_id") == "lesson1" and
                 e.get("type") in ("response.unit.started", "response.output.delta"), 30)
        ws.send_json({"type": "input.append", "input": {
            "input_id": "lesson2",
            "messages": [{"role": "user", "content": "下一个问题：红色的是什么？回答简短。"}],
            "generation": {"max_new_tokens": 64}}})
        log.wait(lambda e: e.get("input_id") == "lesson2" and
                 e.get("type") == "response.unit.committed", 30)
        time.sleep(0.2)
        snap = log.snapshot()
        errors = [e for e in snap if e.get("type") in ("error", "session.closed")]
        text0 = "".join(e.get("text", "") for e in snap if e.get("input_id") == "lesson0"
                        and e.get("type") == "response.output.delta" and e.get("kind") == "text")
        committed = sorted({e.get("input_id") for e in snap if e.get("type") == "response.unit.committed"})
        return {"ok": bool(not errors and "lesson0" in committed and "lesson2" in committed and
                           any(e.get("type") == "response.interrupted" for e in snap)),
                "committed_ids": committed, "errors": errors,
                "lesson0_text": text0[:120],
                "interrupted": [(e.get("input_id"), e["_t"]) for e in snap
                                if e.get("type") == "response.interrupted"],
                "audio_events": sum(1 for e in snap if e.get("type") == "response.output.delta"
                                    and e.get("kind") == "audio")}
    finally:
        log.stop.set()
        try:
            ws.send_json({"type": "session.close"})
            ws.close()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--out", default="/tmp/minicpmo_full_duplex_scenarios.json")
    a = ap.parse_args()
    image_b64 = b64_file("/home/cloud/logs/omni-test-inputs/test.png")
    report = {}
    report["phone_call"] = phone_call_scenario(a.port)
    report["computer_use"] = computer_use_scenario(a.port, image_b64)
    report["watch_class"] = watch_class_scenario(a.port)
    report["ok"] = all(report[k]["ok"] for k in ("phone_call", "computer_use", "watch_class"))
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
