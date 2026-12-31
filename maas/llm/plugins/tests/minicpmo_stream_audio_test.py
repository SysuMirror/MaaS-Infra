#!/usr/bin/env python3
"""Integration test for streaming PCM16 + server VAD on native /backend and OpenAI /v1/realtime.

Usage: run against a MiniCPM-o server (test Q8 config):
  python minicpmo_stream_audio_test.py --port 18093 --out /tmp/minicpmo_stream_audio.json
"""
from __future__ import annotations

import argparse
import array
import base64
import json
import math
import sys
import threading
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/cloud/maas/llm")
from minicpmo_maas_harness import WSClient  # noqa: E402


def load_wav_pcm(path: str) -> tuple[bytes, int]:
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError("test WAV must be mono 16-bit")
        return w.readframes(w.getnframes()), int(w.getframerate())


def stream_native(port: int, wav_path: str, report: dict) -> bool:
    pcm, sr = load_wav_pcm(wav_path)
    # crop to ~2.0s of speech to keep the test fast, add silence to trigger VAD endpoint
    max_samples = int(2.0 * sr)
    speech = pcm[: min(len(pcm), max_samples * 2)]
    silence = b"\x00\x00" * int(0.9 * sr)
    wire = speech + silence
    ws = WSClient("127.0.0.1", port, "/backend", timeout=60)
    events: list[dict] = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            e = ws.recv_json(timeout=0.2)
            if e is None:
                continue
            events.append(e)
            if e.get("type") in ("session.closed",):
                break

    try:
        ws.send_json({"type": "session.init", "payload": {
            "mode": "full_duplex", "use_tts": False, "generate_audio": False,
            "system_prompt": "You are a helpful assistant. Answer briefly."}})
        ev = ws.recv_json(timeout=30)
        assert ev and ev.get("type") == "session.created", ev
        rt = threading.Thread(target=reader, daemon=True)
        rt.start()
        ws.send_json({"type": "input.audio.start", "sample_rate": sr, "vad": {
            "threshold_dbfs": -45, "silence_ms": 300, "min_speech_ms": 80,
            "pre_roll_ms": 200, "max_utterance_ms": 6000}})
        frame_bytes = int(sr * 0.02) * 2
        t0 = time.time()
        for i in range(0, len(wire), frame_bytes):
            chunk = wire[i:i + frame_bytes]
            ws.send_json({"type": "input.audio.append",
                          "audio": base64.b64encode(chunk).decode("ascii")})
        # wait for a voice unit to finish (or max 30s)
        deadline = time.time() + 30.0
        while time.time() < deadline:
            if any(e.get("type") == "response.unit.committed" for e in events):
                break
            time.sleep(0.1)
        stop.set()
        ws.send_json({"type": "session.close"})
        try:
            ws.recv_json(timeout=2)
        except Exception:
            pass
        rt.join(timeout=2)
        types = [e.get("type") for e in events]
        unexpected_closed = [e for e in events if e.get("type") == "session.closed"
                             and e.get("reason") not in (None, "client_close")]
        res = {
            "ok": ("input.audio.speech_started" in types and "input.audio.speech_stopped" in types
                   and "response.unit.committed" in types and "error" not in types
                   and not unexpected_closed),
            "events": len(events),
            "types": {t: types.count(t) for t in sorted(set(types))},
            "elapsed_s": round(time.time() - t0, 3),
            "committed_text": "".join(e.get("text") or "" for e in events if e.get("type") == "response.unit.committed"),
        }
        report["native_stream"] = res
        print("NATIVE", json.dumps(res, ensure_ascii=False), flush=True)
        return bool(res["ok"])
    except Exception as exc:
        report["native_stream"] = {"ok": False, "error": repr(exc)}
        print("NATIVE_FAIL", repr(exc), flush=True)
        return False
    finally:
        stop.set()
        try:
            ws.close()
        except Exception:
            pass


def stream_openai_vad(port: int, wav_path: str, report: dict) -> bool:
    pcm, sr = load_wav_pcm(wav_path)
    speech = pcm[: int(2.0 * sr) * 2]
    silence = b"\x00\x00" * int(0.9 * sr)
    wire = speech + silence
    ws = WSClient("127.0.0.1", port, "/v1/realtime", timeout=60)
    events: list[dict] = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            e = ws.recv_json(timeout=0.2)
            if e is None:
                continue
            events.append(e)

    try:
        ev = ws.recv_json(timeout=30)
        assert ev and ev.get("type") == "session.created", ev
        ws.send_json({"type": "session.update", "session": {
            "instructions": "Answer briefly.", "modalities": ["text"],
            "input_audio_format": "pcm16", "output_audio_format": "pcm16",
            "turn_detection": {"type": "server_vad", "threshold": 0.5,
                               "silence_duration_ms": 300, "prefix_padding_ms": 200}}})
        upd = ws.recv_json(timeout=10)
        assert upd and upd.get("type") == "session.updated", upd
        rt = threading.Thread(target=reader, daemon=True)
        rt.start()
        frame_bytes = int(sr * 0.02) * 2
        t0 = time.time()
        # send chunks from a thread so VAD-triggered response() on the server cannot deadlock with sends
        def sender():
            for i in range(0, len(wire), frame_bytes):
                ws.send_json({"type": "input_audio_buffer.append",
                              "audio": base64.b64encode(wire[i:i + frame_bytes]).decode("ascii")})
                time.sleep(0.002)
        th = threading.Thread(target=sender, daemon=True)
        th.start()
        deadline = time.time() + 30.0
        while time.time() < deadline:
            if any(e.get("type") == "response.done" for e in events):
                break
            time.sleep(0.1)
        stop.set()
        try:
            ws.close()
        except Exception:
            pass
        rt.join(timeout=2)
        th.join(timeout=2)
        types = [e.get("type") for e in events]
        res = {
            "ok": ("input_audio_buffer.speech_started" in types
                   and "input_audio_buffer.committed" in types
                   and "response.done" in types
                   and not any(e.get("type") == "error" for e in events)),
            "events": len(events),
            "types": {t: types.count(t) for t in sorted(set(types))},
            "elapsed_s": round(time.time() - t0, 3),
        }
        report["openai_vad"] = res
        print("OPENAI_VAD", json.dumps(res, ensure_ascii=False), flush=True)
        return bool(res["ok"])
    except Exception as exc:
        report["openai_vad"] = {"ok": False, "error": repr(exc)}
        print("OPENAI_VAD_FAIL", repr(exc), flush=True)
        return False
    finally:
        stop.set()
        try:
            ws.close()
        except Exception:
            pass


def fixed_chunk_native(port: int, wav_path: str, report: dict) -> bool:
    pcm, sr = load_wav_pcm(wav_path)
    speech = pcm[: int(0.45 * sr) * 2]
    ws = WSClient("127.0.0.1", port, "/backend", timeout=60)
    events: list[dict] = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            e = ws.recv_json(timeout=0.2)
            if e is None:
                continue
            events.append(e)
            if e.get("type") == "session.closed":
                break

    try:
        ws.send_json({"type": "session.init", "payload": {
            "mode": "full_duplex", "use_tts": False, "generate_audio": False,
            "system_prompt": "You are a helpful assistant."}})
        assert ws.recv_json(timeout=30).get("type") == "session.created"
        rt = threading.Thread(target=reader, daemon=True)
        rt.start()
        ws.send_json({"type": "input.audio.start", "sample_rate": sr, "vad": False, "chunk_ms": 300})
        frame_bytes = int(sr * 0.02) * 2
        for i in range(0, len(speech), frame_bytes):
            ws.send_json({"type": "input.audio.append",
                          "audio": base64.b64encode(speech[i:i + frame_bytes]).decode("ascii")})
        ws.send_json({"type": "input.audio.commit"})
        deadline = time.time() + 20.0
        while time.time() < deadline:
            if any(e.get("type") == "response.unit.committed" for e in events):
                break
            time.sleep(0.1)
        stop.set()
        ws.send_json({"type": "session.close"})
        rt.join(timeout=2)
        types = [e.get("type") for e in events]
        res = {"ok": ("input.audio.started" in types and "input.audio.speech_stopped" in types
                      and "response.unit.committed" in types and "error" not in types),
               "events": len(events),
               "types": {t: types.count(t) for t in sorted(set(types))}}
        report["native_fixed"] = res
        print("NATIVE_FIXED", json.dumps(res, ensure_ascii=False), flush=True)
        return bool(res["ok"])
    except Exception as exc:
        report["native_fixed"] = {"ok": False, "error": repr(exc)}
        print("NATIVE_FIXED_FAIL", repr(exc), flush=True)
        return False
    finally:
        stop.set()
        try:
            ws.close()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--wav", default="/home/cloud/logs/omni-tts-test/out.wav")
    ap.add_argument("--out", default="/tmp/minicpmo_stream_audio.json")
    a = ap.parse_args()
    report: dict = {}
    ok1 = stream_native(a.port, a.wav, report)
    ok2 = fixed_chunk_native(a.port, a.wav, report)
    ok3 = stream_openai_vad(a.port, a.wav, report)
    report["ok"] = bool(ok1 and ok2 and ok3)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("SUMMARY", json.dumps(report, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
