#!/usr/bin/env python3
"""P0 OmniAgent-Flow-like time-slice test: a long low-priority FC think unit vs a live voice session.

Starts a 300-token FC non-spoken think unit on /backend (fc_duplex, no TTS) in one thread; while it
is running, sends full-duplex voice units from a second WS session and records their latency.  The
priority lane (Service.fifo = PriorityRLock) should let voice units preempt the FC non-spoken token
steps between time slices, while the FC unit still completes with all think deltas intact.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/cloud/maas/llm")
from minicpmo_maas_harness import WSClient, b64_file, http_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--wav", default="/home/cloud/logs/omni-tts-test/out.wav")
    ap.add_argument("--fc-budget", type=int, default=300)
    ap.add_argument("--voice-units", type=int, default=3)
    ap.add_argument("--delay", type=float, default=0.5)
    ap.add_argument("--out", default="/tmp/minicpmo_priority_bench.json")
    a = ap.parse_args()
    wav = b64_file(a.wav)
    fc: dict = {}

    def fc_run():
        ws = WSClient("127.0.0.1", a.port, "/backend", timeout=120)
        try:
            ws.send_json({"type": "session.init", "payload": {
                "mode": "full_duplex", "fc_duplex": True, "input_mode": "audio",
                "use_tts": False, "generate_audio": False,
                "system": {"segments": [{"kind": "text",
                                         "text": "You are a helpful assistant. Think carefully and write a long internal reasoning block before answering."}],
                           "tools": []},
                "config": {"max_spoken_tokens": 8,
                           "non_spoken_budgets_while_listening": [a.fc_budget],
                           "non_spoken_budgets_while_speaking": [a.fc_budget]}}})
            ev = ws.recv_json(timeout=30)
            assert ev and ev.get("type") == "session.created", ev
            t0 = time.time()
            ws.send_json({"type": "input.append", "input": {"input_id": "f0", "audio_base64": wav}})
            types: dict[str, int] = {}
            while True:
                e = ws.recv_json(timeout=120)
                if e is None:
                    raise RuntimeError("fc ws closed")
                t = str(e.get("type"))
                types[t] = types.get(t, 0) + 1
                if t in ("response.unit.committed", "session.closed", "error"):
                    if t != "response.unit.committed":
                        fc["error"] = e
                    break
            fc["elapsed_s"] = round(time.time() - t0, 3)
            fc["events"] = types
            ws.send_json({"type": "session.close"})
            try:
                ws.recv_json(timeout=2)
            except Exception:
                pass
        except Exception as exc:
            fc["error"] = repr(exc)
        finally:
            ws.close()

    th = threading.Thread(target=fc_run, daemon=True)
    th.start()
    time.sleep(a.delay)

    dw = WSClient("127.0.0.1", a.port, "/backend", timeout=120)
    lats = []
    units = []
    try:
        dw.send_json({"type": "session.init", "payload": {
            "mode": "full_duplex", "use_tts": False, "generate_audio": False,
            "system_prompt": "You are a helpful assistant."}})
        ev = dw.recv_json(timeout=30)
        assert ev and ev.get("type") == "session.created", ev
        for i in range(a.voice_units):
            t0 = time.time()
            dw.send_json({"type": "input.append", "input": {"input_id": f"v{i}", "audio_base64": wav}})
            kinds = []
            while True:
                e = dw.recv_json(timeout=60)
                if e is None:
                    raise RuntimeError("duplex ws closed")
                if e.get("type") == "response.output.delta":
                    kinds.append(e.get("kind"))
                if e.get("type") in ("response.unit.committed", "session.closed", "error"):
                    if e.get("type") != "response.unit.committed":
                        raise RuntimeError(f"duplex unit error: {e}")
                    break
            lats.append(round(time.time() - t0, 3))
            units.append({"unit": i, "latency_s": lats[-1], "kinds": kinds})
        dw.send_json({"type": "session.close"})
        try:
            dw.recv_json(timeout=2)
        except Exception:
            pass
    finally:
        dw.close()
    th.join(timeout=60)
    try:
        st = json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/status", timeout=5))
        sched = st.get("concurrency", {}).get("scheduler")
    except Exception:
        sched = None
    res = {"fc": fc, "voice_units": units, "voice_lats_s": lats, "scheduler": sched}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if fc.get("events", {}).get("response.unit.committed") and len(lats) == a.voice_units else 1


if __name__ == "__main__":
    sys.exit(main())
