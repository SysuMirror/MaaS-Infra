#!/usr/bin/env python3
"""CPU unit tests for release-i runtime gaps: reference voices, video options/audio, FC preempt fork."""
from __future__ import annotations

import array
import base64
import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path("/home/cloud/maas/llm")
for _p in (str(ROOT), str(ROOT / "runtime"), "/home/cloud"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TOKENIZER = Path("/home/cloud/maas/llm/releases/qwen4-minicpmo-20261230h/tokenizer")
FFMPEG = "/shared/opt/ffmpeg/7/bin/ffmpeg"
IMAGE = Path("/home/cloud/logs/omni-test-inputs/test.png")
WAV = Path("/home/cloud/logs/omni-tts-test/out.wav")


def _load_tokenizer():
    sys.path.insert(0, "/home/cloud/maas/llm/runtime/tools")
    import strata_tokenizer as ST
    vocab = json.loads((TOKENIZER / "vocab.json").read_text())
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (TOKENIZER / "merges.txt").read_text().split("\n")
    types = json.loads((TOKENIZER / "token_type.json").read_text())
    tcfg = json.loads((TOKENIZER / "tokenizer.json").read_text())
    return ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)


class VoiceResolutionTests(unittest.TestCase):
    def test_voice_presets_and_reference(self):
        from serve.server import resolve_audio_voice, _messages_with_voice_ref
        svc = SimpleNamespace(plugin_config={"plugins": {"minicpmo": {"voices": {
            "alice": "/tmp/a.wav",
            "bob": {"reference_audio": "/tmp/b.wav", "seed": 7},
        }}}})
        self.assertEqual(resolve_audio_voice(svc, "alice"), ("/tmp/a.wav", resolve_audio_voice(svc, "alice")[1],
                                                             "alice", "reference"))
        ref, seed, name, kind = resolve_audio_voice(svc, "bob")
        self.assertEqual((ref, seed, name, kind), ("/tmp/b.wav", 7, "bob", "reference"))
        self.assertEqual(resolve_audio_voice(svc, "123")[1:], (123, "123", "seed"))
        self.assertEqual(resolve_audio_voice(svc, "data:audio/wav;base64,AAAA")[3], "reference")
        msgs = _messages_with_voice_ref([{"role": "system", "content": "sys"},
                                         {"role": "user", "content": "hi"}], "/tmp/ref.wav")
        self.assertEqual(msgs[0]["role"], "system")
        parts = msgs[0]["content"]
        self.assertTrue(any(p.get("type") == "audio" and p.get("source") == "/tmp/ref.wav" for p in parts))
        self.assertEqual(msgs[1], {"role": "user", "content": "hi"})


class VideoExtractionTests(unittest.TestCase):
    def _make_video(self, with_audio: bool) -> str:
        if not (Path(FFMPEG).exists() and IMAGE.exists()):
            self.skipTest("ffmpeg or image fixture missing")
        d = tempfile.mkdtemp(prefix="minicpmo-vt-")
        out = os.path.join(d, "v.mp4")
        cmd = [FFMPEG, "-y", "-v", "error", "-loop", "1", "-i", str(IMAGE)]
        if with_audio and WAV.exists():
            cmd += ["-i", str(WAV)]
        cmd += ["-t", "2", "-r", "4", "-pix_fmt", "yuv420p", "-c:v", "libx264"]
        if with_audio and WAV.exists():
            cmd += ["-c:a", "aac", "-shortest"]
        cmd += [out]
        subprocess.run(cmd, check=True, timeout=60)
        return out

    def test_configurable_frames_and_audio_track(self):
        from plugins.minicpmo.workers import video_frames, video_audio, video_options
        mp4 = self._make_video(True)
        frames = video_frames(mp4, max_frames=3, fps=2.0, max_side=256)
        self.assertEqual(len(frames), 3)
        wav = video_audio(mp4)
        self.assertIsNotNone(wav)
        self.assertEqual(wav[:4], b"RIFF")
        opts = video_options({"video_options": {"fps": 2, "max_frames": 3, "max_side": 256,
                                                "extract_audio": False}})
        self.assertEqual((opts["fps"], opts["max_frames"], opts["max_side"], opts["extract_audio"]),
                         (2.0, 3, 256, False))

    def test_video_without_audio_returns_none(self):
        from plugins.minicpmo.workers import video_audio
        mp4 = self._make_video(False)
        self.assertIsNone(video_audio(mp4))


class PreemptForkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = _load_tokenizer()
        from plugins.protocols import fc_protocol as FC
        cls.FC = FC

    def _state(self):
        from plugins.minicpmo.fc import MiniCPMFCState
        FC = self.FC
        class DummyWorkers:
            def encode_audio(self, *a, **k):
                raise AssertionError("no media expected")
        plugin = SimpleNamespace(ensure_workers=lambda svc: DummyWorkers())
        svc = SimpleNamespace(tok=self.tok, engine=SimpleNamespace(max_context=8192))
        payload = {"mode": "full_duplex", "fc_duplex": True,
                   "system": {"segments": [{"kind": "text", "text": "sys"}],
                              "tools": [{"type": "function", "function": {
                                  "name": "f", "parameters": {"type": "object",
                                                              "properties": {"x": {"type": "string"}}}}}]},
                   "config": {"max_spoken_tokens": 4}}
        st = MiniCPMFCState(svc, plugin, payload, "sess_x")
        self.assertTrue(st.fsm.advance(FC.Sym.SystemPrefill))
        st.system_done = True
        self.assertTrue(st.fsm.advance(FC.Sym.UnitStart))
        st.unit_index = 0
        st.prefix_ids.extend([111, 222])
        st.units.append({"tokens": [111, 222], "streams": []})
        self.assertTrue(st.fsm.advance(FC.Sym.UnitPrefill))
        # leave the FSM at a committed-unit boundary for simplicity (BetweenUnits)
        st.fsm.phase = FC.Phase.BetweenUnits
        st.fsm.unit_index = 0
        st._snapshot_committed()
        return st

    def test_fork_carries_tools_history_fsm_and_call_ids(self):
        st = self._state()
        fork = st.fork_committed("sess_x")
        self.assertEqual(fork.prefix_ids[-2:], [111, 222])
        self.assertEqual(fork.unit_index, 0)
        self.assertTrue(fork.tools)
        self.assertEqual(fork.fsm.phase.name, "BetweenUnits")
        self.assertEqual(fork.fsm.unit_index, 0)
        self.assertNotEqual(fork.calls.next_id, st.calls.next_id)
        cid = fork.calls.next_call_id()
        fork.calls.states[cid] = {"parse_ok": True, "started_sent": False, "response_received": False}
        self.assertTrue(fork.owns_call(cid))
        self.assertFalse(st.owns_call(cid))




class OpenAIRealtimeBargeInTests(unittest.TestCase):
    """OpenAI /v1/realtime server_vad: speech_started cancels the in-flight response asynchronously."""

    def test_server_vad_speech_started_cancels_inflight_response(self):
        from plugins.protocols.realtime import RealtimeProtocolPlugin

        class Tok:
            token_types = [1] * 64

            def decode(self, ids, errors="replace"):
                return "".join(chr(65 + (int(t) % 26)) for t in ids)

        calls = {"n": 0}
        lock = threading.Lock()

        class Engine:
            def generate_raw(self, ids, max_new, sampling=None, embeddings=None, hidden_out=None,
                             on_token=None, priority=None, cancel=None):
                with lock:
                    calls["n"] += 1
                    n = calls["n"]
                count = 24 if n == 1 else 3
                out = []
                for i in range(count):
                    if n == 1:
                        if cancel is not None and cancel.wait(0.04):
                            return out, "cancel"
                    elif cancel is not None and cancel.is_set():
                        return out, "cancel"
                    out.append(i % 26)
                    if on_token is not None:
                        on_token(out[-1], i)
                return out, "stop"

        class Plugin:
            def prepare(self, svc, messages, images, kwargs, max_new):
                return [0], "", max_new

            def ensure_workers(self, svc):
                return SimpleNamespace(dir=Path(tempfile.gettempdir()))

        eng = Engine()
        svc = SimpleNamespace(tok=Tok(), engine=eng, model_plugin=Plugin(),
                              embeddings=SimpleNamespace(path=None),
                              sampling_defaults={"temperature": 0.0},
                              generate_raw=eng.generate_raw)

        class WS:
            def __init__(self):
                self.inbox = queue.Queue()
                self.events = []
                self.cv = threading.Condition()

            def recv_json(self, timeout=None):
                return self.inbox.get()

            def send_json(self, obj):
                with self.cv:
                    self.events.append(obj)
                    self.cv.notify_all()

            def wait_for(self, pred, timeout=8.0):
                end = time.time() + timeout
                with self.cv:
                    while True:
                        if pred(self.events):
                            return True
                        left = end - time.time()
                        if left <= 0:
                            return False
                        self.cv.wait(left)

        ws = WS()
        plugin = RealtimeProtocolPlugin()
        loop = threading.Thread(target=plugin._loop_openai, args=(ws, svc, None), daemon=True)
        loop.start()

        def tone(seconds: float, sr: int = 24000, freq: float = 440.0, amp: float = 0.4) -> bytes:
            n = int(seconds * sr)
            vals = [int(amp * 32767.0 * math.sin(2 * math.pi * freq * i / sr)) for i in range(n)]
            return array.array("h", vals).tobytes()

        def silence(seconds: float, sr: int = 24000) -> bytes:
            return b"\x00\x00" * int(seconds * sr)

        def append_pcm(pcm: bytes) -> None:
            # 20 ms frames, as a real WebSocket client streams
            step = 960  # 20 ms at 24 kHz
            for i in range(0, len(pcm), step):
                ws.inbox.put({"type": "input_audio_buffer.append",
                              "audio": base64.b64encode(pcm[i:i + step]).decode("ascii")})

        ws.inbox.put({"type": "session.update", "session": {
            "instructions": "be brief", "modalities": ["text"],
            "turn_detection": {"type": "server_vad", "threshold": 0.5, "silence_duration_ms": 120,
                               "prefix_padding_ms": 40, "min_speech_ms": 60}}})
        ws.inbox.put({"type": "input_audio_buffer.append",
                      "audio": base64.b64encode(tone(0.22) + silence(0.18)).decode("ascii")})
        self.assertTrue(ws.wait_for(lambda evs: any(e.get("type") == "response.created" for e in evs)
                                    and any(e.get("type") == "response.output_text.delta" for e in evs)),
                        f"first response did not start: {ws.events[-4:]}")
        # user talks over the assistant: VAD speech_started must cancel the in-flight response
        ws.inbox.put({"type": "input_audio_buffer.append",
                      "audio": base64.b64encode(tone(0.22) + silence(0.18)).decode("ascii")})
        self.assertTrue(ws.wait_for(lambda evs: sum(e.get("type") == "response.done" for e in evs) >= 2),
                        f"barge-in response did not finish: {[e.get('type') for e in ws.events]}")
        ws.inbox.put({"type": "disconnect"})
        loop.join(timeout=4.0)
        self.assertFalse(loop.is_alive(), "loop did not stop on disconnect")

        dones = [e for e in ws.events if e.get("type") == "response.done"]
        statuses = [d.get("response", {}).get("status") for d in dones]
        self.assertEqual(statuses[:2], ["cancelled", "completed"], statuses)
        self.assertEqual(sum(e.get("type") == "error" for e in ws.events), 0,
                         [e for e in ws.events if e.get("type") == "error"])
        created = [e["response"]["id"] for e in ws.events if e.get("type") == "response.created"]
        self.assertEqual(len(created), 2, created)
        # the cancelled response is the first one; the second response completes after the barge-in
        self.assertEqual(dones[0]["response"]["id"], created[0])
        self.assertEqual(dones[1]["response"]["id"], created[1])
        # no delta from the cancelled response may arrive after its response.done
        idx_cancel = ws.events.index(dones[0])
        self.assertFalse(any(e.get("type") in ("response.output_text.delta", "response.output_text.done")
                             and e.get("response_id") == created[0] for e in ws.events[idx_cancel + 1:]))

if __name__ == "__main__":
    unittest.main()
