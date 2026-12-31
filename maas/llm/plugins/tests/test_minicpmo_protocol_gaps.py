#!/usr/bin/env python3
"""CPU unit tests for release-i runtime gaps: reference voices, video options/audio, FC preempt fork."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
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


if __name__ == "__main__":
    unittest.main()
