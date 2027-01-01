#!/usr/bin/env python3
"""CPU unit tests for streaming PCM16 + VAD used by full-duplex / OpenAI Realtime."""
from __future__ import annotations

import array
import io
import math
import random
import sys
import unittest
import wave
from pathlib import Path

ROOT = Path("/home/cloud/maas/llm")
for p in (str(ROOT), str(ROOT / "runtime"), "/home/cloud"):
    if p not in sys.path:
        sys.path.insert(0, p)

from maas.llm.plugins.protocols.audio_stream import (StreamingAudioInput, StreamingVad, VadConfig,
                                                     pcm16_duration_ms, pcm16_to_wav, wav_to_pcm16)


def tone(seconds: float, sr: int = 16000, freq: float = 440.0, amp: float = 0.2) -> bytes:
    n = int(seconds * sr)
    vals = [int(max(-32767, min(32767, amp * 32767.0 * math.sin(2 * math.pi * freq * i / sr)))) for i in range(n)]
    return array.array("h", vals).tobytes()


def silence(seconds: float, sr: int = 16000) -> bytes:
    return b"\x00\x00" * int(seconds * sr)


class StreamingVadTests(unittest.TestCase):
    def test_speech_then_silence_emits_one_utterance(self):
        v = StreamingAudioInput(sample_rate=16000, vad=True,
                                vad_params={"threshold_dbfs": -45, "silence_ms": 400, "pre_roll_ms": 200})
        pcm = silence(0.3) + tone(0.8) + silence(0.6)
        evs = []
        for i in range(0, len(pcm), 640):  # 20ms chunks
            evs.extend(v.process(pcm[i:i + 640]))
        types = [e.type for e in evs]
        self.assertEqual(types.count("speech_started"), 1, types)
        utt = [e for e in evs if e.type == "utterance"]
        self.assertEqual(len(utt), 1, types)
        self.assertEqual(utt[0].sample_rate, 16000)
        self.assertGreater(utt[0].duration_ms, 0.9 * 1000)
        self.assertLess(utt[0].duration_ms, 1.8 * 1000)
        self.assertTrue(any(e.type == "speech_stopped" for e in evs))
        self.assertGreater(len(utt[0].pcm), 16000)  # ~1s of 16k mono 16-bit

    def test_short_burst_dropped(self):
        v = StreamingAudioInput(sample_rate=16000, vad=True,
                                vad_params={"threshold_dbfs": -45, "silence_ms": 300,
                                            "min_speech_ms": 120, "min_utterance_ms": 600})
        evs = v.process(tone(0.25) + silence(0.5))
        self.assertFalse(any(e.type == "utterance" for e in evs), [e.type for e in evs])

    def test_max_utterance_splits_continuous_speech(self):
        v = StreamingAudioInput(sample_rate=16000, vad=True,
                                vad_params={"threshold_dbfs": -45, "silence_ms": 400,
                                            "max_utterance_ms": 600, "min_speech_ms": 80,
                                            "min_utterance_ms": 100})
        evs = v.process(tone(1.6))
        utts = [e for e in evs if e.type == "utterance"]
        self.assertGreaterEqual(len(utts), 2, [e.type for e in evs])
        self.assertTrue(any(e.reason == "max_duration" for e in utts))

    def test_adaptive_noise_floor_ignores_quiet_noise(self):
        v = StreamingAudioInput(sample_rate=16000, vad=True,
                                vad_params={"threshold_dbfs": -45, "silence_ms": 300})
        rng = random.Random(1)
        noise = array.array("h", [rng.randint(-300, 300) for _ in range(16000)]).tobytes()
        evs = v.process(noise + tone(0.8, amp=0.25) + silence(0.4))
        self.assertTrue(any(e.type == "utterance" for e in evs))

    def test_fixed_chunk_mode(self):
        v = StreamingAudioInput(sample_rate=24000, vad=False, chunk_ms=100)
        pcm = tone(0.35, sr=24000)
        evs = v.process(pcm)
        utts = [e for e in evs if e.type == "utterance"]
        self.assertEqual(len(utts), 3)
        self.assertTrue(all(e.reason == "chunk" for e in utts))
        self.assertTrue(all(e.sample_rate == 24000 for e in utts))
        rest = v.commit()
        self.assertEqual(len(rest), 1)

    def test_commit_flushes_utterance(self):
        v = StreamingAudioInput(sample_rate=16000, vad=True,
                                vad_params={"threshold_dbfs": -45, "silence_ms": 1000})
        evs = v.process(tone(0.5))
        self.assertFalse(any(e.type == "utterance" for e in evs))
        evs2 = v.commit()
        utts = [e for e in evs2 if e.type == "utterance"]
        self.assertEqual(len(utts), 1, [e.type for e in evs2])
        self.assertEqual(utts[0].reason, "commit")
        self.assertGreater(utts[0].duration_ms, 400)

    def test_wav_roundtrip_and_conversion(self):
        pcm = tone(0.25, sr=24000, amp=0.1)
        wav = pcm16_to_wav(pcm, 24000)
        with wave.open(io.BytesIO(wav), "rb") as w:
            self.assertEqual(w.getframerate(), 24000)
            self.assertEqual(w.getnchannels(), 1)
            self.assertEqual(w.getsampwidth(), 2)
        pcm2, sr = wav_to_pcm16(wav)
        self.assertEqual(sr, 24000)
        self.assertEqual(pcm2, pcm)
        self.assertAlmostEqual(pcm16_duration_ms(pcm, 24000), 250.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
