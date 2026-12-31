"""Streaming PCM16 audio input + server-side VAD for full-duplex / OpenAI Realtime sessions.

Pure-stdlib (no webrtcvad dependency): 20 ms frames, adaptive RMS threshold with hysteresis,
pre-roll, silence endpointing, max-utterance slicing, and a fixed-chunk mode when VAD is off.
Returns events consumed by the realtime protocol plugin, which wraps each utterance as WAV and
feeds it through the existing unit pipeline (audio_base64 -> MiniCPM audio encoder -> O5 unit).
"""
from __future__ import annotations

import array
import io
import math
import struct
import wave
from collections import deque
from dataclasses import dataclass, field


@dataclass
class VadConfig:
    sample_rate: int = 16000
    frame_ms: int = 20
    threshold_dbfs: float = -45.0      # absolute speech threshold (dBFS RMS)
    noise_mult: float = 3.0            # adaptive: speech if rms > noise_floor * noise_mult
    min_speech_ms: int = 120           # consecutive speech before an utterance starts
    silence_ms: int = 500              # silence after speech => endpoint
    min_utterance_ms: int = 200        # shorter bursts are dropped
    max_utterance_ms: int = 10000      # force endpoint for continuous speech
    pre_roll_ms: int = 200             # audio kept before speech start
    noise_smooth: float = 0.05         # EMA update when not speaking


@dataclass
class AudioEvent:
    type: str                          # speech_started | speech_stopped | utterance | error
    pcm: bytes = b""
    sample_rate: int = 16000
    duration_ms: float = 0.0
    reason: str = ""
    data: dict = field(default_factory=dict)


def pcm16_duration_ms(pcm: bytes, sample_rate: int) -> float:
    return round(len(pcm) / 2.0 * 1000.0 / max(1, sample_rate), 1)


def pcm16_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    """Wrap mono signed 16-bit little-endian PCM in a RIFF/WAVE container."""
    if len(pcm) % 2:
        pcm = pcm[:-1]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm)
    return buf.getvalue()


def wav_to_pcm16(raw: bytes) -> tuple[bytes, int]:
    """Extract mono 16-bit PCM and sample rate from a WAV chunk (for append convenience)."""
    with wave.open(io.BytesIO(raw), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV is supported")
        if w.getnchannels() != 1:
            raise ValueError("only mono PCM WAV is supported")
        return w.readframes(w.getnframes()), int(w.getframerate())


class StreamingVad:
    """Energy VAD for mono PCM16 streaming audio."""

    def __init__(self, cfg: VadConfig | None = None):
        self.cfg = cfg or VadConfig()
        self.sample_rate = max(8000, int(self.cfg.sample_rate))
        self.frame_ms = max(10, int(self.cfg.frame_ms))
        self.frame_samples = max(1, int(round(self.sample_rate * self.frame_ms / 1000.0)))
        self.frame_bytes = self.frame_samples * 2
        self._pending = b""
        self._pre: deque[bytes] = deque(maxlen=max(1, int(math.ceil(self.cfg.pre_roll_ms / self.frame_ms))))
        self._utt: list[bytes] = []
        self._speaking = False
        self._speech_run = 0
        self._silence_run = 0
        self._noise_rms = 10.0 ** (-60.0 / 20.0)
        self._speech_frames = max(1, int(math.ceil(self.cfg.min_speech_ms / self.frame_ms)))
        self._silence_frames = max(1, int(math.ceil(self.cfg.silence_ms / self.frame_ms)))
        self._min_ms = max(0.0, float(self.cfg.min_utterance_ms))
        self._max_ms = max(self.frame_ms, float(self.cfg.max_utterance_ms))
        self._abs_thresh = 10.0 ** (float(self.cfg.threshold_dbfs) / 20.0)
        self._processed_frames = 0

    @property
    def speaking(self) -> bool:
        return self._speaking

    def _rms(self, frame: bytes) -> float:
        vals = array.array("h")
        vals.frombytes(frame)
        if not vals:
            return 0.0
        s = 0
        for v in vals:
            s += int(v) * int(v)
        return math.sqrt(s / len(vals)) / 32768.0

    def _threshold(self) -> float:
        return max(self._abs_thresh, self._noise_rms * float(self.cfg.noise_mult))

    def _emit_utterance(self, reason: str) -> AudioEvent:
        pcm = b"".join(self._utt)
        self._utt = []
        self._speaking = False
        self._speech_run = 0
        self._silence_run = 0
        self._pre.clear()
        dur = pcm16_duration_ms(pcm, self.sample_rate)
        if dur < self._min_ms:
            return AudioEvent("silence_dropped", pcm=b"", sample_rate=self.sample_rate, duration_ms=dur, reason=reason)
        return AudioEvent("utterance", pcm=pcm, sample_rate=self.sample_rate, duration_ms=dur, reason=reason)

    def _process_frame(self, frame: bytes, out: list[AudioEvent]) -> None:
        rms = self._rms(frame)
        thr = self._threshold()
        self._processed_frames += 1
        if not self._speaking:
            self._pre.append(frame)
            if rms > thr:
                self._speech_run += 1
            else:
                self._speech_run = 0
                self._noise_rms = (1.0 - self.cfg.noise_smooth) * self._noise_rms + self.cfg.noise_smooth * max(rms, 1e-6)
            if self._speech_run >= self._speech_frames:
                self._speaking = True
                self._utt = list(self._pre)
                self._pre.clear()
                self._silence_run = 0
                self._speech_run = 0
                out.append(AudioEvent("speech_started", sample_rate=self.sample_rate,
                                      data={"frame": self._processed_frames}))
            return
        # speaking
        self._utt.append(frame)
        if rms > thr:
            self._silence_run = 0
        else:
            self._silence_run += 1
        dur_ms = len(self._utt) * self.frame_ms
        if self._silence_run >= self._silence_frames or dur_ms >= self._max_ms:
            reason = "max_duration" if dur_ms >= self._max_ms and self._silence_run < self._silence_frames else "silence"
            ev = self._emit_utterance(reason)
            out.append(ev)
            if ev.type == "utterance":
                out.append(AudioEvent("speech_stopped", sample_rate=self.sample_rate, duration_ms=ev.duration_ms,
                                      reason=reason))

    def process(self, pcm: bytes) -> list[AudioEvent]:
        if len(pcm) % 2:
            pcm = pcm + b"\x00"
        data = self._pending + pcm
        out: list[AudioEvent] = []
        n = len(data) // self.frame_bytes
        for i in range(n):
            self._process_frame(data[i * self.frame_bytes:(i + 1) * self.frame_bytes], out)
        self._pending = data[n * self.frame_bytes:]
        return out

    def reset(self) -> None:
        self._pending = b""
        self._pre.clear()
        self._utt = []
        self._speaking = False
        self._speech_run = 0
        self._silence_run = 0

    def commit(self) -> list[AudioEvent]:
        """Flush any buffered audio as one utterance (manual push-to-talk style)."""
        out: list[AudioEvent] = []
        data = self._pending
        self._pending = b""
        if len(data) % 2:
            data = data + b"\x00"
        if len(data) >= 2:
            if len(data) < self.frame_bytes:
                data = data + b"\x00" * (self.frame_bytes - len(data))
            self._process_frame(data[:self.frame_bytes], out)
        if any(e.type == "utterance" for e in out):
            # the frame itself hit an endpoint: keep the real utterance (and its follow-up event)
            keep = [e for e in out if e.type in ("speech_started", "utterance", "speech_stopped")]
            for e in out:
                if e.type == "utterance":
                    return keep + [AudioEvent("speech_stopped", sample_rate=self.sample_rate,
                                              duration_ms=e.duration_ms, reason="commit")]
            return keep
        pre_ev = [e for e in out if e.type == "speech_started"]
        if not self._speaking and self._pre:
            self._utt = list(self._pre)
            self._pre.clear()
            self._speaking = True
        if self._speaking:
            ev = self._emit_utterance("commit")
            if ev.type == "utterance":
                return pre_ev + [ev, AudioEvent("speech_stopped", sample_rate=self.sample_rate,
                                                duration_ms=ev.duration_ms, reason="commit")]
        return pre_ev


class StreamingAudioInput:
    """Either VAD-endpointed streaming (vad=True) or fixed-size chunks (vad=False, chunk_ms)."""

    def __init__(self, sample_rate: int = 16000, vad: bool = True, chunk_ms: int = 1000,
                 vad_config: VadConfig | None = None, vad_params: dict | None = None):
        self.sample_rate = int(sample_rate)
        self.vad_enabled = bool(vad)
        self.chunk_ms = max(50, int(chunk_ms))
        if self.vad_enabled:
            cfg = vad_config or VadConfig(sample_rate=self.sample_rate)
            if vad_params:
                for k in ("frame_ms", "threshold_dbfs", "noise_mult", "min_speech_ms", "silence_ms",
                          "min_utterance_ms", "max_utterance_ms", "pre_roll_ms"):
                    if k in vad_params:
                        try:
                            setattr(cfg, k, type(getattr(cfg, k))(vad_params[k]))
                        except Exception:
                            pass
            cfg.sample_rate = self.sample_rate
            self.vad = StreamingVad(cfg)
        else:
            self.vad = None
            self._buf = bytearray()
            self._chunk_bytes = max(2, self.sample_rate * self.chunk_ms // 1000 * 2)

    def process(self, pcm: bytes) -> list[AudioEvent]:
        if self.vad is not None:
            return self.vad.process(pcm)
        if len(pcm) % 2:
            pcm = pcm + b"\x00"
        self._buf.extend(pcm)
        out: list[AudioEvent] = []
        while len(self._buf) >= self._chunk_bytes:
            chunk = bytes(self._buf[:self._chunk_bytes])
            del self._buf[:self._chunk_bytes]
            out.append(AudioEvent("utterance", pcm=chunk, sample_rate=self.sample_rate,
                                  duration_ms=pcm16_duration_ms(chunk, self.sample_rate), reason="chunk"))
        return out

    def reset(self) -> None:
        if self.vad is not None:
            self.vad.reset()
        else:
            self._buf.clear()

    def commit(self) -> list[AudioEvent]:
        if self.vad is not None:
            return self.vad.commit()
        pcm = bytes(self._buf)
        self._buf.clear()
        if not pcm:
            return []
        return [AudioEvent("utterance", pcm=pcm, sample_rate=self.sample_rate,
                           duration_ms=pcm16_duration_ms(pcm, self.sample_rate), reason="commit")]
