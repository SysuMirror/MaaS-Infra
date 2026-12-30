"""Incremental streaming TTS driver on top of the native MiniCPM-o worker.

The main LLM emits tokens while the engine appends (token, hidden) HID1 records to ``hidden_out``
(flushed per record).  This client tails the file, filters TTS condition tokens (ordinary +
<|turn_eos|>), and feeds the native talker/Token2Wav worker chunk by chunk:

* ``simplex`` mode: each text chunk is synthesized until its audio EOS; the last chunk appends
  ``<|tts_eos|>`` + ``<|tts_bos|>`` (phase 2) and finalizes Token2Wav.
* ``duplex`` mode: chunks extend the talker KV within a turn; ``<|tts_eos|>`` + flush happen on
  the chunk carrying ``<|turn_eos|>``.

Token2Wav returns PCM pieces (24 kHz mono float32) as they are produced; ``on_pcm(bytes)`` is
invoked for each piece so protocols can push audio deltas with low latency.
"""
from __future__ import annotations

import time
from pathlib import Path

from maas.llm.plugins.minicpmo import hidden as hidden_mod


class StreamingTTS:
    def __init__(self, svc, mode: str = "simplex", seed: int | None = None, chunk_tokens: int = 8):
        self.svc = svc
        self.mode = mode
        self.seed = seed
        self.chunk_tokens = max(1, int(chunk_tokens))
        self.workers = svc.model_plugin.ensure_workers(svc)
        self.types = getattr(svc.tok, "token_types", None) or []
        self.hid_path: Path | None = None
        self.off = 12
        self.ne = 2048
        self.records = 0
        self.buf: list[tuple[int, list[float]]] = []
        self.open = False
        self.sent_any = False
        self.total_pcm = bytearray()
        self.error: str | None = None

    def begin(self, hid_path: str | Path) -> None:
        self.hid_path = Path(hid_path)
        self.off = 12
        self.records = 0
        self.buf = []
        self.total_pcm = bytearray()
        self.ne = 2048
        self.error = None
        self.sent_any = False
        self.workers.tts_stream_begin(self.mode == "duplex", self.seed)
        self.open = True

    def drain(self, expect_records: int | None = None, wait_s: float = 0.0) -> int:
        """Read newly flushed HID1 records (records[0] is the prompt tail and is skipped)."""
        deadline = time.time() + wait_s
        added = 0
        while True:
            if self.hid_path is not None and self.hid_path.exists():
                try:
                    ne, recs, off = hidden_mod.read_hid1_new(self.hid_path, self.off, self.ne)
                except Exception:
                    recs, ne, off = [], self.ne, self.off
                if ne:
                    self.ne = ne
                if recs:
                    self.off = off
                    for tok, h in recs:
                        idx = self.records
                        self.records += 1
                        if idx == 0:
                            continue
                        if hidden_mod.is_tts_token(self.types, tok, duplex=True):
                            self.buf.append((tok, h))
                            added += 1
                    continue
            if expect_records is not None and self.records >= expect_records:
                break
            if time.time() >= deadline:
                break
            time.sleep(0.005)
        return added

    def _send_chunk(self, end_of_turn: bool, on_pcm=None) -> bytes:
        pairs, self.buf = self.buf, []
        if pairs:
            self.sent_any = True
        collected = bytearray()

        def _on_piece(data: bytes):
            if not data:
                return
            collected.extend(data)
            self.total_pcm.extend(data)
            if on_pcm is not None:
                try:
                    on_pcm(data)
                except Exception:
                    pass

        res = self.workers.tts_stream_chunk(pairs, self.ne, end_of_turn, on_pcm=_on_piece)
        if end_of_turn:
            self.open = False
        return bytes(collected)

    def maybe_flush(self, on_pcm=None, final: bool = False, force: bool = False) -> bytes:
        """Flush buffered condition tokens when enough accumulated (or on final chunk)."""
        if not self.open:
            if final and self.buf:
                self.workers.tts_stream_begin(self.mode == "duplex", self.seed)
                self.open = True
            else:
                return b""
        if self.mode == "duplex":
            if not (final or force):
                return b""
            if not self.buf and not final:
                return b""
            return self._send_chunk(bool(final), on_pcm)
        if not self.buf and not final:
            return b""
        if not final and len(self.buf) < self.chunk_tokens:
            return b""
        return self._send_chunk(bool(final), on_pcm)

    def finish(self, on_pcm=None, expected_records: int | None = None) -> bytes:
        if not self.open and self.hid_path is None:
            return b""
        try:
            self.drain(expect_records=expected_records, wait_s=2.0 if expected_records else 0.2)
        except Exception:
            pass
        out = bytearray()
        if self.open:
            if not self.sent_any and not self.buf:
                # nothing was ever fed to the talker: abort instead of synthesizing an empty condition
                self.abort()
                return bytes(out)
            try:
                out.extend(self.maybe_flush(on_pcm, final=True))
            except Exception as exc:
                self.error = str(exc)
                self.abort()
                return bytes(out)
        return bytes(out)

    def abort(self) -> None:
        try:
            self.workers.tts_stream_abort()
        except Exception:
            pass
        self.open = False
        self.buf = []
