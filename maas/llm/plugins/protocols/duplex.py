"""Generic realtime conversation / full-duplex unit state machine.

Model-agnostic: the model plugin supplies prompt planning, encoder/speech workers, while
``ConversationSession`` owns the unit history, per-unit generation, optional TTS and the
structured event payloads shared by turn-based and full-duplex sessions.  New models plug in by
implementing the model plugin interface; new transports only translate their wire format to/from
``ConversationSession.handle_input()``.
"""
from __future__ import annotations

import base64
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from maas.llm.plugins.protocols.common import decode_text, normalize_ws_content, wav_to_f32_b64


@dataclass
class TurnResult:
    input_id: str
    text: str
    audio_b64: str = ""
    finish: str = "stop"
    unit_index: int = 0
    listen: bool = False
    native_events: bool = False
    interrupted: bool = False


@dataclass
class ConversationSession:
    session_id: str
    mode: str                       # turn_based | full_duplex
    use_tts: bool
    generate_audio: bool
    fc_duplex: bool
    system_text: str
    messages: list[dict] = field(default_factory=list)
    unit_index: int = 0
    default_max_new: int = 256
    _native: object = None
    fc_payload: dict = field(default_factory=dict)
    session: object = None

    def _build_user_message(self, inp: dict) -> list[dict]:
        msgs_in = inp.get("messages")
        if msgs_in is not None:
            out = []
            for m in msgs_in:
                if not isinstance(m, dict):
                    continue
                out.append({"role": m.get("role") or "user",
                            "content": normalize_ws_content(m.get("content"))})
            return out
        parts = []
        for fr in inp.get("video_frames") or []:
            parts.append({"type": "image", "source": "data:image/png;base64," + str(fr)})
        if inp.get("audio_base64"):
            parts.append({"type": "audio", "source": "data:audio/wav;base64," + str(inp["audio_base64"])})
        if inp.get("text"):
            parts.append({"type": "text", "text": str(inp["text"])})
        return [{"role": "user", "content": parts}]

    def queue_upstream(self, kind: str, payload: dict) -> tuple[bool, str]:
        if self._native is not None and hasattr(self._native, "queue_upstream"):
            return self._native.queue_upstream(kind, payload)
        return False, "not a function-calling session"

    def ensure_native(self, svc):
        if self._native is None and self.mode == "full_duplex" and self.fc_duplex and \
                svc is not None and getattr(svc, "model_plugin", None) is not None and \
                hasattr(svc.model_plugin, "fc_open"):
            self._native = svc.model_plugin.fc_open(svc, self.fc_payload, self.session_id)
        return self._native

    def handle_input(self, svc, inp: dict, emit=None, cancel=None) -> TurnResult:
        if self.mode == "full_duplex" and self.fc_duplex and svc.model_plugin is not None \
                and hasattr(svc.model_plugin, "fc_open"):
            self.ensure_native(svc)
            res = svc.model_plugin.fc_step(svc, self._native, inp, emit=emit)
            self.unit_index = int(getattr(res, "unit_index", self.unit_index)) + 1
            ref = self._native
            self._default_think = ""
            res.native_events = True
            # expose FC counters to the wire layer (thinking steps etc.)
            self.last_fc_state = ref
            return res
        if (self.mode == "full_duplex" and not self.fc_duplex and svc.model_plugin is not None
                and hasattr(svc.model_plugin, "duplex_open")):
            if self._native is None:
                self._native = svc.model_plugin.duplex_open(svc, self.system_text, session_id=self.session_id)
            want_audio = bool(self.use_tts and self.generate_audio)

            def _emit(ev):
                if emit is not None:
                    ev = dict(ev)
                    ev.setdefault("session_id", self.session_id)
                    ev.setdefault("input_id", str(inp.get("input_id") or "unit"))
                    ev.setdefault("unit_index", self.unit_index)
                    emit(ev)

            res = svc.model_plugin.duplex_step(svc, self._native, inp, want_audio,
                                               emit=_emit if emit is not None else None, cancel=cancel)
            res.unit_index = self.unit_index
            self.unit_index += 1
            return res
        input_id = str(inp.get("input_id") or f"unit_{self.unit_index}")
        self.messages.extend(self._build_user_message(inp))
        gen = inp.get("generation") or {}
        max_new = int(gen.get("max_new_tokens") or (64 if self.fc_duplex else self.default_max_new))
        messages = [{"role": "system", "content": self.system_text}] + self.messages
        want_audio = bool(self.use_tts and self.generate_audio and svc.model_plugin is not None)
        workers = svc.model_plugin.ensure_workers(svc) if svc.model_plugin is not None else None
        hid = str(workers.dir / f"tts-{uuid.uuid4().hex[:12]}.hid") if (want_audio and workers) else None
        if svc.model_plugin is None:
            raise ValueError("no model plugin loaded")
        ids, _thinking, max_new = svc.model_plugin.prepare(svc, messages, None, {}, max_new)
        emb = getattr(svc.embeddings, "path", None)
        sampling = dict(getattr(svc, "sampling_defaults", {}) or {})
        if not sampling:
            sampling = {"temperature": 0.0}
        if emit is not None:
            import base64 as _b64
            from maas.llm.plugins.minicpmo.tts_stream import StreamingTTS

            def _emit(ev):
                ev = dict(ev)
                ev.setdefault("session_id", self.session_id)
                ev.setdefault("input_id", input_id)
                ev.setdefault("unit_index", self.unit_index)
                emit(ev)

            tts = StreamingTTS(svc, "simplex", workers.seed) if (want_audio and workers is not None) else None
            if tts is not None:
                tts.begin(hid)
            stream_ids: list[int] = []
            emitted = {"text": ""}

            def on_pcm(data: bytes):
                if data and not (cancel is not None and cancel.is_set()):
                    _emit({"type": "response.output.delta", "kind": "audio",
                           "audio": _b64.b64encode(data).decode("ascii"), "sample_rate": 24000})

            def on_token(tok, idx):
                stream_ids.append(tok)
                full = decode_text(svc, stream_ids)
                prev = emitted["text"]
                if cancel is not None and cancel.is_set():
                    return
                if full != prev:
                    piece = full[len(prev):] if full.startswith(prev) else full
                    emitted["text"] = full
                    if piece:
                        _emit({"type": "response.output.delta", "kind": "text", "text": piece})
                if tts is not None and tts.open:
                    try:
                        tts.drain(wait_s=0.0)
                        tts.maybe_flush(on_pcm=on_pcm)
                    except Exception:
                        pass

            try:
                tokens, finish = svc.generate_raw(ids, max_new, sampling=sampling, embeddings=emb,
                                                  hidden_out=hid, on_token=on_token,
                                                  priority="voice" if self.mode == "full_duplex" else "normal",
                                                  cancel=cancel)
            except Exception:
                if tts is not None:
                    tts.abort()
                try:
                    Path(hid).unlink(missing_ok=True)
                except Exception:
                    pass
                raise
            if cancel is not None and cancel.is_set():
                if tts is not None:
                    try:
                        tts.abort()
                    except Exception:
                        pass
                try:
                    Path(hid).unlink(missing_ok=True)
                except Exception:
                    pass
                return TurnResult(input_id=input_id, text=emitted["text"], finish="interrupted",
                                  unit_index=self.unit_index, native_events=True, interrupted=True)
            text = decode_text(svc, tokens)
            prev = emitted["text"]
            if text != prev:
                piece = text[len(prev):] if text.startswith(prev) else text
                if piece:
                    _emit({"type": "response.output.delta", "kind": "text", "text": piece})
            audio_b64 = ""
            if tts is not None:
                try:
                    tts.finish(on_pcm=on_pcm)
                except Exception:
                    pass
                if tts.total_pcm:
                    audio_b64 = _b64.b64encode(bytes(tts.total_pcm)).decode("ascii")
                try:
                    Path(hid).unlink(missing_ok=True)
                except Exception:
                    pass
            self.messages.append({"role": "assistant", "content": text})
            res = TurnResult(input_id=input_id, text=text, audio_b64=audio_b64, finish=finish,
                             unit_index=self.unit_index, native_events=True)
            self.unit_index += 1
            return res
        tokens, finish = svc.generate_raw(ids, max_new, sampling=sampling, embeddings=emb,
                                          hidden_out=hid,
                                          priority="voice" if self.mode == "full_duplex" else "normal",
                                          cancel=cancel)
        if cancel is not None and cancel.is_set():
            try:
                Path(hid).unlink(missing_ok=True)
            except Exception:
                pass
            return TurnResult(input_id=input_id, text="", finish="interrupted", unit_index=self.unit_index,
                              native_events=True, interrupted=True)
        text = decode_text(svc, tokens)
        self.messages.append({"role": "assistant", "content": text})
        audio_b64 = ""
        if want_audio and hid and workers is not None:
            wav = workers.dir / f"speech-{uuid.uuid4().hex[:12]}.wav"
            svc.model_plugin.synthesize_speech(svc, hid, wav)
            audio_b64, _raw32, _n = wav_to_f32_b64(wav)
            try:
                from pathlib import Path as _Path
                _Path(wav).unlink(missing_ok=True)
                _Path(hid).unlink(missing_ok=True)
            except Exception:
                pass
        res = TurnResult(input_id=input_id, text=text, audio_b64=audio_b64,
                         finish=finish, unit_index=self.unit_index)
        self.unit_index += 1
        return res

    def turn_events(self, res: TurnResult) -> list[dict]:
        evs = [{"type": "response.output.delta", "session_id": self.session_id,
                "input_id": res.input_id, "kind": "text", "text": res.text}]
        if res.audio_b64:
            evs.append({"type": "response.output.delta", "session_id": self.session_id,
                        "input_id": res.input_id, "kind": "audio", "audio": res.audio_b64})
        done = {"type": "response.done", "session_id": self.session_id, "input_id": res.input_id,
                "text": res.text, "finish_reason": res.finish}
        if res.audio_b64:
            done["audio"] = res.audio_b64
        evs.append(done)
        return evs

    def unit_events(self, res: TurnResult) -> list[dict]:
        """full-duplex / FC events for one unit; the final committed event is deliberately last."""
        idx = res.unit_index
        base = {"session_id": self.session_id, "input_id": res.input_id, "unit_index": idx}
        evs = [{"type": "response.unit.started", **base}]
        if self.fc_duplex:
            evs.append({"type": "response.non_spoken.end", **base, "text": ""})
            evs.append({"type": "response.spoken.end", **base, "text": res.text,
                        "reason": "listen" if not res.text else "slot_eos"})
        if res.listen:
            evs.append({"type": "response.output.delta", **base, "kind": "listen", "text": ""})
        if res.text:
            evs.append({"type": "response.output.delta", **base, "kind": "text", "text": res.text})
        if res.audio_b64:
            evs.append({"type": "response.output.delta", **base, "kind": "audio", "audio": res.audio_b64})
        evs.append({"type": "response.unit.metrics", **base})
        evs.append({"type": "response.unit.committed", **base, "text": res.text})
        return evs
