"""Realtime WebSocket protocol plugin (/backend): session.init / input.append / session.close.

Modes:
  * turn_based  - messages in, text (+ optional TTS audio) out
  * full_duplex - unit audio/video frames in, per-unit events; FC emits protocol slot events.
Wire framing lives here; conversation state and event payloads are the generic
``ConversationSession`` in duplex.py, and model capabilities come from the model plugin.
"""
from __future__ import annotations

import array
import base64
import io
import uuid
import wave

from maas.llm.plugins.protocols.common import extract_system_text
from maas.llm.plugins.protocols.duplex import ConversationSession
from maas.llm.plugins.protocols.wsutil import WSConn
from maas.llm.plugins.registry import ProtocolPlugin, register_protocol


class RealtimeProtocolPlugin(ProtocolPlugin):
    name = "realtime"

    def handles_ws(self, svc, path: str) -> bool:
        # /backend is the native omni realtime endpoint; /v1/realtime is the OpenAI-compatible alias
        return path in ("/backend", "/v1/realtime")

    def handle_ws(self, handler, svc, path: str) -> None:
        if not handler._authorized():
            return
        ws = WSConn.upgrade(handler)
        if ws is None:
            return
        try:
            self._loop(ws, svc, path)
        except Exception as e:
            try:
                ws.send_json({"type": "error", "message": str(e)})
            except Exception:
                pass
        finally:
            try:
                ws.send(8, b"")
            except Exception:
                pass

    OPENAI_TYPES = ("session.update", "input_audio_buffer.append", "input_audio_buffer.commit",
                    "input_audio_buffer.clear", "conversation.item.create", "response.create")

    def _loop(self, ws: WSConn, svc, path: str = "/backend") -> None:
        if path == "/v1/realtime":
            # OpenAI Realtime clients wait for session.created before sending anything
            self._loop_openai(ws, svc, None)
            return
        first = ws.recv_json()
        if first is None:
            return
        if first.get("type") in self.OPENAI_TYPES:
            self._loop_openai(ws, svc, first)
            return
        self._loop_custom(ws, svc, first)

    def _loop_custom(self, ws: WSConn, svc, first) -> None:
        session: ConversationSession | None = None
        pending_first = first
        while True:
            msg = pending_first if pending_first is not None else ws.recv_json()
            pending_first = None
            if msg is None:
                return
            mtype = msg.get("type")
            if session is None:
                if mtype != "session.init":
                    ws.send_json({"type": "session.closed", "reason": "invalid_init"})
                    return
                payload = msg.get("payload") or {}
                mode = str(payload.get("mode") or "turn_based")
                if mode not in ("turn_based", "full_duplex"):
                    ws.send_json({"type": "session.closed", "reason": "invalid_init"})
                    return
                fc_duplex = bool(payload.get("fc_duplex", False))
                if fc_duplex and mode != "full_duplex":
                    ws.send_json({"type": "session.closed", "reason": "invalid_init"})
                    return
                session = ConversationSession(
                    session_id="sess_" + uuid.uuid4().hex[:10],
                    mode=mode,
                    use_tts=bool(payload.get("use_tts", False)),
                    generate_audio=bool(payload.get("generate_audio", False)),
                    fc_duplex=fc_duplex,
                    system_text=extract_system_text(payload),
                    fc_payload=payload,
                )
                created = {"type": "session.created", "session_id": session.session_id, "mode": mode,
                           "model": getattr(svc, "model", ""), "protocol": "realtime"}
                if fc_duplex:
                    created["model_family"] = "o5"
                    created["fc_duplex"] = True
                ws.send_json(created)
                continue
            if mtype == "session.close":
                ws.send_json({"type": "session.closed", "reason": "client_close", "session_id": session.session_id})
                return
            if mtype == "session.init":
                ws.send_json({"type": "session.closed", "reason": "already_initialized",
                              "session_id": session.session_id})
                return
            # FC upstream events (tool_result / standalone_event) -> queued for the next unit's input_event_slot
            up_type = mtype
            up_payload = msg
            if up_type.startswith("input.") and up_type != "input.append":
                bare = up_type[6:]
                if bare in ("tool_result", "tool_result.delta", "tool_result.done", "standalone_event"):
                    up_type, up_payload = bare, msg
            if up_type == "input.append" and isinstance(msg.get("input"), dict):
                inner = msg["input"].get("type")
                if isinstance(inner, str):
                    bare = inner[6:] if inner.startswith("input.") else inner
                    if bare in ("tool_result", "tool_result.delta", "tool_result.done", "standalone_event"):
                        up_type, up_payload = bare, msg["input"]
            if up_type in ("tool_result", "tool_result.delta", "tool_result.done", "standalone_event"):
                if not session.fc_duplex:
                    ws.send_json({"type": "session.closed", "reason": "unexpected_message_type",
                                  "session_id": session.session_id})
                    return
                ok, err = session.queue_upstream(up_type, up_payload.get("payload") if isinstance(up_payload.get("payload"), dict) else up_payload)
                if not ok:
                    ws.send_json({"type": "session.closed", "reason": "tool_result_error",
                                  "message": err, "session_id": session.session_id})
                    return
                continue
            if mtype != "input.append":
                ws.send_json({"type": "session.closed", "reason": "unexpected_message_type",
                              "session_id": session.session_id})
                return
            inp = msg.get("input") or {}
            def emit(ev):
                ev = dict(ev)
                ev.setdefault("session_id", session.session_id)
                ws.send_json(ev)
            try:
                res = session.handle_input(svc, inp, emit=emit)
            except Exception as e:
                if session.fc_duplex:
                    ws.send_json({"type": "session.closed", "reason": "model_protocol_error",
                                  "message": str(e), "session_id": session.session_id})
                    return
                ws.send_json({"type": "error", "message": str(e), "session_id": session.session_id,
                              "input_id": str(inp.get("input_id") or "")})
                continue
            if getattr(res, "native_events", False):
                base = {"session_id": session.session_id, "input_id": res.input_id,
                        "unit_index": res.unit_index}
                if session.mode == "turn_based":
                    done = {"type": "response.done", "session_id": session.session_id,
                            "input_id": res.input_id, "text": res.text, "finish_reason": res.finish}
                    if res.audio_b64:
                        done["audio"] = res.audio_b64
                    ws.send_json(done)
                elif not session.fc_duplex:
                    ws.send_json({"type": "response.unit.metrics", **base})
                    ws.send_json({"type": "response.unit.committed", **base, "text": res.text})
                else:
                    if not getattr(res, "metrics_sent", False):
                        ws.send_json({"type": "response.unit.metrics", **base, "status": "ok"})
                continue
            events = session.turn_events(res) if session.mode == "turn_based" else session.unit_events(res)
            for ev in events:
                ws.send_json(ev)


    def _loop_openai(self, ws: WSConn, svc, first_msg: dict) -> None:
        """OpenAI Realtime API compatible event loop (pcm16 24 kHz, session.update / input_audio_buffer.* /
        conversation.item.create / response.create -> response.output_text|audio_transcript|audio deltas)."""
        cfg = {
            "instructions": "You are a helpful assistant.",
            "modalities": ["audio", "text"],
            "voice": "alloy",
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "turn_detection": None,
        }
        sid = "sess_" + uuid.uuid4().hex[:10]
        model = getattr(svc, "model", "")
        session = ConversationSession(session_id=sid, mode="turn_based", use_tts=True,
                                      generate_audio=True,
                                      system_text=cfg["instructions"], fc_duplex=False)
        audio_pcm = bytearray()
        pending_text: list[str] = []
        seq = {"ev": 0}

        def nid(prefix: str) -> str:
            seq["ev"] += 1
            return f"{prefix}_{seq['ev']:06d}_{uuid.uuid4().hex[:8]}"

        def send(ev: dict) -> None:
            ev.setdefault("event_id", nid("event"))
            ws.send_json(ev)

        def make_wav(pcm: bytes, rate: int = 24000) -> bytes:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(pcm)
            return buf.getvalue()

        def public_session() -> dict:
            return {"id": sid, "object": "realtime.session", "model": model, **cfg}

        def send_session_created() -> None:
            send({"type": "session.created", "session": public_session()})

        def respond() -> None:
            # OpenAI realtime input_audio_format defaults to raw pcm16 24 kHz mono; the model plugin's
            # audio worker expects a WAV container, so wrap the accumulated PCM.
            audio_b64 = base64.b64encode(make_wav(bytes(audio_pcm))).decode("ascii") if audio_pcm else ""
            parts = []
            if pending_text:
                parts.append({"type": "text", "text": "\n".join(pending_text)})
            if audio_b64:
                parts.append({"type": "audio", "source": "data:audio/wav;base64," + audio_b64})
            if not parts:
                send({"type": "error", "error": {"type": "invalid_request_error",
                                                 "message": "no input audio or text to respond to"}})
                return
            messages = [{"role": "user", "content": parts}]
            audio_pcm.clear()
            pending_text.clear()
            rid = nid("resp")
            item_id = nid("item")
            modalities = cfg.get("modalities") or ["audio", "text"]
            want_audio = "audio" in modalities
            session.use_tts = want_audio
            session.generate_audio = want_audio
            session.system_text = str(cfg.get("instructions") or "You are a helpful assistant.")
            send({"type": "response.created",
                  "response": {"id": rid, "object": "realtime.response", "status": "in_progress",
                               "output": []}})
            send({"type": "response.output_item.added", "response_id": rid, "output_index": 0,
                  "item": {"id": item_id, "type": "message", "role": "assistant", "status": "in_progress",
                           "content": []}})
            part_type = "audio" if want_audio else "text"
            send({"type": "response.content_part.added", "response_id": rid, "item_id": item_id,
                  "output_index": 0, "content_index": 0,
                  "part": {"type": part_type, "transcript": ""} if want_audio else {"type": "text", "text": ""}})
            emitted = {"text": ""}

            def emit(ev: dict) -> None:
                kind = ev.get("kind")
                if kind == "text":
                    piece = str(ev.get("text") or "")
                    if not piece:
                        return
                    emitted["text"] += piece
                    if want_audio:
                        send({"type": "response.audio_transcript.delta", "response_id": rid,
                              "item_id": item_id, "output_index": 0, "content_index": 0, "delta": piece})
                    else:
                        send({"type": "response.output_text.delta", "response_id": rid,
                              "item_id": item_id, "output_index": 0, "content_index": 0, "delta": piece})
                elif kind == "audio":
                    raw_b64 = str(ev.get("audio") or "")
                    if not raw_b64 or not want_audio:
                        return
                    try:
                        raw = base64.b64decode(raw_b64)
                    except Exception:
                        return
                    vals = array.array("f")
                    vals.frombytes(raw[: len(raw) // 4 * 4])
                    pcm16 = array.array("h", (max(-32767, min(32767, int(round(x * 32767.0))))
                                              for x in vals)).tobytes()
                    if not pcm16:
                        return
                    send({"type": "response.audio.delta", "response_id": rid, "item_id": item_id,
                          "output_index": 0, "content_index": 0,
                          "delta": base64.b64encode(pcm16).decode("ascii")})

            inp = {"input_id": f"item_{uuid.uuid4().hex[:8]}", "streaming": True,
                   "messages": messages, "generation": {"max_new_tokens": 256}}
            try:
                res = session.handle_input(svc, inp, emit=emit)
            except Exception as exc:
                send({"type": "error", "error": {"type": "server_error", "message": str(exc)}})
                send({"type": "response.done", "response": {"id": rid, "status": "failed", "output": []}})
                return
            text = getattr(res, "text", emitted["text"])
            if not want_audio:
                send({"type": "response.output_text.done", "response_id": rid, "item_id": item_id,
                      "output_index": 0, "content_index": 0, "text": text})
                part = {"type": "text", "text": text}
            else:
                send({"type": "response.audio_transcript.done", "response_id": rid, "item_id": item_id,
                      "output_index": 0, "content_index": 0, "transcript": text})
                part = {"type": "audio", "transcript": text}
            send({"type": "response.content_part.done", "response_id": rid, "item_id": item_id,
                  "output_index": 0, "content_index": 0, "part": part})
            item = {"id": item_id, "type": "message", "role": "assistant", "status": "completed",
                    "content": [part]}
            send({"type": "response.output_item.done", "response_id": rid, "output_index": 0, "item": item})
            send({"type": "response.done",
                  "response": {"id": rid, "object": "realtime.response", "status": "completed",
                               "output": [item],
                               "usage": {"total_tokens": 0, "input_tokens": 0, "output_tokens": 0}}})

        send_session_created()
        msg = first_msg
        while True:
            if msg is None:
                msg = ws.recv_json()
            if msg is None:
                return
            mtype = msg.get("type")
            if mtype == "session.init":
                self._loop_custom(ws, svc, msg)
                return
            if mtype == "session.close" or mtype == "disconnect":
                return
            if mtype == "session.update":
                upd = msg.get("session") if isinstance(msg.get("session"), dict) else {}
                for k in ("instructions", "modalities", "voice", "input_audio_format",
                          "output_audio_format", "turn_detection"):
                    if k in upd:
                        cfg[k] = upd[k]
                session.system_text = str(cfg.get("instructions") or "You are a helpful assistant.")
                send({"type": "session.updated", "session": public_session()})
            elif mtype == "input_audio_buffer.append":
                data = msg.get("audio") or msg.get("delta") or ""
                try:
                    raw = base64.b64decode(str(data))
                    if raw[:4] == b"RIFF":
                        with wave.open(io.BytesIO(raw), "rb") as w:
                            if w.getsampwidth() != 2:
                                raise ValueError("only 16-bit PCM audio is supported")
                            audio_pcm.extend(w.readframes(w.getnframes()))
                    else:
                        audio_pcm.extend(raw)
                except Exception as exc:
                    send({"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}})
            elif mtype == "input_audio_buffer.clear":
                audio_pcm.clear()
                send({"type": "input_audio_buffer.cleared"})
            elif mtype == "input_audio_buffer.commit":
                item_id = nid("item")
                send({"type": "input_audio_buffer.committed", "previous_item_id": None, "item_id": item_id})
                send({"type": "conversation.item.created", "previous_item_id": None,
                      "item": {"id": item_id, "type": "message", "role": "user", "status": "completed",
                               "content": [{"type": "input_audio"}]}})
                td = cfg.get("turn_detection")
                if isinstance(td, dict) and td.get("type") not in (None, "none"):
                    respond()
            elif mtype == "conversation.item.create":
                item = msg.get("item") if isinstance(msg.get("item"), dict) else {}
                if item.get("type") == "message" and item.get("role") in (None, "user"):
                    for part in item.get("content") or []:
                        if isinstance(part, dict) and part.get("type") in ("text", "input_text"):
                            pending_text.append(str(part.get("text") or ""))
                send({"type": "conversation.item.created", "previous_item_id": None, "item": item})
            elif mtype == "response.create":
                respond()
            else:
                send({"type": "error", "error": {"type": "invalid_request_error",
                                                 "message": f"unsupported event type: {mtype}"}})
            msg = None


register_protocol("realtime", RealtimeProtocolPlugin)
