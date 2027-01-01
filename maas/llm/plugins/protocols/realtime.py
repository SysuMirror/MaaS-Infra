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
import queue
import threading
import time
import uuid
import wave

from maas.llm.plugins.protocols.audio_stream import (StreamingAudioInput, pcm16_duration_ms,
                                                     pcm16_to_wav, wav_to_pcm16)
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

    def _dispatch_custom_input(self, ws: WSConn, svc, session, inp: dict, cancel=None) -> bool:
        """Run one unit on the conversation session; returns False if the session must close."""
        def emit(ev):
            ev = dict(ev)
            ev.setdefault("session_id", session.session_id)
            ws.send_json(ev)
        try:
            res = session.handle_input(svc, inp, emit=emit, cancel=cancel)
        except Exception as e:
            if session.fc_duplex:
                ws.send_json({"type": "session.closed", "reason": "model_protocol_error",
                              "message": str(e), "session_id": session.session_id})
                return False
            ws.send_json({"type": "error", "message": str(e), "session_id": session.session_id,
                          "input_id": str(inp.get("input_id") or "")})
            return True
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
                if getattr(res, "interrupted", False):
                    ws.send_json({"type": "response.interrupted", **base, "reason": "barge_in"})
                ws.send_json({"type": "response.unit.metrics", **base})
                ws.send_json({"type": "response.unit.committed", **base, "text": res.text,
                              **({"interrupted": True} if getattr(res, "interrupted", False) else {})})
            else:
                if not getattr(res, "metrics_sent", False):
                    ws.send_json({"type": "response.unit.metrics", **base, "status": "ok"})
            return True
        events = session.turn_events(res) if session.mode == "turn_based" else session.unit_events(res)
        for ev in events:
            ws.send_json(ev)
        return True

    def _loop_custom(self, ws: WSConn, svc, first) -> None:
        session: ConversationSession | None = None
        pending_first = first
        st: dict = {"stream": None, "sample_rate": 16000, "vad": True, "chunk_ms": 1000,
                    "vad_params": {}, "seq": 0, "worker": None, "stop": threading.Event(),
                    "tasks": queue.Queue(), "closed": False, "busy": 0, "cancel": None,
                    "busy_lock": threading.Lock(), "preempt_worker": None,
                    "preempt_session": None, "preempt_tasks": queue.Queue()}

        def start_worker() -> None:
            if st["worker"] is not None:
                return

            def run_worker():
                while not st["stop"].is_set():
                    item = st["tasks"].get()
                    if item is None:
                        break
                    if st["stop"].is_set():
                        break
                    inp, prefix = item
                    try:
                        for ev in prefix:
                            ws.send_json(ev)
                        cancel_ev = threading.Event()
                        with st["busy_lock"]:
                            st["busy"] += 1
                            st["cancel"] = cancel_ev
                        try:
                            ok = self._dispatch_custom_input(ws, svc, session, inp, cancel=cancel_ev)
                        finally:
                            with st["busy_lock"]:
                                st["busy"] = max(0, st["busy"] - 1)
                                if st.get("cancel") is cancel_ev:
                                    st["cancel"] = None
                        if not ok:
                            st["stop"].set()
                            break
                    except Exception as _exc:
                        import traceback as _tb
                        _tb.print_exc()
                        st["stop"].set()
                        break

            th = threading.Thread(target=run_worker, name="minicpmo-ws-worker", daemon=True)
            th.start()
            st["worker"] = th

        def ensure_preempt_worker() -> bool:
            """Same FC session: while a long non-spoken unit is running, answer new voice units on
            a separate full-duplex sub-session so voice stays responsive; the FC unit keeps running
            and commits afterwards ("preempt now, resume FC in parallel")."""
            if session is None or not session.fc_duplex:
                return False
            if st["preempt_worker"] is not None:
                return True
            pre = ConversationSession(session_id=session.session_id, mode="full_duplex",
                                      use_tts=session.use_tts, generate_audio=session.generate_audio,
                                      fc_duplex=bool(session.fc_duplex), system_text=session.system_text,
                                      fc_payload=dict(session.fc_payload or {}))
            # Same-session FC preempt branch: clone committed FC history (system, tools, prior units, FSM) so the
            # preempting unit speaks the FC protocol with tool calls and context; calls use a disjoint id range.
            if session.fc_duplex:
                native = getattr(session, "_native", None)
                if native is not None and hasattr(native, "fork_committed"):
                    pre._native = native.fork_committed(session.session_id)
            st["preempt_session"] = pre

            def run_preempt():
                while not st["stop"].is_set():
                    item = st["preempt_tasks"].get()
                    if item is None:
                        break
                    if st["stop"].is_set():
                        break
                    inp, prefix = item
                    try:
                        for ev in prefix:
                            ws.send_json(ev)
                        self._dispatch_custom_input(ws, svc, pre, inp)
                    except Exception:
                        import traceback as _tb
                        _tb.print_exc()

            th = threading.Thread(target=run_preempt, name="minicpmo-fc-preempt", daemon=True)
            th.start()
            st["preempt_worker"] = th
            return True

        def route_input(inp: dict, prefix: list | None = None) -> None:
            """Route a unit: while a long FC unit is busy, voice/input preempts on the sub-session."""
            with st["busy_lock"]:
                busy = st["busy"] > 0 or not st["tasks"].empty()
                cancel_current = st.get("cancel")
                if busy and session is not None and session.mode == "full_duplex" and not session.fc_duplex \
                        and cancel_current is not None:
                    # real-time barge-in: a new input/speech while an answer is in flight cancels the
                    # partial unit and answers the new one right after the engine STOP acknowledges it.
                    cancel_current.set()
            if busy and ensure_preempt_worker():
                pinp = dict(inp)
                oid = str(pinp.get("input_id") or f"u{st['seq']}")
                pinp["input_id"] = oid if oid.startswith("preempt_") else "preempt_" + oid
                st["preempt_tasks"].put((pinp, list(prefix or [])))
            else:
                ensure_worker_if_needed()
                st["tasks"].put((inp, list(prefix or [])))

        def ensure_worker_if_needed() -> None:
            start_worker()

        def make_stream(sample_rate: int, vad_enabled: bool, chunk_ms: int, vp: dict) -> None:
            st["stream"] = StreamingAudioInput(sample_rate=int(sample_rate), vad=bool(vad_enabled),
                                               chunk_ms=int(chunk_ms), vad_params=vp or {})
            st["sample_rate"] = int(sample_rate)
            st["vad"] = bool(vad_enabled)
            st["chunk_ms"] = int(chunk_ms)
            st["vad_params"] = dict(vp or {})
            start_worker()
            ws.send_json({"type": "input.audio.started", "session_id": session.session_id,
                          "sample_rate": int(sample_rate), "vad": bool(vad_enabled),
                          "chunk_ms": int(chunk_ms) if not vad_enabled else None})

        def handle_stream_events(events) -> None:
            for ev in events:
                if ev.type == "speech_started":
                    with st["busy_lock"]:
                        c = st.get("cancel")
                        if st["busy"] > 0 and c is not None and session is not None and \
                                session.mode == "full_duplex" and not session.fc_duplex:
                            c.set()   # barge-in: caller started speaking while the assistant is generating
                    ws.send_json({"type": "input.audio.speech_started", "session_id": session.session_id,
                                  "stream_id": st["seq"] + 1})
                elif ev.type == "utterance":
                    st["seq"] += 1
                    input_id = f"stream_{st['seq']}"
                    wav = pcm16_to_wav(ev.pcm, ev.sample_rate)
                    b64 = base64.b64encode(wav).decode("ascii")
                    inp = {"input_id": input_id, "audio_base64": b64}
                    prefix = [{"type": "input.audio.speech_stopped", "session_id": session.session_id,
                               "input_id": input_id, "duration_ms": ev.duration_ms, "reason": ev.reason}]
                    route_input(inp, prefix)
                elif ev.type == "silence_dropped":
                    ws.send_json({"type": "input.audio.speech_dropped", "session_id": session.session_id,
                                  "duration_ms": ev.duration_ms, "reason": ev.reason})

        while True:
            msg = pending_first if pending_first is not None else ws.recv_json()
            pending_first = None
            if msg is None:
                st["stop"].set()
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
                start_worker()
                continue
            if mtype == "session.close":
                st["stop"].set()
                if st["worker"] is not None:
                    st["tasks"].put(None)
                if st["preempt_worker"] is not None:
                    st["preempt_tasks"].put(None)
                if st["stream"] is not None:
                    ws.send_json({"type": "input.audio.stopped", "session_id": session.session_id})
                ws.send_json({"type": "session.closed", "reason": "client_close", "session_id": session.session_id})
                return
            if mtype == "session.init":
                ws.send_json({"type": "session.closed", "reason": "already_initialized",
                              "session_id": session.session_id})
                return

            # ---- streaming PCM input / VAD (native full-duplex or turn-based)
            if mtype in ("input.audio.start", "audio.start", "input_audio.start"):
                p = msg.get("input") if isinstance(msg.get("input"), dict) else msg
                sr = int(p.get("sample_rate") or msg.get("sample_rate") or 16000)
                vad_opt = p.get("vad", msg.get("vad", True))
                spread = p.get("vad_config") or (vad_opt if isinstance(vad_opt, dict) else None) or {}
                mode_s = str(p.get("mode") or msg.get("mode") or "").lower()
                vad_enabled = (vad_opt not in (False, 0, "0", "false", "off", "none")
                               and mode_s not in ("fixed", "chunk", "none"))
                chunk_ms = int(p.get("chunk_ms") or msg.get("chunk_ms") or 1000)
                make_stream(sr, vad_enabled, chunk_ms, spread)
                continue
            if mtype in ("input.audio.append", "audio.append", "input_audio.append", "input.audio"):
                p = msg.get("input") if isinstance(msg.get("input"), dict) else msg
                if st["stream"] is None:
                    sr = int(p.get("sample_rate") or msg.get("sample_rate") or 16000)
                    vad_opt = p.get("vad", msg.get("vad", True))
                    spread = p.get("vad_config") or (vad_opt if isinstance(vad_opt, dict) else None) or {}
                    mode_s = str(p.get("mode") or msg.get("mode") or "").lower()
                    vad_enabled = (vad_opt not in (False, 0, "0", "false", "off", "none")
                                   and mode_s not in ("fixed", "chunk", "none"))
                    chunk_ms = int(p.get("chunk_ms") or msg.get("chunk_ms") or 1000)
                    make_stream(sr, vad_enabled, chunk_ms, spread)
                raw_b64 = (msg.get("audio") or msg.get("pcm16") or msg.get("audio_base64")
                           or p.get("audio") or p.get("pcm16") or p.get("audio_base64") or "")
                try:
                    raw = base64.b64decode(str(raw_b64))
                except Exception as exc:
                    ws.send_json({"type": "error", "message": f"bad base64 audio: {exc}",
                                  "session_id": session.session_id})
                    continue
                if raw[:4] == b"RIFF":
                    try:
                        pcm, wav_sr = wav_to_pcm16(raw)
                    except Exception as exc:
                        ws.send_json({"type": "error", "message": f"bad WAV chunk: {exc}",
                                      "session_id": session.session_id})
                        continue
                    if wav_sr != st["sample_rate"]:
                        make_stream(wav_sr, st["vad"], st["chunk_ms"], st["vad_params"])
                else:
                    pcm = raw
                events = st["stream"].process(pcm)
                handle_stream_events(events)
                continue
            if mtype in ("input.audio.commit", "audio.commit"):
                if st["stream"] is not None:
                    events = st["stream"].commit()
                    handle_stream_events(events)
                continue
            if mtype in ("input.audio.stop", "audio.stop"):
                if st["stream"] is not None:
                    events = st["stream"].commit()
                    handle_stream_events(events)
                    st["stream"] = None
                ws.send_json({"type": "input.audio.stopped", "session_id": session.session_id})
                continue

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
                payload = up_payload.get("payload") if isinstance(up_payload.get("payload"), dict) else up_payload
                ok = False
                err = ""
                handled = False
                pre = st.get("preempt_session")
                if pre is not None and up_type in ("tool_result", "tool_result.delta", "tool_result.done"):
                    cid = str((payload or {}).get("tool_call_id") or "")
                    pre_native = getattr(pre, "_native", None)
                    if pre_native is not None and hasattr(pre_native, "owns_call") and pre_native.owns_call(cid):
                        ok, err = pre.queue_upstream(up_type, payload)
                        handled = True
                if not handled:
                    if session.fc_duplex and hasattr(session, "ensure_native"):
                        session.ensure_native(svc)
                    ok, err = session.queue_upstream(up_type, payload)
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
            if st["worker"] is not None:
                route_input(inp)
                continue
            if not self._dispatch_custom_input(ws, svc, session, inp):
                return
            continue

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
        vad_state = {"stream": None, "rate": 24000, "item_id": None}
        resp_state = {"thread": None, "cancel": None, "rid": None}
        seq_lock = threading.Lock()

        def nid(prefix: str) -> str:
            with seq_lock:
                seq["ev"] += 1
                n = seq["ev"]
            return f"{prefix}_{n:06d}_{uuid.uuid4().hex[:8]}"

        def send(ev: dict) -> None:
            ev.setdefault("event_id", nid("event"))
            ws.send_json(ev)

        def make_wav(pcm: bytes, rate: int = 24000) -> bytes:
            return pcm16_to_wav(pcm, rate)

        def setup_vad(td) -> None:
            if isinstance(td, dict) and str(td.get("type") or "") in ("server_vad", "semantic_vad"):
                sr = int(td.get("sample_rate") or 24000)
                try:
                    th = float(td.get("threshold", 0.5))
                except Exception:
                    th = 0.5
                th = max(0.0, min(1.0, th))
                vp = {
                    "threshold_dbfs": -60.0 + 40.0 * th,
                    "silence_ms": int(td.get("silence_duration_ms") or 500),
                    "pre_roll_ms": int(td.get("prefix_padding_ms") or 200),
                    "min_speech_ms": int(td.get("min_speech_ms") or 120),
                }
                vad_state["rate"] = sr
                vad_state["stream"] = StreamingAudioInput(sample_rate=sr, vad=True, vad_params=vp)
            else:
                vad_state["stream"] = None

        def handle_openai_stream_events(events) -> None:
            for ev in events:
                if ev.type == "speech_started":
                    item_id = nid("item")
                    vad_state["item_id"] = item_id
                    if resp_state.get("cancel") is not None:
                        resp_state["cancel"].set()   # server_vad barge-in: cancel in-flight response
                    send({"type": "input_audio_buffer.speech_started", "audio_start_ms": 0, "item_id": item_id})
                elif ev.type == "utterance":
                    item_id = vad_state["item_id"] or nid("item")
                    send({"type": "input_audio_buffer.speech_stopped", "audio_end_ms": 0, "item_id": item_id})
                    send({"type": "input_audio_buffer.committed", "previous_item_id": None, "item_id": item_id})
                    send({"type": "conversation.item.created", "previous_item_id": None,
                          "item": {"id": item_id, "type": "message", "role": "user", "status": "completed",
                                   "content": [{"type": "input_audio"}]}})
                    vad_state["item_id"] = None
                    respond(pcm_override=ev.pcm, input_rate=ev.sample_rate)
                elif ev.type == "silence_dropped":
                    vad_state["item_id"] = None

        def public_session() -> dict:
            return {"id": sid, "object": "realtime.session", "model": model, **cfg}

        def send_session_created() -> None:
            send({"type": "session.created", "session": public_session()})

        def respond(pcm_override: bytes | None = None, input_rate: int | None = None) -> None:
            # OpenAI realtime input_audio_format defaults to raw pcm16 24 kHz mono; the model plugin's
            # audio worker expects a WAV container, so wrap the accumulated PCM.
            src_pcm = bytes(pcm_override) if pcm_override is not None else bytes(audio_pcm)
            rate = int(input_rate or vad_state["rate"] or 24000)
            audio_b64 = base64.b64encode(make_wav(src_pcm, rate)).decode("ascii") if src_pcm else ""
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
            if pcm_override is None:
                vad_state["item_id"] = None
            # cancel/join any response still running; server_vad barge-in must not leave two writers
            if resp_state.get("thread") is not None and resp_state["thread"].is_alive():
                if resp_state.get("cancel") is not None:
                    resp_state["cancel"].set()
                resp_state["thread"].join(timeout=3.0)
            rid = nid("resp")
            item_id = nid("item")
            modalities = cfg.get("modalities") or ["audio", "text"]
            want_audio = "audio" in modalities
            session.use_tts = want_audio
            session.generate_audio = want_audio
            session.system_text = str(cfg.get("instructions") or "You are a helpful assistant.")
            cancel_ev = threading.Event()
            resp_state["cancel"] = cancel_ev
            resp_state["rid"] = rid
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

            def worker():
                def emit(ev: dict) -> None:
                    kind = ev.get("kind")
                    if cancel_ev.is_set():
                        return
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
                    res = session.handle_input(svc, inp, emit=emit, cancel=cancel_ev)
                except Exception as exc:
                    if cancel_ev.is_set():
                        try:
                            send({"type": "response.done",
                                  "response": {"id": rid, "object": "realtime.response", "status": "cancelled",
                                               "output": []}})
                        except Exception:
                            pass
                        return
                    try:
                        send({"type": "error", "error": {"type": "server_error", "message": str(exc)}})
                        send({"type": "response.done", "response": {"id": rid, "status": "failed", "output": []}})
                    except Exception:
                        pass
                    return
                try:
                    if getattr(res, "interrupted", False) or cancel_ev.is_set():
                        send({"type": "response.done",
                              "response": {"id": rid, "object": "realtime.response", "status": "cancelled",
                                           "output": []}})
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
                except Exception:
                    # the websocket closed while the response was flushing: nothing left to deliver
                    return

            th = threading.Thread(target=worker, name="openai-realtime-response", daemon=True)
            resp_state["thread"] = th
            th.start()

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
                if resp_state.get("cancel") is not None:
                    resp_state["cancel"].set()
                return
            if mtype == "session.update":
                upd = msg.get("session") if isinstance(msg.get("session"), dict) else {}
                for k in ("instructions", "modalities", "voice", "input_audio_format",
                          "output_audio_format", "turn_detection"):
                    if k in upd:
                        cfg[k] = upd[k]
                session.system_text = str(cfg.get("instructions") or "You are a helpful assistant.")
                if "turn_detection" in upd:
                    setup_vad(cfg.get("turn_detection"))
                send({"type": "session.updated", "session": public_session()})
            elif mtype == "input_audio_buffer.append":
                data = msg.get("audio") or msg.get("delta") or ""
                try:
                    raw = base64.b64decode(str(data))
                    rate = vad_state["rate"] or 24000
                    if raw[:4] == b"RIFF":
                        pcm_chunk, rate = wav_to_pcm16(raw)
                        vad_state["rate"] = rate
                    else:
                        pcm_chunk = raw
                    if vad_state["stream"] is not None:
                        events = vad_state["stream"].process(pcm_chunk)
                        handle_openai_stream_events(events)
                    else:
                        audio_pcm.extend(pcm_chunk)
                except Exception as exc:
                    send({"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}})
            elif mtype == "input_audio_buffer.clear":
                audio_pcm.clear()
                if vad_state["stream"] is not None:
                    vad_state["stream"].reset()
                vad_state["item_id"] = None
                send({"type": "input_audio_buffer.cleared"})
            elif mtype == "input_audio_buffer.commit":
                if vad_state["stream"] is not None:
                    events = vad_state["stream"].commit()
                    handled = any(ev.type == "utterance" for ev in events)
                    if handled:
                        handle_openai_stream_events(events)
                    else:
                        item_id = nid("item")
                        send({"type": "input_audio_buffer.committed", "previous_item_id": None, "item_id": item_id})
                        send({"type": "conversation.item.created", "previous_item_id": None,
                              "item": {"id": item_id, "type": "message", "role": "user", "status": "completed",
                                       "content": [{"type": "input_audio"}]}})
                        handle_openai_stream_events(events)
                else:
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
