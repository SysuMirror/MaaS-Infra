"""Omni HTTP/SSE protocol plugin (legacy omni_init / prefill / decode / break endpoints)."""
from __future__ import annotations

import array
import base64
import json
import math
import struct
import threading
import uuid
import wave

from maas.llm.plugins.protocols.common import (
    HttpSessionState, decode_text, extract_system_text, write_tts_artifact,
)
from maas.llm.plugins.registry import ProtocolPlugin, register_protocol


def _pcm_f32_to_wav16(pcm: bytes, path, sample_rate: int = 24000) -> tuple[bool, int]:
    """Write raw float32 mono PCM to a 16-bit WAV; returns (ok, n_samples)."""
    vals = array.array("f")
    vals.frombytes(pcm[: len(pcm) // 4 * 4])
    n = len(vals)
    if n == 0:
        return False, 0
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        out = array.array("h", (max(-32767, min(32767, int(round(x * 32767.0)))) for x in vals))
        w.writeframes(out.tobytes())
    return True, n


class OmniHttpPlugin(ProtocolPlugin):
    name = "omni_http"

    def __init__(self):
        self._states_by_svc: dict[int, HttpSessionState] = {}
        self._lock = threading.Lock()

    def _state(self, svc) -> HttpSessionState:
        with self._lock:
            st = self._states_by_svc.get(id(svc))
            if st is None:
                st = HttpSessionState()
                self._states_by_svc[id(svc)] = st
            return st

    def handles_http(self, svc, method: str, path: str) -> bool:
        if path in ("/v1/stream/omni_init", "/v1/stream/prefill", "/v1/stream/decode", "/v1/stream/break",
                    "/v1/health", "/live"):
            return True
        return method == "POST" and path.startswith("/sessions/") and path.endswith("/close")

    def handle_http(self, handler, svc, method: str, path: str, body_obj=None) -> bool:
        if path == "/v1/health":
            handler._json(200, {"status": "ok", "engine": "strata-omni", "model": getattr(svc, "model", "")})
            return True
        if path == "/live":
            handler._json(200, {"status": "ok", "engine": "strata-omni"})
            return True
        if method == "POST" and path.startswith("/sessions/") and path.endswith("/close"):
            handler._json(404, {"error": {"message": "session not found"}})
            return True
        if method != "POST":
            handler._json(405, {"error": {"message": "method not allowed"}})
            return True
        body = body_obj or {}
        if path == "/v1/stream/omni_init":
            return self._init(handler, svc, body)
        if path == "/v1/stream/prefill":
            return self._prefill(handler, svc, body)
        if path == "/v1/stream/decode":
            return self._decode(handler, svc, body)
        if path == "/v1/stream/break":
            self._state(svc).cancel.set()
            handler._json(200, {"success": True})
            return True
        handler._json(404, {"error": {"message": "not found"}})
        return True

    def _init(self, handler, svc, body: dict) -> bool:
        if "msg_type" not in body and "media_type" not in body:
            handler._json(400, {"error": {"message": '"msg_type" or "media_type" must be provided'}})
            return True
        st = self._state(svc)
        with st.lock:
            st.inited = True
            st.media_type = int(body.get("msg_type", body.get("media_type", 2)))
            st.use_tts = bool(body.get("use_tts", False))
            st.duplex_mode = bool(body.get("duplex_mode", False))
            st.fc_mode = bool(body.get("fc_mode", False))
            st.output_dir = body.get("output_dir")
            st.system_text = extract_system_text(body)
            st.pending_ids = None
            st.pending_emb = None
            st.cancel = threading.Event()
            st.init_id += 1
        handler._json(200, {"success": True})
        return True

    def _prefill(self, handler, svc, body: dict) -> bool:
        st = self._state(svc)
        if not st.inited:
            handler._json(400, {"error": {"message": "omni context not initialized. call /v1/stream/omni_init first"}})
            return True
        if not isinstance(body.get("audio_path_prefix"), str) or not isinstance(body.get("cnt"), int):
            handler._json(400, {"error": {"message": '"audio_path_prefix" (string) and "cnt" (int) are required'}})
            return True
        content = []
        img = body.get("img_path_prefix") or ""
        aud = body.get("audio_path_prefix") or ""
        text = body.get("text") or ""
        if img:
            content.append({"type": "image", "source": img})
        if aud:
            content.append({"type": "audio", "source": aud})
        if text:
            content.append({"type": "text", "text": text})
        messages = [{"role": "system", "content": st.system_text}, {"role": "user", "content": content}]
        try:
            if svc.model_plugin is None:
                raise ValueError("no model plugin loaded")
            ms = body.get("max_slice_nums")
            kw = {"max_slice_nums": int(ms)} if isinstance(ms, int) and ms > 0 else {}
            ids, _thinking, _max_new = svc.model_plugin.prepare(svc, messages, None, kw, 512)
        except Exception as e:
            handler._json(400, {"error": {"message": str(e)}})
            return True
        with st.lock:
            st.pending_ids = list(ids)
            st.pending_emb = getattr(svc.embeddings, "path", None)
            st.cancel = threading.Event()
        handler._json(200, {"success": True, "audio_path_prefix": aud, "cnt": body.get("cnt")})
        return True

    def _decode(self, handler, svc, body: dict) -> bool:
        st = self._state(svc)
        if not st.inited or st.pending_ids is None:
            handler._json(400, {"error": {"message": "nothing prefilled"}})
            return True
        with st.lock:
            ids = list(st.pending_ids)
            emb = st.pending_emb
            cancel = st.cancel
            use_tts = st.use_tts
            out_dir = st.output_dir
        workers = svc.model_plugin.ensure_workers(svc) if svc.model_plugin else None
        hid = str(workers.dir / f"tts-{uuid.uuid4().hex[:12]}.hid") if (use_tts and workers) else None
        sampling = dict(getattr(svc, "sampling_defaults", {}) or {})
        if not sampling:
            sampling = {"temperature": 0.0}
        from maas.llm.plugins.minicpmo.tts_stream import StreamingTTS
        from pathlib import Path
        tts = StreamingTTS(svc, "simplex", workers.seed) if (use_tts and workers is not None) else None
        if tts is not None:
            try:
                tts.begin(hid)
            except Exception:
                tts = None
        handler._sse()
        sent_closed = {"v": False}

        def send_event(obj: dict):
            if sent_closed["v"]:
                return
            try:
                handler.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode())
                handler.wfile.flush()
            except (ConnectionError, OSError):
                sent_closed["v"] = True
                cancel.set()
                if tts is not None:
                    tts.abort()

        def on_pcm(data: bytes):
            if data:
                send_event({"content": "", "audio": base64.b64encode(data).decode("ascii"),
                            "sample_rate": 24000, "stop": False})

        stream_tokens: list[int] = []
        emitted = {"text": ""}

        def on_token(tok, idx):
            stream_tokens.append(tok)
            full = decode_text(svc, stream_tokens)
            prev = emitted["text"]
            if full != prev:
                piece = full[len(prev):] if full.startswith(prev) else full
                emitted["text"] = full
                if piece:
                    send_event({"content": piece, "stop": False})
            if tts is not None and tts.open:
                try:
                    tts.drain(wait_s=0.0)
                    tts.maybe_flush(on_pcm=on_pcm)
                except Exception:
                    pass

        finish = "error"
        text = ""
        tts_info = None
        try:
            tokens, finish = svc.generate_raw(ids, 512, sampling=sampling, embeddings=emb,
                                              hidden_out=hid, cancel=cancel,
                                              on_token=on_token)
            text = decode_text(svc, tokens)
            prev = emitted["text"]
            if text != prev:
                piece = text[len(prev):] if text.startswith(prev) else text
                if piece:
                    send_event({"content": piece, "stop": False})
            if tts is not None and not cancel.is_set():
                try:
                    tts.finish(on_pcm=on_pcm)
                except Exception:
                    pass
            if use_tts and workers is not None and svc.model_plugin is not None and not cancel.is_set():
                if tts is not None and tts.total_pcm:
                    wav = workers.dir / f"speech-{uuid.uuid4().hex[:12]}.wav"
                    ok, n_samples = _pcm_f32_to_wav16(bytes(tts.total_pcm), wav)
                    if ok:
                        write_tts_artifact(workers.dir, out_dir, wav)
                        wav.unlink(missing_ok=True)
                        tts_info = {"n_text": len(tokens), "n_audio": 0, "n_samples": n_samples,
                                    "streamed": True}
                else:
                    try:
                        wav = workers.dir / f"speech-{uuid.uuid4().hex[:12]}.wav"
                        tts_info = svc.model_plugin.synthesize_speech(svc, hid, wav)
                        write_tts_artifact(workers.dir, out_dir, wav)
                        wav.unlink(missing_ok=True)
                    except Exception:
                        tts_info = None
        except Exception as e:
            if tts is not None:
                tts.abort()
            # SSE headers are already sent: report the failure as an SSE event, never as a new JSON response
            send_event({"error": {"message": f"decode failed: {e}"}, "stop": True, "end_of_turn": True,
                        "finish": "error"})
            return True
        if tts is not None and tts.open:
            tts.abort()
        if hid:
            try:
                Path(hid).unlink(missing_ok=True)
            except OSError:
                pass
        final = {"content": "", "stop": True, "end_of_turn": True, "finish": finish}
        if tts_info is not None:
            final["tts"] = tts_info
        send_event(final)
        if not sent_closed["v"]:
            try:
                handler.wfile.write(b"data: [DONE]\n\n")
                handler.wfile.flush()
            except (ConnectionError, OSError):
                pass
        return True


register_protocol("omni_http", OmniHttpPlugin)
