#!/usr/bin/env python3
"""MiniCPM-o 5.5 MaaS plugin full-stack harness (no third-party deps).

Covers the trunk OpenAI/Anthropic-compatible access path and the protocol plugins:
  * OpenAI /v1/chat/completions with text, image and audio input
  * omni HTTP/SSE protocol plugin (text/image/audio/TTS side files/break/errors)
  * realtime WebSocket protocol plugin (turn_based, full_duplex, FC, TTS, errors)

Usage (server already running, or with --start-server):
  python minicpmo_maas_harness.py --port 18093 \
      --config /home/cloud/logs/minicpmo-server/config.json \
      --image /home/cloud/logs/omni-test-inputs/test.png \
      --speech-wav /home/cloud/logs/omni-tts-test/out.wav
"""
from __future__ import annotations

import argparse
import array
import base64
import glob
import json
import math
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


# --------------------------------------------------------------------------- HTTP / WS clients
def http_req(method, url, body=None, timeout=180.0):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def http_json(method, url, body=None, timeout=180.0):
    st, raw = http_req(method, url, body, timeout)
    try:
        return st, json.loads(raw)
    except Exception:
        return st, {"_raw": raw.decode("utf-8", "replace")[:300]}


def sse_post(url, body, timeout=180.0):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    evs = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("data:"):
                p = line[5:].strip()
                if p == "[DONE]":
                    break
                try:
                    evs.append(json.loads(p))
                except Exception:
                    pass
    return evs


class WSClient:
    def __init__(self, host, port, path="/backend", timeout=30.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.buf = b""
        key = base64.b64encode(os.urandom(16)).decode()
        req = (f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
               f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
        self.sock.sendall(req.encode())
        head = b""
        while b"\r\n\r\n" not in head:
            c = self.sock.recv(4096)
            if not c:
                raise ConnectionError("websocket handshake closed")
            head += c
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise ConnectionError("websocket upgrade failed: " + head[:200].decode("latin1"))
        # keep any WebSocket frames that arrived in the same recv() as the HTTP upgrade headers
        sep = head.find(b"\r\n\r\n")
        if sep >= 0:
            self.buf = head[sep + 4:]

    def _exact(self, n):
        while len(self.buf) < n:
            c = self.sock.recv(65536)
            if not c:
                raise EOFError
            self.buf += c
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def send_json(self, obj):
        payload = json.dumps(obj, ensure_ascii=False).encode()
        mask = os.urandom(4)
        ln = len(payload)
        if ln < 126:
            hdr = struct.pack("!BB", 0x81, 0x80 | ln)
        elif ln < 65536:
            hdr = struct.pack("!BBH", 0x81, 0x80 | 126, ln)
        else:
            hdr = struct.pack("!BBQ", 0x81, 0x80 | 127, ln)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(hdr + mask + masked)

    def recv_json(self, timeout=5.0):
        self.sock.settimeout(timeout)
        try:
            while True:
                b1, b2 = self._exact(2)
                op = b1 & 0x0F
                ln = b2 & 0x7F
                if ln == 126:
                    ln = struct.unpack("!H", self._exact(2))[0]
                elif ln == 127:
                    ln = struct.unpack("!Q", self._exact(8))[0]
                mask = self._exact(4) if (b2 & 0x80) else b""
                data = self._exact(ln)
                if mask:
                    data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
                if op == 8:
                    return None
                if op == 9:
                    continue
                if op in (1, 2):
                    return json.loads(data.decode("utf-8", "replace"))
        except (EOFError, socket.timeout, ConnectionError, OSError):
            return None

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def b64_file(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


# --------------------------------------------------------------------------- harness
class Harness:
    def __init__(self, args):
        self.a = args
        self.base = f"http://127.0.0.1:{args.port}"
        self.results = []
        self.proc = None

    def log(self, m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    def record(self, name, fn):
        t0 = time.time()
        self.log(f"TEST {name} ...")
        try:
            detail = fn() or ""
            self.results.append({"name": name, "ok": True, "detail": str(detail), "sec": round(time.time() - t0, 2)})
            self.log(f"PASS {name} ({time.time()-t0:.2f}s) {detail}")
        except Exception as e:
            self.results.append({"name": name, "ok": False, "detail": repr(e), "sec": round(time.time() - t0, 2)})
            self.log(f"FAIL {name}: {e!r}")

    def start_server(self):
        if not self.a.start_server:
            st, _ = http_req("GET", self.base + "/health", timeout=2)
            assert st == 200, "server not reachable"
            return
        log = Path("/home/cloud/logs/minicpmo-server/server.harness.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PATH"] = "/usr/local/cuda/bin:/shared/opt/ffmpeg/7/bin:" + env.get("PATH", "")
        self.proc = subprocess.Popen(
            ["/home/cloud/maas/llm/runtime/.venv/bin/python", "/home/cloud/maas/llm/runtime/serve/server.py",
             "--engine", "strata", "--config", self.a.config, "--port", str(self.a.port)],
            cwd="/home/cloud/maas/llm/runtime/serve", stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env)
        deadline = time.time() + self.a.start_timeout
        while time.time() < deadline:
            try:
                st, _ = http_req("GET", self.base + "/health", timeout=2)
                if st == 200:
                    return
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError("server did not become healthy")

    def stop_server(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass

    # -- HTTP tests
    def omni_init(self, **kw):
        body = {"media_type": 2, "use_tts": False, "duplex_mode": False, "fc_mode": False}
        body.update(kw)
        st, js = http_json("POST", self.base + "/v1/stream/omni_init", body)
        assert st == 200, (st, js)

    def prefill_decode(self, text="", img="", audio="", cnt=1):
        st, js = http_json("POST", self.base + "/v1/stream/prefill",
                           {"audio_path_prefix": audio, "img_path_prefix": img, "text": text, "cnt": cnt})
        assert st == 200, (st, js)
        evs = sse_post(self.base + "/v1/stream/decode", {"stream": True})
        out = "".join(str(e.get("content", "")) for e in evs)
        ended = any(e.get("stop") or e.get("end_of_turn") for e in evs)
        return out, evs, ended

    def openai_chat(self, content, max_tokens=64):
        st, js = http_json("POST", self.base + "/v1/chat/completions",
                           {"model": "MiniCPM-o-5.5", "messages": [{"role": "user", "content": content}],
                            "max_tokens": max_tokens, "stream": False})
        assert st == 200, (st, js)
        return js["choices"][0]["message"]["content"]

    # -- WS tests
    def ws_open(self, payload, timeout=30):
        ws = WSClient("127.0.0.1", self.a.port, "/backend", timeout=timeout)
        ws.send_json({"type": "session.init", "payload": payload})
        ev = ws.recv_json(timeout=timeout)
        assert ev and ev.get("type") == "session.created", f"session.init failed: {ev}"
        return ws

    def ws_collect(self, ws, stop, timeout=120, quiet=1.0):
        evs, end, last = [], time.time() + timeout, time.time()
        while time.time() < end:
            ev = ws.recv_json(timeout=min(1.0, max(0.05, end - time.time())))
            if ev is None:
                if evs and time.time() - last > quiet:
                    break
                continue
            last = time.time()
            evs.append(ev)
            if ev.get("type") in stop:
                break
        return evs

    @staticmethod
    def ws_text(evs):
        return "".join(str(e.get("text", "")) for e in evs
                       if e.get("type") == "response.output.delta" and e.get("kind") == "text")

    # -- test cases
    def t_openai_text(self):
        txt = self.openai_chat("What is 2+2? Reply with only the number.", 16)
        assert "4" in txt, txt
        return f"answer={txt.strip()!r}"

    def t_openai_image(self):
        content = [{"type": "text", "text": "What shapes and colors are in this image? Answer briefly."},
                   {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64_file(self.a.image)}}]
        txt = self.openai_chat(content, 80)
        low = txt.lower()
        assert any(k in low for k in ("red", "红")) and any(k in low for k in ("blue", "蓝")), txt
        return f"answer={txt.strip()[:100]!r}"

    def t_openai_audio(self):
        content = [{"type": "text", "text": "请把音频内容转写成中文。"},
                   {"type": "input_audio",
                    "input_audio": {"data": b64_file(self.a.speech_wav), "format": "wav"}}]
        txt = self.openai_chat(content, 80)
        assert "你好" in txt or "今天" in txt, txt
        return f"answer={txt.strip()[:80]!r}"

    def t_http_text(self):
        self.omni_init(voice_clone_prompt="<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
                       assistant_prompt="")
        out, evs, ended = self.prefill_decode("What is 2+2? Reply with only the number.")
        assert ended and "4" in out, (out, evs[-2:])
        return f"answer={out.strip()!r}"

    def t_http_image(self):
        self.omni_init(voice_clone_prompt="<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
                       assistant_prompt="")
        out, evs, ended = self.prefill_decode("What shapes and colors are in this image? Answer briefly.",
                                              img=str(self.a.image))
        low = out.lower()
        assert ended and any(k in low for k in ("red", "红")) and any(k in low for k in ("blue", "蓝")), out
        return f"answer={out.strip()[:100]!r}"

    def t_http_audio(self):
        self.omni_init(voice_clone_prompt="<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
                       assistant_prompt="")
        out, evs, ended = self.prefill_decode("请把音频内容转写成中文。", audio=str(self.a.speech_wav))
        assert ended and ("你好" in out or "今天" in out), out
        return f"answer={out.strip()[:80]!r}"

    def t_http_tts(self):
        out_dir = tempfile.mkdtemp(prefix="minicpmo-http-tts-")
        self.omni_init(use_tts=True, output_dir=out_dir)
        out, evs, ended = self.prefill_decode("请说一句简短的问候语。")
        audio_evs = [e for e in evs if e.get("audio")]
        assert audio_evs, "expected streamed audio events in omni_http SSE"
        wav_dir = Path(out_dir) / "round_000" / "tts_wav"
        deadline = time.time() + 10
        while time.time() < deadline and not (wav_dir / "generation_done.flag").exists():
            time.sleep(0.2)
        wavs = sorted(glob.glob(str(wav_dir / "wav_*.wav")))
        assert ended and wavs and (wav_dir / "tts_output_merged.wav").exists(), (out, list(wav_dir.glob("*")))
        vals = array.array("h")
        with open(wavs[0], "rb") as f:
            raw = f.read()
        # parse 44-byte WAV header and 16-bit mono payload
        vals.frombytes(raw[44:])
        rms = math.sqrt(sum((x / 32768.0) ** 2 for x in vals) / max(1, len(vals)))
        assert len(vals) > 2400 and rms > 1e-4, rms
        return f"text={out.strip()[:50]!r} audio_events={len(audio_evs)} samples={len(vals)} rms={rms:.4f}"

    def t_http_break(self):
        self.omni_init(voice_clone_prompt="<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
                       assistant_prompt="")
        st, js = http_json("POST", self.base + "/v1/stream/prefill",
                           {"audio_path_prefix": "", "img_path_prefix": "",
                            "text": "请写一段大约一千字的关于人工智能历史的中文文章。", "cnt": 1})
        assert st == 200 and js.get("success")
        res = {}
        def dec():
            try:
                res["ev"] = sse_post(self.base + "/v1/stream/decode", {"stream": True}, timeout=60)
            except Exception as e:
                res["err"] = repr(e)
        th = threading.Thread(target=dec, daemon=True)
        th.start()
        time.sleep(0.8)
        st, js = http_json("POST", self.base + "/v1/stream/break", {})
        th.join(timeout=30)
        assert st == 200 and not th.is_alive() and "err" not in res, (st, res.get("err"), th.is_alive())
        return f"break_status={st} events={len(res.get('ev', []))}"

    def t_http_errors(self):
        st1, _ = http_json("POST", self.base + "/v1/stream/prefill", {"cnt": 1})
        st2, _ = http_json("POST", self.base + "/sessions/no-such-session/close", {})
        assert st1 == 400 and st2 == 404, (st1, st2)
        return f"bad_prefill={st1} bad_close={st2}"

    def t_ws_turn_based(self):
        ws = self.ws_open({"mode": "turn_based", "use_tts": False, "generate_audio": False,
                           "system_prompt": "You are a helpful assistant."})
        try:
            ws.send_json({"type": "input.append", "input": {
                "input_id": "tb-text", "streaming": True,
                "messages": [{"role": "user", "content": "What is 2+2? Reply with only the number."}],
                "generation": {"max_new_tokens": 32}}})
            evs = self.ws_collect(ws, {"response.done", "session.closed", "error"}, 60)
            assert not any(e.get("type") in ("session.closed", "error") for e in evs), evs[-2:]
            txt = self.ws_text(evs)
            assert "4" in txt, txt
            ws.send_json({"type": "input.append", "input": {
                "input_id": "tb-img", "streaming": True,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "What shapes and colors are in this image? Answer briefly."},
                    {"type": "image", "data": b64_file(self.a.image)}]}],
                "generation": {"max_new_tokens": 80}}})
            evs = self.ws_collect(ws, {"response.done", "session.closed", "error"}, 60)
            txt_img = self.ws_text(evs)
            low = txt_img.lower()
            assert any(k in low for k in ("red", "红")) and any(k in low for k in ("blue", "蓝")), txt_img
            ws.send_json({"type": "input.append", "input": {
                "input_id": "tb-aud", "streaming": True,
                "messages": [{"role": "user", "content": [
                    {"type": "audio", "data": b64_file(self.a.speech_wav)},
                    {"type": "text", "text": "请把音频内容转写成中文。"}]}],
                "generation": {"max_new_tokens": 80}}})
            evs = self.ws_collect(ws, {"response.done", "session.closed", "error"}, 60)
            txt_aud = self.ws_text(evs)
            assert ("你好" in txt_aud or "今天" in txt_aud), txt_aud
            ws.send_json({"type": "session.close"})
            self.ws_collect(ws, {"session.closed"}, 5)
            return f"text={txt.strip()!r} image={txt_img.strip()[:50]!r} audio={txt_aud.strip()[:50]!r}"
        finally:
            ws.close()

    def t_ws_turn_based_tts(self):
        ws = self.ws_open({"mode": "turn_based", "use_tts": True, "generate_audio": True,
                           "system_prompt": "You are a helpful assistant."})
        try:
            ws.send_json({"type": "input.append", "input": {
                "input_id": "tb-tts", "streaming": False, "use_tts_template": True,
                "messages": [{"role": "user", "content": "请说一句简短的问候语。"}],
                "generation": {"max_new_tokens": 32}}})
            evs = self.ws_collect(ws, {"response.done", "session.closed", "error"}, 120)
            done = next((e for e in evs if e.get("type") == "response.done"), None)
            assert done and done.get("audio"), evs[-2:]
            assert any(e.get("type") == "response.output.delta" and e.get("kind") == "audio" for e in evs), evs[-2:]
            raw = base64.b64decode(done["audio"])
            arr = array.array("f")
            arr.frombytes(raw[: len(raw) // 4 * 4])
            rms = math.sqrt(sum(x * x for x in arr) / max(1, len(arr)))
            assert len(raw) >= 4 and len(raw) % 4 == 0 and rms > 1e-4, (len(raw), rms)
            ws.send_json({"type": "session.close"})
            self.ws_collect(ws, {"session.closed"}, 5)
            return f"text={done.get('text', '').strip()[:40]!r} pcm_bytes={len(raw)} rms={rms:.4f}"
        finally:
            ws.close()

    def t_ws_full_duplex_units(self):
        ws = self.ws_open({"mode": "full_duplex", "use_tts": False, "generate_audio": False,
                           "system_prompt": "You are a helpful assistant."})
        try:
            evs_all, kinds = [], []
            for i in range(3):
                ws.send_json({"type": "input.append", "input": {
                    "input_id": f"u{i}", "audio_base64": b64_file(self.a.speech_wav)}})
                evs = self.ws_collect(ws, {"response.unit.committed", "session.closed", "error"}, 90)
                assert not any(e.get("type") in ("session.closed", "error") for e in evs), evs[-2:]
                assert evs and evs[-1].get("type") == "response.unit.committed", [e.get("type") for e in evs]
                evs_all += evs
                kinds += [e.get("kind") for e in evs if e.get("type") == "response.output.delta"]
            ws.send_json({"type": "input.append", "input": {
                "input_id": "u-video", "audio_base64": b64_file(self.a.speech_wav),
                "video_frames": [b64_file(self.a.image)]}})
            evs = self.ws_collect(ws, {"response.unit.committed", "session.closed", "error"}, 90)
            assert evs and evs[-1].get("type") == "response.unit.committed", [e.get("type") for e in evs]
            ws.send_json({"type": "session.close"})
            self.ws_collect(ws, {"session.closed"}, 5)
            return f"units=3+video events={len(evs_all) + len(evs)} kinds={kinds[:8]}"
        finally:
            ws.close()

    def t_ws_full_duplex_tts(self):
        ws = self.ws_open({"mode": "full_duplex", "use_tts": True, "generate_audio": True,
                           "system_prompt": "You are a helpful assistant. Answer briefly."})
        try:
            evs_all = []
            # The model decides listen/speak per unit, and Token2Wav streams audio once 28 audio tokens
            # accumulate within a turn: drive units (audio + video frames) until both text and audio appear.
            for i in range(6):
                inp = {"input_id": f"t{i}", "audio_base64": b64_file(self.a.speech_wav)}
                if i >= 3:
                    inp["video_frames"] = [b64_file(self.a.image)]
                ws.send_json({"type": "input.append", "input": inp})
                evs = self.ws_collect(ws, {"response.unit.committed", "session.closed", "error"}, 120)
                assert not any(e.get("type") in ("session.closed", "error") for e in evs), evs[-2:]
                evs_all += evs
                text_so_far = [e for e in evs_all if e.get("type") == "response.output.delta" and e.get("kind") == "text"]
                audio_so_far = [e for e in evs_all if e.get("type") == "response.output.delta" and e.get("kind") == "audio"]
                if text_so_far and audio_so_far:
                    break
            audio_evs = [e for e in evs_all if e.get("type") == "response.output.delta" and e.get("kind") == "audio"]
            text_evs = [e for e in evs_all if e.get("type") == "response.output.delta" and e.get("kind") == "text"]
            raw_total = 0
            for e in audio_evs:
                raw = base64.b64decode(e.get("audio") or "")
                assert raw and len(raw) % 4 == 0
                raw_total += len(raw)
            assert text_evs and audio_evs and raw_total > 0, (len(text_evs), len(audio_evs))
            ws.send_json({"type": "session.close"})
            self.ws_collect(ws, {"session.closed"}, 5)
            return f"events={len(evs_all)} text={len(text_evs)} audio={len(audio_evs)} bytes={raw_total}"
        finally:
            ws.close()

    def t_ws_full_duplex_fc(self):
        tools = [{"type": "function", "function": {
            "name": "get_weather", "description": "Get current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
        ws = self.ws_open({"mode": "full_duplex", "fc_duplex": True, "input_mode": "audio",
                           "use_tts": False, "generate_audio": False,
                           "system": {"segments": [{"kind": "text",
                                                    "text": "You are a helpful assistant. Use tools when asked."}],
                                      "tools": tools},
                           "config": {"max_spoken_tokens": 12}})
        try:
            ws.send_json({"type": "input.append", "input": {
                "input_id": "fc-u0", "audio_base64": b64_file(self.a.speech_wav)}})
            evs = self.ws_collect(ws, {"response.unit.committed", "session.closed", "error"}, 90)
            types = [e.get("type") for e in evs]
            assert "response.unit.committed" in types and not any(t in ("session.closed", "error") for t in types)
            ws.send_json({"type": "session.close"})
            self.ws_collect(ws, {"session.closed"}, 5)
            return f"events={len(evs)} types={sorted(set(types))}"
        finally:
            ws.close()

    def _video_b64(self):
        import subprocess
        vp = Path(self.a.image).with_suffix(".mp4")
        if not vp.exists():
            ff = "/shared/opt/ffmpeg/7/bin/ffmpeg"
            subprocess.run([ff, "-y", "-v", "error", "-loop", "1", "-i", self.a.image, "-t", "2",
                            "-r", "2", "-pix_fmt", "yuv420p", str(vp)], check=True, timeout=60)
        return b64_file(vp)

    def t_openai_multi_media(self):
        img_part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64_file(self.a.image)}}
        aud_part = {"type": "input_audio", "input_audio": {"data": b64_file(self.a.speech_wav), "format": "wav"}}
        # two images + audio: audio transcription must still work with multiple image groups in the prompt
        txt_aud = self.openai_chat([{"type": "text", "text": "请只转写音频内容。"},
                                    img_part, dict(img_part), aud_part], 80)
        assert "你好" in txt_aud or "今天" in txt_aud, txt_aud
        # two images: both image groups must be encoded and described
        txt_img = self.openai_chat([{"type": "text", "text": "这两张图片里有什么形状和颜色？简要回答。"},
                                    img_part, dict(img_part)], 80)
        low = txt_img.lower()
        assert any(k in low for k in ("red", "红")) and any(k in low for k in ("blue", "蓝")), txt_img
        return f"audio={txt_aud.strip()[:40]!r} images={txt_img.strip()[:60]!r}"

    def t_openai_video(self):
        body = {"model": "MiniCPM-o-5.5", "max_tokens": 80, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What shapes and colors are in this video? Answer briefly."},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + self._video_b64()}}]}]}
        st, js = http_json("POST", self.base + "/v1/chat/completions", body, timeout=180)
        assert st == 200, (st, js)
        txt = js["choices"][0]["message"]["content"]
        low = txt.lower()
        assert any(k in low for k in ("red", "红")) and any(k in low for k in ("blue", "蓝")), txt
        return f"answer={txt.strip()[:90]!r}"

    def t_openai_audio_output(self):
        body = {"model": "MiniCPM-o-5.5", "max_tokens": 32,
                "messages": [{"role": "user", "content": "请说一句简短的问候语。"}],
                "modalities": ["text", "audio"], "audio": {"format": "wav"}}
        st, js = http_json("POST", self.base + "/v1/chat/completions", body, timeout=180)
        assert st == 200, (st, js)
        msg = js["choices"][0]["message"]
        aud = msg.get("audio") or {}
        raw = base64.b64decode(aud.get("data") or "")
        assert aud.get("format") == "wav" and raw[:4] == b"RIFF" and len(raw) > 20000, (aud.get("format"), len(raw))
        assert msg.get("content"), msg
        # transcribe the produced audio back through the model
        tb = {"model": "MiniCPM-o-5.5", "max_tokens": 40, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "请转写音频"},
            {"type": "input_audio", "input_audio": {"data": aud["data"], "format": "wav"}}]}]}
        st2, tj = http_json("POST", self.base + "/v1/chat/completions", tb, timeout=180)
        tr = tj["choices"][0]["message"]["content"]
        assert st2 == 200 and any(c in tr for c in "你好今天过"), tr
        return f"text={msg['content'][:24]!r} wav={len(raw)}B transcript={tr.strip()[:30]!r}"

    def t_openai_audio_stream(self):
        req = urllib.request.Request(self.base + "/v1/chat/completions",
            data=json.dumps({"model": "MiniCPM-o-5.5", "max_tokens": 32, "stream": True,
                             "messages": [{"role": "user", "content": "请说一句简短的问候语。"}],
                             "modalities": ["text", "audio"], "audio": {"format": "pcm16"}}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        text, pcm, n_audio, chunks = "", b"", 0, 0
        with urllib.request.urlopen(req, timeout=180) as r:
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                c = json.loads(payload)
                chunks += 1
                d = c["choices"][0].get("delta") or {}
                if d.get("content"):
                    text += d["content"]
                aud = d.get("audio")
                if isinstance(aud, dict) and aud.get("data"):
                    pcm += base64.b64decode(aud["data"])
                    n_audio += 1
        assert text and n_audio >= 1 and len(pcm) > 2000 and len(pcm) % 2 == 0, (text, n_audio, len(pcm))
        arr = array.array("h")
        arr.frombytes(pcm[: len(pcm) // 2 * 2])
        rms = math.sqrt(sum(x * x for x in arr) / max(1, len(arr))) / 32768.0
        assert rms > 1e-4, rms
        return f"chunks={chunks} text={text.strip()[:24]!r} audio_chunks={n_audio} pcm16={len(pcm)}B rms={rms:.4f}"

    def t_openai_realtime(self):
        import io
        import wave
        ws = WSClient("127.0.0.1", self.a.port, "/v1/realtime", timeout=180)
        try:
            ev = ws.recv_json(timeout=15)
            assert ev and ev.get("type") == "session.created", ev
            ws.send_json({"type": "session.update", "session": {
                "instructions": "You are a helpful assistant. Answer briefly.",
                "modalities": ["audio", "text"], "voice": "alloy"}})
            ev = ws.recv_json(timeout=15)
            assert ev and ev.get("type") == "session.updated", ev
            with wave.open(self.a.speech_wav, "rb") as w:
                pcm_in = w.readframes(w.getnframes())
            ws.send_json({"type": "input_audio_buffer.append",
                          "audio": base64.b64encode(pcm_in).decode()})
            ws.send_json({"type": "input_audio_buffer.commit"})
            ws.send_json({"type": "response.create"})
            types, transcript, audio_bytes, done = [], "", 0, False
            deadline = time.time() + 120
            while time.time() < deadline:
                e = ws.recv_json(timeout=30)
                if e is None:
                    break
                t = e.get("type")
                types.append(t)
                if t == "response.audio_transcript.delta":
                    transcript += e.get("delta", "")
                elif t == "response.audio.delta":
                    audio_bytes += len(base64.b64decode(e.get("delta", "")))
                elif t == "error":
                    raise AssertionError(e)
                elif t == "response.done":
                    done = e.get("response", {}).get("status") == "completed"
                    break
            assert done and transcript and audio_bytes > 2000, (done, transcript[:40], audio_bytes, sorted(set(types)))
            return f"transcript={transcript.strip()[:40]!r} audio_bytes={audio_bytes} events={len(types)}"
        finally:
            ws.close()

    def t_http_image_slices(self):
        self.omni_init(voice_clone_prompt="<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
                       assistant_prompt="")
        st, js = http_json("POST", self.base + "/v1/stream/prefill",
                           {"audio_path_prefix": "", "img_path_prefix": str(self.a.image),
                            "text": "What shapes and colors are in this image? Answer briefly.",
                            "cnt": 1, "max_slice_nums": 1})
        assert st == 200, (st, js)
        evs = sse_post(self.base + "/v1/stream/decode", {"stream": True})
        out1 = "".join(str(e.get("content", "")) for e in evs)
        low = out1.lower()
        assert any(k in low for k in ("red", "红")) and any(k in low for k in ("blue", "蓝")), out1
        # max_slice_nums setting must not stick for later requests (worker default restored)
        self.omni_init(voice_clone_prompt="<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
                       assistant_prompt="")
        out2, evs2, ended = self.prefill_decode("What shapes and colors are in this image? Answer briefly.",
                                                img=str(self.a.image))
        low2 = out2.lower()
        assert ended and any(k in low2 for k in ("red", "红")) and any(k in low2 for k in ("blue", "蓝")), out2
        return f"slices1={out1.strip()[:50]!r} default={out2.strip()[:50]!r}"

    def t_ws_full_duplex_fc(self):
        tools = [{"type": "function", "function": {
            "name": "get_weather", "description": "Get current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
        ws = WSClient("127.0.0.1", self.a.port, "/backend", timeout=180)
        try:
            ws.send_json({"type": "session.init", "payload": {
                "mode": "full_duplex", "fc_duplex": True, "input_mode": "audio",
                "use_tts": False, "generate_audio": False,
                "system": {"segments": [{"kind": "text",
                                         "text": "You are a helpful assistant. Use tools when asked."}],
                           "tools": tools},
                "config": {"max_spoken_tokens": 12}}})
            ev = ws.recv_json(timeout=30)
            assert ev and ev.get("type") == "session.created" and ev.get("model_family") == "o5", ev
            ws.send_json({"type": "input.append", "input": {
                "input_id": "fc-u0", "audio_base64": b64_file(self.a.speech_wav)}})
            evs = self.ws_collect(ws, {"response.unit.committed", "session.closed", "error"}, 180, quiet=30)
            types = [e.get("type") for e in evs]
            assert "response.unit.committed" in types and not any(t in ("session.closed", "error") for t in types), evs[-2:]
            assert "response.unit.started" in types and "response.spoken.end" in types \
                and "response.non_spoken.end" in types, sorted(set(types))
            call = next((e for e in evs if e.get("type") == "response.tool_call.done" and e.get("call")), None)
            detail = ""
            if call:
                cid = call["tool_call_id"]
                ws.send_json({"type": "tool_result.delta", "tool_call_id": cid,
                              "delta": '{"weather":"sunny"}'})
                ws.send_json({"type": "tool_result.done", "tool_call_id": cid})
                ws.send_json({"type": "standalone_event", "content": "User fidgeted.", "event_id": "ev1"})
                ws.send_json({"type": "input.append", "input": {
                    "input_id": "fc-u1", "audio_base64": b64_file(self.a.speech_wav)}})
                evs1 = self.ws_collect(ws, {"response.unit.committed", "session.closed", "error"}, 180, quiet=30)
                assert evs1 and evs1[-1].get("type") == "response.unit.committed", [e.get("type") for e in evs1]
                started = next((e for e in evs1 if e.get("type") == "response.unit.started"), {})
                te = [(t.get("type"), t.get("tool_call_id")) for t in started.get("tool_events") or []]
                assert ("tool_response", cid) in te, (cid, te)
                assert any(s.get("event_id") == "ev1" for s in started.get("standalone_events") or []), started
                detail = f"tool={call['call']} roundtrip={te}"
            ws.send_json({"type": "session.close"})
            for _ in range(5):
                e = ws.recv_json(timeout=5)
                if e is None or e.get("type") == "session.closed":
                    break
            return f"events={len(evs)} types={sorted(set(types))} {detail}"
        finally:
            ws.close()

    def t_ws_fc_tts(self):
        tools = [{"type": "function", "function": {
            "name": "get_weather", "description": "Get current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
        ws = WSClient("127.0.0.1", self.a.port, "/backend", timeout=180)
        try:
            ws.send_json({"type": "session.init", "payload": {
                "mode": "full_duplex", "fc_duplex": True, "input_mode": "audio",
                "use_tts": True, "generate_audio": True,
                "system": {"segments": [{"kind": "text",
                                         "text": "You are a helpful assistant. Use tools when asked."}],
                           "tools": tools},
                "config": {"max_spoken_tokens": 12}}})
            assert ws.recv_json(timeout=30).get("type") == "session.created"
            audio_events = 0
            total_b64 = 0
            all_types = []
            for i in range(2):
                ws.send_json({"type": "input.append", "input": {
                    "input_id": f"fc-tts-{i}", "audio_base64": b64_file(self.a.speech_wav)}})
                evs = self.ws_collect(ws, {"response.unit.committed", "session.closed", "error"}, 180, quiet=30)
                assert evs and evs[-1].get("type") == "response.unit.committed", [e.get("type") for e in evs]
                all_types += [e.get("type") for e in evs]
                for e in evs:
                    if e.get("type") == "response.spoken.delta" and e.get("audio"):
                        audio_events += 1
                        total_b64 += len(e["audio"])
                call = next((e for e in evs if e.get("type") == "response.tool_call.done" and e.get("call")), None)
                if call:
                    ws.send_json({"type": "tool_result", "tool_call_id": call["tool_call_id"],
                                  "content": '{"weather":"sunny"}'})
            assert audio_events >= 1 and total_b64 > 1000, (audio_events, total_b64, sorted(set(all_types)))
            ws.send_json({"type": "session.close"})
            for _ in range(5):
                e = ws.recv_json(timeout=5)
                if e is None or e.get("type") == "session.closed":
                    break
            return f"audio_events={audio_events} b64={total_b64} types={sorted(set(all_types))}"
        finally:
            ws.close()

    def t_ws_errors(self):
        ws = WSClient("127.0.0.1", self.a.port, "/backend", timeout=15)
        try:
            ws.send_json({"type": "session.init", "payload": {"mode": "bogus"}})
            evs = self.ws_collect(ws, {"session.closed", "error"}, 10)
            reason1 = next((e.get("reason") for e in evs if e.get("type") == "session.closed"), None)
            assert reason1 == "invalid_init", evs
        finally:
            ws.close()
        ws = self.ws_open({"mode": "turn_based", "use_tts": False, "generate_audio": False})
        try:
            ws.send_json({"type": "bogus.message"})
            evs = self.ws_collect(ws, {"session.closed", "error"}, 10)
            reason2 = next((e.get("reason") for e in evs if e.get("type") == "session.closed"), None)
            assert reason2 == "unexpected_message_type", evs
        finally:
            ws.close()
        return f"invalid_init={reason1} unknown_msg={reason2}"

    def run(self):
        self.start_server()
        try:
            self.record("openai_text", self.t_openai_text)
            self.record("openai_image", self.t_openai_image)
            self.record("openai_audio", self.t_openai_audio)
            self.record("openai_multi_media", self.t_openai_multi_media)
            self.record("openai_video", self.t_openai_video)
            self.record("openai_audio_output", self.t_openai_audio_output)
            self.record("openai_audio_stream", self.t_openai_audio_stream)
            self.record("openai_realtime", self.t_openai_realtime)
            self.record("omni_http_text", self.t_http_text)
            self.record("omni_http_image", self.t_http_image)
            self.record("omni_http_image_slices", self.t_http_image_slices)
            self.record("omni_http_audio", self.t_http_audio)
            self.record("omni_http_tts", self.t_http_tts)
            self.record("omni_http_break", self.t_http_break)
            self.record("omni_http_errors", self.t_http_errors)
            self.record("ws_turn_based", self.t_ws_turn_based)
            self.record("ws_turn_based_tts", self.t_ws_turn_based_tts)
            self.record("ws_full_duplex_units", self.t_ws_full_duplex_units)
            self.record("ws_full_duplex_tts", self.t_ws_full_duplex_tts)
            self.record("ws_full_duplex_fc", self.t_ws_full_duplex_fc)
            self.record("ws_fc_tts", self.t_ws_fc_tts)
            self.record("ws_errors", self.t_ws_errors)
        finally:
            self.stop_server()
        npass = sum(1 for r in self.results if r["ok"])
        nfail = len(self.results) - npass
        out = Path(self.a.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"suite": "minicpmo_maas", "passed": npass, "failed": nfail,
                                   "results": self.results}, ensure_ascii=False, indent=2))
        print("\n=== SUMMARY ===")
        for r in self.results:
            print(f"  {'PASS' if r['ok'] else 'FAIL'} {r['name']} ({r['sec']}s) {r['detail'][:160]}")
        print(f"PASSED {npass}, FAILED {nfail}; report={out}")
        return 0 if nfail == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--config", default="/home/cloud/logs/minicpmo-server/config.json")
    ap.add_argument("--start-server", action="store_true")
    ap.add_argument("--start-timeout", type=int, default=180)
    ap.add_argument("--image", default="/home/cloud/logs/omni-test-inputs/test.png")
    ap.add_argument("--speech-wav", default="/home/cloud/logs/omni-tts-test/out.wav")
    ap.add_argument("--report", default="/home/cloud/logs/minicpmo-server/maas_harness_report.json")
    args = ap.parse_args()
    return Harness(args).run()


if __name__ == "__main__":
    sys.exit(main())
