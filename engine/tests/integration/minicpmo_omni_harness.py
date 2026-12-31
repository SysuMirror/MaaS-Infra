#!/usr/bin/env python3
"""MiniCPM-o 5.5 full-stack functional test harness (llama.cpp-omni server).

Covers HTTP omni endpoints and WebSocket /backend (turn_based, full_duplex, FC),
modalities (text, image, audio, video frames/inline images), TTS WAV/PCM output,
cancellation, error paths and server-log error scan.

Run inside the pod (GPU window required to start the server):

  /home/cloud/maas/llm/runtime/.venv/bin/python \\
      tests/integration/minicpmo_omni_harness.py \\
      --start-server --gpus 0,1 --port 19095 \\
      --llama-omni-dir /home/cloud/maas/llm/engines/llama-omni \\
      --weights /shared/weights/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf

Pure standard library (a small RFC6455 WebSocket client is included).
"""
from __future__ import annotations

import argparse
import array
import base64
import glob
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import wave
from pathlib import Path


# ----------------------------------------------------------------------------- tiny HTTP helpers
def http_req(method: str, url: str, body=None, timeout: float = 30.0):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def http_json(method: str, url: str, body=None, timeout: float = 30.0):
    st, raw = http_req(method, url, body, timeout)
    try:
        return st, json.loads(raw.decode("utf-8", "replace"))
    except Exception:
        return st, {"_raw": raw.decode("utf-8", "replace")[:500]}


def sse_post(url: str, body: dict, timeout: float = 180.0):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    events = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                events.append(json.loads(payload))
            except Exception:
                pass
    return events


# ----------------------------------------------------------------------------- tiny RFC6455 WS client
class WSClient:
    def __init__(self, host: str, port: int, path: str = "/backend", timeout: float = 30.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.buf = b""
        self.closed = False
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode())
        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WS handshake: connection closed")
            self.buf += chunk
        head, self.buf = self.buf.split(b"\r\n\r\n", 1)
        status = head.split(b"\r\n", 1)[0]
        if b" 101 " not in status:
            raise RuntimeError(f"WS handshake failed: {status!r}")

    def _exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("WS closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def _send_frame(self, payload: bytes, opcode: int = 1):
        mask = os.urandom(4)
        header = bytearray([0x80 | opcode])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack("!H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack("!Q", n)
        header += mask
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def send_json(self, obj):
        self._send_frame(json.dumps(obj, ensure_ascii=False).encode("utf-8"), 1)

    def recv_json(self, timeout: float = 5.0):
        old_timeout = self.sock.gettimeout()
        self.sock.settimeout(timeout)
        frag = bytearray()
        try:
            while True:
                try:
                    b1, b2 = self._exact(2)
                except socket.timeout:
                    return None
                except ConnectionError:
                    self.closed = True
                    return {"type": "__ws_closed__"}
                fin = (b1 >> 7) & 1
                opcode = b1 & 0x0F
                masked = (b2 >> 7) & 1
                ln = b2 & 0x7F
                if ln == 126:
                    ln = struct.unpack("!H", self._exact(2))[0]
                elif ln == 127:
                    ln = struct.unpack("!Q", self._exact(8))[0]
                mask = self._exact(4) if masked else None
                payload = self._exact(ln)
                if mask:
                    payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
                if opcode == 9:   # ping
                    self._send_frame(payload, 10)
                    continue
                if opcode == 10:  # pong
                    continue
                if opcode == 8:   # close
                    try:
                        self._send_frame(payload[:2] if len(payload) >= 2 else b"", 8)
                    except Exception:
                        pass
                    self.closed = True
                    return {"type": "__ws_closed__"}
                if opcode == 1 or opcode == 2 or opcode == 0:
                    frag += payload
                    if fin:
                        try:
                            return json.loads(bytes(frag).decode("utf-8", "replace"))
                        except Exception:
                            return {"type": "__non_json__", "raw": bytes(frag[:200]).decode("utf-8", "replace")}
        finally:
            self.sock.settimeout(old_timeout)

    def close(self):
        if not self.closed:
            try:
                self._send_frame(struct.pack("!H", 1000), 8)
            except Exception:
                pass
            self.closed = True
        try:
            self.sock.close()
        except Exception:
            pass


# ----------------------------------------------------------------------------- fixtures & helpers
ASSETS_DEFAULT = "/home/cloud/maas/llm/engines/llama-omni/tools/omni/assets"


def ensure_fixtures(workdir: Path, assets_dir: Path):
    workdir.mkdir(parents=True, exist_ok=True)
    media = workdir / "media"
    media.mkdir(exist_ok=True)
    img = media / "test.png"
    wide = media / "wide.png"
    if not img.exists() or not wide.exists():
        try:
            from PIL import Image, ImageDraw, ImageFont
            if not img.exists():
                im = Image.new("RGB", (448, 448), (255, 255, 255))
                d = ImageDraw.Draw(im)
                d.rectangle([40, 40, 408, 408], outline=(220, 0, 0), width=12)
                d.ellipse([120, 120, 328, 328], fill=(0, 90, 220))
                d.text((170, 200), "TEST 42", fill=(255, 255, 0))
                im.save(img)
            if not wide.exists():
                im = Image.new("RGB", (1400, 700), (245, 245, 245))
                d = ImageDraw.Draw(im)
                d.rectangle([30, 30, 1370, 670], outline=(0, 120, 0), width=16)
                d.rectangle([120, 180, 620, 520], fill=(200, 30, 30))
                d.ellipse([780, 160, 1220, 560], fill=(20, 80, 200))
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 96)
                except Exception:
                    font = None
                d.text((180, 300), "LEFT RED", fill=(255, 255, 255), font=font)
                d.text((820, 310), "RIGHT BLUE", fill=(255, 255, 0), font=font)
                im.save(wide)
        except Exception:
            # fall back to pre-existing files if present
            fallback = Path("/home/cloud/logs/omni-test-inputs")
            if not img.exists() and (fallback / "test.png").exists():
                shutil.copy(fallback / "test.png", img)
            if not wide.exists() and (fallback / "wide.png").exists():
                shutil.copy(fallback / "wide.png", wide)
    if not img.exists() or not wide.exists():
        raise RuntimeError("cannot create image fixtures (PIL missing and no fallback)")
    test_case_dir = assets_dir / "test_case" / "omni_test_case"
    wavs = sorted(test_case_dir.glob("omni_test_case_*.wav"))
    ref_wav = assets_dir / "default_ref_audio" / "default_ref_audio.wav"
    silence = media / "silence_1s.wav"
    if not silence.exists():
        with wave.open(str(silence), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b"\x00\x00" * 16000)
    return {
        "img": img,
        "wide": wide,
        "wavs": wavs,
        "ref_wav": ref_wav,
        "silence": silence,
    }


def wav_info(path: Path):
    with wave.open(str(path), "rb") as w:
        nch, sw, sr, nf = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        frames = w.readframes(nf)
    if sw == 2:
        a = array.array("h")
        a.frombytes(frames[: len(frames) // 2 * 2])
        rms = math.sqrt(sum(float(x) * x for x in a) / max(1, len(a))) / 32768.0
    else:
        rms = 0.0
    return {
        "channels": nch,
        "sampwidth": sw,
        "rate": sr,
        "frames": nf,
        "duration": nf / float(sr or 1),
        "rms": rms,
        "bytes": len(frames),
    }


def b64_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def rms_f32le_bytes(raw: bytes) -> float:
    n = len(raw) // 4
    if n == 0:
        return 0.0
    a = array.array("f")
    a.frombytes(raw[: n * 4])
    return math.sqrt(sum(float(x) * x for x in a) / n)


def event_text(events):
    txt = "".join(str(e.get("text", "")) for e in events if e.get("type") == "response.output.delta" and e.get("kind") == "text")
    for e in events:
        if e.get("type") == "response.done" and e.get("text"):
            txt = txt or str(e.get("text"))
    return txt


def has_kind(events, kind):
    return any(e.get("type") == "response.output.delta" and e.get("kind") == kind for e in events)


# ----------------------------------------------------------------------------- test runner
class Harness:
    def __init__(self, args):
        self.args = args
        self.base = f"http://127.0.0.1:{args.port}"
        self.workdir = Path(args.workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.fixtures = None
        self.results = []
        self.server_proc = None
        self.server_log = self.workdir / "llama-omni-server.log"

    def log(self, msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def record(self, name, fn):
        t0 = time.time()
        self.log(f"TEST {name} ...")
        try:
            detail = fn()
            self.results.append({"name": name, "ok": True, "detail": detail or "", "sec": round(time.time() - t0, 2)})
            self.log(f"PASS {name} ({time.time() - t0:.1f}s) {detail or ''}")
        except Exception as e:
            tb = traceback.format_exc()
            self.results.append({"name": name, "ok": False, "detail": f"{e}\n{tb}", "sec": round(time.time() - t0, 2)})
            self.log(f"FAIL {name}: {e}\n{tb}")

    def start_server(self):
        if not self.args.start_server:
            return
        exe = Path(self.args.llama_omni_dir) / "build-cuda" / "bin" / "llama-omni-server"
        if not exe.exists():
            raise RuntimeError(f"missing {exe}")
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"/usr/local/cuda/lib64:{exe.parent}:" + env.get("LD_LIBRARY_PATH", "")
        env["CUDA_VISIBLE_DEVICES"] = self.args.gpus
        env["PATH"] = "/shared/opt/ffmpeg/7/bin:" + env.get("PATH", "")
        cmd = [
            str(exe), "-m", self.args.weights, "--host", "127.0.0.1", "--port", str(self.args.port),
            "-ngl", "99", "-c", "16384", "-b", "2048", "-ub", "512", "--threads", "16",
            "--seed", "42",
        ]
        self.log(f"starting server: CUDA_VISIBLE_DEVICES={self.args.gpus} {' '.join(cmd)}")
        self.logf = open(self.server_log, "wb")
        self.server_proc = subprocess.Popen(cmd, stdout=self.logf, stderr=subprocess.STDOUT, env=env,
                                            cwd=self.args.llama_omni_dir)
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                st, _ = http_req("GET", self.base + "/health", timeout=2)
                if st == 200:
                    self.log("server /health ok")
                    return
            except Exception:
                pass
            if self.server_proc.poll() is not None:
                raise RuntimeError(f"server exited early rc={self.server_proc.returncode}")
            time.sleep(0.5)
        raise RuntimeError("server did not become healthy in 60s")

    def stop_server(self):
        if self.server_proc is not None and self.server_proc.poll() is None:
            self.server_proc.terminate()
            try:
                self.server_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.server_proc.kill()
        try:
            self.logf.close()
        except Exception:
            pass

    # -- HTTP helpers
    def omni_init(self, media_type=2, use_tts=False, duplex_mode=False, fc_mode=False, output_dir=None,
                  timeout=600, pure_chat=False):
        out = Path(output_dir or (self.workdir / f"out-{time.time_ns()}"))
        out.mkdir(parents=True, exist_ok=True)
        body = {
            "media_type": media_type,
            "duplex_mode": duplex_mode,
            "use_tts": use_tts,
            "fc_mode": fc_mode,
            "output_dir": str(out),
        }
        if pure_chat:
            # No reference-audio system slot: plain assistant system prompt (avoids voice-clone prompt
            # interfering with pure text/image/audio QA on the legacy HTTP API).
            body["voice_clone_prompt"] = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            body["assistant_prompt"] = ""
        st, js = http_json("POST", self.base + "/v1/stream/omni_init", body, timeout=timeout)
        if st != 200 or not js.get("success"):
            raise AssertionError(f"omni_init failed: status={st} body={js}")
        return out

    def http_prefill_decode(self, text="", img="", audio="", cnt=1, timeout=180):
        st, js = http_json("POST", self.base + "/v1/stream/prefill", {
            "audio_path_prefix": str(audio),
            "img_path_prefix": str(img),
            "text": text,
            "cnt": cnt,
        }, timeout=30)
        if st != 200 or not js.get("success"):
            raise AssertionError(f"prefill failed: status={st} body={js}")
        events = sse_post(self.base + "/v1/stream/decode", {"stream": True}, timeout=timeout)
        text_out = "".join(str(e.get("content", "")) for e in events)
        ended = any(e.get("stop") or e.get("end_of_turn") for e in events)
        if not events or not ended:
            raise AssertionError(f"decode did not terminate cleanly: events={events[-3:]}")
        return text_out, events

    def decode_wait(self, timeout=180):
        events = sse_post(self.base + "/v1/stream/decode", {"stream": True}, timeout=timeout)
        text_out = "".join(str(e.get("content", "")) for e in events)
        ended = any(e.get("stop") or e.get("end_of_turn") for e in events)
        if not events or not ended:
            raise AssertionError(f"decode did not terminate cleanly: events={events[-3:]}")
        return text_out, events

    # -- WS helpers
    def ws_connect(self):
        return WSClient("127.0.0.1", self.args.port, "/backend", timeout=30)

    def ws_init(self, ws, payload, timeout=60):
        ws.send_json({"type": "session.init", "payload": payload})
        deadline = time.time() + timeout
        while time.time() < deadline:
            ev = ws.recv_json(timeout=min(5.0, deadline - time.time()))
            if ev is None:
                continue
            if ev.get("type") == "session.created":
                return ev
            if ev.get("type") in ("session.closed", "error"):
                raise AssertionError(f"session.init failed: {ev}")
        raise AssertionError("session.init timed out")

    def ws_open_session(self, payload, timeout=20):
        deadline = time.time() + timeout
        while True:
            ws = self.ws_connect()
            try:
                self.ws_init(ws, payload, timeout=min(60, max(5, deadline - time.time())))
                return ws
            except AssertionError as e:
                ws.close()
                if "session_limit_reached" in str(e) and time.time() < deadline:
                    time.sleep(0.5)
                    continue
                raise

    def ws_collect_until(self, ws, stop_types, timeout=60, extra_quiet=0.0):
        events = []
        deadline = time.time() + timeout
        last = time.time()
        while time.time() < deadline:
            ev = ws.recv_json(timeout=min(1.0, max(0.05, deadline - time.time())))
            if ev is None:
                if events and time.time() - last >= max(0.5, extra_quiet):
                    break
                continue
            last = time.time()
            events.append(ev)
            if ev.get("type") in stop_types:
                if extra_quiet > 0:
                    # drain async audio/events for extra_quiet seconds
                    end = time.time() + extra_quiet
                    while time.time() < end:
                        more = ws.recv_json(timeout=0.5)
                        if more is not None:
                            events.append(more)
                            end = time.time() + extra_quiet if more.get("type") == "response.output.delta" else end
                break
        return events

    # ------------------------------------------------------------------ tests
    def t_health(self):
        st, js = http_json("GET", self.base + "/health", timeout=5)
        assert st == 200 and js.get("status") == "ok" and js.get("engine") == "comni", f"health: {st} {js}"
        st, js2 = http_json("GET", self.base + "/v1/health", timeout=5)
        assert st == 200 and js2.get("status") == "ok", f"v1/health: {st} {js2}"
        st, raw = http_req("GET", self.base + "/live", timeout=5)
        return f"health={js} live_status={st}"

    def t_http_text(self):
        out = self.omni_init(media_type=2, use_tts=False, pure_chat=True)
        text, evs = self.http_prefill_decode("What is 2+2? Reply with only the number.", cnt=1)
        assert ("4" in text) or ("四" in text), f"text answer missing 4: {text!r}"
        return f"answer={text.strip()[:80]!r} events={len(evs)}"

    def t_http_image(self):
        f = self.fixtures
        self.omni_init(media_type=2, use_tts=False, pure_chat=True)
        text, evs = self.http_prefill_decode(
            "What shapes and colors are in this image? Answer briefly.", img=f["img"], cnt=1)
        low = text.lower()
        assert len(text.strip()) > 5, f"empty image answer: {text!r}"
        has_red = any(k in low for k in ("red", "红"))
        has_blue = any(k in low for k in ("blue", "蓝"))
        assert has_red and has_blue, f"image answer must mention red AND blue: {text!r}"
        return f"answer={text.strip()[:120]!r}"

    def t_http_audio(self):
        f = self.fixtures
        if not f["wavs"]:
            raise AssertionError("no test_case wav fixtures")
        self.omni_init(media_type=1, use_tts=False, pure_chat=True)
        text, evs = self.http_prefill_decode("请回答音频里的问题。", audio=f["wavs"][min(4, len(f["wavs"]) - 1)], cnt=1)
        assert len(text.strip()) > 1, f"empty audio answer: {text!r}"
        assert text.strip() not in ("请回答音频里的问题。",), f"audio answer echoed prompt: {text!r}"
        return f"answer={text.strip()[:120]!r}"

    def t_http_omni_image_audio(self):
        f = self.fixtures
        self.omni_init(media_type=2, use_tts=False, pure_chat=True)
        aud = f["wavs"][min(4, len(f["wavs"]) - 1)] if f["wavs"] else f["silence"]
        text, evs = self.http_prefill_decode(
            "请描述图像并回答音频里的话。", img=f["img"], audio=aud, cnt=1)
        low = text.lower()
        assert len(text.strip()) > 2, f"empty omni answer: {text!r}"
        assert any(k in low for k in ("red", "红")) and any(k in low for k in ("blue", "蓝")), f"omni answer must describe image: {text!r}"
        return f"answer={text.strip()[:120]!r}"

    def t_http_tts(self):
        f = self.fixtures
        out = self.omni_init(media_type=2, use_tts=True)
        text, evs = self.http_prefill_decode("请说一句简短的问候语。", cnt=1)
        assert len(text.strip()) > 0, "empty text with TTS"
        # wait for TTS wav chunks
        wav_dir = out / "round_000" / "tts_wav"
        deadline = time.time() + 40
        wavs = []
        while time.time() < deadline:
            wavs = sorted(glob.glob(str(wav_dir / "wav_*.wav")), key=lambda p: int(re.findall(r"wav_(\d+)", p)[-1]))
            if wavs and Path(str(wav_dir) + "/generation_done.flag").exists():
                break
            time.sleep(0.5)
        assert wavs, f"no TTS wav chunks in {wav_dir}"
        total_dur = 0.0
        rms_vals = []
        for p in wavs[:40]:
            info = wav_info(Path(p))
            assert info["rate"] == 24000 and info["channels"] == 1, f"unexpected TTS wav format: {info}"
            total_dur += info["duration"]
            rms_vals.append(info["rms"])
        assert total_dur > 0.2, f"TTS audio too short: {total_dur:.2f}s"
        assert max(rms_vals) > 1e-4, f"TTS audio silent: rms={rms_vals[:5]}"
        merged = Path(str(wav_dir) + "/tts_output_merged.wav")
        assert merged.exists() and merged.stat().st_size > 44, f"merged WAV missing: {merged}"
        return f"text={text.strip()[:60]!r} wavs={len(wavs)} dur={total_dur:.2f}s max_rms={max(rms_vals):.4f} merged_ok=True dir={wav_dir}"

    def t_http_tts_audio_closed_loop(self):
        """TTS generates known speech -> fresh audio session must answer correctly."""
        import subprocess as sp
        out = self.omni_init(media_type=2, use_tts=True)
        spoken_text, _ = self.http_prefill_decode("请用中文说这句话：答案是四。", cnt=1)
        wav_dir = out / "round_000" / "tts_wav"
        deadline = time.time() + 40
        wavs = []
        while time.time() < deadline:
            wavs = sorted(glob.glob(str(wav_dir / "wav_*.wav")), key=lambda p: int(re.findall(r"wav_(\d+)", p)[-1]))
            if wavs and Path(str(wav_dir) + "/generation_done.flag").exists():
                break
            time.sleep(0.5)
        assert wavs, f"no TTS wavs for closed loop in {wav_dir}"
        merged = wav_dir / "tts_output_merged.wav"
        raw24 = out / "tts_speech_24k.wav"
        if merged.exists() and merged.stat().st_size > 44:
            raw24 = merged
        else:
            # concatenate wav_N chunks with stdlib wave
            with wave.open(str(raw24), "wb") as wo:
                wo.setnchannels(1); wo.setsampwidth(2); wo.setframerate(24000)
                for pth in wavs:
                    with wave.open(pth, "rb") as wi:
                        assert wi.getframerate() == 24000 and wi.getnchannels() == 1
                        wo.writeframes(wi.readframes(wi.getnframes()))
        speech16 = out / "tts_speech_16k.wav"
        ffmpeg = shutil.which("ffmpeg") or "/shared/opt/ffmpeg/7/bin/ffmpeg"
        cp = sp.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(raw24), "-ar", "16000", "-ac", "1", str(speech16)],
                    capture_output=True, text=True)
        assert cp.returncode == 0 and speech16.exists() and speech16.stat().st_size > 1000, f"ffmpeg resample failed: {cp.stderr}"
        info = wav_info(speech16)
        assert info["rms"] > 1e-4, f"speech silent: {info}"
        self.omni_init(media_type=1, use_tts=False, pure_chat=True)
        ans, _ = self.http_prefill_decode("请听这段音频，音频里提到的答案数字是多少？只回答数字。", audio=speech16, cnt=1)
        assert ("4" in ans) or ("四" in ans) or ("four" in ans.lower()), f"audio closed-loop answer wrong: spoken={spoken_text!r} answer={ans!r}"
        return f"spoken={spoken_text.strip()[:40]!r} speech_dur={info['duration']:.2f}s answer={ans.strip()[:40]!r}"

    def t_http_break(self):
        self.omni_init(media_type=2, use_tts=False, pure_chat=True)
        st, js = http_json("POST", self.base + "/v1/stream/prefill", {
            "audio_path_prefix": "", "img_path_prefix": "",
            "text": "请写一段大约一千字的关于人工智能历史的中文文章。", "cnt": 1,
        }, timeout=30)
        assert st == 200 and js.get("success"), f"prefill failed: {st} {js}"
        result = {}

        def do_decode():
            try:
                result["events"] = sse_post(self.base + "/v1/stream/decode", {"stream": True}, timeout=60)
            except Exception as e:
                result["error"] = repr(e)

        th = threading.Thread(target=do_decode, daemon=True)
        th.start()
        time.sleep(1.0)
        st, js = http_json("POST", self.base + "/v1/stream/break", {}, timeout=5)
        th.join(timeout=30)
        st_h, _ = http_req("GET", self.base + "/health", timeout=5)
        assert st_h == 200, "server unhealthy after break"
        assert not th.is_alive(), "decode did not stop after break"
        assert "error" not in result, f"decode errored after break: {result.get('error')}"
        return f"break_status={st} decode_events={len(result.get('events', []))} alive={st_h == 200}"

    def t_http_errors(self):
        st, js = http_json("POST", self.base + "/v1/stream/prefill", {"cnt": 1}, timeout=10)
        assert st >= 400 or "error" in js, f"invalid prefill accepted: {st} {js}"
        st, js = http_json("POST", self.base + "/sessions/no-such-session/close", {}, timeout=10)
        assert st == 404 or "error" in js, f"invalid close accepted: {st} {js}"
        st_h, _ = http_req("GET", self.base + "/health", timeout=5)
        assert st_h == 200
        return f"bad_prefill={st} bad_close={st} alive=ok"

    def t_ws_turn_based_text(self):
        ws = None
        try:
            ws = self.ws_open_session({"mode": "turn_based", "use_tts": False, "generate_audio": False,
                                       "system_prompt": "You are a helpful assistant. Answer concisely."})
            ws.send_json({"type": "input.append", "input": {
                "input_id": "tb-text-1", "streaming": True,
                "messages": [{"role": "user", "content": "What is 2+2? Reply with only the number."}],
                "generation": {"max_new_tokens": 64, "length_penalty": 1.0},
            }})
            evs = self.ws_collect_until(ws, {"response.done", "session.closed", "error"}, timeout=90)
            assert not any(e.get("type") in ("session.closed", "error") for e in evs), f"turn failed: {evs[-3:]}"
            txt = event_text(evs)
            assert "4" in txt, f"turn text missing 4: {txt!r} events={[e.get('type') for e in evs]}"
            # close
            ws.send_json({"type": "session.close"})
            evs2 = self.ws_collect_until(ws, {"session.closed", "error"}, timeout=10)
            return f"answer={txt.strip()[:60]!r} n_events={len(evs)} closed={any(e.get('type')=='session.closed' for e in evs2)}"
        finally:
            if ws is not None:
                ws.close()

    def t_ws_turn_based_image_audio(self):
        f = self.fixtures
        ws = None
        try:
            ws = self.ws_open_session({"mode": "turn_based", "use_tts": False, "generate_audio": False,
                                       "system_prompt": "You are a helpful assistant. Answer concisely."})
            content = [
                {"type": "text", "text": "What shapes and colors are in this image? Answer briefly."},
                {"type": "image", "data": b64_file(f["img"])},
            ]
            ws.send_json({"type": "input.append", "input": {
                "input_id": "tb-img-1", "streaming": True,
                "messages": [{"role": "user", "content": content}],
                "generation": {"max_new_tokens": 96, "length_penalty": 1.0},
            }})
            evs = self.ws_collect_until(ws, {"response.done", "session.closed", "error"}, timeout=90)
            assert not any(e.get("type") in ("session.closed", "error") for e in evs), f"image turn failed: {evs[-3:]}"
            txt = event_text(evs)
            low = txt.lower()
            assert any(k in low for k in ("red", "红")) and any(k in low for k in ("blue", "蓝")), \
                f"image turn answer must mention red and blue: {txt!r}"
            # audio follow-up in same session (new message turn)
            aud = f["wavs"][min(4, len(f["wavs"]) - 1)] if f["wavs"] else f["silence"]
            content2 = [
                {"type": "audio", "data": b64_file(aud)},
                {"type": "text", "text": "请回答音频里的话，简短回答。"},
            ]
            ws.send_json({"type": "input.append", "input": {
                "input_id": "tb-aud-1", "streaming": True,
                "messages": [{"role": "user", "content": content2}],
                "generation": {"max_new_tokens": 96, "length_penalty": 1.0},
            }})
            evs_a = self.ws_collect_until(ws, {"response.done", "session.closed", "error"}, timeout=90)
            assert not any(e.get("type") in ("session.closed", "error") for e in evs_a), f"audio turn failed: {evs_a[-3:]}"
            txt_a = event_text(evs_a)
            assert len(txt_a.strip()) > 1, f"audio turn empty answer: {txt_a!r}"
            ws.send_json({"type": "session.close"})
            self.ws_collect_until(ws, {"session.closed", "error"}, timeout=10)
            return f"image_ans={txt.strip()[:60]!r} audio_ans={txt_a.strip()[:60]!r}"
        finally:
            if ws is not None:
                ws.close()

    def t_ws_turn_based_tts(self):
        ws = None
        try:
            ws = self.ws_open_session({"mode": "turn_based", "use_tts": True, "generate_audio": True,
                                       "system_prompt": "You are a helpful assistant."})
            ws.send_json({"type": "input.append", "input": {
                "input_id": "tb-tts-1", "streaming": False, "use_tts_template": True,
                "messages": [{"role": "user", "content": "请说一句简短的问候语。Just say hello in Chinese."}],
                "generation": {"max_new_tokens": 64, "length_penalty": 1.0},
            }})
            evs = self.ws_collect_until(ws, {"response.done", "session.closed", "error"}, timeout=120, extra_quiet=1.0)
            assert not any(e.get("type") in ("session.closed", "error") for e in evs), f"tts turn failed: {evs[-3:]}"
            done = next((e for e in evs if e.get("type") == "response.done"), None)
            assert done is not None, "no response.done"
            txt = done.get("text") or event_text(evs)
            aud = done.get("audio")
            assert aud, f"response.done has no audio: keys={list(done.keys())} text={txt!r}"
            raw = base64.b64decode(aud)
            rms = rms_f32le_bytes(raw)
            assert len(raw) >= 4 and len(raw) % 4 == 0 and rms > 1e-4, f"bad TTS pcm len={len(raw)} rms={rms}"
            ws.send_json({"type": "session.close"})
            self.ws_collect_until(ws, {"session.closed", "error"}, timeout=10)
            return f"text={txt.strip()[:50]!r} pcm_bytes={len(raw)} samples={len(raw)//4} rms={rms:.4f}"
        finally:
            if ws is not None:
                ws.close()

    def t_ws_full_duplex_audio_units(self):
        f = self.fixtures
        units = f["wavs"][:] if f["wavs"] else []
        if not units:
            units = [f["silence"]]
        ws = None
        try:
            ws = self.ws_open_session({"mode": "full_duplex", "use_tts": False, "generate_audio": False,
                                       "system_prompt": "You are a helpful assistant."})
            all_events = []
            kinds = []
            n_units = min(len(units), 8)
            for i in range(n_units):
                ws.send_json({"type": "input.append", "input": {
                    "input_id": f"u{i}", "audio_base64": b64_file(units[i]),
                }})
                evs = self.ws_collect_until(ws, {"response.done", "response.unit.committed", "error"}, timeout=30,
                                            extra_quiet=0.5)
                all_events += evs
                for e in evs:
                    if e.get("type") == "response.output.delta":
                        kinds.append(e.get("kind"))
                assert not any(e.get("type") in ("session.closed", "error") for e in evs), f"unit {i} failed: {evs[-3:]}"
            # video frame unit in full-duplex
            ws.send_json({"type": "input.append", "input": {
                "input_id": "u-video", "audio_base64": b64_file(f["silence"]),
                "video_frames": [b64_file(f["img"])],
            }})
            vevs = self.ws_collect_until(ws, {"response.done", "response.unit.committed", "error"}, timeout=45,
                                         extra_quiet=0.5)
            all_events += vevs
            assert not any(e.get("type") in ("session.closed", "error") for e in vevs), f"video frame unit failed: {vevs[-3:]}"
            ws.send_json({"type": "session.close"})
            closed = self.ws_collect_until(ws, {"session.closed", "error"}, timeout=10)
            return f"units={n_units} video_units=1 events={len(all_events)} kinds={kinds[:12]} closed={any(e.get('type')=='session.closed' for e in closed)}"
        finally:
            if ws is not None:
                ws.close()

    def t_ws_full_duplex_tts(self):
        f = self.fixtures
        ws = None
        try:
            payload = {"mode": "full_duplex", "use_tts": True, "generate_audio": True,
                       "system_prompt": "You are a helpful assistant. Answer briefly."}
            if f["ref_wav"].exists():
                payload["tts_prompt_audio"] = b64_file(f["ref_wav"])
            ws = self.ws_open_session(payload)
            aud_units = f["wavs"][: min(3, len(f["wavs"]))] if f["wavs"] else [f["silence"]]
            all_events = []
            for i, p in enumerate(aud_units):
                ws.send_json({"type": "input.append", "input": {
                    "input_id": f"t{i}", "audio_base64": b64_file(p),
                }})
                evs = self.ws_collect_until(ws, {"response.done", "response.unit.committed", "error"}, timeout=60,
                                            extra_quiet=1.0)
                all_events += evs
                assert not any(e.get("type") in ("session.closed", "error") for e in evs), f"duplex tts unit {i} failed: {evs[-3:]}"
            audio_evs = [e for e in all_events if e.get("type") == "response.output.delta" and e.get("kind") == "audio"]
            text_evs = [e for e in all_events if e.get("type") == "response.output.delta" and e.get("kind") == "text"]
            # validate any audio event payload
            audio_bytes = 0
            for e in audio_evs:
                b = e.get("audio") or ""
                if b:
                    raw = base64.b64decode(b)
                    audio_bytes += len(raw)
                    assert len(raw) > 0 and len(raw) % 4 == 0, "bad duplex audio delta payload"
            ws.send_json({"type": "session.close"})
            closed = self.ws_collect_until(ws, {"session.closed", "error"}, timeout=10)
            assert not any(e.get("type") == "error" for e in closed)
            return f"units={len(aud_units)} events={len(all_events)} text_events={len(text_evs)} audio_events={len(audio_evs)} audio_bytes={audio_bytes}"
        finally:
            if ws is not None:
                ws.close()

    def t_ws_full_duplex_fc(self):
        f = self.fixtures
        ws = None
        try:
            tools = [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city.",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }]
            payload = {
                "mode": "full_duplex",
                "fc_duplex": True,
                "input_mode": "audio",
                "use_tts": False,
                "generate_audio": False,
                "system": {"segments": [{"kind": "text", "text": "You are a helpful assistant. Use tools when asked."}],
                           "tools": tools},
                "config": {"max_spoken_tokens": 12},
            }
            ws = self.ws_open_session(payload)
            aud = f["wavs"][0] if f["wavs"] else f["silence"]
            ws.send_json({"type": "input.append", "input": {"input_id": "fc-u0", "audio_base64": b64_file(aud)}})
            evs = self.ws_collect_until(ws, {"response.unit.committed", "session.closed", "error"}, timeout=90,
                                        extra_quiet=0.5)
            assert not any(e.get("type") in ("session.closed", "error") for e in evs), f"fc unit failed: {evs[-4:]}"
            types = [e.get("type") for e in evs]
            assert "response.unit.committed" in types, f"fc unit did not commit: {types}"
            ws.send_json({"type": "session.close"})
            self.ws_collect_until(ws, {"session.closed", "error"}, timeout=15)
            return f"events={len(evs)} types={sorted(set(types))[:12]}"
        finally:
            if ws is not None:
                ws.close()

    def t_ws_errors(self):
        # invalid init
        ws = self.ws_connect()
        try:
            ws.send_json({"type": "session.init", "payload": {"mode": "bogus"}})
            evs = self.ws_collect_until(ws, {"session.closed", "error"}, timeout=10)
            assert any(e.get("type") == "session.closed" for e in evs), f"invalid init not rejected: {evs}"
            reason1 = next((e.get("reason") for e in evs if e.get("type") == "session.closed"), None)
        finally:
            if ws is not None:
                ws.close()
        # unknown message after valid init
        ws = self.ws_connect()
        try:
            self.ws_init(ws, {"mode": "turn_based", "use_tts": False, "generate_audio": False})
            ws.send_json({"type": "bogus.message"})
            evs = self.ws_collect_until(ws, {"session.closed", "error"}, timeout=10)
            assert any(e.get("type") == "session.closed" for e in evs), f"unknown message not rejected: {evs}"
            reason2 = next((e.get("reason") for e in evs if e.get("type") == "session.closed"), None)
        finally:
            if ws is not None:
                ws.close()
        st, _ = http_req("GET", self.base + "/health", timeout=5)
        assert st == 200
        return f"invalid_init_reason={reason1} unknown_msg_reason={reason2} alive=ok"

    # ------------------------------------------------------------------ run
    def run(self):
        self.fixtures = ensure_fixtures(self.workdir, Path(self.args.assets_dir))
        self.start_server()
        try:
            # warm up / load model once (slow) before timed tests
            self.log("warming up model (omni_init; first load can take 1-3 min) ...")
            t0 = time.time()
            self.omni_init(media_type=2, use_tts=True)
            self.log(f"model warmup done in {time.time() - t0:.1f}s")
            self.record("health", self.t_health)
            self.record("http_text", self.t_http_text)
            self.record("http_image", self.t_http_image)
            self.record("http_audio", self.t_http_audio)
            self.record("http_omni_image_audio", self.t_http_omni_image_audio)
            self.record("http_tts", self.t_http_tts)
            self.record("http_tts_audio_closed_loop", self.t_http_tts_audio_closed_loop)
            self.record("http_break", self.t_http_break)
            self.record("http_errors", self.t_http_errors)
            self.record("ws_turn_based_text", self.t_ws_turn_based_text)
            self.record("ws_turn_based_image_audio", self.t_ws_turn_based_image_audio)
            self.record("ws_turn_based_tts", self.t_ws_turn_based_tts)
            self.record("ws_full_duplex_audio_units", self.t_ws_full_duplex_audio_units)
            self.record("ws_full_duplex_tts", self.t_ws_full_duplex_tts)
            self.record("ws_full_duplex_fc", self.t_ws_full_duplex_fc)
            self.record("ws_errors", self.t_ws_errors)
        finally:
            self.stop_server()
        # scan server log
        log_txt = self.server_log.read_text(errors="replace") if self.server_log.exists() else ""
        err_lines = [ln for ln in log_txt.splitlines() if re.search(r"\b(ERROR|Error|FATAL|Traceback|assert|Segmentation|abort)\b", ln)]
        warn_lines = [ln for ln in log_txt.splitlines() if re.search(r"\b(WARN|WRN|warning)\b|does not exist or is empty|no valid WAV files to merge", ln)]
        self.results.append({"name": "server_log_errors", "ok": not err_lines,
                             "detail": f"errors={len(err_lines)} warnings={len(warn_lines)}" +
                                       ((" first=" + err_lines[0][:200]) if err_lines else ""), "sec": 0})
        # json summary
        n_pass = sum(1 for r in self.results if r["ok"])
        n_fail = len(self.results) - n_pass
        summary = {"suite": "minicpmo_omni", "passed": n_pass, "failed": n_fail,
                   "warnings": len(warn_lines), "warn_sample": warn_lines[:5],
                   "results": self.results, "log": str(self.server_log),
                   "workdir": str(self.workdir)}
        out_json = self.workdir / "omni_harness_report.json"
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print("\n=== SUMMARY ===")
        for r in self.results:
            print(f"  {'PASS' if r['ok'] else 'FAIL'} {r['name']} ({r['sec']}s) {str(r['detail']).splitlines()[0][:150]}")
        print(f"PASSED {n_pass}, FAILED {n_fail}; log warnings={len(warn_lines)}; report={out_json}")
        return 0 if n_fail == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=19095)
    ap.add_argument("--start-server", action="store_true")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--llama-omni-dir", default="/home/cloud/maas/llm/engines/llama-omni")
    ap.add_argument("--weights", default="/shared/weights/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf")
    ap.add_argument("--assets-dir", default=ASSETS_DEFAULT)
    ap.add_argument("--workdir", default="/home/cloud/logs/omni-harness")
    args = ap.parse_args()
    h = Harness(args)
    try:
        return h.run()
    except Exception as e:
        print("HARNESS FATAL:", e, file=sys.stderr)
        traceback.print_exc()
        h.stop_server()
        return 2


if __name__ == "__main__":
    sys.exit(main())
