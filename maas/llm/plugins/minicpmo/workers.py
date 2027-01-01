"""Resident worker clients for the MiniCPM-o 5.5 modality plugins.

Each worker is ``strata-omni-plugin <vision|audio|tts>``: a small native process that owns one
modality model (vision encoder, Whisper audio encoder, or talker + Token2Wav).  The text / omni
inference itself stays in the Strata engine; these workers only produce MME1 embeddings or PCM.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from maas.llm.plugins.mme1 import MediaStream, read_mme1

try:
    from serve.winjob import contain
except Exception:  # pragma: no cover - standalone tests
    def contain(_proc):  # type: ignore
        return None


@dataclass
class EncodedMedia:
    path: Path
    stream: MediaStream


class _ResidentWorker:
    def __init__(self, argv: list[str], log_path: Path, env: dict | None = None, ready_prefix: str = "READY"):
        self.argv, self.log_path, self.env = argv, log_path, env
        self.ready_prefix = ready_prefix
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self._start()

    def _start(self):
        log = open(self.log_path, "a", encoding="utf-8")
        last = ""
        for attempt in range(4):
            self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=log, text=True, encoding="utf-8", bufsize=1, env=self.env)
            contain(self.proc)
            line = self.proc.stdout.readline() if self.proc.stdout else ""
            if line.startswith(self.ready_prefix):
                return
            last = line.strip()
            try:
                self.proc.kill()
                self.proc.wait(timeout=10)
            except Exception:
                pass
            time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"modality worker failed to start ({self.argv[0]}): {last or 'no READY'}")

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def request(self, line: str, timeout: float = 300.0) -> str:
        with self.lock:
            if not self.alive():
                self._start()
            assert self.proc is not None and self.proc.stdin and self.proc.stdout
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
            out = self.proc.stdout.readline()
            if not out:
                raise RuntimeError("modality worker stopped unexpectedly")
            out = out.strip()
            if out.startswith("ERR "):
                raise ValueError(out[4:])
            return out

    def request_streaming(self, line: str, on_piece=None, timeout: float = 900.0) -> str:
        """Send a command whose response is a sequence of ``PIECE <idx> <path> <n>`` lines followed by OK/ERR."""
        with self.lock:
            if not self.alive():
                self._start()
            assert self.proc is not None and self.proc.stdin and self.proc.stdout
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
            while True:
                out = self.proc.stdout.readline()
                if not out:
                    raise RuntimeError("modality worker stopped unexpectedly")
                out = out.strip()
                if out.startswith("PIECE "):
                    parts = out.split()
                    if len(parts) >= 4 and on_piece is not None:
                        try:
                            on_piece(int(parts[1]), parts[2], int(parts[3]))
                        except Exception:
                            pass
                    continue
                if out.startswith("ERR "):
                    raise ValueError(out[4:])
                return out

    def close(self):
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None and self.proc.stdin:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None



def video_source_url(src) -> str:
    """Normalize a video source (str / OpenAI-style dict / nested video_url) to a loadable URL or path."""
    if isinstance(src, str):
        return src
    if isinstance(src, dict):
        for key in ("video_url", "url", "data", "source"):
            if key in src:
                url = video_source_url(src.get(key))
                if url:
                    return url
    return ""


def video_sources(value) -> list[str]:
    """Flatten a video field (single source, list, or message content part) into source strings."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            out.extend(video_sources(item))
        return out
    url = video_source_url(value)
    return [url] if url else []


def _load_media_bytes(source: str) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    s = str(source)
    if s.startswith("data:"):
        return base64.b64decode(s.split(",", 1)[1])
    if s.startswith(("http://", "https://")):
        req = urllib.request.Request(s, headers={"User-Agent": "strata-minicpmo"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()
    p = s[7:] if s.startswith("file://") else s
    if p and os.path.isfile(p):
        return Path(p).read_bytes()
    # bare base64 (WS protocol style)
    try:
        return base64.b64decode(s, validate=True)
    except Exception:
        raise ValueError("media input must be a data: URL, an http(s) URL, a local path or base64 data") from None


def _prepare_image(data: bytes) -> bytes:
    """PNG/JPEG/BMP/GIF pass through; other formats / alpha are converted to RGB PNG."""
    stbi = (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or
            data[:6] in (b"GIF87a", b"GIF89a"))
    try:
        from PIL import Image
    except ImportError:
        if stbi:
            return data
        raise ValueError("this image format needs Pillow") from None
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as exc:
        if stbi:
            return data
        raise ValueError(f"cannot read image: {exc}") from None
    if im.mode == "RGB" and stbi:
        return data
    if im.mode in ("RGBA", "LA", "P") and ("transparency" in im.info or im.mode in ("RGBA", "LA")):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    out = io.BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


class MiniCPMWorkers:
    def __init__(self, cfg: dict, env: dict | None = None, log: str | None = None):
        self.cfg = cfg
        self.dir = Path(tempfile.mkdtemp(prefix="minicpmo-plugin-"))
        self.env = dict(os.environ if env is None else env)
        self.log_path = Path(log) if log else self.dir / "workers.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.bin = (cfg.get("worker_exe") or os.environ.get("STRATA_OMNI_PLUGIN_BIN") or
                    "/home/cloud/maas/llm/runtime/bin/strata-omni-plugin")
        self.gpu = bool(cfg.get("gpu", True))
        self.threads = int(cfg.get("threads", 4))
        self.max_slices = int(cfg.get("max_slices", 9))
        self._vision: _ResidentWorker | None = None
        self._audio: _ResidentWorker | None = None
        self._tts: _ResidentWorker | None = None
        self._vision_max = self.max_slices
        self._locks = {"vision": threading.Lock(), "audio": threading.Lock(), "tts": threading.Lock()}
        self._cache: dict[str, EncodedMedia] = {}
        self._cache_max = int(cfg.get("cache_max_entries", 256))
        self.seed = int(cfg.get("tts_seed", 42))
        self.last_used = time.time()
        self.idle_unload_s = float(cfg.get("idle_unload_s", 0) or 0)
        self._stream_seq = 0

    def _role_override(self, role: str):
        """Optional per-worker GPU placement: <role>_worker_gpu (e.g. tts_worker_gpu: 0)
        overrides the shared worker_gpu placement for that modality worker only."""
        return self.cfg.get(f"{role}_worker_gpu")

    def _role_env(self, role: str) -> dict:
        env = dict(self.env)
        v = self._role_override(role)
        if v is not None and str(v).lower() not in ("cpu", "none", "false", ""):
            if isinstance(v, (list, tuple)):
                v = ",".join(str(x) for x in v)
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = str(v)
        return env

    def _base_args(self, role: str = "vision") -> list[str]:
        v = self._role_override(role)
        use_gpu = self.gpu
        if v is not None and str(v).lower() in ("cpu", "none", "false", ""):
            use_gpu = False
        return ["--gpu" if use_gpu else "--cpu", "--threads", str(self.threads)]

    def _ensure_vision(self) -> _ResidentWorker:
        if self._vision is None:
            path = self.cfg.get("vision_gguf")
            if not path:
                raise ValueError("minicpmo plugin config needs vision_gguf")
            argv = [self.bin, "vision", "--mmproj", str(path), "--max-slices", str(self.max_slices),
                    *self._base_args("vision")]
            self._vision = _ResidentWorker(argv, self.log_path, self._role_env("vision"))
        return self._vision

    def _ensure_audio(self) -> _ResidentWorker:
        if self._audio is None:
            path = self.cfg.get("audio_gguf")
            if not path:
                raise ValueError("minicpmo plugin config needs audio_gguf")
            argv = [self.bin, "audio", "--audio", str(path), *self._base_args("audio")]
            self._audio = _ResidentWorker(argv, self.log_path, self._role_env("audio"))
        return self._audio

    def _ensure_tts(self) -> _ResidentWorker:
        if self._tts is None:
            path = self.cfg.get("tts_gguf")
            if not path:
                raise ValueError("minicpmo plugin config needs tts_gguf")
            argv = [self.bin, "tts", "--tts", str(path), *self._base_args("tts")]
            if self.cfg.get("projector_gguf"):
                argv += ["--projector", str(self.cfg["projector_gguf"])]
            if self.cfg.get("token2wav_dir"):
                argv += ["--token2wav-dir", str(self.cfg["token2wav_dir"])]
            if self.cfg.get("greedy"):
                argv.append("--greedy")
            self._tts = _ResidentWorker(argv, self.log_path, self._role_env("tts"), ready_prefix="READY")
        return self._tts

    def encode_image(self, source: str | bytes, max_slices: int | None = None) -> EncodedMedia:
        self.last_used = time.time()
        data = _prepare_image(_load_media_bytes(source))
        key = "img:" + hashlib.sha256(data).hexdigest()[:32] + (f":s{max_slices}" if max_slices else "")
        if key in self._cache:
            return self._cache[key]
        with self._locks["vision"]:
            if key in self._cache:
                return self._cache[key]
            worker = self._ensure_vision()
            want_max = int(max_slices) if max_slices is not None else self.max_slices
            if want_max != self._vision_max:
                worker.request(f"SETMAX {want_max}")
                self._vision_max = want_max
            img = self.dir / f"{key}.img"
            out = self.dir / f"{key}.mme"
            img.write_bytes(data)
            try:
                line = worker.request(f"ENC {img} {out}")
            finally:
                img.unlink(missing_ok=True)
            parts = line.split()
            if not parts or parts[0] != "OK":
                raise ValueError("vision worker: " + line)
            em = EncodedMedia(out, read_mme1(out))
            self._cache_put(key, em)
            return em

    def encode_audio(self, source: str | bytes) -> EncodedMedia:
        self.last_used = time.time()
        data = _load_media_bytes(source)
        key = "aud:" + hashlib.sha256(data).hexdigest()[:32]
        if key in self._cache:
            return self._cache[key]
        with self._locks["audio"]:
            if key in self._cache:
                return self._cache[key]
            worker = self._ensure_audio()
            wav = self.dir / f"{key}.wav"
            out = self.dir / f"{key}.mme"
            wav.write_bytes(data)
            try:
                line = worker.request(f"ENC {wav} {out}")
            finally:
                wav.unlink(missing_ok=True)
            parts = line.split()
            if not parts or parts[0] != "OK":
                raise ValueError("audio worker: " + line)
            em = EncodedMedia(out, read_mme1(out))
            self._cache_put(key, em)
            return em

    def video_frames(self, source: str | bytes, max_frames: int = 8, fps: float = 1.0,
                     max_side: int = 896) -> list[bytes]:
        """Decode a video source into PNG frame bytes (ffmpeg); see module-level video_frames."""
        self.last_used = time.time()
        return _decode_video_frames(source, max_frames=max_frames, fps=fps, max_side=max_side)

    def video_audio(self, source: str | bytes) -> bytes | None:
        """Extract the first audio track of a video as 16 kHz mono WAV bytes (None when the video has no audio)."""
        self.last_used = time.time()
        return _extract_video_audio(source)

    def _cache_put(self, key: str, em: EncodedMedia) -> None:
        self._cache[key] = em
        while len(self._cache) > max(1, self._cache_max):
            old_key, old = next(iter(self._cache.items()))
            if old_key == key:
                break
            self._cache.pop(old_key, None)
            try:
                Path(old.path).unlink(missing_ok=True)
            except OSError:
                pass

    def synthesize(self, hidden_path: str | Path, out_wav: str | Path, seed: int | None = None) -> dict:
        self.last_used = time.time()
        with self._locks["tts"]:
            worker = self._ensure_tts()
            line = worker.request(f"TTS {hidden_path} {out_wav} {self.seed if seed is None else int(seed)}", timeout=900.0)
            parts = line.split()
            if not parts or parts[0] != "OK":
                raise ValueError("tts worker: " + line)
            return {"n_text": int(parts[1]), "n_audio": int(parts[2]), "n_samples": int(parts[3]),
                    "talker_ms": float(parts[4]), "t2w_ms": float(parts[5]), "total_ms": float(parts[6])}

    # ---- streaming TTS (native talker KV persists across chunks within a turn; Token2Wav emits PCM pieces)
    def tts_stream_begin(self, duplex: bool = True, seed: int | None = None) -> None:
        self.last_used = time.time()
        with self._locks["tts"]:
            worker = self._ensure_tts()
            line = worker.request(f"TSB {'duplex' if duplex else 'simplex'} {self.seed if seed is None else int(seed)}")
            if not line.startswith("OK"):
                raise ValueError("tts worker: " + line)

    def tts_stream_abort(self) -> None:
        with self._locks["tts"]:
            if self._tts is not None and self._tts.alive():
                try:
                    self._tts.request("TSA")
                except Exception:
                    pass

    def tts_stream_chunk(self, pairs: list[tuple[int, list[float]]], n_embd: int, end_of_turn: bool,
                         on_pcm=None) -> dict:
        """Feed one text/hidden chunk; ``on_pcm(bytes)`` receives float32 24kHz PCM pieces as they are produced."""
        self.last_used = time.time()
        from maas.llm.plugins.minicpmo import hidden as hidden_mod
        with self._locks["tts"]:
            worker = self._ensure_tts()
            self._stream_seq += 1
            hid = self.dir / f"stream-{self._stream_seq}.hid"
            if pairs:
                hidden_mod.write_hid1(hid, n_embd, pairs)
            else:
                # worker expects a readable HID1; write an empty record stream
                hid.write_bytes(hidden_mod.hid_header(n_embd))
            prefix = self.dir / f"pcm-{self._stream_seq}"
            total = bytearray()

            def _piece(idx, path, n):
                p = Path(path)
                try:
                    data = p.read_bytes()
                except OSError:
                    data = b""
                finally:
                    try:
                        p.unlink()
                    except OSError:
                        pass
                if data:
                    total.extend(data)
                    if on_pcm is not None:
                        on_pcm(data)

            line = worker.request_streaming(f"TSU {hid} {1 if end_of_turn else 0} {prefix}", on_piece=_piece,
                                            timeout=900.0)
            parts = line.split()
            try:
                hid.unlink()
            except OSError:
                pass
            if not parts or parts[0] != "OK":
                raise ValueError("tts worker: " + line)
            try:
                Path(prefix).unlink()
            except OSError:
                pass
            return {"n_text": int(parts[1]), "n_audio": int(parts[2]), "n_samples": int(parts[3]),
                    "ms": float(parts[4]), "pcm": bytes(total)}

    def maybe_idle_unload(self) -> bool:
        if self.idle_unload_s <= 0:
            return False
        if time.time() - self.last_used < self.idle_unload_s:
            return False
        # only unload when no modality lock is held (no request in flight); hold all locks while unloading
        acquired = []
        try:
            for lk in self._locks.values():
                if not lk.acquire(blocking=False):
                    return False
                acquired.append(lk)
            self.unload()
            return True
        finally:
            for lk in acquired:
                lk.release()

    def unload(self):
        for w in (self._vision, self._audio, self._tts):
            if w is not None:
                w.close()
        self._vision = self._audio = self._tts = None
        self._vision_max = self.max_slices

    def close(self):
        for w in (self._vision, self._audio, self._tts):
            if w is not None:
                w.close()
        self._vision = self._audio = self._tts = None
        try:
            shutil.rmtree(self.dir, ignore_errors=True)
        except Exception:
            pass


def video_options(inp: dict | None = None, item: dict | None = None) -> dict:
    """Video extraction knobs: {fps, max_frames, max_side, extract_audio} from request/item fields."""
    out = {"fps": 1.0, "max_frames": 8, "max_side": 896, "extract_audio": True}
    srcs = []
    if isinstance(inp, dict):
        if isinstance(inp.get("video_options"), dict):
            srcs.append(inp["video_options"])
        srcs.append({k: inp.get("video_" + k) for k in ("fps", "max_frames", "max_side", "extract_audio")
                     if inp.get("video_" + k) is not None})
    if isinstance(item, dict):
        srcs.append({k: item.get(k) for k in ("fps", "max_frames", "max_side", "extract_audio")
                     if item.get(k) is not None})
        if isinstance(item.get("video_options"), dict):
            srcs.append(item["video_options"])
    for src in srcs:
        for k, v in src.items():
            if v is None:
                continue
            if k == "extract_audio":
                if isinstance(v, str):
                    out[k] = v.strip().lower() not in ("0", "false", "no", "off", "")
                else:
                    out[k] = bool(v)
            elif k in ("fps", "max_frames", "max_side"):
                try:
                    out[k] = float(v) if k == "fps" else int(v)
                except (TypeError, ValueError):
                    pass
    out["fps"] = max(0.05, min(10.0, float(out["fps"])))
    out["max_frames"] = max(1, min(64, int(out["max_frames"])))
    out["max_side"] = max(128, min(2048, int(out["max_side"])))
    return out


def _ffmpeg_exe(ffmpeg: str = "/shared/opt/ffmpeg/7/bin/ffmpeg") -> str:
    import shutil
    return ffmpeg if os.path.exists(ffmpeg) else (shutil.which("ffmpeg") or "ffmpeg")


def _decode_video_frames(source: str | bytes, max_frames: int = 8, fps: float = 1.0, max_side: int = 896,
                         ffmpeg: str = "/shared/opt/ffmpeg/7/bin/ffmpeg") -> list[bytes]:
    """Decode a video file / URL / base64 blob into up to ``max_frames`` PNG frames (ffmpeg)."""
    import shutil
    import subprocess
    exe = _ffmpeg_exe(ffmpeg)
    max_frames = max(1, min(64, int(max_frames)))
    fps = max(0.05, min(10.0, float(fps)))
    max_side = max(128, min(2048, int(max_side)))
    data = _load_media_bytes(source)
    tmp = Path(tempfile.mkdtemp(prefix="minicpmo-video-"))
    try:
        src = tmp / "in.video"
        src.write_bytes(data)
        outdir = tmp / "frames"
        outdir.mkdir()
        # sample at fps and cap at max_frames; width capped to max_side (height keeps aspect, even)
        vf = f"fps={fps},scale='min({max_side},iw)':-2"
        cmd = [exe, "-v", "error", "-i", str(src), "-vf", vf,
               "-frames:v", str(max_frames), str(outdir / "f_%04d.png")]
        subprocess.run(cmd, check=True, timeout=120)
        frames = [p.read_bytes() for p in sorted(outdir.glob("f_*.png"))]
        if not frames:
            # try a single frame at t=0 (very short videos / odd fps)
            cmd = [exe, "-v", "error", "-i", str(src), "-vf", f"scale='min({max_side},iw)':-2",
                   "-frames:v", "1", str(outdir / "one.png")]
            subprocess.run(cmd, check=True, timeout=60)
            one = outdir / "one.png"
            if one.exists():
                frames = [one.read_bytes()]
        if not frames:
            raise ValueError("no video frames decoded")
        return frames[:max_frames]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _extract_video_audio(source: str | bytes, ffmpeg: str = "/shared/opt/ffmpeg/7/bin/ffmpeg") -> bytes | None:
    """Extract the first audio stream of a video to 16 kHz mono WAV bytes; None when there is no audio track."""
    import shutil
    import subprocess
    exe = _ffmpeg_exe(ffmpeg)
    try:
        data = _load_media_bytes(source)
    except Exception:
        return None
    tmp = Path(tempfile.mkdtemp(prefix="minicpmo-video-audio-"))
    try:
        src = tmp / "in.video"
        out = tmp / "audio.wav"
        src.write_bytes(data)
        cmd = [exe, "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
               "-c:a", "pcm_s16le", str(out)]
        p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        if p.returncode == 0 and out.exists() and out.stat().st_size > 44:
            return out.read_bytes()
        return None
    except Exception:
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


video_frames = _decode_video_frames

video_audio = _extract_video_audio
