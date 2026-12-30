"""Shared helpers for the omni protocol plugins (no wire/state ownership)."""
from __future__ import annotations

import array
import base64
import os
import re
import shutil
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
import threading


def decode_text(svc, tokens: list[int]) -> str:
    """Decode generated ids to text, dropping CONTROL/USER_DEFINED special tokens."""
    types = getattr(svc.tok, "token_types", None) or []
    keep = []
    for t in tokens:
        ty = types[t] if 0 <= t < len(types) else 1
        if ty in (3, 4):
            continue
        keep.append(t)
    return svc.tok.decode(keep, errors="replace")


def wav_to_f32_b64(path: str | Path) -> tuple[str, bytes, int]:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        raw = w.readframes(w.getnframes())
    vals = array.array("h")
    vals.frombytes(raw)
    f = array.array("f", (v / 32768.0 for v in vals))
    raw32 = f.tobytes()
    return base64.b64encode(raw32).decode("ascii"), raw32, len(vals)


def normalize_ws_content(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    out = []
    for it in content:
        if not isinstance(it, dict):
            continue
        t = it.get("type")
        if t == "text":
            out.append({"type": "text", "text": it.get("text", "")})
        elif t in ("image", "image_url", "input_image"):
            src = it.get("source") or it.get("url") or it.get("path") or it.get("data") or ""
            if t == "image_url":
                u = it.get("image_url")
                src = u.get("url") if isinstance(u, dict) else (u or src)
            if it.get("data") and not str(it.get("data")).startswith("data:"):
                src = "data:image/png;base64," + str(it["data"])
            out.append({"type": "image", "source": src})
        elif t in ("audio", "audio_url", "input_audio"):
            if t == "input_audio":
                ia = it.get("input_audio") or {}
                src = "data:audio/wav;base64," + str(ia.get("data", ""))
            elif t == "audio_url":
                u = it.get("audio_url")
                src = u.get("url") if isinstance(u, dict) else (u or "")
            else:
                src = it.get("source") or it.get("data") or it.get("url") or ""
                if it.get("data") and not str(it.get("data")).startswith("data:"):
                    src = "data:audio/wav;base64," + str(it["data"])
            out.append({"type": "audio", "source": src})
        elif t in ("video", "video_url", "input_video"):
            u = it.get("video_url") if t == "video_url" else (it.get("source") or it.get("data") or it.get("url"))
            if isinstance(u, dict):
                u = u.get("url") or u.get("data") or u.get("path") or ""
            if it.get("data") and not str(it.get("data")).startswith("data:"):
                u = "data:video/mp4;base64," + str(it["data"])
            out.append({"type": "video", "source": u or ""})
        elif "image" in it or "image_url" in it:
            out.append({"type": "image", "source": it.get("image") or it.get("image_url") or ""})
        elif "audio" in it or "audio_url" in it or "input_audio" in it:
            a = it.get("input_audio") or it.get("audio") or it.get("audio_url")
            if isinstance(a, dict):
                src = "data:audio/wav;base64," + str(a.get("data", ""))
            else:
                src = str(a or "")
            out.append({"type": "audio", "source": src})
    return out


def extract_system_text(payload: dict, default: str = "You are a helpful assistant.") -> str:
    if payload.get("system_prompt"):
        return str(payload["system_prompt"])
    sys = payload.get("system")
    if isinstance(sys, str):
        return sys
    if isinstance(sys, dict):
        segs = sys.get("segments") or []
        txt = "".join(str(s.get("text", "")) for s in segs if isinstance(s, dict) and s.get("kind", "text") == "text")
        if txt:
            return txt
    vcp = payload.get("voice_clone_prompt")
    if isinstance(vcp, str) and vcp:
        m = re.search(r"<\|im_start\|>system\n(.*?)(?:<\|audio_start\|>|<\|im_end\|>)", vcp, re.S)
        if m:
            return m.group(1).strip()
    return default


def write_tts_artifact(workers_dir: Path, output_dir: str | None, wav: Path) -> Path:
    d = (Path(output_dir) / "round_000" / "tts_wav") if output_dir else \
        (workers_dir / f"tts-out-{uuid.uuid4().hex[:8]}" / "tts_wav")
    d.mkdir(parents=True, exist_ok=True)
    dst = d / "wav_0.wav"
    shutil.copyfile(wav, dst)
    shutil.copyfile(wav, d / "tts_output_merged.wav")
    (d / "generation_done.flag").write_text("1\n", encoding="utf-8")
    return dst


@dataclass
class HttpSessionState:
    inited: bool = False
    media_type: int = 2
    use_tts: bool = False
    duplex_mode: bool = False
    fc_mode: bool = False
    output_dir: str | None = None
    system_text: str = "You are a helpful assistant."
    pending_ids: list[int] | None = None
    pending_emb: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    init_id: int = 0
