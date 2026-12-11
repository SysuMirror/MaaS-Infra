"""MaaS-TTS 客户端层（从 rag_proxy.py 剥离，零全局状态依赖）。

支持 GPT-SoVITS 本地/隧道 worker（/tts）与磁盘 WAV 缓存。
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def resolve_tts_cfg(root_cfg: dict[str, Any]) -> dict[str, Any]:
    t = root_cfg.get("tts") or {}
    voice = t.get("voice") or {}
    return {
        "local_url": str(t.get("local_url") or "http://127.0.0.1:9882").rstrip("/"),
        "cache_dir": Path(t.get("cache_dir") or "/home/cloud/logs/tts-cache"),
        "max_chars": int(t.get("max_chars") or 1200),
        "voice": voice,
    }


def clean_tts_text(text: str) -> str:
    s = str(text or "")
    s = re.sub(r"```[\s\S]*?```", " ", s)            # 代码块不朗读
    s = re.sub(r"`[^`]*`", " ", s)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)      # 图片
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)   # 链接只读文字
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"^\s{0,3}#{1,6}\s*", "", s, flags=re.M)
    s = re.sub(r"^\s*[-*+]\s+", "", s, flags=re.M)
    s = re.sub(r"[*_>#|]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def synthesize_wav(root_cfg: dict[str, Any], text: str, speed: float = 1.0) -> bytes:
    cfg = resolve_tts_cfg(root_cfg)
    s = clean_tts_text(text)
    if not s:
        raise ValueError("没有可朗读的文字")
    if len(s) > cfg["max_chars"]:
        cut = s[:cfg["max_chars"]]
        at = max(cut.rfind("。"), cut.rfind("！"), cut.rfind("？"), cut.rfind("，"))
        s = cut[:at + 1] if at > cfg["max_chars"] * 0.6 else cut
    v = cfg["voice"]
    key = hashlib.sha256(
        (v.get("id") or "hutao").encode() + b"|" + s.encode() + b"|" + str(speed).encode()
    ).hexdigest()
    cfg["cache_dir"].mkdir(parents=True, exist_ok=True)
    cache = cfg["cache_dir"] / f"{key}.wav"
    if cache.exists() and cache.stat().st_size > 1000:
        return cache.read_bytes()
    body = {
        "text": s,
        "text_lang": v.get("text_lang") or "zh",
        "ref_audio_path": v.get("ref_audio") or "",
        "prompt_text": v.get("prompt_text") or "",
        "prompt_lang": v.get("prompt_lang") or "zh",
        "text_split_method": "cut5",
        "batch_size": 1,
        "media_type": "wav",
        "streaming_mode": False,
        "speed_factor": max(0.5, min(float(speed or 1.0), 2.0)),
    }
    req = urllib.request.Request(
        cfg["local_url"] + "/tts",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise ValueError(f"TTS 合成失败: {detail}")
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"TTS 服务不可用（胡桃 worker 隧道没起来？）: {e!r}")
    if not data or b"RIFF" not in data[:16]:
        raise ValueError("TTS 返回的不是 WAV 音频")
    tmp = cache.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(cache)
    return data
