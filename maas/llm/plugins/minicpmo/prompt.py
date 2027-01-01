"""MiniCPM-o 5.5 prompt planning for the MaaS model plugin.

Renders the model's Jinja chat template with sentinel placeholders for image/audio items, encodes
each media item through the native modality workers into MME1, and expands the placeholders into
the exact marker/placeholder runs the Strata qwen35 core planner expects:

  image: <image> <unk>*N </image> [ <slice> <unk>*M </slice> ... newline between slice rows ]
  audio: <|audio_start|> <unk>*K <|audio_end|>

The core engine consumes the MME1 records and builds the canvas M-RoPE positions itself; this
module only produces the token id list and the combined MME1 file.
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from maas.llm.plugins.mme1 import concatenate

K_IMAGE_START = 248078
K_IMAGE_END = 248079
K_SLICE_START = 248088
K_SLICE_END = 248089
K_AUDIO_START = 248070
K_AUDIO_END = 248071
K_UNK = 248077

_SENTINEL_RE = re.compile(r"@@STRATA_MEDIA_(\d+)@@")


def _media_item(item: dict):
    t = item.get("type")
    if t == "image":
        return "image", item.get("source") or item.get("data") or ""
    if t == "audio":
        return "audio", item.get("source") or item.get("data") or ""
    if t == "input_audio":
        ia = item.get("input_audio") or {}
        return "audio", ia.get("data") or ""
    if t in ("video", "video_url", "input_video"):
        src = item.get("source") or item.get("data") or item.get("url") or ""
        if t == "video_url":
            v = item.get("video_url")
            src = v.get("url") if isinstance(v, dict) else (v or src)
        elif t == "input_video":
            v = item.get("input_video")
            src = v.get("url") if isinstance(v, dict) else (v or src)
        return "video", src
    return None


def _replace_media(messages: list[dict], video_options: dict | None = None) -> tuple[list[dict], list[tuple[str, str]]]:
    media: list[tuple[str, str]] = []
    out: list[dict] = []
    has_explicit_audio = any(
        isinstance(item, dict) and (item.get("type") in ("audio", "input_audio"))
        for m in messages for item in (m.get("content") if isinstance(m.get("content"), list) else [])
    )
    for m in messages:
        msg = dict(m)
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    got = _media_item(item)
                    if got is not None:
                        kind, src = got
                        if kind == "video":
                            # decode the video into frames (ffmpeg) and treat each frame as an image part
                            from maas.llm.plugins.minicpmo.workers import video_frames, video_audio, video_options as _vo
                            import base64 as _b64
                            opts = _vo({"video_options": video_options or {}}, item)
                            frames = video_frames(src, max_frames=opts["max_frames"], fps=opts["fps"],
                                                  max_side=opts["max_side"])
                            sentinels = []
                            for frame in frames:
                                idx = len(media)
                                media.append(("image", "data:image/png;base64," + _b64.b64encode(frame).decode("ascii")))
                                sentinels.append(f"@@STRATA_MEDIA_{idx}@@")
                            if (not has_explicit_audio) and opts.get("extract_audio", True):
                                try:
                                    wav = video_audio(src)
                                except Exception:
                                    wav = None
                                if wav:
                                    has_explicit_audio = True
                                    idx = len(media)
                                    media.append(("audio", wav))
                                    sentinels.append(f"@@STRATA_MEDIA_{idx}@@")
                            parts.append({"type": "text", "text": "\n".join(sentinels)})
                            continue
                        idx = len(media)
                        media.append((kind, src))
                        parts.append({"type": "text", "text": f"@@STRATA_MEDIA_{idx}@@"})
                        continue
                parts.append(item)
            msg["content"] = parts
        out.append(msg)
    return out, media


def _image_tokens(stream, tok) -> list[int]:
    recs = stream.records
    if not recs:
        return []
    images = [r for r in recs if r.kind == 1]
    if not images:
        return []
    thumb, slices = images[0], images[1:]
    out = [K_IMAGE_START] + [K_UNK] * thumb.n_tokens + [K_IMAGE_END]
    prev_row = None
    for i, s in enumerate(slices):
        row = s.h_off // max(1, s.grid_h)
        if i > 0 and row != prev_row:
            out += tok.encode("\n", parse_special=False)
        prev_row = row
        out += [K_SLICE_START] + [K_UNK] * s.n_tokens + [K_SLICE_END]
    return out


def _audio_tokens(stream) -> list[int]:
    out: list[int] = []
    for r in stream.records:
        if r.kind == 2:
            out += [K_AUDIO_START] + [K_UNK] * r.n_tokens + [K_AUDIO_END]
    return out


def build_prompt(svc, plugin, messages: list[dict], tools, kwargs: dict, max_new):
    proc_messages, media = _replace_media(messages, (kwargs or {}).get("video_options"))
    proc_messages, tools = svc.sanitize_prompt_inputs(proc_messages, tools)
    render_kwargs = dict(kwargs or {})
    render_kwargs.pop("video_options", None)
    # MiniCPM-o 5.5: non-thinking is the template default when enable_thinking is absent.
    prompt = svc.template.render(proc_messages, tools=tools, **render_kwargs)
    ids: list[int] = []
    streams = []
    last = 0
    for m in _SENTINEL_RE.finditer(prompt):
        if m.start() > last:
            ids += svc.tok.encode(prompt[last:m.start()], parse_special=True)
        idx = int(m.group(1))
        if idx >= len(media):
            raise ValueError("internal media placeholder mismatch")
        kind, src = media[idx]
        if kind == "image":
            ms = (kwargs or {}).get("max_slice_nums")
            em = plugin.ensure_workers(svc).encode_image(src, int(ms) if ms else None)
            streams.append(em.stream)
            ids += _image_tokens(em.stream, svc.tok)
        else:
            em = plugin.ensure_workers(svc).encode_audio(src)
            streams.append(em.stream)
            ids += _audio_tokens(em.stream)
        last = m.end()
    if last < len(prompt):
        ids += svc.tok.encode(prompt[last:], parse_special=True)
    if media:
        if not streams:
            raise ValueError("media placeholders were not encoded")
        combined = plugin.ensure_workers(svc).dir / f"req-{uuid.uuid4().hex[:12]}.mme"
        concatenate(streams, combined)
        svc.embeddings.path = combined
    else:
        svc.embeddings.path = None
    thinking = bool((kwargs or {}).get("enable_thinking") is True)
    # context room, same policy as Service.prepare (8 token slack)
    ctx = int(getattr(svc.engine, "max_context", 0) or 0)
    if ctx <= 0:
        from maas.llm.adapters.strata_serve.engine_ipc import EngineStarting
        raise EngineStarting("the engine is starting (a minute or two); try again shortly")
    room = ctx - 8 - len(ids)
    if max_new is None or max_new <= 0 or (getattr(svc, "fit_max_tokens", False) and room < 1):
        if room < 1:
            raise ValueError(f"prompt ({len(ids)} tokens) leaves no room to answer in the context ({ctx}); "
                             "requests are never truncated")
        max_new = room
    elif max_new > room:
        if not getattr(svc, "fit_max_tokens", False):
            raise ValueError(f"prompt ({len(ids)} tokens) + max tokens ({max_new}) exceeds the context ({ctx}); "
                             "requests are never truncated")
        max_new = max(1, room)
    return ids, thinking, max_new
