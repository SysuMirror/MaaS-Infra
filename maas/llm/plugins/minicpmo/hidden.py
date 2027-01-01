"""HID1 hidden-state stream reader + MiniCPM-o TTS condition filtering.

Strata's ``hidden_out=<path>`` writes:
    int32 magic 'HID1', int32 version=1, int32 n_embd,
    repeated [int32 token, n_embd float32 values]
The first record is the last prompt token (its hidden predicts the first generated token); every
following record is a generated token that was fed back, paired with its own post-layer hidden.
That is exactly the (text token, hidden) pairing MiniCPM-o's talker condition expects.
"""
from __future__ import annotations

import array
import struct
from pathlib import Path

HID_MAGIC = 0x31444948


def read_hid1(path: str | Path) -> tuple[int, list[tuple[int, list[float]]]]:
    raw = Path(path).read_bytes()
    if len(raw) < 12:
        raise ValueError("short HID1 header")
    magic, ver, ne = struct.unpack_from("<III", raw, 0)
    if magic != HID_MAGIC or ver != 1 or ne <= 0:
        raise ValueError(f"bad HID1 header: {magic:#x}/{ver}/{ne}")
    recs: list[tuple[int, list[float]]] = []
    off = 12
    stride = 4 + ne * 4
    while off + stride <= len(raw):
        tok = struct.unpack_from("<i", raw, off)[0]
        a = array.array("f")
        a.frombytes(raw[off + 4:off + 4 + ne * 4])
        recs.append((tok, a.tolist()))
        off += stride
    return ne, recs


def hid_header(n_embd: int) -> bytes:
    return struct.pack("<III", HID_MAGIC, 1, n_embd)


def write_hid1(path: str | Path, n_embd: int, recs: list[tuple[int, list[float]]]) -> Path:
    out = bytearray(hid_header(n_embd))
    for tok, vals in recs:
        out += struct.pack("<i", int(tok))
        out += array.array("f", vals).tobytes()
    p = Path(path)
    p.write_bytes(bytes(out))
    return p


def read_hid1_new(path: str | Path, offset: int = 12, n_embd: int | None = None):
    """Read complete HID1 records appended after ``offset`` (incremental tail reader).

    Returns (n_embd, records, new_offset); partial trailing records are left for the next poll."""
    import os
    p = Path(path)
    if not p.exists():
        return n_embd or 0, [], offset
    raw = p.read_bytes()
    if len(raw) < 12:
        return n_embd or 0, [], offset
    magic, ver, ne = struct.unpack_from("<III", raw, 0)
    if magic != HID_MAGIC or ver != 1 or ne <= 0:
        raise ValueError(f"bad HID1 header: {magic:#x}/{ver}/{ne}")
    if offset < 12:
        offset = 12
    stride = 4 + ne * 4
    recs: list[tuple[int, list[float]]] = []
    off = offset
    while off + stride <= len(raw):
        tok = struct.unpack_from("<i", raw, off)[0]
        a = array.array("f")
        a.frombytes(raw[off + 4:off + 4 + ne * 4])
        recs.append((tok, a.tolist()))
        off += stride
    return ne, recs, off


def text_hidden_pairs(svc, raw_path: str | Path) -> list[tuple[int, list[float]]]:
    """Filter a Strata HID1 stream into (ordinary-text-token, hidden) pairs for TTS."""
    ne, recs = read_hid1(raw_path)
    types = getattr(svc.tok, "token_types", None) or []
    out: list[tuple[int, list[float]]] = []
    for tok, hid in recs[1:]:            # skip the prompt-last primer record
        if not is_tts_token(types, tok):
            continue
        out.append((tok, hid))
    return out


# O5 TTS condition filter (llama-omni is_valid_tts_token): ordinary tokens + <|turn_eos|> (duplex turn boundary)
K_TURN_EOS = 248143


def is_tts_token(types, tok: int, duplex: bool = True) -> bool:
    ty = types[tok] if 0 <= tok < len(types) else 1
    if ty == 1:
        return True
    return bool(duplex and tok == K_TURN_EOS)
