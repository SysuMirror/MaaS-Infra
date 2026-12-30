"""MME1 - generic multimodal embedding stream shared by all modality plugins and the Strata core.

Binary format (little endian): a 16 x int32 header
    magic 'MME1' (0x31454D4D), version=1, kind (1=image, 2=audio), n_tokens, n_embd,
    group, grid_h, grid_w, canvas_h, canvas_w, h_off, w_off, flags, reserved[3]
followed by n_tokens * n_embd float32 values.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

MME1_MAGIC = 0x31454D4D
FLAG_THUMBNAIL = 1
FLAG_SLICE = 2
FLAG_HAS_SLICES = 4


@dataclass
class MediaRecord:
    kind: int = 1
    n_tokens: int = 0
    n_embd: int = 0
    group: int = 0
    grid_h: int = 0
    grid_w: int = 0
    canvas_h: int = 0
    canvas_w: int = 0
    h_off: int = 0
    w_off: int = 0
    flags: int = 0
    data: bytes = b""          # raw float32 payload (n_tokens * n_embd * 4 bytes)

    def header(self) -> tuple[int, ...]:
        return (MME1_MAGIC, 1, self.kind, self.n_tokens, self.n_embd, self.group, self.grid_h, self.grid_w,
                self.canvas_h, self.canvas_w, self.h_off, self.w_off, self.flags, 0, 0, 0)

    def to_bytes(self) -> bytes:
        return struct.pack("<16i", *self.header()) + self.data


@dataclass
class MediaStream:
    records: list[MediaRecord] = field(default_factory=list)

    @property
    def n_embd(self) -> int:
        return self.records[0].n_embd if self.records else 0

    def to_bytes(self) -> bytes:
        return b"".join(r.to_bytes() for r in self.records)

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_bytes(self.to_bytes())
        return p


def read_mme1(path: str | Path) -> MediaStream:
    raw = Path(path).read_bytes()
    out = MediaStream()
    off = 0
    while off < len(raw):
        if off + 64 > len(raw):
            raise ValueError(f"truncated MME1 header in {path}")
        hdr = struct.unpack_from("<16i", raw, off)
        off += 64
        magic, ver, kind, n, ne, group, gh, gw, ch, cw, ho, wo, flags = hdr[:13]
        if magic != MME1_MAGIC or ver != 1:
            raise ValueError(f"bad MME1 magic/version in {path}: {magic:#x}/{ver}")
        if n < 1 or ne < 1:
            raise ValueError(f"bad MME1 dimensions in {path}: {n}x{ne}")
        nbytes = n * ne * 4
        if off + nbytes > len(raw):
            raise ValueError(f"truncated MME1 payload in {path}")
        data = raw[off:off + nbytes]
        off += nbytes
        out.records.append(MediaRecord(kind, n, ne, group, gh, gw, ch, cw, ho, wo, flags, data))
    return out


def concatenate(streams: list[MediaStream], path: str | Path, group_offset: bool = True) -> Path:
    """Write several MME1 streams into one file.

    Image group ids are made unique across streams when ``group_offset`` is true (the core planner
    walks consecutive records with the same group id as one image's thumbnail+slices).
    """
    merged = MediaStream()
    next_group = 0
    for s in streams:
        gmap: dict[int, int] = {}
        for r in s.records:
            if r.kind == 1:
                if r.group not in gmap:
                    gmap[r.group] = next_group
                    next_group += 1
                grp = gmap[r.group]
            else:
                grp = r.group
            merged.records.append(MediaRecord(
                r.kind, r.n_tokens, r.n_embd, grp, r.grid_h, r.grid_w, r.canvas_h, r.canvas_w,
                r.h_off, r.w_off, r.flags, r.data))
    return merged.write(path)
