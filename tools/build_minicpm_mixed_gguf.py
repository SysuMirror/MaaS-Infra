#!/usr/bin/env python3
"""Build a mixed-precision GGUF for MiniCPM-o 5.5: Q8_0 routed experts + Q4_K_M/Q6_K dense.

LES-2.0-style mixed quantization: active routed experts stay Q8_0 (the bulk of the model and the
quality-critical path), while dense attention/GDN/shared/output tensors come from the Q4_K_M file.
Designed for the q36 mixture where dense weights dominate the per-token read bandwidth.

Usage:
    /usr/bin/python3 tools/build_minicpm_mixed_gguf.py \
        --q8 /shared/weights/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q8_0.gguf \
        --q4 /shared/weights/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf \
        --out /home/cloud/models/MiniCPM-o-5_5-Q4dense-Q8exp.gguf
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

# ggml block size / bytes per block for the types in the two source files
TYPES = {
    0: (1, 4),      # F32
    8: (32, 34),    # Q8_0
    12: (256, 144), # Q4_K
    14: (256, 210), # Q6_K
}


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def tensor_size(ty: int, dims: tuple[int, ...]) -> int:
    if ty not in TYPES:
        raise ValueError(f"unsupported ggml type {ty}")
    n = 1
    for d in dims:
        n *= int(d)
    block, size = TYPES[ty]
    if n % block:
        raise ValueError(f"elements {n} not multiple of block {block} for type {ty}")
    return (n // block) * size


def parse(path: str):
    with open(path, "rb") as f:
        hdr = f.read(24)
        magic, ver, n_t, n_kv = struct.unpack("<4sIQQ", hdr)
        if magic != b"GGUF" or ver != 3:
            raise ValueError(f"{path}: not GGUF v3")

        def rs():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rv(t: int):
            if t in (0, 1, 7):
                f.read(1)
            elif t in (2, 3):
                f.read(2)
            elif t in (4, 5, 6):
                f.read(4)
            elif t == 8:
                rs()
            elif t == 9:
                et, na = struct.unpack("<IQ", f.read(12))
                for _ in range(na):
                    rv(et)
            elif t in (10, 11, 12):
                f.read(8)
            else:
                raise ValueError(f"unknown GGUF value type {t}")

        kv_start = f.tell()
        align = 32
        for _ in range(n_kv):
            k = rs()
            t = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment":
                align = struct.unpack("<I", f.read(4))[0]
            else:
                rv(t)
        kv_end = f.tell()
        infos = []
        for _ in range(n_t):
            name = rs()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = tuple(struct.unpack("<%dQ" % nd, f.read(8 * nd)))
            ty = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            infos.append((name, ty, dims, off))
        info_end = f.tell()
        data_start = align_up(info_end, align)
        size = os.path.getsize(path)
        total = max(o + tensor_size(t, d) for _, t, d, o in infos)
        if data_start + total != size:
            raise ValueError(f"{path}: layout mismatch data_start+total={data_start + total} != size={size}")
        return {
            "hdr": hdr, "n_t": n_t, "n_kv": n_kv, "align": align,
            "kv_start": kv_start, "kv_end": kv_end, "infos": infos,
            "info_end": info_end, "data_start": data_start, "size": size,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q8", required=True)
    ap.add_argument("--q4", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", default="exps", help="name substring whose tensors come from Q8 (default: exps)")
    a = ap.parse_args()
    q8 = parse(a.q8)
    q4 = parse(a.q4)
    if [x[0] for x in q8["infos"]] != [x[0] for x in q4["infos"]]:
        raise ValueError("tensor order differs between the two files")
    m4 = {name: (ty, dims, off) for name, ty, dims, off in q4["infos"]}
    align = max(q8["align"], q4["align"])
    out_infos = []
    off = 0
    entries = []
    for name, ty8, dims8, off8 in q8["infos"]:
        use_q8 = a.keep in name
        ty, dims, src_off = (ty8, dims8, off8) if use_q8 else m4[name]
        sz = tensor_size(ty, dims)
        out_infos.append((name, ty, dims, off))
        entries.append((name, ty, dims, off, sz, q8 if use_q8 else q4, src_off))
        off = align_up(off + sz, align)
    # header + KV raw from Q8 (same metadata layout), tensor infos rewritten
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    with open(a.q8, "rb") as f:
        f.seek(0)
        hdr = f.read(24)
        f.seek(q8["kv_start"])
        kv_raw = f.read(q8["kv_end"] - q8["kv_start"])
    info_blob = bytearray()
    for name, ty, dims, o in out_infos:
        info_blob += pack_str(name)
        info_blob += struct.pack("<I", len(dims))
        info_blob += struct.pack("<%dQ" % len(dims), *dims)
        info_blob += struct.pack("<IQ", ty, o)
    info_end = 24 + len(kv_raw) + len(info_blob)
    data_start = align_up(info_end, align)
    total_out = data_start + off
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"{out} exists")
    print(f"writing {out}: tensors={len(entries)} data_start={data_start} total={total_out / 2**30:.2f} GiB", flush=True)
    fhs = {k: open(v, "rb") for k, v in (("q8", a.q8), ("q4", a.q4))}
    try:
        with open(out, "wb") as fo:
            fo.write(hdr)
            fo.write(kv_raw)
            fo.write(info_blob)
            fo.write(b"\0" * (data_start - info_end))
            written = data_start
            buf = 32 << 20
            for idx, (name, ty, dims, o, sz, src, src_off) in enumerate(entries):
                fh = fhs["q8" if src is q8 else "q4"]
                fh.seek(src["data_start"] + src_off)
                remain = sz
                while remain:
                    chunk = fh.read(min(buf, remain))
                    if not chunk:
                        raise IOError(f"short read on {name}")
                    fo.write(chunk)
                    remain -= len(chunk)
                written += sz
                pad = align_up(written, align) - written
                if pad:
                    fo.write(b"\0" * pad)
                    written += pad
                if (idx + 1) % 50 == 0 or idx + 1 == len(entries):
                    print(f"  [{idx + 1}/{len(entries)}] {written / 2**30:.2f} GiB", flush=True)
            fo.flush()
            os.fsync(fo.fileno())
    except Exception:
        try:
            out.unlink(missing_ok=True)
        except Exception:
            pass
        raise
    finally:
        for fh in fhs.values():
            fh.close()
    print(f"done: {out} {out.stat().st_size} bytes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
