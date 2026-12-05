#!/usr/bin/env python3
"""Extract the Qwen4 checkpoint's 31 mtp.* tensors for tools/mtp_pack.py.

mtp_fetch.py is pinned to the Qwen3.8 repository; the Qwen4 checkpoint is local and
has the same tensor names, so this reads the safetensors headers and copies only
those ranges.  Output: raw BF16 files plus mtp-manifest.json, the layout
mtp_pack.py expects.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

DTYPE = {"BF16": np.dtype("<u2"), "F32": np.dtype("<f4"), "I64": np.dtype("<i8")}


def read_tensor(path: Path, name: str) -> tuple[np.ndarray, list[int]]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        start, end = hdr[name]["data_offsets"]
        f.seek(8 + n + start)
        raw = f.read(end - start)
    return np.frombuffer(raw, dtype=DTYPE[hdr[name]["dtype"]]), list(hdr[name]["shape"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model = Path(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((model / "model.safetensors.index.json").read_text())
    manifest = []
    for name, shard in sorted(index["weight_map"].items()):
        if not name.startswith("mtp."):
            continue
        data, shape = read_tensor(model / shard, name)
        if data.dtype != np.dtype("<u2"):
            raise ValueError(f"{name}: dtype {data.dtype}, expected BF16")
        fn = name.replace(".", "_") + ".bin"
        (out / fn).write_bytes(data.tobytes())
        manifest.append({
            "name": name,
            "shape": shape,
            "file": fn,
            "sha256": hashlib.sha256(data.tobytes()).hexdigest(),
        })
    (out / "mtp-manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(manifest)} mtp tensors -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())