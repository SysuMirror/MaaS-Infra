#!/usr/bin/env python3
"""Write the Qwen4 PLE n-gram table as a BF16 GGUF from the HF checkpoint.

The table is 20.5B values (128 wide), so it is streamed one checkpoint shard at a
time; no float32 copy of the whole table is written.  The main model GGUF omits
this tensor and the engine reads it through --ple-gguf.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

import gguf
from gguf.lazy import LazyChunkedTensor
from gguf.constants import GGMLQuantizationType as Q
from gguf.quants import quant_shape_to_byte_shape

PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
TABLE = "per_layer_token_embd.weight"
DTYPE = {"BF16": np.dtype("<u2"), "I64": np.dtype("<i8"), "F32": np.dtype("<f4")}


def header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def tensor_bytes(path: Path, name: str) -> np.ndarray:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        start, end = hdr[name]["data_offsets"]
        f.seek(8 + n + start)
        raw = f.read(end - start)
    return np.frombuffer(raw, dtype=DTYPE[hdr[name]["dtype"]])


def shape(path: Path, name: str) -> tuple[int, ...]:
    return tuple(header(path)[name]["shape"])


def read_i64(index: dict, suffix: str) -> list[int]:
    for name, path in index["weight_map"].items():
        if name.endswith(suffix):
            return [int(x) for x in tensor_bytes(Path(index["dir"]) / path, name).tolist()]
    raise ValueError(f"missing {suffix}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF checkpoint directory")
    ap.add_argument("--out", required=True, help="output GGUF")
    ap.add_argument("--sparse", action="store_true", help="header only, a zero-filled hole for the table (a smoke test)")
    args = ap.parse_args()

    model = Path(args.model)
    index = json.loads((model / "model.safetensors.index.json").read_text())
    cfg = json.loads((model / "config.json").read_text())
    hp = cfg.get("text_config", cfg)
    index["dir"] = str(model)

    names = {}
    for name in index["weight_map"]:
        if name.startswith(PREFIX):
            idx = int(name[len(PREFIX):].split(".")[0])
            names[idx] = name
    n_parts = int(hp["split_ngram_parts"])
    if sorted(names) != list(range(n_parts)):
        raise ValueError(f"got PLE shards {sorted(names)[:3]}... ({len(names)}), expected {n_parts}")

    shapes = [shape(model / index["weight_map"][names[i]], names[i]) for i in range(n_parts)]
    width = shapes[0][1]
    if any(s[1] != width for s in shapes):
        raise ValueError(f"PLE shard widths differ: {set(s[1] for s in shapes)}")
    rows = sum(s[0] for s in shapes)
    print(f"PLE table: {n_parts} shards, {rows} rows x {width}", flush=True)

    def loader(i: int):
        def load() -> np.ndarray:
            path = model / index["weight_map"][names[i]]
            u = tensor_bytes(path, names[i]).astype(np.uint32) << 16
            return u.view(np.float32).reshape(shapes[i])
        return load

    table = LazyChunkedTensor(
        [loader(i) for i in range(n_parts)], shape=(rows, width), dtype=np.float32
    ).quantize(Q.BF16)

    w = gguf.GGUFWriter(args.out, "qwen4exp")
    w.add_ple_layers([int(x) - 1 for x in hp["ple_layer_ids"]])
    w.add_ple_ngram_size(int(hp["ngram_size"]))
    w.add_ple_heads_per_ngram(int(hp["heads_per_ngram"]))
    w.add_ple_conv_kernel(int(hp["ple_conv_kernel_size"]))
    eos = hp["eos_token_id"]
    w.add_ple_eos_token_id(int(eos[-1] if isinstance(eos, list) else eos))
    if "image_token_id" in cfg:
        w.add_ple_image_token_id(int(cfg["image_token_id"]))
    w.add_embedding_length_per_layer_input(width)
    w.add_ple_layer_multipliers(read_i64(index, "ple_embedding.layer_multipliers"))
    w.add_ple_head_offsets(read_i64(index, "ple_embedding.ngram_heads_offsets"))
    w.add_ple_head_vocab_sizes(read_i64(index, "ple_embedding.ngram_heads_vocab_sizes"))
    if args.sparse:
        byte_shape = quant_shape_to_byte_shape((rows, width), Q.BF16)
        nbytes = rows * width * 2
        w.add_tensor_info(TABLE, byte_shape, np.dtype(np.uint8), nbytes, raw_dtype=Q.BF16)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        for fout in w.fout:
            w.write_padding(fout, fout.tell())
        data_start = (os.path.getsize(args.out) + 31) // 32 * 32
        w.close()
        os.truncate(args.out, data_start + nbytes)
        print(f"wrote {args.out}: sparse, {nbytes / 2**30:.2f} GiB of zeros", flush=True)
        return 0
    w.add_tensor_info(TABLE, table.shape, np.dtype(np.uint8), table.nbytes, raw_dtype=Q.BF16)
    w.tensors[-1][TABLE].tensor = table
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out}: {table.nbytes / 2**30:.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())