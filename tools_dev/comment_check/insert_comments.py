#!/usr/bin/env python3
"""Insert comment lines above specified 1-based source line numbers.

Usage: insert_comments.py <src> <out> <spec.json>
spec.json: {"1": ["comment", ...], "12": ["..."], ...}
Comments are indented to match the target line's leading whitespace.
Code lines are copied byte-for-byte.
"""
import json, sys

src, out, spec_path = sys.argv[1], sys.argv[2], sys.argv[3]
spec = json.load(open(spec_path, encoding="utf-8"))
lines = open(src, "rb").read().decode("utf-8", "surrogateescape").splitlines(keepends=True)
res = []
for idx, line in enumerate(lines, 1):
    key = str(idx)
    if key in spec:
        stripped = line.rstrip("\r\n")
        indent = stripped[: len(stripped) - len(stripped.lstrip())]
        for c in spec[key]:
            res.append((indent + c if c else c) + "\n")
    res.append(line)
open(out, "wb").write("".join(res).encode("utf-8", "surrogateescape"))
