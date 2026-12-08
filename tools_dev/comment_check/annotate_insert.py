#!/usr/bin/env python3
"""Insert // comment lines above specified 1-based lines, preserving all code bytes."""
import sys, json

path, mapfile = sys.argv[1], sys.argv[2]
with open(path, 'r', encoding='utf-8', newline='') as fh:
    lines = fh.read().splitlines(keepends=True)
spec = json.load(open(mapfile, encoding='utf-8'))
header = spec.get("header", [])
comments = spec.get("lines", {})
out = []
if header:
    out.append("".join(h + "\n" for h in header))
for i, line in enumerate(lines, 1):
    c = comments.get(str(i))
    if c:
        body = line.rstrip("\r\n")
        indent = body[:len(body) - len(body.lstrip())]
        out.append(indent + "// " + c + "\n")
    out.append(line)
with open(path, 'w', encoding='utf-8', newline='') as fh:
    fh.write("".join(out))
print(f"inserted into {path}: header={len(header)} comments={len(comments)}")
