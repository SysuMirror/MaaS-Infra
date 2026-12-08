#!/usr/bin/env python3
"""按行号在原文件上插入整行中文注释；代码行逐字节保留。
spec JSON: {"header_line": N, "header": ["...", ...],
            "before": {"12": ["注释1", "注释2"], ...}}
header 在原始第 N 行之前插入（1-based）；before 的键同理。
"""
import json
import sys

src, spec_path, dst = sys.argv[1], sys.argv[2], sys.argv[3]
spec = json.load(open(spec_path, encoding="utf-8"))
lines = open(src, encoding="utf-8").read().split("\n")

# 安全断言：多行宏续行处不能插入整行注释
for i, ln in enumerate(lines, 1):
    if ln.rstrip().endswith("\\"):
        raise SystemExit(f"line {i} ends with backslash; insertion unsafe")

header_line = spec.get("header_line")
before = {int(k): v for k, v in spec.get("before", {}).items()}
out = []
for i, ln in enumerate(lines, 1):
    if header_line is not None and i == header_line:
        out.append("// ============================================================================")
        for c in spec["header"]:
            out.append("// " + c)
        out.append("// ============================================================================")
    if i in before:
        for c in before[i]:
            out.append("// " + c)
    out.append(ln)

open(dst, "w", encoding="utf-8").write("\n".join(out))
print(f"wrote {dst}: {len(lines)} -> {len(out)} lines")
