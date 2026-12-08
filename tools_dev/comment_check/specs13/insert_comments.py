#!/usr/bin/env python3
"""Insert whole-line comments before given 1-based line numbers, preserving all code bytes.

Usage: insert_comments.py <target> <spec.py> <prefix>
spec.py defines SPEC = {"header": [str], line_no(int): [str], ...}
"""
import sys, runpy

def main():
    target, spec_path, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
    spec = runpy.run_path(spec_path)["SPEC"]
    header = spec.get("header", [])
    with open(target, "r", encoding="utf-8", newline="") as f:
        lines = f.readlines()
    out = []
    if header:
        for h in header:
            out.append((prefix + (" " + h if h else "")).rstrip() + "\n")
    for i, line in enumerate(lines, 1):
        if i in spec:
            indent = line[: len(line) - len(line.lstrip())]
            for c in spec[i]:
                out.append(indent + prefix + (" " + c if c else "") + "\n")
        out.append(line)
    with open(target, "w", encoding="utf-8", newline="") as f:
        f.writelines(out)
    print(f"inserted {sum(len(v) for k, v in spec.items() if k != 'header') + len(header)} comments into {target}")

if __name__ == "__main__":
    main()
