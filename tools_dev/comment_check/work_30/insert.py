#!/usr/bin/env python3
"""Insert full-line Chinese comments above given original line numbers.
Usage: insert.py <orig> <spec.py> <out>
Spec defines HEADER (list, without leading //) and ABOVE (dict lineno -> list of text).
Only inserts comment lines; never modifies existing characters.
"""
import sys

def load_spec(path):
    ns = {}
    with open(path, encoding="utf-8") as f:
        exec(compile(f.read(), path, "exec"), ns)
    return ns["HEADER"], ns["ABOVE"]

def main():
    orig, spec_path, out = sys.argv[1:4]
    header, above = load_spec(spec_path)
    with open(orig, encoding="utf-8") as f:
        text = f.read()
    lines = text.split("\n")
    above = {int(k): v for k, v in above.items()}
    for ln in sorted(above):
        if ln < 1 or ln > len(lines):
            raise SystemExit(f"line {ln} out of range 1..{len(lines)}")
        if not lines[ln - 1].strip():
            raise SystemExit(f"line {ln} is blank; refusing to place comment")
        prev = lines[ln - 2] if ln >= 2 else ""
        if prev.rstrip().endswith("\\"):
            raise SystemExit(f"line {ln} follows a backslash-continued line; unsafe")
    res = []
    for c in header:
        res.append("// " + c)
    for i, line in enumerate(lines, 1):
        if i in above:
            ind = line[: len(line) - len(line.lstrip())]
            for c in above[i]:
                res.append(ind + "// " + c)
        res.append(line)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(res))
    print(f"wrote {out}: +{sum(len(v) for v in above.values())} comment lines")

if __name__ == "__main__":
    main()
