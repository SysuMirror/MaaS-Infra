#!/usr/bin/env python3
"""按“行号 -> 中文注释”映射，向源文件中插入 // 注释行或追加行尾注释。
原始代码行一个字符都不改（只新增整行注释，或在行尾追加 // 注释）。
用法: inject_cn_comments.py <src> <map.tsv> <dst>
map.tsv 每行: 行号<TAB>位置(a=上方/t=行尾)<TAB>注释文本
"""
import sys


def main() -> None:
    src, mapfile, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(src, encoding="utf-8") as f:
        lines = f.read().split("\n")
    mapping = {}
    with open(mapfile, encoding="utf-8") as f:
        for raw in f:
            raw = raw.rstrip("\n")
            if not raw or raw.startswith("#"):
                continue
            parts = raw.split("\t", 2)
            if len(parts) != 3:
                raise SystemExit("bad map line: %r" % raw)
            lineno, pos, text = int(parts[0]), parts[1], parts[2]
            mapping.setdefault(lineno, []).append((pos, text))
    out = []
    for i, line in enumerate(lines, 1):
        entries = mapping.get(i, [])
        above = [t for p, t in entries if p == "a"]
        trail = [t for p, t in entries if p == "t"]
        stripped = line.strip()
        indent = line[: len(line) - len(line.lstrip())]
        if stripped:  # 空行不注释
            for t in above:
                out.append((indent + "// " + t) if indent else ("// " + t))
        newline = line
        for t in trail:
            newline = newline + "  // " + t
        out.append(newline)
    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


if __name__ == "__main__":
    main()
