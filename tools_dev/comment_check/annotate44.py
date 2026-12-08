#!/usr/bin/env python3
"""按行号向快照文件插入中文注释，输出到目标文件。
spec JSON: [{"line": 1-based, "text": "...", "mode": "above|inline"}]
above 模式缩进自动对齐目标行的前导空白；inline 模式在行尾追加 "  // text"。
代码字符不增不减，只在行间/行尾添加注释。"""
import json, sys, os

SNAP = "/home/cloud/archive/snapshots/SSEStraBed-precomment-20261017"
DST = "/home/cloud/SSEStraBed"

def main():
    spec_path = sys.argv[1]
    rel = sys.argv[2]
    with open(spec_path, encoding="utf-8") as f:
        spec = json.load(f)
    src = os.path.join(SNAP, rel)
    dst = os.path.join(DST, rel)
    with open(src, encoding="utf-8") as f:
        lines = f.read().split("\n")
    # 按行号分组，保持文件内顺序
    above, inline = {}, {}
    for item in spec:
        ln = item["line"]
        mode = item.get("mode", "above")
        if mode == "inline":
            inline.setdefault(ln, []).append(item["text"])
        else:
            above.setdefault(ln, []).append(item["text"])
    out = []
    n = len(lines)
    for idx, line in enumerate(lines, start=1):
        for text in above.get(idx, []):
            indent = line[:len(line) - len(line.lstrip())] if line.strip() else ""
            for sub in text.split("\n"):
                out.append(indent + sub)
        newline = line
        if idx in inline:
            for text in inline[idx]:
                newline = newline + "  // " + text
        out.append(newline)
    # 允许在文件末尾（n+1）追加注释（一般不用）
    for text in above.get(n + 1, []):
        out.append(text)
    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(out))

if __name__ == "__main__":
    main()
