#!/usr/bin/env python3
"""在指定行号之前插入 // 中文注释，原文件其余字节原样保留。

用法: apply_comments.py <target_file> <map.json>
map.json: {"行号(原始行号, 1-based)": "注释文本，可含\\n"}
插入行的缩进 = 目标行自身的行首缩进；插入 "\n" 分段时每段都加前缀。
"""
import json
import sys


def leading_ws(s: str) -> str:
    return s[: len(s) - len(s.lstrip(" \t"))]


def main() -> int:
    target, map_path = sys.argv[1], sys.argv[2]
    with open(map_path, encoding="utf-8") as f:
        cmap = {int(k): v for k, v in json.load(f).items()}
    with open(target, encoding="utf-8", newline="") as f:
        lines = f.readlines()
    out = []
    for i, line in enumerate(lines, start=1):
        if i in cmap:
            indent = leading_ws(line)
            for piece in cmap[i].split("\n"):
                out.append(f"{indent}// {piece}\n" if piece else f"{indent}//\n")
        out.append(line)
    with open(target, "w", encoding="utf-8", newline="") as f:
        f.writelines(out)
    print(f"inserted {len(cmap)} comment blocks into {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
