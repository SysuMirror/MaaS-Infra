#!/usr/bin/env python3
"""按原始行号在指定行上方插入注释行（只增行，不改任何已有字符）。

用法：python3 insert_comments_b24.py <目标文件> <注释映射.py>
映射模块提供 COMMENTS: dict[int, str]，键为原始 1-based 行号，0 表示文件头。
单行注释若以 // 或 # 开头，会自动按目标行的缩进对齐。
"""
import importlib.util
import sys

target, mapfile = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("b24_comments", mapfile)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
comments = mod.COMMENTS

with open(target, encoding="utf-8") as f:
    text = f.read()
lines = text.split("\n")

marker = "#" if target.endswith((".py", ".cmake")) or target.endswith("CMakeLists.txt") else "//"
out = []
for idx, line in enumerate(lines, 1):
    # 文件头注释（键 0）插在最前面
    pass
if 0 in comments:
    out.extend(comments[0].split("\n"))
for idx, line in enumerate(lines, 1):
    if idx in comments:
        indent = line[: len(line) - len(line.lstrip())]
        for c in comments[idx].split("\n"):
            if c.startswith(marker):
                out.append(indent + c if indent else c)
            else:
                out.append(c)
    out.append(line)

with open(target, "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("inserted", len(comments) - (1 if 0 in comments else 0), "comment blocks into", target)
