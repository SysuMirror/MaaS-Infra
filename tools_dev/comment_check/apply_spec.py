#!/usr/bin/env python3
"""按 spec 给文件添加中文注释，保证「只加注释、不改代码」。

用法: apply_spec.py <spec1.py|.json> [spec2 ...] <目标文件>
（最后一个参数是目标文件，其余都是 spec，可多个，键为「当前文件的 1-based 行号」）

spec 格式（Python 变量 SPEC 或 JSON 对象）:
{
  "append":        {"行号": "中文文本"},              # 行尾追加注释
  "insert_before": {"行号": ["中文行1", ...]},        # 该行之前插入整行注释
  "insert_after":  {"行号": ["中文行1", ...]},        # 该行之后插入整行注释
}

安全规则（违规自动跳过并报告）:
- 宏续行（行尾反斜杠）及其所属行：禁止任何插入/追加
- raw string R"(...)" 内部行：禁止任何插入/追加
- 注释风格按文件类型自动选择 // 或 #
"""
import json, re, sys

def load_spec(path):
    if path.endswith(".py"):
        ns = {}
        exec(compile(open(path, encoding="utf-8").read(), path, "exec"), ns)
        return ns["SPEC"]
    return json.load(open(path, encoding="utf-8"))

def main():
    args = sys.argv[1:]
    target, spec_paths = args[-1], args[:-1]
    append, before, after = {}, {}, {}
    for p in spec_paths:
        s = load_spec(p)
        for k, v in s.get("append", {}).items():
            append[int(k)] = v
        for k, v in s.get("insert_before", {}).items():
            before.setdefault(int(k), []).extend(v)
        for k, v in s.get("insert_after", {}).items():
            after.setdefault(int(k), []).extend(v)

    text = open(target, encoding="utf-8").read()
    lines = text.split("\n")
    n = len(lines)

    in_macro = [False] * (n + 2)
    prev_cont = False
    for i in range(1, n + 1):
        cont = lines[i - 1].rstrip().endswith("\\")
        if cont or prev_cont:
            in_macro[i] = True
        prev_cont = cont
    in_raw = [False] * (n + 2)
    raw_delim = None
    for i in range(1, n + 1):
        l = lines[i - 1]
        if raw_delim is None:
            m = re.search(r'R"([^(]*)\(', l)
            if m:
                delim = m.group(1) + ")"
                if l.find(delim, m.end()) == -1:
                    raw_delim = delim
                    in_raw[i] = True
        else:
            in_raw[i] = True
            if l.find(raw_delim) != -1:
                raw_delim = None

    is_hash = target.endswith((".py", ".cmake")) or target.endswith("CMakeLists.txt") or target.endswith("switch-engine")
    marker = "#" if is_hash else "//"

    skipped = []
    out = []
    for i in range(1, n + 1):
        l = lines[i - 1]
        blocked = in_macro[i] or in_raw[i]
        indent = re.match(r"\s*", l).group(0)
        if i in before:
            if blocked:
                skipped.append(("insert_before", i))
            else:
                for c in before[i]:
                    out.append(f"{indent}{marker} {c}")
        if i in after:
            if blocked:
                skipped.append(("insert_after", i))
            else:
                out.append(l)
                for c in after[i]:
                    out.append(f"{indent}{marker} {c}")
            continue
        if i in append:
            if blocked:
                skipped.append(("append", i))
            else:
                out.append(f"{l}  {marker} {append[i]}")
            continue
        out.append(l)

    open(target, "w", encoding="utf-8").write("\n".join(out))
    print(f"applied: append={len(append)} before={len(before)} after={len(after)} skipped={skipped}")

if __name__ == "__main__":
    main()
