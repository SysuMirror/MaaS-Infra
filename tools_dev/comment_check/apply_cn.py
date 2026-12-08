#!/usr/bin/env python3
"""按「内容锚点」给源文件插入中文注释，保证只加注释、不改代码，且锚点必须唯一。

用法: apply_cn.py <spec1.json> [spec2 ...] <目标文件> [--dry-run]

spec JSON:
{
  "after":  [{"match": "文件中唯一的子串", "lines": ["中文行1", "中文行2"]}],
  "before": [{"match": "...", "lines": ["..."]}],
  "append": [{"match": "...", "text": "行尾中文"}]
}

规则:
- match 必须在文件里恰好命中一行（按 rstrip 后的整行做子串匹配）；命中 0 行或 >1 行 -> 报错并跳过该条。
- 宏续行 / raw string 内部的行禁止插入（沿用 apply_spec.py 的判断）。
- 插入行沿用锚点行的缩进；注释符号按文件类型选 // 或 #。
"""
import json, re, sys

def load(path):
    return json.load(open(path, encoding="utf-8"))

def main():
    args = sys.argv[1:]
    dry = "--dry-run" in args
    args = [a for a in args if a != "--dry-run"]
    target, spec_paths = args[-1], args[:-1]

    text = open(target, encoding="utf-8").read()
    lines = text.split("\n")
    n = len(lines)
    stripped = [l.rstrip() for l in lines]

    # 宏续行与 raw string 内部：禁止插入（与 apply_spec.py 一致）
    in_macro = [False] * (n + 2)
    prev_cont = False
    for i in range(1, n + 1):
        cont = stripped[i - 1].endswith("\\")
        if cont or prev_cont:
            in_macro[i] = True
        prev_cont = cont
    in_raw = [False] * (n + 2)
    raw_delim = None
    for i in range(1, n + 1):
        l = stripped[i - 1]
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

    is_hash = target.endswith((".py", ".cmake")) or target.endswith("CMakeLists.txt")
    marker = "#" if is_hash else "//"

    # 收集锚点 -> 行号
    ins_after, ins_before, appends = {}, {}, {}
    errors = []
    total = 0
    for p in spec_paths:
        spec = load(p)
        for kind in ("after", "before", "append"):
            for item in spec.get(kind, []):
                total += 1
                m = item["match"]
                # 注释正文的三种写法：after/before 用 lines，append 用 text；
                # 草稿里有一批条目把正文写在 append 键下（schema 笔误），这里一并接住。
                if "lines" in item:
                    note_lines, tail = item["lines"], None
                elif "text" in item:
                    note_lines, tail = None, item["text"]
                elif "append" in item:
                    note_lines, tail = None, item["append"]
                else:
                    errors.append(f"{p} [{kind}] 缺 lines/text/append: {m[:70]}")
                    continue
                hits = [i for i in range(1, n + 1) if m in stripped[i - 1]]
                if len(hits) == 0:
                    errors.append(f"{p} [{kind}] 未命中: {m[:70]}")
                    continue
                if len(hits) > 1:
                    errors.append(f"{p} [{kind}] 命中 {len(hits)} 次(需唯一): {m[:70]} -> 行 {hits[:6]}")
                    continue
                i = hits[0]
                if in_macro[i] or in_raw[i]:
                    errors.append(f"{p} [{kind}] 锚点在宏续行/raw string 内，跳过: 行{i}")
                    continue
                if tail is not None:
                    appends[i] = tail
                elif kind == "before":
                    ins_before.setdefault(i, []).extend(note_lines)
                else:
                    ins_after.setdefault(i, []).extend(note_lines)

    out = []
    for i in range(1, n + 1):
        l = lines[i - 1]
        indent = re.match(r"\s*", l).group(0)
        for c in ins_before.get(i, []):
            out.append(f"{indent}{marker} {c}")
        out.append(l)
        if i in appends:
            out[-1] = f"{l}  {marker} {appends[i]}"
        for c in ins_after.get(i, []):
            out.append(f"{indent}{marker} {c}")

    print(f"spec 条目 {total}：after={sum(len(v) for v in ins_after.values())} 行 / "
          f"before={sum(len(v) for v in ins_before.values())} 行 / append={len(appends)} 处；"
          f"锚点命中 {len(ins_after)+len(ins_before)+len(appends)}")
    if errors:
        print("!! 问题:")
        for e in errors:
            print("  -", e)
    if dry:
        print("(dry-run，未写入)")
        return 1 if errors else 0
    if errors:
        print("存在锚点问题，未写入文件。")
        return 1
    open(target, "w", encoding="utf-8").write("\n".join(out))
    print(f"已写入 {target}：{n} -> {len(out)} 行")
    return 0

if __name__ == "__main__":
    sys.exit(main())
