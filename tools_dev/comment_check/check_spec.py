#!/usr/bin/env python3
"""只读体检：统计 gen1/*.json 的锚点在 generate.cpp 里的命中情况，不写任何文件。

同时把「kind 是 after/before 但条目里只有 append」的 schema 错误单独计数（apply_cn.py 会 KeyError）。
"""
import json, glob, sys

TARGET = "/home/cloud/SSEStraBed/src/program/generate.cpp"
lines = open(TARGET, encoding="utf-8").read().split("\n")
stripped = [l.rstrip() for l in lines]
print(f"目标 {TARGET}: {len(lines)} 行")

grand = {"items": 0, "unique": 0, "miss": 0, "ambig": 0, "schema": 0}
for p in sorted(glob.glob("gen1/*.json")):
    spec = json.load(open(p, encoding="utf-8"))
    tot = uniq = miss = amb = bad = 0
    misses = []
    for kind in ("after", "before", "append"):
        for it in spec.get(kind, []):
            tot += 1
            has_lines = isinstance(it.get("lines"), list)
            has_text = isinstance(it.get("text"), str)
            has_app = isinstance(it.get("append"), str)
            if kind in ("after", "before") and not has_lines:
                bad += 1
                if not (has_app or has_text):
                    misses.append(f"[{kind}] 无 lines/append: {it.get('match','')[:60]}")
                    continue
            if kind == "append" and not (has_text or has_app):
                bad += 1
                continue
            m = it.get("match", "")
            hits = [i for i in range(1, len(lines) + 1) if m in stripped[i - 1]]
            if not hits:
                miss += 1
                misses.append(f"[{kind}] 未命中: {m[:78]}")
            elif len(hits) > 1:
                amb += 1
                misses.append(f"[{kind}] 命中 {len(hits)} 次: {m[:60]} -> {hits[:5]}")
            else:
                uniq += 1
    print(f"\n== {p}: 条目 {tot} | 唯一命中 {uniq} | 未命中 {miss} | 多重命中 {amb} | schema 错 {bad}")
    for m in misses[:40]:
        print("   -", m)
    if len(misses) > 40:
        print(f"   ... 另有 {len(misses)-40} 条")
    for k, v in (("items", tot), ("unique", uniq), ("miss", miss), ("ambig", amb), ("schema", bad)):
        grand[k] += v
print(f"\n合计: 条目 {grand['items']} | 唯一命中 {grand['unique']} | 未命中 {grand['miss']} | "
      f"多重 {grand['ambig']} | schema 错 {grand['schema']}")
