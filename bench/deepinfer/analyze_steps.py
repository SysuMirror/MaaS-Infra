#!/usr/bin/env python3
"""analyze_steps.py - 读引擎的 STRATA_STEP_STATS JSONL，产出 DeepInfer 形状的两张表。

引擎（0.1.38 + varlen 补丁）在 STRATA_STEP_STATS=<path> 时每个 batch/chain 窗口写一行：
  {"t":...,"kind":"chain","slots":S,"rows":S*L,"drafts":L-1,"accepted":k,"step_ms":...,"ctx":[p0,p1,...]}
以及每次 prompt 读完写一行 prefill 记录。

输出：
  * (rows -> step_ms) 桶中位数表，并给出一条可直接喂给 varlen_plan --curve 的字符串；
  * 接受率：总 marginal（Σaccepted/Σdrafts）与按位置的接受率（用 accepted 的分布近似）；
  * 上下文长度分桶的 step_ms（回答“长上下文是否拖慢一步”）。

用法：analyze_steps.py /home/cloud/logs/step-stats.jsonl [--max-rows 16]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def median(xs: list[float]) -> float:
    return statistics.median(xs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--max-rows", type=int, default=16)
    a = ap.parse_args()

    rows: dict[int, list[float]] = defaultdict(list)
    ctx_bucket: dict[int, list[float]] = defaultdict(list)
    drafts = accepted = windows = 0
    prefill = []
    pos_hits = defaultdict(int)  # 位置 j 被接受的窗口数（下界：只统计 k > j 的窗口）
    pos_seen = defaultdict(int)

    for line in Path(a.path).read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = r.get("kind")
        if kind == "prefill":
            prefill.append(r)
            continue
        if kind not in ("chain", "batch"):
            continue
        windows += 1
        rows[int(r["rows"])].append(float(r["step_ms"]))
        ctx = [c for c in (r.get("ctx") or []) if c is not None and c >= 0]
        if ctx:
            b = int(max(ctx) // 32768) * 32768
            ctx_bucket[b].append(float(r["step_ms"]))
        if kind == "chain":
            slots = int(r.get("slots") or 0)
            n_rows = int(r.get("rows") or 0)
            d = n_rows // slots - 1 if slots else 0   # 每槽草稿数 L-1
            k = int(r.get("accepted") or 0)
            drafts += slots * d
            accepted += k
            keeps = r.get("keeps")
            if keeps and d:
                for a1 in keeps:                     # a1 = 该槽提交的行数（含 golden）
                    acc = int(a1) - 1
                    if acc < 0:
                        continue
                    for j in range(d):
                        pos_seen[j] += 1
                        if acc > j:
                            pos_hits[j] += 1
            elif d:                                  # 兼容修复前的记录：只有总 accepted
                for j in range(d):
                    pos_seen[j] += 1
                    if k > j:
                        pos_hits[j] += 1

    print(f"windows={windows}")
    print(f"\n(rows -> step_ms)")
    pts = []
    for r in sorted(rows):
        if r > a.max_rows:
            continue
        v = rows[r]
        pts.append((r, median(v)))
        print(f"  rows={r:3d} n={len(v):5d} median={median(v):8.2f}ms  p90={sorted(v)[int(0.9*(len(v)-1))]:8.2f}ms")
    if pts:
        curve = ",".join(f"{r}:{ms:.1f}" for r, ms in pts)
        print(f"\n  varlen_plan --curve '{curve}'")

    if drafts:
        print(f"\nacceptance: {accepted}/{drafts} = {accepted/drafts:.3f} (marginal, all positions)")
        for j in sorted(pos_seen):
            print(f"  pos {j}: {pos_hits[j]}/{pos_seen[j]} = {pos_hits[j]/pos_seen[j]:.3f}")

    if ctx_bucket:
        print("\n(最大上下文 -> step_ms)")
        for b in sorted(ctx_bucket):
            print(f"  ctx>={b:6d} n={len(ctx_bucket[b]):5d} median={median(ctx_bucket[b]):8.2f}ms")

    if prefill:
        read = sum(int(p["read"]) for p in prefill)
        reused = sum(int(p["reused"]) for p in prefill)
        ms = sum(float(p["step_ms"]) for p in prefill)
        print(f"\nprefill: {len(prefill)} prompts, read={read}, reused={reused}, "
              f"{1000*read/ms if ms else 0:.1f} tok/s, reuse={reused/(read+reused) if read+reused else 0:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())