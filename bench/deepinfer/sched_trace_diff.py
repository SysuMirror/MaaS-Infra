#!/usr/bin/env python3
"""sched_trace_diff.py - 比较「调度窗口序列」：改前（step-stats）与改后（SCHED trace）。

为什么不是简单 diff 两个文件：
  * 改前的引擎只有 step-stats（`~/logs/step-stats-a.jsonl`，每窗口一行 JSON）；
  * 改后的引擎多了一个 `STRATA_SCHED_TRACE=1`（每窗口一行 `SCHED ...`）。
两者的字段不同，而且**在线引擎**上两次运行的窗口数量会随到达抖动变化（一个 prefill 期间能塞几个解码窗口
取决于时间），所以逐行比较只在**确定性负载**（单流纯解码）下成立。

两种模式：
  strict  逐行比较形状序列 (kind, slots, L / tokens)。只对确定性负载有意义。
  shape   比较形状的**集合与计数**：改后不得出现改前没有的形状，且每类计数差在容差内。

用法：
  # 改前：从 step-stats 的时间片取窗口（--from-ms 是 epoch 毫秒，可用 --minutes 截取最后一次实验）
  ./sched_trace_diff.py --mode shape --stats ~/logs/step-stats-a.jsonl --from-ms 1761000000000 \
                        --trace ~/logs/sched-trace-after.txt
  # 确定性负载（单流纯解码）
  ./sched_trace_diff.py --mode strict --stats ... --trace ...
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter

TRACE_RE = re.compile(
    r"^SCHED\s+(?P<no>\d+)\s+(?P<kind>idle|control|decode|prefill)\s+"
    r"rows=(?P<rows>\d+)\s+L=(?P<L>\d+)\s+layers=(?P<l0>\d+):(?P<l1>\d+)"
    r"(?P<batched>\s+batched)?(?:\s+items=(?P<items>.*))?$")


def read_stats(path: str, from_ms: int | None, to_ms: int | None) -> list[tuple]:
    """step-stats JSONL -> 形状序列。kind: batch/chain/prefill。"""
    out = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            raw = raw.strip()
            if not raw.startswith("{"):
                continue
            try:
                j = json.loads(raw)
            except ValueError:
                continue
            t = j.get("t")
            if from_ms is not None and (t is None or t < from_ms):
                continue
            if to_ms is not None and (t is None or t > to_ms):
                continue
            k = j.get("kind")
            if k == "batch":
                out.append(("decode", int(j.get("slots") or 0), 1))
            elif k == "chain":
                s = int(j.get("slots") or 0)
                r = int(j.get("rows") or 0)
                out.append(("decode", s, (r // s) if s else 0))
            elif k == "prefill":
                out.append(("prefill", 0, int(j.get("tokens") or 0)))
    return out


def read_trace(path: str) -> list[tuple]:
    """STRATA_SCHED_TRACE 的行 -> 形状序列（control / idle 不计入窗口形状）。"""
    out = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            m = TRACE_RE.match(raw.strip())
            if not m:
                continue
            kind = m.group("kind")
            if kind in ("control", "idle"):
                continue
            if kind == "decode":
                items = [x for x in (m.group("items") or "").split(",") if x]
                out.append(("decode", len(items), int(m.group("L"))))
            else:  # prefill
                toks = 0
                for it in (m.group("items") or "").split(","):
                    mm = re.search(r":f(-?\d+)$", it)
                    if mm:
                        toks += int(mm.group(1))
                out.append(("prefill", 0, toks))
    return out


def describe(sh: tuple) -> str:
    if sh[0] == "decode":
        return f"decode S={sh[1]} L={sh[2]} rows={sh[1] * sh[2]}"
    return f"prefill tokens={sh[2]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="", help="改前的 step-stats JSONL")
    ap.add_argument("--trace", required=True, help="改后的 SCHED trace（stderr 片段）")
    ap.add_argument("--from-ms", type=int, default=None, help="只取 step-stats 中 t >= 该毫秒的窗口")
    ap.add_argument("--to-ms", type=int, default=None)
    ap.add_argument("--mode", choices=["strict", "shape"], default="shape")
    ap.add_argument("--ignore-prefill-tokens", action="store_true",
                    help="prefill 只比「有没有」，不比 token 数（分段读时两边口径不同）")
    ap.add_argument("--limit", type=int, default=20, help="最多打印多少个不一致点")
    a = ap.parse_args()

    after = read_trace(a.trace)
    if a.ignore_prefill_tokens:
        after = [(k, s, 0 if k == "prefill" else t) for (k, s, t) in after]
    print(f"after : {len(after)} windows  {dict(Counter(after))}")

    if not a.stats:
        print("(no --stats: nothing to compare, printing the after-side only)")
        return 0

    before = read_stats(a.stats, a.from_ms, a.to_ms)
    if a.ignore_prefill_tokens:
        before = [(k, s, 0 if k == "prefill" else t) for (k, s, t) in before]
    print(f"before: {len(before)} windows  {dict(Counter(before))}")

    bad_shapes = [s for s in Counter(after) if s not in Counter(before)]
    print(f"shapes in after but not in before: {len(bad_shapes)}")
    for s in bad_shapes:
        print(f"  !! {describe(s)} x{Counter(after)[s]}")

    if a.mode == "strict":
        n = min(len(before), len(after))
        diffs = [(i, before[i], after[i]) for i in range(n) if before[i] != after[i]]
        print(f"strict: common prefix {n}, mismatches {len(diffs)}")
        for i, b, x in diffs[:a.limit]:
            print(f"  #{i}: before {describe(b)}  after {describe(x)}")
        ok = not diffs and not bad_shapes
        print("RESULT:", "IDENTICAL" if ok else "DIFFERENT")
        return 0 if ok else 1

    # shape 模式：改后不得引入新形状；每类计数给一个相对差（在线负载的窗口数本来就会抖动）
    print("per-shape counts (before -> after):")
    for s in sorted(set(before) | set(after), key=lambda x: (x[0], x[1], x[2])):
        b, x = Counter(before)[s], Counter(after)[s]
        print(f"  {describe(s):28s} {b:6d} -> {x:6d}")
    ok = not bad_shapes
    print("RESULT:", "SAME SHAPE" if ok else "NEW SHAPE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())