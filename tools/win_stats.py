#!/usr/bin/env python3
"""Bucket engine step-stats windows by (kind, slots, rows) -> ms/accept curve.

Usage: win_stats.py <step-stats.jsonl> [tail_mb]
Reads the last `tail_mb` megabytes (default 300) and prints per-shape stats.
"""
import json
import math
import os
import sys
from collections import defaultdict


def main(path, tail_mb=300):
    size = os.path.getsize(path)
    start = max(0, size - int(tail_mb) * 1024 * 1024)
    buckets = defaultdict(lambda: {"n": 0, "ms": [], "acc": 0, "dr": 0, "act": 0})
    with open(path, "r", errors="replace") as f:
        if start:
            f.seek(start)
            f.readline()  # drop partial line
        for line in f:
            i = line.find('{"t"')
            if i < 0:
                continue
            try:
                r = json.loads(line[i:])
            except Exception:
                continue
            k = r.get("kind")
            if not k:
                continue
            slots = r.get("slots", 0)
            rows = r.get("rows", 0)
            ctx = r.get("ctx") or []
            act = sum(1 for c in ctx if isinstance(c, int) and c >= 0)
            b = buckets[(k, slots, rows)]
            b["n"] += 1
            b["ms"].append(r.get("step_ms", 0.0))
            b["acc"] += r.get("accepted", 0) or 0
            b["dr"] += r.get("drafts", 0) or 0
            b["act"] += max(act, 1) if k != "prefill" else 0
    print(f"{'kind':8} {'slots':>5} {'rows':>5} {'n':>8} {'ms med':>8} {'ms p90':>8} "
          f"{'acc/win':>7} {'tok/slot*s':>10} {'ms/row':>7}")
    for (k, slots, rows), b in sorted(buckets.items(), key=lambda x: (x[0][0], x[0][2])):
        if b["n"] < 20 or k == "prefill":
            continue
        ms = sorted(b["ms"])
        med = ms[len(ms) // 2]
        p90 = ms[int(len(ms) * 0.9)]
        acc_win = b["acc"] / b["n"]
        # tokens committed per window ~ accepted + slots (each slot keeps >=1 token when active)
        act_per_win = b["act"] / b["n"]
        toks_win = acc_win + min(act_per_win, slots or act_per_win)
        tps = 1000.0 * toks_win / med if med > 0 else 0
        print(f"{k:8} {slots:5} {rows:5} {b['n']:8} {med:8.1f} {p90:8.1f} "
              f"{acc_win:7.2f} {tps:10.1f} {med / max(rows, 1):7.2f}")
    # marginal ms/row curve: chain windows grouped by rows regardless of slots
    print("\nchain: ms vs rows (all slot counts)")
    by_rows = defaultdict(list)
    for (k, slots, rows), b in buckets.items():
        if k == "chain" and b["n"] >= 20:
            by_rows[rows] += b["ms"]
    for rows in sorted(by_rows):
        ms = sorted(by_rows[rows])
        med = ms[len(ms) // 2]
        print(f"  rows={rows:3} n={len(ms):8} median={med:7.1f} ms  ({med / rows:5.2f} ms/row)")
    print("\nbatch: ms vs rows (all slot counts)")
    by_rows = defaultdict(list)
    for (k, slots, rows), b in buckets.items():
        if k == "batch" and b["n"] >= 20:
            by_rows[rows] += b["ms"]
    for rows in sorted(by_rows):
        ms = sorted(by_rows[rows])
        med = ms[len(ms) // 2]
        print(f"  rows={rows:3} n={len(ms):8} median={med:7.1f} ms  ({med / rows:5.2f} ms/row)")


if __name__ == "__main__":
    p = sys.argv[1]
    mb = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    main(p, mb)
