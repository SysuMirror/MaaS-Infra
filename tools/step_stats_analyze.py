#!/usr/bin/env python3
"""step_stats_analyze.py - 聚合 STRATA_STEP_STATS 的 JSONL：按 kind(batch/chain) 看窗口行数与耗时分布。"""
import json, sys, statistics as st
from collections import defaultdict
by=defaultdict(list)
for line in open(sys.argv[1]):
    try: d=json.loads(line)
    except ValueError: continue
    by[d.get("kind","?")].append(d)
for k, rows in by.items():
    ms=[r.get("ms", r.get("chain_ms", 0)) for r in rows]
    rws=[r.get("rows", r.get("S", 0)) for r in rows]
    if not ms: continue
    print(f"{k}: n={len(rows)} rows/window avg {st.mean(rws):.1f} | ms/window p50 {st.median(ms):.1f} p90 {sorted(ms)[int(len(ms)*.9)]:.1f} | 行速 {(st.mean(rws)/st.median(ms)*1000):.0f} rows/s")
