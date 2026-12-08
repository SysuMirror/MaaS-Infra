#!/usr/bin/env python3
"""Analyze STRATA_PAGED_DEBUG logs: reconstruct per-state host_block table heads,
detect physical blocks held by two live states at once (double-allocation evidence).

Usage: python3 analyze_log.py <engine.log> [--verbose]
"""
import re, sys, collections

ENSURE = re.compile(r"\[paged_dbg\] ensure st=(0x[0-9a-f]+) blo=(\d+) bhi=(\d+) frontier=(-?\d+) nblk=(\d+) table:([-\d ]*)")
FREE = re.compile(r"\[free_dbg\] st=(0x[0-9a-f]+) frontier=(-?\d+)")
DUMP = re.compile(r"\[dump (\w+) aux=(-?\d+)\] st=(0x[0-9a-f]+) frontier=(-?\d+) hb:([-\d ]*) pt:([-\d ]*)")
RESOLVE = re.compile(r"\[resolve_dbg\] st=(0x[0-9a-f]+) nkv=(\d+) hb0_before=(-?\d+) frontier=(-?\d+)")

def main(path, verbose=False):
    tables = {}      # st -> list of table head (first 10), as last seen
    frontier = {}    # st -> frontier
    freed_at = {}    # st -> event index of last free
    events = []      # (idx, kind, st, data)
    collisions = []
    n_ens = n_free = 0
    with open(path, errors="replace") as f:
        for idx, line in enumerate(f):
            m = ENSURE.search(line)
            if m:
                st, blo, bhi, fr, nblk, tab = m.groups()
                head = [int(x) for x in tab.split()]
                n_ens += 1
                # before updating, check collision with OTHER live states
                old = tables.get(st)
                for other, ohead in tables.items():
                    if other == st: continue
                    if freed_at.get(other, -1) > freed_at.get(st, -1):
                        pass  # other freed more recently... still compare current heads
                    common = set(head) & set(ohead)
                    common.discard(-1)
                    if common:
                        collisions.append((idx, st, other, sorted(common), head[:6], ohead[:6]))
                tables[st] = head
                frontier[st] = int(fr)
                events.append((idx, "ensure", st, (int(blo), int(bhi), head)))
                continue
            m = FREE.search(line)
            if m:
                st, fr = m.groups()
                n_free += 1
                freed_at[st] = idx
                tables[st] = []   # table cleared to -1
                frontier[st] = int(fr)
                events.append((idx, "free", st, int(fr)))
                continue
            m = DUMP.search(line)
            if m and verbose:
                kind, aux, st, fr, hb, pt = m.groups()
                events.append((idx, "dump:" + kind, st, (aux, [int(x) for x in hb.split()][:8])))
    print(f"file={path}")
    print(f"ensure={n_ens} free={n_free} states_seen={len(frontier)}")
    print(f"collisions (same physical block in two states' table heads): {len(collisions)}")
    for c in collisions[:25]:
        idx, a, b, common, ha, hb = c
        print(f"  line {idx}: {a} & {b} share {common}  heads {ha} / {hb}")
    # per-state summary
    print("states (st, last frontier, #ensure events):")
    cnt = collections.Counter(st for _, k, st, _ in events if k == "ensure")
    for st, fr in sorted(frontier.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  {st} frontier={fr} ensures={cnt[st]}")

if __name__ == "__main__":
    main(sys.argv[1], "--verbose" in sys.argv)
