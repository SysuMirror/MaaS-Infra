#!/usr/bin/env python3
"""把 speedtest.py --matrix 的日志转成 markdown 表格（报告/文档直接用）。

用法：./venv/bin/python matrix_table.py runs/speed-ext/matrix-exit-1802.log
列：上下文 | 并发 | 每路解码 tok/s（客户端） | 聚合 tok/s | TTFT | MTP 接受
"""
import re
import sys

POINT = re.compile(r"ctx=\s*(\d+)\s+并发 (\d+): 端到端 \[([^\]]*)\] \| 解码 \[([^\]]*)\] \| "
                   r"引擎解码均\s*(\S+)\s+tok/s \|.*?聚合\s+([\d.]+) tok/s.*?TTFT\s+([\d.]+)s"
                   r"(?:.*?MTP 接受 (\d+)/(\d+)=(\d+%))?")


def main():
    rows = []
    for line in open(sys.argv[1], errors="replace"):
        m = POINT.search(line)
        if not m:
            continue
        ctx, conc = int(m.group(1)), int(m.group(2))
        dec = [float(x) for x in m.group(4).split(",")]
        agg, ttft = float(m.group(6)), float(m.group(7))
        acc = (f"{m.group(9)}/{m.group(8)}={m.group(10)}" if m.group(10) else "—")
        rows.append((ctx, conc, sum(dec) / len(dec), agg, ttft, acc))
    ctxs = sorted({r[0] for r in rows})
    concs = sorted({r[1] for r in rows})
    tab = {(r[0], r[1]): r for r in rows}
    print("| 请求上下文 | " + " | ".join(f"{c} 路" for c in concs) + " |")
    print("|---|" + "---|" * len(concs))
    for ctx in ctxs:
        cells = []
        for c in concs:
            r = tab.get((ctx, c))
            cells.append(f"{r[2]:.0f} / {r[3]:.0f} / {r[4]:.1f}s" if r else "—")
        print(f"| {ctx:,} | " + " | ".join(cells) + " |")
    print("\n（每格 = 每路解码 tok/s / 聚合 tok/s / TTFT）\n")
    print("| 上下文 | 并发 | 每路解码 tok/s | 聚合 tok/s | TTFT | MTP 草稿接受 |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]:,} | {r[1]} | {r[2]:.1f} | {r[3]:.1f} | {r[4]:.2f}s | {r[5]} |")


if __name__ == "__main__":
    main()
