#!/usr/bin/env python3
"""把引擎明细日志里的每条请求统计抽出来：prefill / decode / MTP 草稿接受率。

引擎明细日志（/home/cloud/Strata/strata-iq3_xxs.log）每完成一条请求写一行：
  strata serve: prompt 1000 tokens = 0 reused + 1000 read in 755 ms (1324.1 tok/s),
                256 generated in 2116 ms (121.0 tok/s), drafts accepted 112 of 225, 1 checkpoints

用法：
  ./venv/bin/python parse_engine_log.py --since 18:03            # 只看该时刻之后（服务器本地时间）
  ./venv/bin/python parse_engine_log.py --since 18:03 --csv out.csv
"""
import argparse
import re
import sys
from datetime import datetime

LOG = "/home/cloud/Strata/strata-iq3_xxs.log"
PAT = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")
TS = re.compile(r"^\[?(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="", help="只统计该本地时刻之后的请求，如 18:03")
    ap.add_argument("--csv", default="")
    ap.add_argument("--min-gen", type=int, default=2, help="只看生成 >= N token 的请求（滤掉探针）")
    a = ap.parse_args()
    rows, last_ts = [], ""
    for line in open(LOG, errors="replace"):
        m = TS.match(line.strip())
        if m:
            last_ts = m.group(1)
        g = PAT.search(line)
        if not g:
            continue
        if a.since and last_ts and last_ts[11:16] < a.since:
            continue
        p, reu, read, pms, prate, gen, dms, drate, acc, off = g.groups()
        rows.append(dict(ts=last_ts, prompt=int(p), reused=int(reu), read=int(read), prompt_ms=int(pms),
                         prefill_tps=float(prate), gen=int(gen), decode_ms=int(dms), decode_tps=float(drate),
                         draft_acc=int(acc), draft_off=int(off)))
    rows = [r for r in rows if r["gen"] >= a.min_gen]
    if not rows:
        print("没有匹配的请求行")
        return
    print(f"{'时间':<8} {'prompt':>9} {'reused':>8} {'prefill t/s':>11} {'gen':>5} {'decode t/s':>10} "
          f"{'MTP 接受':>12}")
    for r in rows:
        acc = f"{r['draft_acc']}/{r['draft_off']}={r['draft_acc'] / r['draft_off']:.0%}" if r["draft_off"] else "—"
        print(f"{r['ts'][11:]:<8} {r['prompt']:>9} {r['reused']:>8} {r['prefill_tps']:>11.0f} {r['gen']:>5} "
              f"{r['decode_tps']:>10.1f} {acc:>12}")
    off_t = sum(r["draft_off"] for r in rows)
    acc_t = sum(r["draft_acc"] for r in rows)
    print(f"\n合计 {len(rows)} 条请求；MTP 草稿接受 {acc_t}/{off_t}"
          + (f" = {acc_t / off_t:.1%}" if off_t else ""))
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"已写 {a.csv}")


if __name__ == "__main__":
    sys.exit(main())
