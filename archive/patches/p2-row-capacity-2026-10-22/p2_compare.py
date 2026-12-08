#!/usr/bin/env python3
"""P2 门禁对比：两份 p2_identity.py 留档的逐字一致性与时延口径。

用法: python3 p2_compare.py before.json after.json [more.json ...]

为什么要有这个脚本:
  p2_identity.py 记录的是原始请求留档；并发模式下引擎返回的 predicted_per_second
  （tok_s）在批路径上不可信（已知做到 0.2 这种值），所以这里统一用
  「墙钟 + prompt_ms」自己算：
    itl_ms   = (wall_s*1000 - ttft_ms) / (predicted_n - 1)     每请求平均解码间隔
    聚合吞吐 = sum(predicted_n) / parallel_wall_s
  内容一致性比较 content 与 reasoning_content 的**每一个字节**。
"""
import json
import statistics
import sys


def rows(doc):
    return doc["serial"] if doc["serial"] else doc["parallel"]


def stats(doc):
    rs = [r for r in rows(doc) if r and not r.get("error")]
    itl, tt, ntok = [], [], 0
    for r in rs:
        n = r.get("predicted_n") or 0
        ttft = r.get("ttft_ms") or 0.0
        wall = (r.get("wall_s") or 0.0) * 1000.0
        ntok += n
        if r.get("ttft_ms") is not None:
            tt.append(ttft)
        if n > 1 and wall > ttft:
            itl.append((wall - ttft) / (n - 1))
    wall_total = doc.get("parallel_wall_s") or sum((r.get("wall_s") or 0) for r in rs)
    return {
        "n": len(rs),
        "ttft_median": round(statistics.median(tt), 1) if tt else None,
        "ttft_p90": round(sorted(tt)[int(0.9 * (len(tt) - 1))], 1) if tt else None,
        "itl_median": round(statistics.median(itl), 2) if itl else None,
        "itl_p90": round(sorted(itl)[int(0.9 * (len(itl) - 1))], 2) if itl else None,
        "tok": ntok,
        "wall_s": wall_total,
        "agg_tok_s": round(ntok / wall_total, 2) if wall_total else None,
    }


def main():
    files = sys.argv[1:]
    docs = [json.load(open(f, encoding="utf-8")) for f in files]
    base = docs[0]
    bstats = stats(base)
    print(f"{'file':28s} {'n':>3s} {'ttft_med':>9s} {'ttft_p90':>9s} {'itl_med':>8s} "
          f"{'itl_p90':>8s} {'tok':>5s} {'wall_s':>7s} {'agg_tok/s':>9s}")
    for doc, f in zip(docs, files):
        s = stats(doc)
        print(f"{f.split('/')[-1]:28s} {s['n']:3d} {str(s['ttft_median']):>9s} {str(s['ttft_p90']):>9s} "
              f"{str(s['itl_median']):>8s} {str(s['itl_p90']):>8s} {s['tok']:5d} "
              f"{s['wall_s']:7.2f} {str(s['agg_tok_s']):>9s}")
    print()
    brow = rows(base)
    for doc, f in zip(docs[1:], files[1:]):
        arow = rows(doc)
        same = sum(1 for a, b in zip(arow, brow)
                   if a and b and a.get("content") == b.get("content")
                   and a.get("reasoning") == b.get("reasoning"))
        s, bs = stats(doc), bstats
        d_ttft = ((s["ttft_median"] / bs["ttft_median"] - 1) * 100
                  if s["ttft_median"] and bs["ttft_median"] else None)
        d_itl = ((s["itl_median"] / bs["itl_median"] - 1) * 100
                 if s["itl_median"] and bs["itl_median"] else None)
        print(f"{f.split('/')[-1]}: content identical {same}/{len(brow)}"
              f" | ttft {d_ttft:+.2f}% | itl {d_itl:+.2f}%"
              if d_ttft is not None else f"{f}: content identical {same}/{len(brow)}")


if __name__ == "__main__":
    main()