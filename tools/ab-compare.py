#!/usr/bin/env python3
"""对比 parallel_baseline.py 的 base / mixed 两份 JSON（2026-12-02 A/B）。

判据（docs/plans/PREFILL-CONCURRENCY-PLAN §8）：
  - 长 prefill 期间解码 TBT <= 1.0 s（freeze_max_s / during_prefill_all.max）
  - prefill 墙钟 <= base * 1.10
  - prefill 期间解码聚合 >= 纯解码的 60%
用法：python3 ~/tools/ab-compare.py base.json mixed.json
"""
import json
import sys


def load(p):
    return json.load(open(p))


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: ab-compare.py base.json mixed.json", file=sys.stderr)
        return 2
    a, b = load(sys.argv[1]), load(sys.argv[2])
    for name, d in (("base", a), ("mixed", b)):
        print(f"[{name}] tag={d.get('tag')} streams={d.get('decode_streams')} "
              f"prefill_tokens={d.get('prefill_usage', {}).get('prompt_tokens')}")
        print(f"  prefill: ttft={d.get('prefill_ttft_s'):.2f}s wall={d.get('prefill_wall_s'):.2f}s "
              f"chunks={d.get('prefill_chunks')}")
        print(f"  decode during prefill: {d.get('during_prefill_all')}")
        print(f"  freeze max={d.get('freeze_max_s')}s median={d.get('freeze_median_s')}s")
        print(f"  agg tok/s: before={d.get('agg_decode_tok_s_before_prefill')} "
              f"during={d.get('agg_decode_tok_s_during_prefill')} overall={d.get('agg_decode_tok_s_overall')}")
    fz_a, fz_b = a.get("freeze_max_s") or 0, b.get("freeze_max_s") or 0
    wall_a, wall_b = a.get("prefill_wall_s") or 0, b.get("prefill_wall_s") or 0
    before_b = b.get("agg_decode_tok_s_before_prefill") or 0
    during_b = b.get("agg_decode_tok_s_during_prefill") or 0
    checks = [
        (f"TBT <= 1.0 s (mixed {fz_b:.2f}s)", fz_b <= 1.0),
        (f"prefill wall <= +10% ({wall_b:.2f}s vs {wall_a:.2f}s)", wall_a > 0 and wall_b <= wall_a * 1.10),
        (f"during decode >= 60% of pure ({during_b:.1f} vs {before_b:.1f} tok/s)",
         before_b > 0 and during_b >= 0.60 * before_b),
    ]
    print("\n=== verdict ===")
    for text, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + text)
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())