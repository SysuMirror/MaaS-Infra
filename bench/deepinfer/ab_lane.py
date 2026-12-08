#!/usr/bin/env python3
"""ab_lane.py - 快道上的 A/B 测量：跑一次 profile_decode，并把另一条道（8092）的并发流量记为协变量。

为什么需要它：两条道各自占一张卡，但共用宿主机 CPU 池（prefill / 采样线程），普道 8092 上的真实
请求会污染快道的测量。只看快道的数字无法区分「varlen 变快/变慢」和「另一条道刚好在忙」。所以每次
测量前后各取一次普道 /metrics，把落在测量窗口内的普道请求数、输出 token 数记下来，报告时一起给出。

用法：
    python3 ab_lane.py --label varlen --repeats 9 --max-tokens 32
    python3 ab_lane.py --label baseline --repeats 9 --max-tokens 32 --note "varlen flag removed"

输出：bench/runs/ab/<label>-<UTC时间>.json（含 profile_decode 的原始结果 + 普道负载协变量）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

KEY_FILE = "/home/cloud/logs/strata-api-key.txt"
OUT_DIR = Path("/home/cloud/bench/runs/ab")


def fetch_requests(base: str, key: str) -> list[dict]:
    """普道 /metrics 里的最近请求列表；拿不到就返回空（不阻断测量）。"""
    try:
        r = httpx.get(f"{base}/metrics", headers={"Authorization": f"Bearer {key}"}, timeout=10.0)
        r.raise_for_status()
        return list(r.json().get("requests") or [])
    except Exception as exc:  # noqa: BLE001 - 观测失败不应让测量失败
        print(f"warn: cannot read {base}/metrics: {exc}", file=sys.stderr)
        return []


def foreign_load(base: str, key: str, t0: float, t1: float) -> dict:
    """统计测量窗口 [t0,t1] 内普道完成的请求（按请求结束时间近似）。"""
    reqs = fetch_requests(base, key)
    inside = [r for r in reqs if t0 - 5.0 <= float(r.get("time", 0)) <= t1 + 1.0]
    return {
        "requests": len(inside),
        "output_tokens": sum(int(r.get("output_tokens", 0)) for r in inside),
        "samples": sorted((time.strftime("%H:%M:%S", time.gmtime(float(r["time"]))),
                           int(r.get("output_tokens", 0))) for r in inside),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:8091")
    ap.add_argument("--other", default="http://127.0.0.1:8092", help="被观测的另一条道")
    ap.add_argument("--key-file", default=KEY_FILE)
    ap.add_argument("--concurrency", default="1,2,4")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=9)
    ap.add_argument("--note", default="")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    a = ap.parse_args()

    key = Path(a.key_file).read_text().strip()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    raw = out_dir / f"{a.label}-{stamp}.json"

    t0 = time.time()
    cmd = [sys.executable, str(Path(__file__).with_name("profile_decode.py")),
           "--base", a.base, "--concurrency", a.concurrency,
           "--max-tokens", str(a.max_tokens), "--repeats", str(a.repeats),
           "--no-cache", "--out", str(raw)]
    print("run:", " ".join(cmd[1:]))
    subprocess.run(cmd, check=True)
    t1 = time.time()

    other = foreign_load(a.other, key, t0, t1)
    result = {"label": a.label, "note": a.note, "base": a.base,
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t0)),
              "duration_s": round(t1 - t0, 1), "other_lane": other,
              "measurement": json.loads(raw.read_text()) if raw.exists() else None}
    merged = raw.with_name(f"{a.label}-{stamp}-with-load.json")
    merged.write_text(json.dumps(result, indent=2))
    print(f"\nother-lane load during window: {other['requests']} requests, {other['output_tokens']} out-tokens")
    print(json.dumps(result.get("measurement"), indent=2)[:2000])
    print(f"\nsaved {merged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())