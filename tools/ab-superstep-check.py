#!/usr/bin/env python3
"""A 道 C3b superstep 功能冒烟 + 判读（2026-12-03，离线准备，未跑）。

前提：已用 `bash ~/tools/ab-mixed-switch.sh superstep` 切档并等 lane A loaded。
本工具只读本机 8091 与引擎日志，不改任何部署：
  1) 跑 tools/ab-mixed-smoke.py（S 解码 + 8k token 长 prefill L 并发）；
  2) 从引擎日志取本次运行期间的 `strata superstep:` 行（windows/fused/fell back/ms）；
  3) 汇总判读：S 的最大 token 间隔、L 墙钟、合流层数是否 > 0。
判据（首冒烟）：smoke 通过（S 最大间隔 < 1.5s 且 L 正确）且 fused > 0。
失败时先看日志里有没有 ERR / watchdog / 停滞签名，再回 mixed：
  bash ~/tools/ab-mixed-switch.sh mixed
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ENVF = Path("/home/cloud/deploy/engines/active-a.env")
SMOKE = Path("/home/cloud/tools/ab-mixed-smoke.py")
KEYF = Path("/home/cloud/logs/strata-api-key.txt")


def profile():
    cfg = None
    for line in ENVF.read_text().splitlines():
        if line.startswith("CONFIG="):
            cfg = line.split("=", 1)[1].strip()
    if not cfg:
        sys.exit("active-a.env has no CONFIG")
    d = json.loads(Path(cfg).read_text())
    args = d.get("args", [])
    mode = None
    for i, a in enumerate(args):
        if a == "--mixed-batch" and i + 1 < len(args):
            mode = args[i + 1]
    return cfg, d.get("log"), mode, d.get("exe")


def main() -> int:
    cfg, logp, mode, exe = profile()
    print(f"profile: {cfg}\nmode: {mode}\nexe: {exe}\nlog: {logp}")
    if mode != "superstep":
        print("WARN: active lane A is not superstep; the fused count will stay 0")
    log = Path(logp) if logp else None
    if log and not log.exists():
        print(f"WARN: engine log missing: {log}")
        log = None
    # 记录起点，只统计本次运行之后新出现的 superstep 行
    start_size = log.stat().st_size if log else 0
    t0 = time.monotonic()
    r = subprocess.run([sys.executable, str(SMOKE)], capture_output=True, text=True, timeout=900)
    print(r.stdout)
    if r.stderr.strip():
        print("smoke stderr:", r.stderr.strip()[:400])
    smoke_ok = r.returncode == 0
    fused = missed = windows = 0
    ms = 0.0
    lines = []
    if log:
        with log.open("rb") as f:
            f.seek(start_size)
            for raw in f:
                line = raw.decode("utf-8", "replace")
                if "strata superstep:" in line:
                    lines.append(line.strip())
                    m = re.search(r"(\d+) windows, (\d+) layers fused, (\d+) fell back, fused (\d+) ms", line)
                    if m:
                        windows += int(m.group(1)); fused += int(m.group(2))
                        missed += int(m.group(3)); ms += float(m.group(4))
    print(f"superstep lines this run: {len(lines)}")
    for l in lines[-3:]:
        print("  " + l)
    print(f"totals: windows={windows} fused_layers={fused} fell_back={missed} fused_ms={ms:.0f}")
    ok = smoke_ok and (fused > 0 or mode != "superstep")
    print(f"VERDICT: {'PASS' if ok else 'FAIL'} (smoke_ok={smoke_ok}, fused={fused}, mode={mode})")
    print(f"elapsed {time.monotonic() - t0:.1f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())