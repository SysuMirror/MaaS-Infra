#!/usr/bin/env python3
"""P3：把 lane A 的 `--batch S`（可选 `--max-rows R`）写进 profile，重启 lane A，等它就绪。

只碰 lane A（8091 / GPU0）。注释与用法：
  python3 tools/p3_set_batch.py --batch 4            # 回到基线
  python3 tools/p3_set_batch.py --batch 16 --max-rows 16
  python3 tools/p3_set_batch.py --show               # 只打印当前参数

为什么用 profile json：supervisor 跑的是 `~/Strata/run-iq3_xxs-a.sh` → `server.py --config <profile>`，
命令行参数全部来自这个 json。改完必须重启（= 停服 30–90 s，已获用户同意）。
"""
import argparse
import json
import os
import subprocess
import time
import urllib.request

PROFILE = "/home/cloud/deploy/engines/profiles/ab-novarlen/strata-a.json"
SUPERVISORCTL = "/home/cloud/.local/bin/supervisorctl"
CONF = "/home/cloud/deploy/supervisord.conf"


def load():
    with open(PROFILE) as f:
        return json.load(f)


def save(d):
    tmp = PROFILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    os.replace(tmp, PROFILE)


def set_arg(args, name, value):
    """把 `--name value`（或 `--name`) 设成给定值；不存在就追加。"""
    if name in args:
        i = args.index(name)
        if value is None:
            # 删除参数时连它的值一起删——只删 flag 会把值留成一个非法位置参数，
            # 引擎会打印 usage 后立刻退出（supervisor 报 "Exited too quickly"）
            del args[i]
            if i < len(args) and not args[i].startswith("--"):
                del args[i]
            return
        if i + 1 < len(args) and not args[i + 1].startswith("--"):
            args[i + 1] = str(value)
        else:
            args.insert(i + 1, str(value))
    elif value is not None:
        args.extend([name, str(value)])


def health():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=3) as r:
            return json.loads(r.read().decode())
    except Exception:  # noqa: BLE001
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int)
    ap.add_argument("--max-rows", type=int)
    ap.add_argument("--pcie-frac", type=float)
    ap.add_argument("--env", action="append", default=[], metavar="K=V",
                    help="写入 profile 的 env（例如 STRATA_PREFILL_YIELD_CHUNKS=1）")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--restart", action="store_true")
    a = ap.parse_args()

    d = load()
    if a.batch is not None:
        set_arg(d["args"], "--batch", a.batch)
    if a.max_rows is not None:
        # max_rows 默认 8；要回到默认就传 --max-rows 0（0 = 删掉这个参数）
        set_arg(d["args"], "--max-rows", None if a.max_rows == 0 else a.max_rows)
    if a.pcie_frac is not None:
        set_arg(d["args"], "--pcie-frac", a.pcie_frac)
    if a.batch is not None or a.max_rows is not None or a.pcie_frac is not None:
        save(d)
    if a.env:
        d = load()
        e = d.setdefault("env", {})
        for kv in a.env:
            k, _, v = kv.partition("=")
            e[k] = v
        save(d)
        print("env:", e)
        print("profile updated:", " ".join(d["args"][-8:]))

    d = load()
    keep = ("--batch", "--max-rows", "--spec", "--batch-mtp", "--batch-groups")
    print("current:", " ".join(x for i, x in enumerate(d["args"]) if x in keep or (i and d["args"][i - 1] in keep and not x.startswith("--"))))
    if a.show or not a.restart:
        print("exe:", d["exe"])
        return
    t0 = time.time()
    subprocess.run([SUPERVISORCTL, "-c", CONF, "restart", "strata-a"], check=False)
    deadline = t0 + 900
    while time.time() < deadline:
        h = health()
        if h.get("status") == "ok" and h.get("loaded"):
            print(f"lane A ready in {time.time() - t0:.0f}s, engine {h.get('engine_version')}")
            return
        time.sleep(5)
    raise SystemExit("lane A did not become ready in 900s")


if __name__ == "__main__":
    main()