#!/usr/bin/env python3
"""实验执行器：run.py <scenario> [--cases ...] [--out DIR] [--repeat N]

一个 run = 一个场景；场景内每个 case 独立一个目录，全局采样写 samples.jsonl。
"""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH / "lib"))

import httpx  # noqa: E402
import prompts  # noqa: E402
import scenarios  # noqa: E402
from client import burst  # noqa: E402
from sampler import Sampler, engine_pids, gpu_sample  # noqa: E402

# 默认直连引擎（回环 8090，测引擎原始性能）；STRATA_BASE=http://127.0.0.1:8080 可测端到端（经 RAG 代理）
BASE = os.environ.get("STRATA_BASE", "http://127.0.0.1:8090")
KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()
H = {"Authorization": f"Bearer {KEY}"}


def _proc_mem():
    out = {}
    for name, pid in engine_pids().items():
        try:
            st = open(f"/proc/{pid}/status").read()
            rss = [l for l in st.splitlines() if l.startswith("VmRSS")]
            io = open(f"/proc/{pid}/io").read()
            rd = [l for l in io.splitlines() if l.startswith("read_bytes")]
            out[name] = {"pid": pid,
                         "rss_mib": int(rss[0].split()[1]) // 1024 if rss else None,
                         "read_mib": int(rd[0].split()[1]) // 1048576 if rd else None}
        except Exception as e:
            out[name] = {"pid": pid, "error": repr(e)}
    return out


def snapshot():
    gpu = gpu_sample()
    try:
        m = httpx.get(f"{BASE}/metrics", headers=H, timeout=10).json()
        eng = m.get("engine") or {}
        live = m.get("live") or {}
        srv = {"vram_free_mib": eng.get("vram_free_mib"),
               "expert_cache_mib": eng.get("expert_cache_mib"),
               "conversation_cache_mib": eng.get("conversation_cache_mib"),
               "queued": live.get("queued"), "state": live.get("state")}
    except Exception as e:
        gpu, srv = gpu, {"error": repr(e)}
    mem = int(open("/sys/fs/cgroup/memory.current").read())
    return {"ts": time.time(), "gpu": gpu, "procs": _proc_mem(), "srv": srv,
            "cgroup_mem_mib": mem // 1048576}


def server_status():
    try:
        return httpx.get(f"{BASE}/status", headers=H, timeout=5).json()
    except Exception:
        return {}


def wait_idle(max_wait=600, quiet_for=10):
    """等外部调用结束：连续 quiet_for 秒 queued==0 且 busy==False。"""
    t0 = time.time()
    quiet_since = None
    while time.time() - t0 < max_wait:
        st = server_status()
        idle = (not st.get("busy")) and not st.get("queued")
        if idle:
            quiet_since = quiet_since or time.time()
            if time.time() - quiet_since >= quiet_for:
                return True
        else:
            quiet_since = None
        time.sleep(2)
    return False


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def summarize(results):
    ok = [r for r in results if not r.get("error")]
    err = [r for r in results if r.get("error")]
    out = {"n": len(results), "ok": len(ok), "err": len(err)}
    if ok:
        ttf = [r["ttft"] for r in ok if r.get("ttft")]
        tps = [r["client_tok_s"] for r in ok if r.get("client_tok_s")]
        toks = [r["usage"]["completion_tokens"] for r in ok if r.get("usage")]
        out.update({
            "ttft_mean": sum(ttf) / len(ttf) if ttf else None,
            "tok_s_mean": sum(tps) / len(tps) if tps else None,
            "tok_s_each": [round(t, 1) for t in tps],
            "gen_tokens": sum(toks),
            "wall": max((r["t_end"] for r in ok), default=None),
        })
    if err:
        out["errors"] = [r["error"][:120] for r in err]
    return out


def trim(rec):
    """请求记录瘦身：正文只留片段。"""
    r = dict(rec)
    for k in ("content", "reasoning"):
        v = r.get(k) or ""
        r[k] = v[:600]
        r[k + "_len"] = len(v)
    if r.get("tool_calls"):
        r["tool_calls"] = [
            {"name": t["function"]["name"], "args": t["function"]["arguments"][:300]}
            for t in r["tool_calls"]]
    return r


async def run_case(case, run_dir, repeat):
    cdir = run_dir / case["id"]
    cdir.mkdir(parents=True, exist_ok=True)
    c = case["concurrency"]
    log(f"▶ case {case['id']}：{case['desc']}（{len(case['specs'])} 请求，并发 {c}）")
    recs_file = open(cdir / "requests.jsonl", "a")
    all_sum = []
    for k in range(case["warmup"]):
        wr = await burst([{"tag": "warmup",
                           "body": scenarios._chat(
                               scenarios.ARTICLE.format(topic=scenarios._topic(k)),
                               192, seed=9000 + k)}],
                         concurrency=1, base_url=BASE, api_key=KEY)
        log(f"   热身 {k}: {wr[0]['t_end']:.1f}s")
    for rep in range(repeat):
        chunks = [case["specs"][i:i + c] for i in range(0, len(case["specs"]), c)]
        for ci, chunk in enumerate(chunks):
            pre = snapshot()
            t0 = time.perf_counter()
            res = await burst(chunk, concurrency=c, base_url=BASE, api_key=KEY)
            wall = time.perf_counter() - t0
            post = snapshot()
            for r in res:
                r["repeat"] = rep
                r["chunk"] = ci
                recs_file.write(json.dumps(trim(r), ensure_ascii=False) + "\n")
            s = summarize(res)
            s["repeat"], s["chunk"], s["burst_wall"] = rep, ci, round(wall, 2)
            s["pre"], s["post"] = pre, post
            all_sum.append(s)
            log(f"   chunk {ci}: ok={s['ok']}/{s['n']} 墙钟 {wall:.1f}s "
                f"tok/s={[round(x,1) for x in s.get('tok_s_each', [])]} "
                f"TTFT={s.get('ttft_mean') and round(s['ttft_mean'],2)}s")
    recs_file.close()
    (cdir / "case.json").write_text(json.dumps(
        {"id": case["id"], "desc": case["desc"], "concurrency": c,
         "n_specs": len(case["specs"]), "summary": all_sum},
        ensure_ascii=False, indent=1))
    time.sleep(case["cooldown"])
    return all_sum


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--cases", default="")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-idle-wait", action="store_true")
    args = ap.parse_args()

    calib = prompts.calibrate(BASE, KEY, BENCH / "data" / "calib.json")
    cpt = calib["chars_per_token"]
    log(f"校准：{cpt:.3f} chars/token（探测 {calib['probe_tokens']} tok）")

    if not args.skip_idle_wait and not wait_idle():
        log("⚠ 服务持续繁忙（可能有外部调用），仍继续")

    cases = scenarios.REGISTRY[args.scenario](cpt)
    if args.cases:
        want = set(args.cases.split(","))
        cases = [c for c in cases if c["id"] in want]

    stamp = time.strftime("%m%d-%H%M%S")
    run_dir = Path(args.out) if args.out else BENCH / "runs" / f"{args.scenario}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    sampler = Sampler(run_dir / "samples.jsonl", interval=0.5, key=KEY)
    sampler.start()

    log(f"run 目录：{run_dir}（采样进程 {sampler.pids}）")
    log("采集 5s 空闲基线…")
    time.sleep(5)
    base_idle = snapshot()

    t0 = time.time()
    try:
        for case in cases:
            await run_case(case, run_dir, args.repeat)
    finally:
        time.sleep(3)
        end_idle = snapshot()
        sampler.stop()

    eng = {}
    try:
        eng = httpx.get(f"{BASE}/metrics", headers=H, timeout=10).json().get("engine")
    except Exception:
        pass
    (run_dir / "run.json").write_text(json.dumps({
        "scenario": args.scenario, "cases": [c["id"] for c in cases],
        "repeat": args.repeat, "start": t0, "end": time.time(),
        "calib": calib, "engine": eng, "idle_before": base_idle,
        "idle_after": end_idle, "host": {"nproc": 76, "cpu_quota_cores": 16},
    }, ensure_ascii=False, indent=1))
    log(f"✅ 完成：{run_dir}（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    asyncio.run(main())
