#!/usr/bin/env python3
"""分析器：把客户端记录、服务端 /metrics 记录、采样（GPU/内存/IO）按请求对齐，出表。

用法：analyze.py runs/xxx [runs/yyy ...] [--md 输出.md]
"""
import argparse
import glob
import json
import os
import statistics as st
import time
from pathlib import Path


def load_run(rd):
    rd = Path(rd)
    run = json.loads((rd / "run.json").read_text())
    samples = [json.loads(l) for l in open(rd / "samples.jsonl")] if (rd / "samples.jsonl").exists() else []
    mrecs = {}
    for s in samples:
        for r in s.get("new_metric_reqs", []):
            mrecs[r["time"]] = r
    mrecs = sorted(mrecs.values(), key=lambda r: r["time"])
    order = run.get("cases") or []
    dirs = [d for d in rd.iterdir() if d.is_dir() and (d / "requests.jsonl").exists()]
    dirs.sort(key=lambda d: order.index(d.name) if d.name in order else 999)
    cases = []
    for cd in dirs:
        reqs = [json.loads(l) for l in open(cd / "requests.jsonl")]
        meta = json.loads((cd / "case.json").read_text())
        cases.append({"id": cd.name, "dir": cd, "reqs": reqs, "meta": meta})
    return {"dir": rd, "run": run, "samples": samples, "mrecs": mrecs, "cases": cases}


def join(run):
    """客户端请求 ↔ 服务端 metric 记录：prompt_tokens 精确匹配 + 时间最近。"""
    claimed = set()
    joined = []
    for c in run["cases"]:
        for req in c["reqs"]:
            u = req.get("usage") or {}
            best, bd = None, 1e18
            for i, r in enumerate(run["mrecs"]):
                if i in claimed:
                    continue
                if r.get("prompt_tokens") != u.get("prompt_tokens"):
                    continue
                d = abs(r["time"] - req["wall1"])
                if d < bd:
                    bd, best = d, i
            m = None
            if best is not None and bd < 120:
                claimed.add(best)
                m = run["mrecs"][best]
            joined.append({"case": c["id"], "tag": req["tag"], "req": req, "srv": m,
                           "match_dt": None if m is None else round(bd, 1)})
    external = [r for i, r in enumerate(run["mrecs"]) if i not in claimed]
    return joined, external


def _p(xs, q=50):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = max(0, min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1)))))
    return xs[k]


def _f(x, n=2):
    return None if x is None else round(x, n)


def window_stats(run, t0, t1, key):
    """采样窗口内的统计（GPU/进程/内存）。"""
    win = [s for s in run["samples"] if t0 - 1 <= s["ts"] <= t1 + 1]
    out = {"n": len(win)}
    if not win:
        return out
    gpu = [s["gpu"] for s in win if s.get("gpu")]
    if gpu:
        for gi in (0, 1, 2):
            used = [g[gi]["used_mib"] for g in gpu if len(g) > gi]
            util = [g[gi]["util"] for g in gpu if len(g) > gi]
            out[f"gpu{gi}_used_max"] = max(used) if used else None
            out[f"gpu{gi}_used_min"] = min(used) if used else None
            out[f"gpu{gi}_util_max"] = max(util) if util else None
    vf = [s.get("vram_free_mib") for s in win if s.get("vram_free_mib") is not None]
    if vf:
        out["vram_free_min"] = min(vf)
    rss = [s["procs"].get("engine", {}).get("rss_kb") for s in win]
    rss = [x for x in rss if x]
    if rss:
        out["engine_rss_max_mib"] = max(rss) // 1024
        out["engine_rss_min_mib"] = min(rss) // 1024
    rd = [s["procs"].get("engine", {}).get("read_bytes") for s in win]
    rd = [x for x in rd if x is not None]
    if rd and len(rd) > 1:
        out["engine_read_mib"] = (max(rd) - min(rd)) // 1048576
    mc = [s.get("mem_current") for s in win]
    mc = [x for x in mc if x]
    if mc:
        out["cgroup_mem_max_mib"] = max(mc) // 1048576
        out["cgroup_mem_min_mib"] = min(mc) // 1048576
    thr = [s.get("cpu_stat", {}).get("nr_throttled") for s in win]
    thr = [x for x in thr if x is not None]
    if thr and len(thr) > 1:
        out["cpu_throttled_delta"] = max(thr) - min(thr)
    q = [s.get("live", {}).get("queued") for s in win]
    q = [x for x in q if x is not None]
    if q:
        out["queued_max"] = max(q)
    return out


def case_table(run, joined):
    rows = []
    for c in run["cases"]:
        js = [j for j in joined if j["case"] == c["id"]]
        ok = [j for j in js if j["req"].get("error") is None]
        u = [j["req"].get("usage") or {} for j in ok]
        gen = sum(x.get("completion_tokens", 0) for x in u)
        t0 = min((j["req"]["wall0"] for j in js), default=0)
        t1 = max((j["req"]["wall1"] for j in js), default=0)
        burst_wall = sum(s["burst_wall"] for s in c["meta"]["summary"]) if c["meta"].get("summary") else (t1 - t0)
        conc = c["meta"]["concurrency"]
        ttf = [j["req"].get("ttft") for j in ok]
        tps = [j["req"].get("client_tok_s") for j in ok]
        srv = [j["srv"] for j in ok if j["srv"]]
        agg = {
            "case": c["id"], "conc": conc, "n": len(js), "ok": len(ok),
            "err": len(js) - len(ok),
            "ttft_mean": _f(st.mean([x for x in ttf if x]), 2) if any(ttf) else None,
            "ttft_p50": _f(_p(ttf, 50), 2),
            "e2e_mean": _f(st.mean([j["req"]["t_end"] for j in ok]), 2) if ok else None,
            "tok_s_stream": _f(st.mean([x for x in tps if x]), 1) if any(tps) else None,
            "tok_s_agg": _f(gen / burst_wall, 1) if burst_wall else None,
            "gen_tokens": gen,
            "prompt_tok": _f(st.mean([x.get("prompt_tokens", 0) for x in u]), 0) if u else None,
            "prompt_ms": _f(st.mean([s["prompt_ms"] for s in srv if s.get("prompt_ms")]), 0) if srv else None,
            "prefill_tok_s": _f(sum(s.get("prompt_tokens", 0) for s in srv) /
                                max(1e-9, sum(s.get("prompt_ms", 0) for s in srv) / 1000), 0) if srv else None,
            "reused": _f(st.mean([s.get("reused", 0) for s in srv]), 0) if srv else None,
            "prompt_read": _f(st.mean([s.get("prompt_read", 0) for s in srv]), 0) if srv else None,
            "hit_rate": _f(st.mean([s.get("hit_rate", 0) for s in srv]), 3) if srv else None,
            "draft_acc": None,
            "burst_wall": _f(burst_wall, 1),
        }
        dr = [(s.get("drafts_offered", 0), s.get("drafts_accepted", 0)) for s in srv
              if s.get("drafts_offered")]
        if dr:
            agg["draft_acc"] = _f(sum(a for _, a in dr) / max(1, sum(o for o, _ in dr)), 3)
        agg.update(window_stats(run, t0, t1, None))
        rows.append(agg)
    return rows


KEYS = ["case", "conc", "n", "ok", "err", "prompt_tok", "ttft_mean", "ttft_p50",
        "e2e_mean", "tok_s_stream", "tok_s_agg", "gen_tokens", "burst_wall",
        "prompt_ms", "prefill_tok_s", "reused", "prompt_read", "hit_rate",
        "draft_acc", "vram_free_min", "gpu1_used_max", "engine_rss_max_mib",
        "engine_read_mib", "cgroup_mem_max_mib", "queued_max", "cpu_throttled_delta"]


def md_table(rows):
    hdr = "| " + " | ".join(KEYS) + " |"
    sep = "|" + "---|" * len(KEYS)
    lines = [hdr, sep]
    for r in rows:
        lines.append("| " + " | ".join(
            "-" if r.get(k) is None else str(r.get(k)) for k in KEYS) + " |")
    return "\n".join(lines)


def report(run):
    joined, external = join(run)
    rows = case_table(run, joined)
    out = [f"# {run['dir'].name}", "",
           f"场景 `{run['run']['scenario']}`，case：{', '.join(c['id'] for c in run['cases'])}",
           f"未匹配到客户端记录的引擎请求（外部/热身）：{len(external)} 条", ""]
    if external:
        ext = [f"{time.strftime('%H:%M:%S', time.localtime(r['time']))}"
               f"(prompt={r.get('prompt_tokens')},out={r.get('output_tokens')})"
               for r in external[:10]]
        out.append("外部请求样例：" + ", ".join(ext))
        out.append("")
    out.append(md_table(rows))
    out.append("")
    # 每 case 明细
    for c in run["cases"]:
        js = [j for j in joined if j["case"] == c["id"]]
        out.append(f"\n## {c['id']} — {c['meta']['desc']}")
        out.append("")
        out.append("| tag | ttft | tpot | c_tok/s | e2e | out | prompt | prompt_ms | "
                   "prefill_t/s | reused | read | hit | draft | finish | dt |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for j in js:
            r, s = j["req"], j["srv"] or {}
            out.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                j["tag"], _f(r.get("ttft"), 2), _f(r.get("tpot"), 4),
                _f(r.get("client_tok_s"), 1), _f(r.get("t_end"), 2),
                (r.get("usage") or {}).get("completion_tokens"),
                s.get("prompt_tokens", "-"), _f(s.get("prompt_ms"), 0),
                _f(s.get("prompt_tokens", 0) / max(1e-9, (s.get("prompt_ms") or 1) / 1000), 0) if s else "-",
                s.get("reused", "-"), s.get("prompt_read", "-"), s.get("hit_rate", "-"),
                ("{}/{}".format(s.get("drafts_accepted", 0), s.get("drafts_offered", 0))
                 if s.get("drafts_offered") else "-"),
                r.get("finish_reason"), j["match_dt"]))
        errs = [j for j in js if j["req"].get("error")]
        for e in errs:
            out.append(f"\n> ⚠ {e['tag']}: {e['req']['error'][:200]}")
    return "\n".join(out), joined, external


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--md", default="")
    args = ap.parse_args()
    alldocs = []
    for rd in args.runs:
        for sub in sorted(glob.glob(os.path.join(rd, "*/run.json"))):
            pass
        r = load_run(rd)
        doc, joined, external = report(r)
        alldocs.append(doc)
        with open(Path(rd) / "joined.jsonl", "w") as f:
            for j in joined:
                f.write(json.dumps(j, ensure_ascii=False) + "\n")
        print(doc)
    if args.md:
        Path(args.md).write_text("\n\n".join(alldocs))


if __name__ == "__main__":
    main()
