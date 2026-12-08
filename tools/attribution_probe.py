#!/usr/bin/env python3
"""attribution_probe.py — decode concurrency attribution without restarting anything.

Fires N-stream greedy probes at lane B (8092, the bench channel) and samples every 100 ms:
  * per-thread CPU deltas of the engine process (main thread tid==pid vs the rest)
  * fresh step-stats-b window records aligned to the same intervals

Reports, per scenario: what fraction of decode wall time the pool workers were busy
(CPU expert leg) vs main-thread spin only (GPU/doorbell leg), restricted to intervals
that contain probe windows.
"""
import argparse
import glob
import json
import os
import subprocess
import threading
import time
import urllib.request

PROF = json.load(open("/home/cloud/deploy/engines/profiles/ssebed/strata-b.json"))
PORT = PROF["port"]
KEY = PROF["api_key"]
STATS = PROF["env"].get("STRATA_STEP_STATS", "/home/cloud/logs/step-stats-b.jsonl")
TOPICS = ["讲讲注意力机制的历史", "介绍操作系统内存管理", "为什么天空是蓝色的", "解释量子隧穿效应"]


def read_threads(pid):
    out = {}
    for d in glob.glob(f"/proc/{pid}/task/[0-9]*/stat"):
        try:
            with open(d) as f:
                parts = f.read().split()
            tid = int(parts[0])
            out[tid] = int(parts[13]) + int(parts[14])  # utime+stime ticks
        except (OSError, IndexError, ValueError):
            pass
    return out


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = pid
        self.stop_flag = threading.Event()
        self.rows = []  # dict per interval
        self.hz = os.sysconf("SC_CLK_TCK")

    def run(self):
        prev = read_threads(self.pid)
        stats_f = open(STATS, "rb")
        stats_f.seek(0, os.SEEK_END)
        tprev = time.time()
        while not self.stop_flag.is_set():
            time.sleep(0.1)
            now = time.time()
            cur = read_threads(self.pid)
            dt = now - tprev
            tprev = now
            main_d = cur.get(self.pid, 0) - prev.get(self.pid, 0)
            other_d = sum((cur[t] - prev.get(t, cur[t])) for t in cur if t != self.pid)
            busy_o = 0
            for t in cur:
                if t == self.pid:
                    continue
                d = (cur[t] - prev.get(t, cur[t])) / (dt * self.hz)
                if d > 0.7:
                    busy_o += 1
            # windows landed in this interval
            wins = []
            line = stats_f.readline()
            while line:
                s = line.decode("utf-8", "replace")
                i = s.find('{"t"')
                if i >= 0:
                    try:
                        r = json.loads(s[i:])
                        if r.get("kind") in ("chain", "batch"):
                            wins.append(r)
                    except Exception:
                        pass
                line = stats_f.readline()
            self.rows.append({"t": now, "dt": dt, "main": main_d / (dt * self.hz),
                              "other": other_d / (dt * self.hz), "busy": busy_o, "wins": wins})
            prev = cur
        stats_f.close()


def fire(topic, seed, n):
    body = json.dumps({"model": "qwen3.8-flash-next-iq3xxs",
                       "messages": [{"role": "user", "content": topic + f"（编号 {seed}，请从编号说起）"}],
                       "max_tokens": n, "temperature": 0, "seed": seed}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                                 headers={"Authorization": "Bearer " + KEY,
                                          "Content-Type": "application/json"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    wall = time.time() - t0
    u = d.get("usage", {})
    return wall, u.get("completion_tokens", 0), u.get("prompt_tokens", 0)


def report(rows, tag):
    # intervals that contain windows = decode-active
    act = [r for r in rows if r["wins"]]
    if not act:
        print(f"  {tag}: no windows sampled")
        return
    wall = sum(r["dt"] for r in act)
    main_cores = sum(r["main"] * r["dt"] for r in act) / wall
    oth_cores = sum(r["other"] * r["dt"] for r in act) / wall
    busy = sum(r["busy"] * r["dt"] for r in act) / wall
    win_ms = sum(w["step_ms"] for r in act for w in r["wins"])
    n = sum(len(r["wins"]) for r in act)
    shapes = {}
    for r in act:
        for w in r["wins"]:
            k = (w["kind"], w.get("slots"), w.get("rows"))
            sh = shapes.setdefault(k, [0, 0.0])
            sh[0] += 1
            sh[1] += w["step_ms"]
    print(f"  {tag}: active wall {wall:5.2f}s windows {n:4} avg {win_ms / max(n, 1):5.1f} ms "
          f"| Σstep_ms {win_ms / 1000:5.2f}s ({100 * win_ms / 1000 / wall:4.0f}% of wall)")
    print(f"        CPU: main {main_cores:4.2f} cores, workers {oth_cores:4.2f} cores "
          f"(~{busy:3.1f} threads >70%) → workers/Σstep = {oth_cores * wall / max(win_ms / 1000, 0.001):4.2f}")
    for (k, sl, rw), (c, ms) in sorted(shapes.items(), key=lambda x: -x[1][0])[:6]:
        print(f"          {k:5} slots={sl} rows={rw:2} n={c:4} avg {ms / c:5.1f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=250)
    ap.add_argument("--gap", type=float, default=8.0)
    a = ap.parse_args()
    pid = None
    out = subprocess.run(["pgrep", "-f", "strata --serve"], capture_output=True, text=True)
    for c in out.stdout.split():
        env = open(f"/proc/{c}/environ", "rb").read().decode("utf-8", "replace")
        if "step-stats-b" in env:
            pid = int(c)
    print("lane B engine pid:", pid)
    for name, ns in [("单流", 1), ("双流", 2), ("四流", 4)]:
        print(f"\n=== {name} (streams={ns}, tokens={a.tokens}) ===")
        s = Sampler(pid)
        s.start()
        time.sleep(2.0)  # baseline before firing (idle-ish)
        pre = list(s.rows)
        s.rows.clear()
        ths, res = [], []

        def go(i):
            try:
                res.append(fire(TOPICS[i % len(TOPICS)], 8100 + i * 37 + int(time.time()) % 97, a.tokens))
            except Exception as e:
                print("  ERR", e)
        t0 = time.time()
        for i in range(ns):
            t = threading.Thread(target=go, args=(i,))
            t.start()
            ths.append(t)
            time.sleep(0.15)
        for t in ths:
            t.join()
        wall = time.time() - t0
        time.sleep(0.5)
        s.stop_flag.set()
        s.join()
        report(s.rows, "during")
        toks = sum(r[1] for r in res)
        print(f"  probe: wall {wall:5.1f}s tokens {toks} aggregate {toks / wall:5.1f} tok/s "
              f"per-stream {[f'{r[1] / r[0]:.1f}' for r in res]}")
        time.sleep(a.gap)


if __name__ == "__main__":
    main()
