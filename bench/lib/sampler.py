"""后台采样线程：GPU / 引擎进程 / cgroup / 服务端 /metrics，2Hz 落 JSONL。"""
import json
import os
import re
import subprocess
import threading
import time

import httpx

BASE = "http://127.0.0.1:8080"


def _read(p, default=None):
    try:
        with open(p) as f:
            return f.read()
    except Exception:
        return default


def _kv(path, keys):
    txt = _read(path, "") or ""
    out = {}
    for line in txt.splitlines():
        for k in keys:
            if line.startswith(k + ":"):
                out[k] = line.split(":", 1)[1].strip()
    return out


def _cpu_stat():
    txt = _read("/sys/fs/cgroup/cpu.stat", "") or ""
    return {k: int(v) for k, v in re.findall(r"^(\w+) (\d+)$", txt, re.M)}


def engine_pids():
    """找引擎/视觉进程 pid。"""
    out = {}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                            text=True, timeout=10).stdout
    except Exception:
        return out
    for line in ps.splitlines():
        if "/Strata/engine/strata " in line + " " and "--serve" in line:
            out["engine"] = int(line.split()[0])
        elif "/Strata/engine/strata-vision" in line:
            out["vision"] = int(line.split()[0])
    return out


def gpu_sample():
    try:
        r = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        gpus = []
        for line in r.splitlines():
            idx, used, free, util = [x.strip() for x in line.split(",")]
            gpus.append({"i": int(idx), "used_mib": int(used),
                         "free_mib": int(free), "util": int(util)})
        return gpus
    except Exception:
        return None


class Sampler(threading.Thread):
    def __init__(self, out_path, interval=0.5, key=None):
        super().__init__(daemon=True)
        self.out_path = out_path
        self.interval = interval
        self.key = key or open(os.path.expanduser(
            "~/logs/strata-api-key.txt")).read().strip()
        self.pids = engine_pids()
        self.stop_flag = threading.Event()
        self.seen_metric_reqs = set()
        self.f = open(out_path, "w")

    def _proc_stats(self):
        out = {}
        for name, pid in self.pids.items():
            st = {}
            roll = _read(f"/proc/{pid}/smaps_rollup", "")
            if roll:
                for line in roll.splitlines():
                    for k in ("Rss", "Pss", "Private_Clean", "Private_Dirty"):
                        if line.startswith(k + ":"):
                            st[k.lower() + "_kb"] = int(line.split()[1])
            io = _read(f"/proc/{pid}/io", "")
            for line in (io or "").splitlines():
                k, _, v = line.partition(": ")
                if k in ("read_bytes", "write_bytes", "rchar", "syscr"):
                    st[k] = int(v)
            out[name] = st
        return out

    def sample_once(self):
        rec = {"ts": time.time(),
               "gpu": gpu_sample(),
               "procs": self._proc_stats(),
               "cpu_stat": _cpu_stat(),
               "mem_current": int(_read("/sys/fs/cgroup/memory.current", "0") or 0),
               "loadavg": (_read("/proc/loadavg", "") or "").split()[:3]}
        try:
            m = httpx.get(f"{BASE}/metrics",
                          headers={"Authorization": f"Bearer {self.key}"},
                          timeout=10).json()
            live = m.get("live") or {}
            rec["live"] = {k: live.get(k) for k in (
                "state", "queued", "phase", "prompt_tokens", "prompt_read",
                "prompt_total", "generated", "max_tokens", "elapsed_s",
                "tok_s", "tok_s_mean", "prefill_tok_s_mean")}
            rec["vram_free_mib"] = (m.get("engine") or {}).get("vram_free_mib")
            new = []
            for rr in (m.get("requests") or []):
                key = rr.get("time")
                if key is not None and key not in self.seen_metric_reqs:
                    self.seen_metric_reqs.add(key)
                    new.append(rr)
            if new:
                rec["new_metric_reqs"] = new
        except Exception as e:
            rec["metrics_error"] = repr(e)
        return rec

    def run(self):
        while not self.stop_flag.is_set():
            t0 = time.time()
            try:
                self.f.write(json.dumps(self.sample_once()) + "\n")
                self.f.flush()
            except Exception:
                pass
            self.stop_flag.wait(max(0.05, self.interval - (time.time() - t0)))

    def stop(self):
        self.stop_flag.set()
        self.join(timeout=5)
        self.f.close()
