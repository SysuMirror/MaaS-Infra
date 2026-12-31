"""High-resolution telemetry ring buffer, infer.db 24h/7d analytics, storage audit, and alert engine."""
from __future__ import annotations

import collections
import glob
import json
import os
import resource
import shutil
import sqlite3
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

HOME = Path("/home/cloud")
ACTIVE_A_ENV = HOME / "deploy" / "engines" / "active-a.env"
DEFAULT_LLM_PROFILE = HOME / "maas" / "llm" / "profiles" / "qwen4-uncensored.json"


def get_active_llm_profile() -> Path:
    try:
        if ACTIVE_A_ENV.exists():
            for line in ACTIVE_A_ENV.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "CONFIG":
                    cand = Path(v.strip().strip('"').strip("'"))
                    if cand.exists():
                        return cand
    except Exception:
        pass
    return DEFAULT_LLM_PROFILE


def get_active_llm_log() -> Path:
    prof = get_active_llm_profile()
    try:
        lp = json.loads(prof.read_text(encoding="utf-8")).get("log")
        if lp:
            return Path(str(lp))
    except Exception:
        pass
    return HOME / "data" / "strata" / "models" / "Qwen4-35B-A3B-unc" / "logs" / "qwen4-uncensored.log"


LLM_PROFILE = get_active_llm_profile()
INFER_DB = HOME / "logs" / "infer.db"
ALERT_RULES_FILE = HOME / "deploy" / "infra-alert-rules.json"

DEFAULT_THRESHOLDS: dict[str, float] = {
    "gpu_vram_warn_pct": 92.0,
    "gpu_vram_crit_pct": 97.0,
    "gpu_temp_warn_c": 75.0,
    "gpu_temp_crit_c": 84.0,
    "ram_warn_pct": 80.0,
    "ram_crit_pct": 90.0,
    "fd_warn_pct": 70.0,
    "conn_warn_pct": 80.0,
    "kv_warn_pct": 80.0,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _read_llm_api_key() -> str:
    try:
        return str(json.loads(get_active_llm_profile().read_text(encoding="utf-8")).get("api_key") or "")
    except Exception:
        return ""


def query_nvidia_extended() -> list[dict[str, Any]]:
    """Query 13 real hardware metrics per GPU from nvidia-smi."""
    try:
        p = subprocess.run([
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu,utilization.memory,"
            "temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,fan.speed,pstate,"
            "pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader,nounits",
        ], capture_output=True, text=True, timeout=6.0)
        if p.returncode != 0 or not p.stdout.strip():
            return []
    except Exception:
        return []

    def _f(v: str) -> float | None:
        try:
            return round(float(v), 1)
        except Exception:
            return None

    def _i(v: str) -> int | None:
        try:
            return int(float(v))
        except Exception:
            return None

    gpus: list[dict[str, Any]] = []
    by_uuid: dict[str, dict[str, Any]] = {}
    for line in p.stdout.strip().splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 14:
            continue
        used = _i(cols[3]) or 0
        total = _i(cols[4]) or 1
        g = {
            "index": int(cols[0]),
            "name": cols[1],
            "uuid": cols[2],
            "mem_used_mib": used,
            "mem_total_mib": total,
            "mem_free_mib": max(0, total - used),
            "mem_pct": round(used * 100.0 / max(1, total), 1),
            "util_pct": _f(cols[5]) or 0.0,
            "mem_util_pct": _f(cols[6]) or 0.0,
            "temp_c": _f(cols[7]),
            "power_w": _f(cols[8]),
            "power_limit_w": _f(cols[9]),
            "clock_sm_mhz": _i(cols[10]),
            "clock_mem_mhz": _i(cols[11]),
            "fan_pct": _i(cols[12]),
            "pstate": cols[13],
            "pcie_gen": _i(cols[14]) if len(cols) > 14 else None,
            "pcie_width": _i(cols[15]) if len(cols) > 15 else None,
            "processes": [],
        }
        gpus.append(g)
        by_uuid[g["uuid"]] = g

    try:
        p2 = subprocess.run([
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ], capture_output=True, text=True, timeout=5.0)
        if p2.returncode == 0 and p2.stdout.strip():
            for line in p2.stdout.strip().splitlines():
                cols = [c.strip() for c in line.split(",")]
                if len(cols) >= 4 and cols[0] in by_uuid:
                    pid_s = cols[1]
                    raw_name = cols[2]
                    scope = "neighbor"
                    cmd_short = raw_name
                    try:
                        cmd_p = Path(f"/proc/{pid_s}/cmdline")
                        if cmd_p.exists():
                            scope = "local"
                            parts = [x for x in cmd_p.read_bytes().decode("utf-8", "ignore").split(chr(0)) if x]
                            if parts:
                                base = Path(parts[0]).name
                                cmd_short = (base + " " + " ".join(parts[1:3]))[:72]
                    except Exception:
                        pass
                    if raw_name == "[Not Found]" and scope == "neighbor":
                        cmd_short = "邻 Pod / 宿主机进程"
                    by_uuid[cols[0]]["processes"].append({
                        "pid": pid_s,
                        "name": cmd_short,
                        "raw_name": raw_name,
                        "scope": scope,
                        "mem_mib": _i(cols[3]) or 0,
                    })
    except Exception:
        pass
    return gpus


def fetch_strata_status(timeout: float = 1.5) -> dict[str, Any]:
    """Authenticated GET http://127.0.0.1:8093/v1/status."""
    key = _read_llm_api_key()
    hdrs = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        req = urllib.request.Request("http://127.0.0.1:8093/v1/status", headers=hdrs, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
            if isinstance(data, dict):
                return {"reachable": True, **data}
    except Exception as e:
        return {"reachable": False, "error": str(e)}
    return {"reachable": False}


def read_process_fds() -> dict[str, int]:
    try:
        open_fds = len(os.listdir("/proc/self/fd"))
    except Exception:
        open_fds = 0
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except Exception:
        soft, hard = 1024, 1024
    return {
        "open": open_fds,
        "soft": int(soft),
        "hard": int(hard),
        "pct": round(open_fds * 100.0 / max(1, soft), 1),
    }


def read_cgroup_ram() -> dict[str, Any]:
    try:
        cur_p = Path("/sys/fs/cgroup/memory.current")
        max_p = Path("/sys/fs/cgroup/memory.max")
        if cur_p.exists() and max_p.exists():
            used = int(cur_p.read_text().strip())
            raw_max = max_p.read_text().strip()
            total = int(raw_max) if raw_max.isdigit() else None
            if total and total > 0:
                return {
                    "used_gib": round(used / (1024**3), 2),
                    "total_gib": round(total / (1024**3), 2),
                    "pct": round(used * 100.0 / total, 1),
                    "source": "cgroup-v2",
                }
    except Exception:
        pass
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1]) * 1024
        tot = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", 0)
        used = max(0, tot - avail)
        if tot > 0:
            return {
                "used_gib": round(used / (1024**3), 2),
                "total_gib": round(tot / (1024**3), 2),
                "pct": round(used * 100.0 / tot, 1),
                "source": "proc-meminfo",
            }
    except Exception:
        pass
    return {"used_gib": 0.0, "total_gib": 0.0, "pct": 0.0, "source": "unknown"}


class TelemetryStore:
    """Maintains a 3s live ring buffer (120 samples = 6 min) + cached 24h/7d infer.db analytics + alert rules."""

    def __init__(self, max_points: int = 120, interval_s: float = 3.0):
        self._lock = threading.Lock()
        self._points: collections.deque[dict[str, Any]] = collections.deque(maxlen=max_points)
        self._interval_s = interval_s
        self._gw_snapshot_fn: Callable[[], dict[str, Any]] | None = None
        self._started = False
        self._prev_cpu: tuple[int, int] | None = None
        self._prev_net: tuple[float, int, int] | None = None
        self._prev_reqs: tuple[float, int] | None = None
        self._analytics_cache: tuple[float, dict[str, Any]] = (0.0, {})
        self._storage_cache: tuple[float, dict[str, Any]] = (0.0, {})
        self._vram_breakdown_cache: tuple[float, dict[int, list[dict[str, Any]]]] = (0.0, {})
        self._last_gpus: list[dict[str, Any]] = []
        self._last_llm: dict[str, Any] = {"reachable": False}

    def attach_gateway(self, gw_snapshot_fn: Callable[[], dict[str, Any]] | None) -> None:
        if gw_snapshot_fn is not None:
            self._gw_snapshot_fn = gw_snapshot_fn
        if not self._started:
            self._started = True
            t = threading.Thread(target=self._loop, name="infra-telemetry", daemon=True)
            t.start()

    def _read_cpu_pct(self) -> float:
        try:
            line = Path("/proc/stat").read_text().splitlines()[0]
            nums = [int(x) for x in line.split()[1:9]]
            idle = nums[3] + nums[4]
            total = sum(nums)
            if self._prev_cpu is None:
                self._prev_cpu = (idle, total)
                return 0.0
            d_idle = idle - self._prev_cpu[0]
            d_total = total - self._prev_cpu[1]
            self._prev_cpu = (idle, total)
            if d_total <= 0:
                return 0.0
            return round(max(0.0, min(100.0, (1.0 - d_idle / d_total) * 100.0)), 1)
        except Exception:
            return 0.0

    def sample_once(self) -> dict[str, Any]:
        now = time.time()
        gpus = query_nvidia_extended()
        llm = fetch_strata_status(timeout=1.5)
        ram = read_cgroup_ram()
        fds = read_process_fds()
        cpu_pct = self._read_cpu_pct()
        net_rx_kbps, net_tx_kbps = self._read_net_kbps(now)

        gw = {}
        if self._gw_snapshot_fn:
            try:
                gw = self._gw_snapshot_fn() or {}
            except Exception:
                gw = {}

        reqs_total = int((gw.get("counters") or {}).get("requests") or 0)
        rps = 0.0
        if self._prev_reqs is not None and now > self._prev_reqs[0]:
            dt = now - self._prev_reqs[0]
            dr = max(0, reqs_total - self._prev_reqs[1])
            rps = round(dr / dt, 2)
        self._prev_reqs = (now, reqs_total)

        conc = llm.get("concurrency") or {}
        lt = llm.get("last_timings") or {}
        act = llm.get("activity") or {}
        draft_n = int(lt.get("draft_n") or 0)
        draft_acc = int(lt.get("draft_n_accepted") or 0)
        mtp_pct = round(draft_acc * 100.0 / draft_n, 1) if draft_n > 0 else None

        kv_bud = int(conc.get("kv_budget_tokens") or 2880000)
        kv_in = int(conc.get("kv_inflight_tokens") or 0)
        pt = {
            "ts": round(now, 1),
            "label": datetime.fromtimestamp(now).strftime("%H:%M:%S"),
            "cpu_pct": cpu_pct,
            "net_rx_kbps": net_rx_kbps,
            "net_tx_kbps": net_tx_kbps,
            "ram_gib": ram["used_gib"],
            "ram_pct": ram["pct"],
            "fd_open": fds["open"],
            "fd_pct": fds["pct"],
            "gw_rps": rps,
            "gw_active_conns": int((gw.get("connections") or {}).get("active") or 0),
            "llm_inflight": int(act.get("in_flight") or 0),
            "llm_waiting": int(conc.get("waiting") or 0),
            "kv_inflight": kv_in,
            "kv_pct": round(kv_in * 100.0 / max(1, kv_bud), 1),
            "kv_queued": int(conc.get("kv_queued") or 0),
            "decode_tok_s": round(float(lt.get("predicted_per_second") or 0.0), 1),
            "prompt_tok_s": round(float(lt.get("prompt_per_second") or 0.0), 1),
            "mtp_accept_pct": mtp_pct,
            "gpus": [
                {
                    "i": g["index"],
                    "u": g["util_pct"],
                    "mu": g["mem_util_pct"],
                    "m": g["mem_used_mib"],
                    "mp": g["mem_pct"],
                    "t": g["temp_c"],
                    "w": g["power_w"],
                }
                for g in gpus
            ],
        }
        with self._lock:
            self._points.append(pt)
            if gpus:
                self._last_gpus = gpus
            self._last_llm = llm
        return pt

    def _loop(self) -> None:
        while True:
            try:
                self.sample_once()
            except Exception:
                pass
            time.sleep(self._interval_s)

    def get_series(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self._points:
                pass
            else:
                return list(self._points)
        self.sample_once()
        with self._lock:
            return list(self._points)

    def get_latest_hardware(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        with self._lock:
            if self._last_gpus:
                return list(self._last_gpus), dict(self._last_llm)
        self.sample_once()
        with self._lock:
            return list(self._last_gpus), dict(self._last_llm)

    def get_recent_infer(self, limit: int = 25) -> list[dict[str, Any]]:
        """Read latest exact completed inference records from infer.db (survives gateway restarts)."""
        if not INFER_DB.exists():
            return []
        try:
            conn = sqlite3.connect(f"file:{INFER_DB}?mode=ro", uri=True, timeout=2.0)
            rows = conn.execute(
                """SELECT id, ts, iso, path, model, http_status, state,
                          prompt_tokens, cached_tokens, completion_tokens,
                          ttft_ms, total_ms, decode_tok_s, error
                   FROM infer ORDER BY ts DESC LIMIT ?""",
                (max(1, min(100, int(limit))),),
            ).fetchall()
            conn.close()
            out = []
            for r in rows:
                out.append({
                    "id": r[0],
                    "ts": r[1],
                    "iso": r[2],
                    "path": r[3],
                    "model": r[4] or "-",
                    "status": r[5],
                    "state": r[6] or "done",
                    "prompt_tokens": int(r[7] or 0),
                    "cached_tokens": int(r[8] or 0),
                    "completion_tokens": int(r[9] or 0),
                    "ttft_ms": round(float(r[10]), 1) if r[10] is not None else None,
                    "total_ms": round(float(r[11]), 1) if r[11] is not None else None,
                    "decode_tok_s": round(float(r[12]), 1) if r[12] is not None else None,
                    "error": r[13],
                })
            return out
        except Exception:
            return []

    def get_live_vram_breakdown(self) -> dict[int, list[dict[str, Any]]]:
        """Parse exact latest startup VRAM component breakdown from qwen4-iq3-2gpu.log (cached 30s)."""
        now = time.time()
        if now - self._vram_breakdown_cache[0] < 30.0 and self._vram_breakdown_cache[1]:
            return self._vram_breakdown_cache[1]
        log_path = get_active_llm_log()
        if not log_path.exists():
            return {}
        try:
            sz = log_path.stat().st_size
            read_b = min(sz, 1024 * 1024)
            with open(log_path, "rb") as f:
                if sz > read_b:
                    f.seek(sz - read_b)
                text = f.read(read_b).decode("utf-8", errors="replace")
            marker = "strata generate: layer split across 2 GPUs:"
            idx = text.rfind(marker)
            if idx < 0:
                return {}
            block = text[idx:idx + 16000]
            import re
            def _m(pat, default=0.0):
                m = re.search(pat, block)
                return float(m.group(1)) if m else default
            exp0_n = int(_m(r"expert cache (\d+) slots,\s*[0-9.]+ GiB of VRAM", 5120))
            exp0 = _m(r"expert cache \d+ slots,\s*([0-9.]+) GiB of VRAM")
            exp1_n = int(_m(r"CUDA1 runs layers [^,]+, expert cache (\d+) slots", 5120))
            exp1 = _m(r"CUDA1 runs layers [^,]+, expert cache \d+ slots \(([0-9.]+) GiB\)")
            slot0 = _m(r"--batch \d+: the slot sessions take ([0-9.]+) GiB")
            pb0 = _m(r"CUDA0 keeps its own prompt buffers \(([0-9.]+) GiB")
            pb1 = _m(r"CUDA1 keeps its own prompt buffers \(([0-9.]+) GiB")
            own_pf = "the prompt path allocates its own buffers" in block
            if own_pf and pb0 <= 0:
                pb0 = 1.05
            if own_pf and pb1 <= 0:
                pb1 = 1.05
            df2_head = _m(r"strata dflash2: \d+-token draft head \(([0-9.]+) MiB\)")
            df2_mib = _m(r"strata dflash2: .*?drafter ([0-9.]+) MiB of VRAM")
            mtp_mib = _m(r"strata mtp: draft layer loaded,\s*([0-9.]+) MiB")
            head_mib = _m(r"strata mtp: draft head over \d+ tokens \(([0-9.]+) MiB\)")
            if df2_mib > 0:
                draft_label = "DFlash2 草稿+Head"
                draft_gib = round((df2_mib + df2_head) / 1024.0, 2)
            else:
                draft_label = "MTP 草稿层+Head"
                draft_gib = round((mtp_mib + head_mib) / 1024.0, 2)
            res: dict[int, list[dict[str, Any]]] = {}
            if exp0 > 0:
                res[0] = [
                    {"label": f"路由专家 ({exp0_n:,})", "gib": round(exp0, 2), "color": "#1a7cf8"},
                    {"label": "8槽 KV 缓存", "gib": round(slot0, 2), "color": "#0e9f6e"},
                    {"label": "Prefill 缓冲", "gib": round(pb0, 2), "color": "#7c3aed"},
                ]
            if exp1 > 0:
                res[1] = [
                    {"label": f"路由专家 ({exp1_n:,})", "gib": round(exp1, 2), "color": "#1a7cf8"},
                    {"label": "8槽 KV 缓存", "gib": round(slot0, 2), "color": "#0e9f6e"},
                    {"label": draft_label, "gib": draft_gib, "color": "#e0283f"},
                    {"label": "Prefill 缓冲", "gib": round(pb1, 2), "color": "#7c3aed"},
                ]
            self._vram_breakdown_cache = (now, res)
            return res
        except Exception:
            return {}

    def get_analytics_24h(self) -> dict[str, Any]:
        now = time.time()
        if now - self._analytics_cache[0] < 30.0 and self._analytics_cache[1]:
            return self._analytics_cache[1]
        if not INFER_DB.exists():
            return {"available": False}
        try:
            conn = sqlite3.connect(f"file:{INFER_DB}?mode=ro", uri=True, timeout=2.0)
            cut24 = now - 86400
            cut7d = now - 7 * 86400
            tot = conn.execute(
                """SELECT COUNT(*),
                          SUM(CASE WHEN http_status >= 200 AND http_status < 300 THEN 1 ELSE 0 END),
                          SUM(CASE WHEN http_status >= 400 OR error IS NOT NULL THEN 1 ELSE 0 END),
                          SUM(COALESCE(prompt_tokens, 0)),
                          SUM(MIN(COALESCE(cached_tokens, 0), COALESCE(prompt_tokens, 0))),
                          SUM(COALESCE(completion_tokens, 0)),
                          AVG(CASE WHEN ttft_ms > 0 AND ttft_ms < 600000 THEN ttft_ms END),
                          AVG(CASE WHEN decode_tok_s > 0 AND decode_tok_s < 2000 THEN decode_tok_s END)
                   FROM infer WHERE ts >= ?""",
                (cut24,),
            ).fetchone()
            all_total = conn.execute("SELECT COUNT(*) FROM infer").fetchone()[0]

            h_rows = conn.execute(
                """SELECT CAST((ts - ?) / 3600 AS INT) AS h,
                          COUNT(*),
                          SUM(COALESCE(prompt_tokens,0)+COALESCE(completion_tokens,0)),
                          AVG(CASE WHEN ttft_ms > 0 AND ttft_ms < 600000 THEN ttft_ms END),
                          AVG(CASE WHEN decode_tok_s > 0 AND decode_tok_s < 2000 THEN decode_tok_s END),
                          SUM(CASE WHEN http_status >= 400 OR error IS NOT NULL THEN 1 ELSE 0 END)
                   FROM infer WHERE ts >= ?
                   GROUP BY h ORDER BY h""",
                (cut24, cut24),
            ).fetchall()
            h_map = {int(r[0]): r for r in h_rows if r[0] is not None}
            hourly = []
            for h in range(24):
                r = h_map.get(h)
                ts_h = cut24 + (h + 0.5) * 3600
                hourly.append({
                    "hour": datetime.fromtimestamp(ts_h).strftime("%H:00"),
                    "requests": int(r[1]) if r else 0,
                    "tokens": int(r[2] or 0) if r else 0,
                    "avg_ttft_ms": round(float(r[3]), 1) if (r and r[3] is not None) else 0.0,
                    "avg_tok_s": round(float(r[4]), 1) if (r and r[4] is not None) else 0.0,
                    "errors": int(r[5] or 0) if r else 0,
                })

            models = conn.execute(
                """SELECT COALESCE(model, 'unknown'), COUNT(*),
                          SUM(COALESCE(prompt_tokens,0)+COALESCE(completion_tokens,0)),
                          AVG(CASE WHEN decode_tok_s > 0 AND decode_tok_s < 2000 THEN decode_tok_s END)
                   FROM infer WHERE ts >= ?
                   GROUP BY model ORDER BY COUNT(*) DESC LIMIT 8""",
                (cut24,),
            ).fetchall()

            daily_rows = conn.execute(
                """SELECT substr(iso, 1, 10) AS d, COUNT(*),
                          SUM(COALESCE(prompt_tokens,0)+COALESCE(completion_tokens,0)),
                          SUM(CASE WHEN http_status >= 400 OR error IS NOT NULL THEN 1 ELSE 0 END)
                   FROM infer WHERE ts >= ? AND iso IS NOT NULL
                   GROUP BY d ORDER BY d DESC LIMIT 7""",
                (cut7d,),
            ).fetchall()
            conn.close()

            reqs = int(tot[0] or 0)
            ok_cnt = int(tot[1] or 0)
            err_cnt = int(tot[2] or 0)
            ptok = int(tot[3] or 0)
            ctok = int(tot[4] or 0)
            gtok = int(tot[5] or 0)
            res = {
                "available": True,
                "all_time_requests": int(all_total),
                "last_24h": {
                    "requests": reqs,
                    "ok": ok_cnt,
                    "errors": err_cnt,
                    "success_rate_pct": round(ok_cnt * 100.0 / reqs, 2) if reqs > 0 else 100.0,
                    "prompt_tokens": ptok,
                    "cached_tokens": ctok,
                    "prefix_hit_pct": round(min(100.0, ctok * 100.0 / ptok), 1) if ptok > 0 else 0.0,
                    "completion_tokens": gtok,
                    "total_tokens": ptok + gtok,
                    "avg_ttft_ms": round(float(tot[6]), 1) if tot[6] is not None else 0.0,
                    "avg_decode_tok_s": round(float(tot[7]), 1) if tot[7] is not None else 0.0,
                },
                "hourly": hourly,
                "models": [
                    {
                        "model": m[0],
                        "requests": int(m[1]),
                        "tokens": int(m[2] or 0),
                        "avg_tok_s": round(float(m[3]), 1) if m[3] is not None else 0.0,
                    }
                    for m in models
                ],
                "daily_7d": [
                    {"date": d[0], "requests": int(d[1]), "tokens": int(d[2] or 0), "errors": int(d[3] or 0)}
                    for d in reversed(daily_rows)
                ],
            }
            self._analytics_cache = (now, res)
            return res
        except Exception as e:
            return {"available": False, "error": str(e)}

    def get_storage_breakdown(self, force: bool = False) -> dict[str, Any]:
        now = time.time()
        if not force and now - self._storage_cache[0] < 60.0 and self._storage_cache[1]:
            return self._storage_cache[1]

        targets = [
            ("archive", HOME / "archive", "历史归档与快照"),
            ("data", HOME / "data", "模型权重与打包数据"),
            ("logs", HOME / "logs", "推理数据库、日志与压测"),
            ("workspaces", HOME / "workspaces", "用户在线工作空间"),
            ("backups", HOME / "deploy" / "backups", "配置与切版备份"),
        ]
        items = []
        for key, path, desc in targets:
            mb = 0.0
            if path.exists():
                try:
                    p = subprocess.run(["du", "-sm", str(path)], capture_output=True, text=True, timeout=8.0)
                    if p.returncode == 0 and p.stdout.strip():
                        mb = float(p.stdout.strip().split()[0])
                except Exception:
                    pass
            items.append({"key": key, "path": str(path), "desc": desc, "size_mb": round(mb, 1)})

        # Inspect /tmp/strata-vision-* directories
        v_dirs = sorted(glob.glob("/tmp/strata-vision-*"))
        empty_dirs = []
        active_files = 0
        active_bytes = 0
        for d in v_dirs:
            try:
                entries = list(os.scandir(d))
                if not entries:
                    empty_dirs.append(d)
                else:
                    for e in entries:
                        if e.is_file():
                            active_files += 1
                            active_bytes += e.stat().st_size
            except Exception:
                pass

        du_home = shutil.disk_usage(HOME)
        du_tmp = shutil.disk_usage("/tmp")
        res = {
            "ts": _now_iso(),
            "home_disk": {
                "used_gib": round(du_home.used / (1024**3), 1),
                "total_gib": round(du_home.total / (1024**3), 1),
                "free_gib": round(du_home.free / (1024**3), 1),
                "pct": round(du_home.used * 100.0 / max(1, du_home.total), 1),
            },
            "tmp_disk": {
                "used_gib": round(du_tmp.used / (1024**3), 1),
                "total_gib": round(du_tmp.total / (1024**3), 1),
                "free_gib": round(du_tmp.free / (1024**3), 1),
                "pct": round(du_tmp.used * 100.0 / max(1, du_tmp.total), 1),
            },
            "directories": items,
            "vision_tmp": {
                "total_dirs": len(v_dirs),
                "stale_empty_dirs": len(empty_dirs),
                "cache_files": active_files,
                "cache_mb": round(active_bytes / 1048576, 1),
            },
        }
        self._storage_cache = (now, res)
        return res

    # --- Alert Rules ---
    def get_thresholds(self) -> dict[str, float]:
        th = dict(DEFAULT_THRESHOLDS)
        if ALERT_RULES_FILE.exists():
            try:
                raw = json.loads(ALERT_RULES_FILE.read_text(encoding="utf-8"))
                for k, v in raw.items():
                    if k in th:
                        th[k] = float(v)
            except Exception:
                pass
        return th

    def save_thresholds(self, updates: dict[str, Any]) -> dict[str, float]:
        th = self.get_thresholds()
        for k, v in updates.items():
            if k not in DEFAULT_THRESHOLDS:
                raise ValueError(f"Unknown alert threshold key: {k}")
            fv = float(v)
            if fv < 0 or fv > 1000:
                raise ValueError(f"Invalid value {fv} for {k}")
            th[k] = fv
        ALERT_RULES_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = ALERT_RULES_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(th, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, ALERT_RULES_FILE)
        return th

    def evaluate_alerts(self, overview: dict[str, Any]) -> dict[str, Any]:
        th = self.get_thresholds()
        alerts: list[dict[str, Any]] = []
        rules: list[dict[str, Any]] = []

        def _check(code: str, name: str, cur_str: str, th_str: str, sev: str, detail: str, tab: str):
            rules.append({"code": code, "name": name, "current": cur_str, "threshold": th_str, "state": sev, "tab": tab})
            if sev in ("warn", "critical"):
                alerts.append({"code": code, "severity": sev, "title": name, "detail": detail, "tab": tab})

        # 1. LLM health
        llm_sv = (overview.get("services") or {}).get("llm") or {}
        llm_ok = bool(llm_sv.get("healthy"))
        _check("llm_health", "主 LLM 服务健康", "HEALTHY" if llm_ok else str(llm_sv.get("state", "DOWN")),
               "HEALTHY", "ok" if llm_ok else "critical",
               "strata-a (:8093) 探活未通过", "gov")

        # 2. GPU VRAM & Temp
        gpus = overview.get("gpus") or []
        max_vram = max((g.get("mem_pct", 0) for g in gpus), default=0)
        max_temp = max((g.get("temp_c") or 0 for g in gpus), default=0)
        v_sev = "critical" if max_vram >= th["gpu_vram_crit_pct"] else ("warn" if max_vram >= th["gpu_vram_warn_pct"] else "ok")
        _check("gpu_vram", "GPU 最高显存水位", f"{max_vram}%", f"warn>{th['gpu_vram_warn_pct']}% / crit>{th['gpu_vram_crit_pct']}%",
               v_sev, f"最高单卡显存已用 {max_vram}%", "gpu")
        t_sev = "critical" if max_temp >= th["gpu_temp_crit_c"] else ("warn" if max_temp >= th["gpu_temp_warn_c"] else "ok")
        _check("gpu_temp", "GPU 最高核心温度", f"{max_temp}°C", f"warn>{th['gpu_temp_warn_c']}°C",
               t_sev, f"最高单卡温度 {max_temp}°C", "gpu")

        # 3. Host RAM
        ram = (overview.get("host") or {}).get("ram") or {}
        ram_pct = float(ram.get("pct") or 0)
        r_sev = "critical" if ram_pct >= th["ram_crit_pct"] else ("warn" if ram_pct >= th["ram_warn_pct"] else "ok")
        _check("host_ram", "容器内存水位 (cgroup)", f"{ram_pct}% ({ram.get('used_gib','-')} GiB)",
               f"warn>{th['ram_warn_pct']}% / crit>{th['ram_crit_pct']}%",
               r_sev, f"容器内存已用 {ram.get('used_gib')}/{ram.get('total_gib')} GiB ({ram_pct}%)", "overview")

        # 4. Gateway FDs & Connections
        fds = (overview.get("host") or {}).get("fds") or {}
        fd_pct = float(fds.get("pct") or 0)
        _check("gateway_fd", "网关进程 FD 水位", f"{fds.get('open',0)}/{fds.get('soft',1024)} ({fd_pct}%)",
               f"warn>{th['fd_warn_pct']}%", "warn" if fd_pct >= th["fd_warn_pct"] else "ok",
               f"网关打开文件描述符占比 {fd_pct}%", "cluster")

        conn = (overview.get("gateway") or {}).get("connections") or {}
        c_act = int(conn.get("active") or 0)
        c_max = int(conn.get("max") or 256)
        c_pct = round(c_act * 100.0 / max(1, c_max), 1)
        _check("gateway_conn", "网关活跃连接占比", f"{c_act}/{c_max} ({c_pct}%)",
               f"warn>{th['conn_warn_pct']}%", "warn" if c_pct >= th["conn_warn_pct"] else "ok",
               f"活跃 TCP 连接 {c_act}/{c_max}", "cluster")

        # 5. KV Quota & Queue
        conc = (overview.get("llm_live") or {}).get("concurrency") or {}
        kv_in = int(conc.get("kv_inflight_tokens") or 0)
        kv_bud = int(conc.get("kv_budget_tokens") or 2880000)
        kv_q = int(conc.get("kv_queued") or 0)
        kv_pct = round(kv_in * 100.0 / max(1, kv_bud), 1)
        kv_sev = "warn" if (kv_pct >= th["kv_warn_pct"] or kv_q > 0) else "ok"
        _check("kv_quota", "Host KV 池配额与排队", f"{kv_pct}% · 排队 {kv_q}",
               f"warn>{th['kv_warn_pct']}% 或排队>0", kv_sev,
               f"KV 池占用 {kv_pct}%，排队 {kv_q} 个请求", "cluster")

        # 6. External cluster services
        ext = (overview.get("cluster") or {}).get("services") or []
        down = [s for s in ext if not s.get("up")]
        _check("ext_services", "外部与邻居节点在线率", f"{len(ext)-len(down)}/{len(ext)} 在线",
               "全部在线", "warn" if down else "ok",
               "离线节点：" + "、".join(f"{s.get('id')}({s.get('label')})" for s in down) if down else "全部在线",
               "cluster")

        # 7. Maintenance mode notice
        maint = (overview.get("governance") or {}).get("maintenance") or {}
        if maint.get("enabled"):
            alerts.append({
                "code": "maintenance_mode",
                "severity": "warn",
                "title": "维护模式已开启（拦截新推理请求）",
                "detail": maint.get("message") or "系统维护中",
                "tab": "gov",
            })

        return {"thresholds": th, "alerts": alerts, "rules": rules}

    def _read_net_kbps(self, now: float) -> tuple[float, float]:
        try:
            rx = tx = 0
            for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
                if ":" not in line:
                    continue
                iface, rest = line.split(":", 1)
                if iface.strip() == "lo":
                    continue
                cols = rest.split()
                if len(cols) >= 9:
                    rx += int(cols[0])
                    tx += int(cols[8])
            if self._prev_net is None or now <= self._prev_net[0]:
                self._prev_net = (now, rx, tx)
                return 0.0, 0.0
            dt = now - self._prev_net[0]
            drx = max(0, rx - self._prev_net[1])
            dtx = max(0, tx - self._prev_net[2])
            self._prev_net = (now, rx, tx)
            return round(drx / 1024.0 / dt, 1), round(dtx / 1024.0 / dt, 1)
        except Exception:
            return 0.0, 0.0

    def get_infer_analytics(self, range_key: str = "24h") -> dict[str, Any]:
        """Rich latency percentiles, histograms, trends, and breakdowns from infer.db."""
        ranges = {
            "1h": (3600, 300, "%H:%M"),
            "6h": (6 * 3600, 1800, "%H:%M"),
            "24h": (24 * 3600, 3600, "%H:00"),
            "7d": (7 * 86400, 86400, "%m-%d"),
        }
        if range_key not in ranges:
            range_key = "24h"
        span_s, bucket_s, fmt = ranges[range_key]
        now = time.time()
        since = now - span_s

        out: dict[str, Any] = {
            "range": range_key,
            "summary": {},
            "buckets": [],
            "ttft_hist": [],
            "decode_hist": [],
            "by_model": [],
            "by_finish": [],
            "by_status": [],
            "by_mode": [],
            "by_ua": [],
        }
        if not INFER_DB.exists():
            return out

        def _pct(arr: list[float], q: float) -> float | None:
            if not arr:
                return None
            idx = min(len(arr) - 1, max(0, int(round((len(arr) - 1) * q))))
            return round(arr[idx], 1)

        try:
            con = sqlite3.connect(f"file:{INFER_DB}?mode=ro", uri=True, timeout=3.0)
            cur = con.cursor()
            rows = cur.execute(
                """SELECT ts, model, lane_label, state, http_status, mode,
                          prompt_tokens, cached_tokens, completion_tokens,
                          ttft_ms, total_ms, decode_tok_s, finish_reason,
                          reasoning_chars, tool_calls, ua
                   FROM infer WHERE ts >= ? ORDER BY ts ASC""",
                (since,),
            ).fetchall()
            con.close()
        except Exception as e:
            out["error"] = str(e)
            return out

        total = len(rows)
        ok_cnt = err_cnt = rag_cnt = reason_cnt = tool_cnt = 0
        ptok_sum = ctok_sum = cmp_sum = 0
        ttfts: list[float] = []
        totals: list[float] = []
        decs: list[float] = []

        ttft_bins = [
            ("<100ms", 0, 100),
            ("100-300ms", 100, 300),
            ("300-800ms", 300, 800),
            ("0.8-2s", 800, 2000),
            ("2-5s", 2000, 5000),
            (">5s", 5000, 1e12),
        ]
        ttft_counts = [0] * len(ttft_bins)
        dec_bins = [
            ("<30 t/s", 0, 30),
            ("30-60", 30, 60),
            ("60-100", 60, 100),
            ("100-140", 100, 140),
            (">140 t/s", 140, 1e12),
        ]
        dec_counts = [0] * len(dec_bins)

        bmap: dict[int, dict[str, Any]] = {}
        start_b = int(since // bucket_s) * bucket_s
        end_b = int(now // bucket_s) * bucket_s
        cur_b = start_b
        while cur_b <= end_b:
            bmap[cur_b] = {
                "ts": cur_b,
                "label": datetime.fromtimestamp(cur_b).strftime(fmt),
                "requests": 0,
                "tokens": 0,
                "errors": 0,
                "ttft_sum": 0.0,
                "ttft_n": 0,
                "dec_sum": 0.0,
                "dec_n": 0,
            }
            cur_b += bucket_s

        m_stats: dict[str, dict[str, Any]] = {}
        f_stats: dict[str, int] = {}
        s_stats: dict[str, int] = {}
        md_stats: dict[str, int] = {}
        ua_stats: dict[str, int] = {}

        for (ts, model, lane, state, http_s, mode, ptok, ctok, cmp_tok,
             ttft, tot_ms, dec, finish, rchars, tcalls, ua) in rows:
            is_err = (state == "error") or (http_s is not None and int(http_s) >= 400)
            if is_err:
                err_cnt += 1
            else:
                ok_cnt += 1
            if mode and mode != "no_rag":
                rag_cnt += 1
            if (rchars or 0) > 0:
                reason_cnt += 1
            if (tcalls or 0) > 0:
                tool_cnt += 1

            p_i = int(ptok or 0)
            c_i = min(int(ctok or 0), p_i)
            o_i = int(cmp_tok or 0)
            ptok_sum += p_i
            ctok_sum += c_i
            cmp_sum += o_i

            if ttft is not None and ttft >= 0:
                tf = float(ttft)
                ttfts.append(tf)
                for idx, (_, lo, hi) in enumerate(ttft_bins):
                    if lo <= tf < hi:
                        ttft_counts[idx] += 1
                        break
            if tot_ms is not None and tot_ms >= 0:
                totals.append(float(tot_ms))
            if dec is not None and dec > 0:
                df = float(dec)
                decs.append(df)
                for idx, (_, lo, hi) in enumerate(dec_bins):
                    if lo <= df < hi:
                        dec_counts[idx] += 1
                        break

            bk = int(float(ts) // bucket_s) * bucket_s
            if bk in bmap:
                b = bmap[bk]
                b["requests"] += 1
                b["tokens"] += p_i + o_i
                if is_err:
                    b["errors"] += 1
                if ttft is not None and ttft >= 0:
                    b["ttft_sum"] += float(ttft)
                    b["ttft_n"] += 1
                if dec is not None and dec > 0:
                    b["dec_sum"] += float(dec)
                    b["dec_n"] += 1

            mkey = model or "unknown"
            ms = m_stats.setdefault(mkey, {
                "label": mkey, "count": 0, "tokens": 0, "errors": 0,
                "ttft_sum": 0.0, "ttft_n": 0, "dec_sum": 0.0, "dec_n": 0,
            })
            ms["count"] += 1
            ms["tokens"] += p_i + o_i
            if is_err:
                ms["errors"] += 1
            if ttft is not None and ttft >= 0:
                ms["ttft_sum"] += float(ttft)
                ms["ttft_n"] += 1
            if dec is not None and dec > 0:
                ms["dec_sum"] += float(dec)
                ms["dec_n"] += 1

            fk = finish or ("error" if is_err else "other")
            f_stats[fk] = f_stats.get(fk, 0) + 1
            sk = str(http_s) if http_s is not None else "unknown"
            s_stats[sk] = s_stats.get(sk, 0) + 1
            mdk = mode or "no_rag"
            md_stats[mdk] = md_stats.get(mdk, 0) + 1
            uak = (ua or "unknown").split("/")[0][:24]
            ua_stats[uak] = ua_stats.get(uak, 0) + 1

        ttfts.sort()
        totals.sort()
        decs.sort()

        out["summary"] = {
            "requests": total,
            "ok_requests": ok_cnt,
            "error_requests": err_cnt,
            "success_rate_pct": round(ok_cnt * 100.0 / total, 2) if total else 100.0,
            "prompt_tokens": ptok_sum,
            "cached_tokens": ctok_sum,
            "completion_tokens": cmp_sum,
            "total_tokens": ptok_sum + cmp_sum,
            "prefix_hit_pct": round(min(100.0, ctok_sum * 100.0 / ptok_sum), 1) if ptok_sum else 0.0,
            "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else None,
            "p50_ttft_ms": _pct(ttfts, 0.50),
            "p90_ttft_ms": _pct(ttfts, 0.90),
            "p95_ttft_ms": _pct(ttfts, 0.95),
            "p99_ttft_ms": _pct(ttfts, 0.99),
            "avg_total_ms": round(sum(totals) / len(totals), 1) if totals else None,
            "p50_total_ms": _pct(totals, 0.50),
            "p95_total_ms": _pct(totals, 0.95),
            "avg_decode_tps": round(sum(decs) / len(decs), 1) if decs else None,
            "p50_decode_tps": _pct(decs, 0.50),
            "p95_decode_tps": _pct(decs, 0.95),
            "rag_requests": rag_cnt,
            "reasoning_requests": reason_cnt,
            "tool_call_requests": tool_cnt,
        }
        out["buckets"] = [
            {
                "label": b["label"],
                "requests": b["requests"],
                "tokens": b["tokens"],
                "errors": b["errors"],
                "avg_ttft_ms": round(b["ttft_sum"] / b["ttft_n"], 1) if b["ttft_n"] else None,
                "avg_decode_tps": round(b["dec_sum"] / b["dec_n"], 1) if b["dec_n"] else None,
            }
            for _, b in sorted(bmap.items())
        ]
        out["ttft_hist"] = [{"label": b[0], "count": c} for b, c in zip(ttft_bins, ttft_counts)]
        out["decode_hist"] = [{"label": b[0], "count": c} for b, c in zip(dec_bins, dec_counts)]
        out["by_model"] = sorted(
            [
                {
                    "label": m["label"],
                    "count": m["count"],
                    "tokens": m["tokens"],
                    "errors": m["errors"],
                    "avg_ttft_ms": round(m["ttft_sum"] / m["ttft_n"], 1) if m["ttft_n"] else None,
                    "avg_decode_tps": round(m["dec_sum"] / m["dec_n"], 1) if m["dec_n"] else None,
                }
                for m in m_stats.values()
            ],
            key=lambda x: -x["count"],
        )
        out["by_finish"] = [{"label": k, "count": v} for k, v in sorted(f_stats.items(), key=lambda kv: -kv[1])]
        out["by_status"] = [{"label": k, "count": v} for k, v in sorted(s_stats.items(), key=lambda kv: -kv[1])]
        out["by_mode"] = [{"label": k, "count": v} for k, v in sorted(md_stats.items(), key=lambda kv: -kv[1])]
        out["by_ua"] = [{"label": k, "count": v} for k, v in sorted(ua_stats.items(), key=lambda kv: -kv[1])[:8]]
        return out

    def query_infer_requests(
        self,
        q: str = "",
        model: str = "",
        errors_only: bool = False,
        limit: int = 40,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Filtered paginated explorer over infer.db."""
        limit = max(1, min(int(limit), 100))
        offset = max(0, int(offset))
        if not INFER_DB.exists():
            return {"total": 0, "items": [], "models": []}
        try:
            con = sqlite3.connect(f"file:{INFER_DB}?mode=ro", uri=True, timeout=3.0)
            con.row_factory = sqlite3.Row
            cur = con.cursor()
            where = []
            params: list[Any] = []
            if q:
                like = f"%{q}%"
                where.append("(id LIKE ? OR session LIKE ? OR model LIKE ? OR error LIKE ? OR ua LIKE ?)")
                params.extend([like, like, like, like, like])
            if model:
                where.append("model = ?")
                params.append(model)
            if errors_only:
                where.append("(state = 'error' OR (http_status IS NOT NULL AND http_status >= 400))")
            wsql = ("WHERE " + " AND ".join(where)) if where else ""
            total = cur.execute(f"SELECT COUNT(*) FROM infer {wsql}", params).fetchone()[0]
            rows = cur.execute(
                f"""SELECT id, ts, iso, path, model, lane_label, session, state, http_status, error, mode,
                           prompt_tokens, cached_tokens, completion_tokens, ttft_ms, total_ms,
                           decode_tok_s, finish_reason, content_chars, reasoning_chars, tool_calls, ua
                    FROM infer {wsql} ORDER BY ts DESC LIMIT ? OFFSET ?""",
                params + [limit, offset],
            ).fetchall()
            models = [
                r[0]
                for r in cur.execute(
                    "SELECT DISTINCT model FROM infer WHERE ts >= ? AND model IS NOT NULL ORDER BY model",
                    (time.time() - 7 * 86400,),
                ).fetchall()
            ]
            con.close()
            return {"total": total, "items": [dict(r) for r in rows], "models": models}
        except Exception as e:
            return {"total": 0, "items": [], "models": [], "error": str(e)}

    def get_infer_request_detail(self, req_id: str) -> dict[str, Any] | None:
        if not INFER_DB.exists() or not req_id:
            return None
        try:
            con = sqlite3.connect(f"file:{INFER_DB}?mode=ro", uri=True, timeout=3.0)
            con.row_factory = sqlite3.Row
            row = con.execute("SELECT * FROM infer WHERE id = ? LIMIT 1", (req_id,)).fetchone()
            con.close()
            return dict(row) if row else None
        except Exception:
            return None

