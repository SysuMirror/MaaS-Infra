"""Operations, telemetry, logs, config tuning, governance actions, and async job runner for /infra console."""
from __future__ import annotations

import collections
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from console.telemetry_store import (
    TelemetryStore,
    fetch_strata_status,
    read_cgroup_ram,
    read_process_fds,
)

HOME = Path("/home/cloud")
GPU_CTL_PATH = HOME / "tools" / "gpu-ctl.py"
RELEASES_DIR = HOME / "maas" / "llm" / "releases"
LLM_PROFILE = HOME / "maas" / "llm" / "profiles" / "qwen4-iq3-2gpu.json"
GW_CONFIG = HOME / "platform" / "gateway" / "runtime" / "config.json"
LOGS_DIR = HOME / "logs"
DEPLOY_LOGS_DIR = HOME / "deploy" / "logs"
AUDIT_LOG = LOGS_DIR / "infra-console-audit.jsonl"

LOG_SOURCES: dict[str, Path] = {
    "strata-llm": HOME / "data" / "strata" / "models" / "Qwen4-35B-A3B" / "logs" / "qwen4-iq3-2gpu.log",
    "strata-server-out": DEPLOY_LOGS_DIR / "strata-a.out.log",
    "strata-server-err": DEPLOY_LOGS_DIR / "strata-a.err.log",
    "rag-proxy-out": DEPLOY_LOGS_DIR / "rag-proxy.out.log",
    "rag-proxy-err": DEPLOY_LOGS_DIR / "rag-proxy.err.log",
    "face-service": DEPLOY_LOGS_DIR / "face-service.out.log",
    "face-service-err": DEPLOY_LOGS_DIR / "face-service.err.log",
    "health-watchdog": LOGS_DIR / "health-watchdog.log",
    "tts-tunnel-err": DEPLOY_LOGS_DIR / "tts-tunnel.err.log",
    "supervisord": DEPLOY_LOGS_DIR / "supervisord.log",
    "audit": AUDIT_LOG,
}

ALLOWED_SERVICES = {"strata-a", "face-service", "health-watchdog", "tts-tunnel", "rag-proxy"}
ALLOWED_ENV_KEYS = {
    "STRATA_KV_PAGED_COW": {"0", "1"},
    "STRATA_PIPED_MTP": {"0", "1"},
    "STRATA_SPLIT_OVERLAP": {"0", "1"},
    "STRATA_PIPED_CONCURRENT": {"0", "1"},
    "STRATA_BATCH_TRACE": {"0", "1"},
    "STRATA_P4_TIMING": {"0", "1"},
    "STRATA_KV_POOL_LAZY": {"0", "1"},
    "STRATA_KV_POOL_RELEASE": {"0", "1"},
    "STRATA_KV_FREE_IDLE": {"0", "1"},
    "STRATA_HYBRID_PREFIX_MIB": None,
}

BENCH_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.json$")


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _load_gpu_ctl():
    spec = importlib.util.spec_from_file_location("_sse_gpu_ctl", str(GPU_CTL_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {GPU_CTL_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_disk(path: Path) -> dict[str, Any]:
    try:
        du = shutil.disk_usage(path)
        return {
            "path": str(path),
            "used_gib": round(du.used / (1024**3), 1),
            "total_gib": round(du.total / (1024**3), 1),
            "free_gib": round(du.free / (1024**3), 1),
            "pct": round(du.used * 100.0 / max(1, du.total), 1),
        }
    except Exception:
        return {"path": str(path), "used_gib": 0, "total_gib": 0, "free_gib": 0, "pct": 0}


def _http_json(url: str, method: str = "GET", body: dict | None = None,
               headers: dict[str, str] | None = None, timeout: float = 3.0) -> tuple[bool, int, Any]:
    try:
        hdrs = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", errors="replace")
            try:
                return True, r.status, json.loads(raw)
            except Exception:
                return True, r.status, {"raw": raw}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")[:500]
        return False, e.code, {"error": raw}
    except Exception as e:
        return False, 0, {"error": str(e)}


class JobManager:
    def __init__(self, max_jobs: int = 40):
        self._lock = threading.Lock()
        self._mutate_lock = threading.Lock()
        self._jobs: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()
        self._max_jobs = max_jobs

    def submit(self, kind: str, label: str, fn: Callable[[Callable[[str], None]], Any],
               exclusive: bool = False) -> dict[str, Any]:
        jid = f"job-{uuid.uuid4().hex[:10]}"
        rec: dict[str, Any] = {
            "id": jid,
            "kind": kind,
            "label": label,
            "exclusive": exclusive,
            "state": "running",
            "created_at": _now_iso(),
            "finished_at": None,
            "duration_ms": None,
            "logs": [],
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[jid] = rec
            while len(self._jobs) > self._max_jobs:
                self._jobs.popitem(last=False)

        def _append(msg: str):
            line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
            with self._lock:
                rec["logs"].append(line)
                if len(rec["logs"]) > 400:
                    rec["logs"] = rec["logs"][-400:]

        def _worker():
            t0 = time.perf_counter()
            acquired = False
            try:
                if exclusive:
                    acquired = self._mutate_lock.acquire(blocking=False)
                    if not acquired:
                        raise RuntimeError("Another exclusive GPU/service/release operation is already running")
                _append(f"Started: {label}")
                res = fn(_append)
                with self._lock:
                    rec["result"] = res
                    rec["state"] = "succeeded" if (not isinstance(res, dict) or res.get("ok", True)) else "failed"
            except Exception as e:
                _append(f"ERROR: {e}")
                with self._lock:
                    rec["error"] = str(e)
                    rec["state"] = "failed"
            finally:
                if acquired:
                    self._mutate_lock.release()
                with self._lock:
                    rec["finished_at"] = _now_iso()
                    rec["duration_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        threading.Thread(target=_worker, name=f"infra-{jid}", daemon=True).start()
        return self.get(jid)

    def get(self, jid: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(jid)
            return dict(j, logs=list(j["logs"])) if j else None

    def list_all(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._jobs.values())[-limit:]
            return [dict(j, logs=list(j["logs"][-30:])) for j in reversed(items)]


class ConsoleOps:
    def __init__(self, audit_log: Path | str | None = None):
        self.jobs = JobManager()
        self.telemetry = TelemetryStore(max_points=120, interval_s=3.0)
        self._plugins_cache: tuple[float, dict[str, Any]] = (0.0, {})
        self._gpu_ctl = None
        self.audit_log = Path(audit_log) if audit_log else AUDIT_LOG

    def write_audit(self, action: str, params: dict[str, Any], ok: bool, detail: str = "", actor: str = "admin") -> None:
        try:
            self.audit_log.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "ts": _now_iso(),
                "actor": actor,
                "action": action,
                "params": params,
                "ok": ok,
                "detail": str(detail)[:500],
            }
            with open(self.audit_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _ctl(self):
        if self._gpu_ctl is None:
            self._gpu_ctl = _load_gpu_ctl()
        return self._gpu_ctl

    def attach_gateway(self, gw_snapshot_fn: Callable[[], dict[str, Any]] | None) -> None:
        self.telemetry.attach_gateway(gw_snapshot_fn)

    def get_overview(
        self,
        gw_snapshot: dict[str, Any] | None = None,
        conc_snapshot: dict[str, Any] | None = None,
        gov_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ctl = self._ctl()
        gpu_status = ctl.get_full_status()
        ext_gpus, llm_live = self.telemetry.get_latest_hardware()
        if not llm_live or not llm_live.get("reachable"):
            llm_live = fetch_strata_status(timeout=1.5)

        # Merge extended 13-metric nvidia-smi fields + live parsed VRAM breakdown into gpu_status["gpus"]
        ext_by_idx = {g["index"]: g for g in ext_gpus}
        vram_bd = self.telemetry.get_live_vram_breakdown() if llm_live.get("loaded") else {}
        llm_gpus = gpu_status["services"]["llm"]["gpus"]
        merged_gpus = []
        for g in gpu_status["gpus"]:
            eg = ext_by_idx.get(g["index"], {})
            m = dict(g)
            for k in ("mem_pct", "mem_util_pct", "clock_sm_mhz", "clock_mem_mhz", "fan_pct", "pstate", "pcie_gen", "pcie_width", "processes"):
                if k in eg:
                    m[k] = eg[k]
            if "mem_pct" not in m:
                m["mem_pct"] = round(m["mem_used_mib"] * 100.0 / max(1, m["mem_total_mib"]), 1)
            # Only attach parsed breakdown if LLM is loaded on this card AND live used VRAM >= 10 GiB
            if len(llm_gpus) == 2 and m["mem_used_mib"] >= 10240:
                stage = 0 if g["index"] == llm_gpus[0] else (1 if g["index"] == llm_gpus[1] else -1)
                if stage in vram_bd:
                    segs = list(vram_bd[stage])
                    known_gib = sum(s["gib"] for s in segs)
                    used_gib = m["mem_used_mib"] / 1024.0
                    other_gib = round(max(0.0, used_gib - known_gib), 2)
                    if other_gib > 0.1:
                        segs.append({"label": "Dense / Graph / 上下文", "gib": other_gib, "color": "#64748b"})
                    m["vram_segments"] = segs
            merged_gpus.append(m)

        face_ok, _, face_health = _http_json("http://127.0.0.1:8095/face/health", timeout=1.5)
        try:
            load1, load5, load15 = os.getloadavg()
        except Exception:
            load1 = load5 = load15 = 0.0

        conc = conc_snapshot or {}
        db_recent = self.telemetry.get_recent_infer(limit=25)
        cluster = {
            "services": conc.get("services") or [],
            "spark": conc.get("spark") or {},
            "in_flight": conc.get("in_flight") or [],
            "recent": db_recent if db_recent else (conc.get("recent") or [])[:20],
            "aggregate": conc.get("aggregate") or {},
        }

        series = self.telemetry.get_series()
        latest_pt = series[-1] if series else {}

        overview = {
            "ts": _now_iso(),
            "host": {
                "ram": read_cgroup_ram(),
                "fds": read_process_fds(),
                "cpu_pct": latest_pt.get("cpu_pct", 0.0),
                "cpu_count": os.cpu_count() or 0,
                "loadavg": [round(load1, 2), round(load5, 2), round(load15, 2)],
                "disks": [_read_disk(HOME), _read_disk(Path("/tmp"))],
            },
            "gpus": merged_gpus,
            "services": gpu_status["services"],
            "supervisor": gpu_status["supervisor"],
            "llm_live": llm_live,
            "face_live": {"reachable": face_ok, **(face_health.get("data", {}) if isinstance(face_health, dict) else {})},
            "gateway": gw_snapshot or {},
            "cluster": cluster,
            "governance": gov_state or {},
            "live_point": latest_pt,
            "active_jobs": [j for j in self.jobs.list_all(10) if j["state"] == "running"],
        }
        overview["alert_summary"] = self.telemetry.evaluate_alerts(overview)
        return overview

    def get_timeseries(self) -> dict[str, Any]:
        return {
            "series": self.telemetry.get_series(),
            "analytics": self.telemetry.get_analytics_24h(),
        }

    def get_storage(self, force: bool = False) -> dict[str, Any]:
        return self.telemetry.get_storage_breakdown(force=force)

    def run_cleanup(self, target: str, actor: str = "admin") -> dict[str, Any]:
        ctl = self._ctl()
        if target == "vision_stale_dirs":
            removed = 0
            for d in glob.glob("/tmp/strata-vision-*"):
                try:
                    if os.path.isdir(d) and not os.listdir(d):
                        os.rmdir(d)
                        removed += 1
                except OSError:
                    pass
            res = {"ok": True, "target": target, "removed_dirs": removed}
        elif target == "old_backups":
            bdir = HOME / "deploy" / "backups"
            removed = 0
            freed_b = 0
            if bdir.is_dir():
                files = sorted((p for p in bdir.iterdir() if p.is_file()), key=lambda x: x.stat().st_mtime, reverse=True)
                for p in files[10:]:  # always retain newest 10 backups
                    freed_b += p.stat().st_size
                    p.unlink(missing_ok=True)
                    removed += 1
            res = {"ok": True, "target": target, "removed_files": removed, "freed_kb": round(freed_b / 1024, 1)}
        else:
            raise ValueError(f"Unsupported cleanup target '{target}'. Allowed: vision_stale_dirs, old_backups")
        self.telemetry.get_storage_breakdown(force=True)
        ctl.write_audit("governance.cleanup", {"target": target}, True, json.dumps(res), actor=actor)
        return res

    def list_releases(self) -> dict[str, Any]:
        cur_link = RELEASES_DIR / "current"
        current = os.path.basename(os.readlink(cur_link)) if cur_link.is_symlink() else ""
        items = []
        if RELEASES_DIR.is_dir():
            for entry in sorted(RELEASES_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if entry.name == "current" or not entry.is_dir() or entry.name.startswith("."):
                    continue
                build = {}
                bp = entry / "BUILD.json"
                if bp.exists():
                    try:
                        build = json.loads(bp.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                items.append({
                    "name": entry.name,
                    "is_current": entry.name == current,
                    "has_strata": (entry / "strata").exists(),
                    "has_vision": (entry / "strata-vision").exists(),
                    "has_build_json": bp.exists(),
                    "build": build,
                })
        return {"current": current, "releases": items, "plugins": self.get_plugins()}

    def get_plugins(self) -> dict[str, Any]:
        now = time.time()
        if now - self._plugins_cache[0] < 60.0 and self._plugins_cache[1]:
            return self._plugins_cache[1]
        exe = RELEASES_DIR / "current" / "strata"
        if not exe.exists():
            return {"ok": False, "raw": "strata binary not found"}
        try:
            p = subprocess.run([str(exe), "--plugins"], capture_output=True, text=True, timeout=5.0)
            res = {"ok": p.returncode == 0, "raw": (p.stdout or p.stderr).strip()}
        except Exception as e:
            res = {"ok": False, "raw": str(e)}
        self._plugins_cache = (now, res)
        return res

    def get_config(self) -> dict[str, Any]:
        llm_cfg: dict[str, Any] = {}
        if LLM_PROFILE.exists():
            try:
                raw = json.loads(LLM_PROFILE.read_text(encoding="utf-8"))
                llm_cfg = {
                    "model_name": raw.get("model_name"),
                    "port": raw.get("port"),
                    "gpu": raw.get("gpu"),
                    "fit_max_tokens": raw.get("fit_max_tokens"),
                    "vision": raw.get("vision"),
                    "env": raw.get("env", {}),
                    "args": raw.get("args", []),
                }
            except Exception as e:
                llm_cfg = {"error": str(e)}

        gw_cfg: dict[str, Any] = {}
        if GW_CONFIG.exists():
            try:
                raw = json.loads(GW_CONFIG.read_text(encoding="utf-8"))
                gw_cfg = {
                    "listen": raw.get("listen"),
                    "max_context": raw.get("max_context"),
                    "rag_enabled": raw.get("rag_enabled"),
                    "backends": [
                        {k: v for k, v in b.items() if "key" not in k.lower() and "secret" not in k.lower()}
                        for b in (raw.get("backends") or [])
                    ],
                    "rate_limit": raw.get("rate_limit"),
                    "documents": raw.get("documents"),
                }
            except Exception as e:
                gw_cfg = {"error": str(e)}

        return {
            "llm_profile_path": str(LLM_PROFILE),
            "llm": llm_cfg,
            "gateway": gw_cfg,
            "editable_env_keys": {k: (sorted(v) if v else "number") for k, v in ALLOWED_ENV_KEYS.items()},
        }

    def update_llm_env(self, updates: dict[str, Any], dry_run: bool = True, actor: str = "admin") -> dict[str, Any]:
        if not isinstance(updates, dict) or not updates:
            raise ValueError("updates must be a non-empty object")
        cfg = json.loads(LLM_PROFILE.read_text(encoding="utf-8"))
        env = dict(cfg.get("env") or {})
        diff = []
        for k, v in updates.items():
            if k not in ALLOWED_ENV_KEYS:
                raise ValueError(f"Key '{k}' is not in editable whitelist")
            sv = str(v).strip()
            allowed = ALLOWED_ENV_KEYS[k]
            if allowed is not None and sv not in allowed:
                raise ValueError(f"Invalid value '{sv}' for {k}; allowed: {sorted(allowed)}")
            if allowed is None and not sv.isdigit():
                raise ValueError(f"Invalid numeric value '{sv}' for {k}")
            old = env.get(k)
            if old != sv:
                diff.append({"key": k, "old": old, "new": sv})
                env[k] = sv

        if dry_run or not diff:
            return {"ok": True, "dry_run": dry_run, "diff": diff}

        ctl = self._ctl()
        ctl.BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(LLM_PROFILE, ctl.BACKUP_DIR / f"qwen4-iq3-2gpu.json.{int(time.time())}")
        cfg["env"] = env
        tmp = LLM_PROFILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, LLM_PROFILE)
        ctl.write_audit("config.env", {"diff": diff}, True, "saved (restart strata-a to apply)", actor=actor)
        return {"ok": True, "dry_run": False, "diff": diff, "note": "Saved to profile. Restart strata-a to apply."}

    def tail_log(self, source: str, lines: int = 200, query: str = "") -> dict[str, Any]:
        if source not in LOG_SOURCES:
            raise ValueError(f"Unknown log source '{source}'. Allowed: {sorted(LOG_SOURCES)}")
        path = LOG_SOURCES[source]
        lines = max(10, min(2000, int(lines)))
        if not path.exists():
            return {"source": source, "path": str(path), "exists": False, "lines": [], "size_bytes": 0, "mtime": None}
        st = path.stat()
        sz = st.st_size
        mtime = datetime.fromtimestamp(st.st_mtime, timezone.utc).astimezone().isoformat(timespec="seconds")
        read_bytes = min(sz, 1024 * 1024)  # read up to last 1 MiB for full accurate grep/tail
        with open(path, "rb") as f:
            if sz > read_bytes:
                f.seek(sz - read_bytes)
            chunk = f.read(read_bytes).decode("utf-8", errors="replace")
        all_lines = chunk.splitlines()
        if sz > read_bytes and all_lines:
            all_lines = all_lines[1:]
        q = (query or "").strip().lower()
        if q:
            all_lines = [l for l in all_lines if q in l.lower()]
        return {
            "source": source,
            "path": str(path),
            "exists": True,
            "size_bytes": sz,
            "mtime": mtime,
            "truncated_window": sz > read_bytes,
            "matched": len(all_lines),
            "lines": all_lines[-lines:],
        }

    def list_benchmarks(self) -> list[dict[str, Any]]:
        out = []
        if LOGS_DIR.is_dir():
            for p in sorted(LOGS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                if not any(p.name.startswith(pref) for pref in ("bench_", "ceiling-", "gold-", "p0-")):
                    continue
                st = p.stat()
                out.append({
                    "name": p.name,
                    "size_kb": round(st.st_size / 1024, 1),
                    "mtime": datetime.fromtimestamp(st.st_mtime, timezone.utc).astimezone().isoformat(timespec="seconds"),
                })
        return out[:30]

    def read_benchmark(self, name: str) -> dict[str, Any]:
        if not BENCH_NAME_RE.match(name):
            raise ValueError("Invalid benchmark filename")
        p = (LOGS_DIR / name).resolve()
        if p.parent != LOGS_DIR.resolve() or not p.exists():
            raise FileNotFoundError(name)
        return {"name": name, "data": json.loads(p.read_text(encoding="utf-8"))}

    def list_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.audit_log.exists():
            return []
        rows = []
        for line in self.audit_log.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
        return list(reversed(rows))

    # --- Async Job Triggers ---
    def submit_gpu_llm(self, gpus: list[int], dry_run: bool, actor: str) -> dict[str, Any]:
        ctl = self._ctl()
        if dry_run:
            return {"sync": True, "result": ctl.set_llm_gpus(gpus, dry_run=True, actor=actor)}
        return self.jobs.submit(
            "gpu_llm", f"Reassign strata-llm GPUs -> {gpus}",
            lambda log: ctl.set_llm_gpus(gpus, dry_run=False, actor=actor, log_fn=log),
            exclusive=True,
        )

    def submit_gpu_face(self, target: str, dry_run: bool, actor: str) -> dict[str, Any]:
        ctl = self._ctl()
        if dry_run:
            return {"sync": True, "result": ctl.set_face_gpu(target, dry_run=True, actor=actor)}
        return self.jobs.submit(
            "gpu_face", f"Move face-service -> {target}",
            lambda log: ctl.set_face_gpu(target, dry_run=False, actor=actor, log_fn=log),
            exclusive=True,
        )

    def submit_gpu_release(self, gpu_idx: int, face_fallback: str, llm_fallback: list[int] | None,
                           dry_run: bool, actor: str) -> dict[str, Any]:
        ctl = self._ctl()
        if dry_run:
            return {"sync": True, "result": ctl.release_gpu(gpu_idx, face_fallback, llm_fallback, dry_run=True, actor=actor)}
        return self.jobs.submit(
            "gpu_release", f"Evacuate Pod services from GPU {gpu_idx}",
            lambda log: ctl.release_gpu(gpu_idx, face_fallback, llm_fallback, dry_run=False, actor=actor, log_fn=log),
            exclusive=True,
        )

    def submit_service_action(self, name: str, action: str, actor: str) -> dict[str, Any]:
        if name not in ALLOWED_SERVICES:
            raise ValueError(f"Service '{name}' not allowed. Allowed: {sorted(ALLOWED_SERVICES)}")
        if action not in ("start", "stop", "restart"):
            raise ValueError(f"Action '{action}' not allowed")
        ctl = self._ctl()

        def _run(log):
            def _exec():
                rc, out, err = ctl.sup_ctl(action, name, timeout=45.0)
                log(f"supervisorctl {action} {name}: rc={rc} {out} {err}")
                healthy = True
                if action in ("start", "restart"):
                    if name == "strata-a":
                        healthy = ctl.wait_health(ctl.LLM_HEALTH_URL, timeout_s=120.0, log_fn=log)
                    elif name == "face-service":
                        healthy = ctl.wait_health(ctl.FACE_HEALTH_URL, timeout_s=25.0, log_fn=log)
                return {"ok": rc == 0 and healthy, "rc": rc, "out": out, "err": err, "healthy": healthy}

            if name == "strata-a" and action in ("stop", "restart"):
                res = ctl._with_watchdog_paused(_exec, log_fn=log)
            else:
                res = _exec()
            ctl.write_audit(f"service.{action}", {"service": name}, res["ok"], res.get("out", ""), actor=actor)
            return res

        return self.jobs.submit(f"service_{action}", f"{action} {name}", _run, exclusive=True)

    def submit_llm_power(self, action: str, actor: str) -> dict[str, Any]:
        if action not in ("unload", "load"):
            raise ValueError("action must be unload or load")
        ctl = self._ctl()

        def _run(log):
            key = ""
            try:
                key = json.loads(LLM_PROFILE.read_text(encoding="utf-8")).get("api_key", "")
            except Exception:
                pass
            hdrs = {"Authorization": f"Bearer {key}"} if key else {}
            url = f"http://127.0.0.1:8093/v1/models/{action}"
            log(f"POST {url}")
            ok, code, data = _http_json(url, method="POST", body={}, headers=hdrs, timeout=90.0)
            log(f"HTTP {code}: {json.dumps(data, ensure_ascii=False)[:240]}")
            ctl.write_audit(f"llm.{action}", {}, ok, f"http={code}", actor=actor)
            return {"ok": ok, "http_code": code, "data": data}

        return self.jobs.submit(f"llm_{action}", f"LLM {action}", _run, exclusive=True)

    def submit_release_switch(self, version: str, dry_run: bool, actor: str) -> dict[str, Any]:
        ctl = self._ctl()
        if dry_run:
            return {"sync": True, "result": ctl.switch_release(version, dry_run=True, actor=actor)}
        return self.jobs.submit(
            "release_switch", f"Switch LLM release -> {version}",
            lambda log: ctl.switch_release(version, dry_run=False, actor=actor, log_fn=log),
            exclusive=True,
        )

    def submit_diagnostic(self, kind: str, actor: str) -> dict[str, Any]:
        if kind not in ("contract", "text_probe", "vision_probe"):
            raise ValueError("Unknown diagnostic kind")
        ctl = self._ctl()

        def _run(log):
            if kind == "contract":
                py = str(HOME / "maas" / "llm" / "runtime" / ".venv" / "bin" / "python")
                script = str(HOME / "tools" / "verify_contract.py")
                p = subprocess.run([py, script], capture_output=True, text=True, timeout=60.0)
                for line in (p.stdout + "\n" + p.stderr).splitlines():
                    if line.strip():
                        log(line)
                ok = p.returncode == 0
                ctl.write_audit("diag.contract", {}, ok, f"rc={p.returncode}", actor=actor)
                return {"ok": ok, "rc": p.returncode}

            api_key = (LOGS_DIR / "strata-api-key.txt").read_text(encoding="utf-8").strip()
            hdrs = {"Authorization": f"Bearer {api_key}"}

            if kind == "ecosystem_probe":
                topo = self.get_routing_topology()
                eps = topo.get("endpoints") or []
                for ep in eps:
                    st = "PASS" if ep["ok"] else "FAIL"
                    log(f"[{st}] {ep['name']} -> HTTP {ep['code']} ({ep['ms']}ms) {ep['detail']}")
                all_ok = all(ep["ok"] for ep in eps if ep["id"] in ("strata-a", "face"))
                ctl.write_audit("diag.ecosystem_probe", {}, all_ok, f"{sum(e['ok'] for e in eps)}/{len(eps)} online", actor=actor)
                return {"ok": all_ok, "endpoints": eps}

            if kind == "quick_bench":
                from concurrent.futures import ThreadPoolExecutor

                def _one(idx: int) -> dict[str, Any]:
                    t0 = time.perf_counter()
                    ok, code, data = _http_json(
                        "http://127.0.0.1:8080/v1/chat/completions",
                        method="POST",
                        headers=hdrs,
                        body={
                            "model": "qwen3.8-flash",
                            "messages": [{"role": "user", "content": f"请用60字简要说明 KV Cache 的作用（样本 {idx}）。"}],
                            "max_tokens": 96,
                            "temperature": 0.1,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "stream": False,
                        },
                        timeout=45.0,
                    )
                    ms = round((time.perf_counter() - t0) * 1000, 1)
                    u = (data or {}).get("usage") if isinstance(data, dict) else {}
                    ctok = int((u or {}).get("completion_tokens") or 0)
                    return {"ok": ok, "code": code, "ms": ms, "completion_tokens": ctok}

                stages = []
                for conc in (1, 4):
                    log(f"--- Stage N={conc} ---")
                    ts0 = time.perf_counter()
                    with ThreadPoolExecutor(max_workers=conc) as pool:
                        res_list = list(pool.map(_one, range(conc)))
                    wall_s = round(time.perf_counter() - ts0, 3)
                    ok_n = sum(1 for r in res_list if r["ok"])
                    tot_toks = sum(r["completion_tokens"] for r in res_list)
                    avg_ms = round(sum(r["ms"] for r in res_list) / len(res_list), 1)
                    agg_tps = round(tot_toks / max(0.01, wall_s), 1)
                    log(f"N={conc}: ok={ok_n}/{conc} wall={wall_s}s avg={avg_ms}ms agg_tps={agg_tps} tok/s")
                    stages.append({"concurrency": conc, "ok": ok_n, "total": conc, "wall_s": wall_s, "avg_ms": avg_ms, "agg_tps": agg_tps})
                report = {"ts": _now_iso(), "kind": "console_quick_bench", "stages": stages}
                rname = f"bench_console_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                (LOGS_DIR / rname).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                log(f"Saved report: {rname}")
                all_ok = all(s["ok"] == s["total"] for s in stages)
                ctl.write_audit("diag.quick_bench", {"report": rname}, all_ok, f"N=1/4 -> {stages[-1]['agg_tps']} tok/s", actor=actor)
                return {"ok": all_ok, "report": rname, "stages": stages}

            if kind == "text_probe":
                cases = [
                    ("17*23=?", "391"),
                    ("123+456=?", "579"),
                    ("Reply ONLY with the word PONG.", "PONG"),
                ]
                results = []
                for q, exp in cases:
                    t0 = time.perf_counter()
                    ok, code, data = _http_json(
                        "http://127.0.0.1:8080/v1/chat/completions",
                        method="POST",
                        headers=hdrs,
                        body={
                            "model": "qwen3.8-flash",
                            "messages": [{"role": "user", "content": q}],
                            "max_tokens": 32,
                            "temperature": 0.0,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "stream": False,
                        },
                        timeout=30.0,
                    )
                    ms = round((time.perf_counter() - t0) * 1000, 1)
                    ans = ""
                    if ok and isinstance(data, dict):
                        ans = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
                    hit = ok and (exp.lower() in ans.lower())
                    log(f"[{'PASS' if hit else 'FAIL'}] {q} -> {ms}ms ans={ans!r}")
                    results.append({"prompt": q, "expected": exp, "ms": ms, "ok": hit, "answer": ans})
                all_ok = all(r["ok"] for r in results)
                ctl.write_audit("diag.text_probe", {}, all_ok, f"{sum(r['ok'] for r in results)}/{len(results)}", actor=actor)
                return {"ok": all_ok, "cases": results}

            import base64, io
            from PIL import Image, ImageDraw, ImageFont
            im = Image.new("RGB", (512, 512), (35, 95, 220))
            draw = ImageDraw.Draw(im)
            draw.rectangle([100, 128, 412, 384], fill=(255, 255, 255), outline=(20, 20, 20), width=4)
            font = ImageFont.load_default(size=128)
            bb = draw.textbbox((0, 0), "42", font=font)
            draw.text(((512 - (bb[2] - bb[0])) // 2 - bb[0], (512 - (bb[3] - bb[1])) // 2 - bb[1]), "42", fill=(15, 15, 15), font=font)
            im.putpixel((0, 0), (int(time.time()) % 255, 11, 22))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            t0 = time.perf_counter()
            ok, code, data = _http_json(
                "http://127.0.0.1:8080/v1/chat/completions",
                method="POST",
                headers=hdrs,
                body={
                    "model": "qwen3.8-flash",
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": b64}},
                        {"type": "text", "text": "What background color and number are shown? Reply in 1 short sentence."}
                    ]}],
                    "max_tokens": 48,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "stream": False,
                },
                timeout=60.0,
            )
            ms = round((time.perf_counter() - t0) * 1000, 1)
            ans = ""
            ptok = None
            if ok and isinstance(data, dict):
                ans = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
                ptok = (data.get("usage") or {}).get("prompt_tokens")
            hit = ok and ("42" in ans) and ("blue" in ans.lower() or "蓝" in ans)
            log(f"[{'PASS' if hit else 'FAIL'}] 512x512 cold image -> {ms}ms ptok={ptok} ans={ans!r}")
            ctl.write_audit("diag.vision_probe", {}, hit, f"ms={ms}", actor=actor)
            return {"ok": hit, "ms": ms, "prompt_tokens": ptok, "answer": ans}

        return self.jobs.submit(f"diag_{kind}", f"Diagnostic: {kind}", _run, exclusive=False)

    def get_infer_analytics(self, range_key: str = "24h") -> dict[str, Any]:
        return self.telemetry.get_infer_analytics(range_key)

    def query_infer_requests(
        self, q: str = "", model: str = "", errors_only: bool = False, limit: int = 40, offset: int = 0
    ) -> dict[str, Any]:
        return self.telemetry.query_infer_requests(q=q, model=model, errors_only=errors_only, limit=limit, offset=offset)

    def get_infer_request_detail(self, req_id: str) -> dict[str, Any] | None:
        return self.telemetry.get_infer_request_detail(req_id)

    def get_routing_topology(self) -> dict[str, Any]:
        """Return sanitized gateway routing table + live downstream latency probes."""
        from concurrent.futures import ThreadPoolExecutor

        cfg_path = HOME / "platform" / "gateway" / "runtime" / "config.json"
        cfg: dict[str, Any] = {}
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            pass

        spark_cfg = cfg.get("spark") or {}
        tts_cfg = cfg.get("tts") or {}
        endpoints = [
            {"id": "strata-a", "name": "LLM 主引擎 (strata-a)", "url": "http://127.0.0.1:8093/health", "kind": "llm"},
            {"id": "face", "name": "人脸识别 (face-service)", "url": f"{cfg.get('face_upstream', 'http://127.0.0.1:8095')}/face/health", "kind": "vision"},
            {"id": "embed", "name": "向量嵌入 (Embedding)", "url": str(cfg.get("embed_url") or "").replace("/v1/embeddings", "/health"), "kind": "rag"},
            {"id": "rerank", "name": "精排服务 (Rerank)", "url": str(cfg.get("rerank_url") or "").replace("/v1/rerank", "/health"), "kind": "rag"},
            {"id": "tts", "name": "语音合成 (TTS)", "url": f"{str(tts_cfg.get('base_url') or '').rstrip('/')}/health" if tts_cfg.get("base_url") else "", "kind": "audio"},
            {"id": "spark", "name": "远端节点 (Spark GB10)", "url": f"{str(spark_cfg.get('base_url') or '').rstrip('/')}/health" if spark_cfg.get("base_url") else "", "kind": "remote"},
        ]

        def _probe(ep: dict[str, Any]) -> dict[str, Any]:
            url = ep["url"]
            if not url:
                return {**ep, "ok": False, "code": 0, "ms": None, "detail": "未配置"}
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    ms = round((time.perf_counter() - t0) * 1000, 1)
                    raw = resp.read(256).decode("utf-8", "ignore")
                    return {**ep, "ok": 200 <= resp.status < 400, "code": resp.status, "ms": ms, "detail": raw[:120]}
            except urllib.error.HTTPError as he:
                ms = round((time.perf_counter() - t0) * 1000, 1)
                # 401/404/405 still proves service is reachable
                reachable = he.code in (401, 403, 404, 405)
                return {**ep, "ok": reachable, "code": he.code, "ms": ms, "detail": f"HTTP {he.code}"}
            except Exception as e:
                ms = round((time.perf_counter() - t0) * 1000, 1)
                return {**ep, "ok": False, "code": 0, "ms": ms, "detail": str(e)[:80]}

        with ThreadPoolExecutor(max_workers=6) as pool:
            probed = list(pool.map(_probe, endpoints))

        return {
            "default_upstream": cfg.get("default_upstream"),
            "upstreams": cfg.get("upstreams") or [],
            "model_routes": cfg.get("model_routes") or {},
            "lane_labels": cfg.get("lane_labels") or {},
            "flags": {
                "rag_enabled": bool(cfg.get("rag_enabled")),
                "thinking_budget_guard": bool(cfg.get("thinking_budget_guard")),
                "least_load_routing": bool(cfg.get("least_load_routing")),
                "max_context": cfg.get("max_context"),
                "long_ctx_tokens": cfg.get("long_ctx_tokens"),
                "tts_voice": (tts_cfg.get("voice") or {}).get("name"),
            },
            "endpoints": probed,
        }

    def run_playground(self, payload: dict[str, Any], actor: str = "admin") -> dict[str, Any]:
        """Interactive streaming chat/vision test bench with exact TTFT & decode speed."""
        import base64
        import io as _io

        target = str(payload.get("target") or "gateway")
        model = str(payload.get("model") or "qwen3.8-flash")
        prompt = str(payload.get("prompt") or "").strip()
        system_msg = str(payload.get("system") or "").strip()
        max_tokens = max(8, min(int(payload.get("max_tokens") or 256), 2048))
        temperature = max(0.0, min(float(payload.get("temperature") if payload.get("temperature") is not None else 0.2), 2.0))
        enable_thinking = bool(payload.get("enable_thinking", False))
        image_data_url = str(payload.get("image_data_url") or "").strip()
        synth = str(payload.get("synthetic_image") or "").strip()

        if not prompt:
            raise ValueError("prompt 不能为空")

        if synth in ("512", "1024") and not image_data_url:
            from PIL import Image, ImageDraw, ImageFont
            sz = int(synth)
            im = Image.new("RGB", (sz, sz), (24, 92, 210))
            draw = ImageDraw.Draw(im)
            pad = sz // 5
            draw.rectangle([pad, pad, sz - pad, sz - pad], fill=(250, 250, 252), outline=(25, 25, 25), width=max(3, sz // 128))
            num_txt = str(int(time.time()) % 90 + 10)
            font = ImageFont.load_default(size=sz // 4)
            bb = draw.textbbox((0, 0), num_txt, font=font)
            draw.text(
                ((sz - (bb[2] - bb[0])) // 2 - bb[0], (sz - (bb[3] - bb[1])) // 2 - bb[1]),
                num_txt, fill=(18, 22, 32), font=font,
            )
            im.putpixel((0, 0), (int(time.time() * 10) % 255, 19, 77))
            buf = _io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            image_data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        messages: list[dict[str, Any]] = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
        if image_data_url:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": prompt},
                ],
            })
        else:
            messages.append({"role": "user", "content": prompt})

        if target == "direct":
            url = "http://127.0.0.1:8093/v1/chat/completions"
            key = ""
            try:
                key = json.loads((HOME / "maas" / "llm" / "profiles" / "qwen4-iq3-2gpu.json").read_text()).get("api_key", "")
            except Exception:
                pass
        else:
            url = "http://127.0.0.1:8080/v1/chat/completions"
            key = (LOGS_DIR / "strata-api-key.txt").read_text(encoding="utf-8").strip()

        req_body = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        raw_req = json.dumps(req_body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw_req,
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )

        t0 = time.perf_counter()
        first_tok_t: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        finish_reason = ""
        chunks = 0
        http_status = 0

        try:
            with urllib.request.urlopen(req, timeout=90.0) as resp:
                http_status = resp.status
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        evt = json.loads(data_str)
                    except Exception:
                        continue
                    if isinstance(evt.get("usage"), dict) and evt["usage"]:
                        usage = evt["usage"]
                    if isinstance(evt.get("timings"), dict) and evt["timings"]:
                        timings = evt["timings"]
                    choices = evt.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        if c0.get("finish_reason"):
                            finish_reason = str(c0["finish_reason"])
                        delta = c0.get("delta") or {}
                        rc = delta.get("reasoning_content") or ""
                        cc = delta.get("content") or ""
                        if rc or cc:
                            if first_tok_t is None:
                                first_tok_t = time.perf_counter()
                            chunks += 1
                            if rc:
                                reasoning_parts.append(rc)
                            if cc:
                                content_parts.append(cc)
        except urllib.error.HTTPError as he:
            err_body = he.read(512).decode("utf-8", "ignore")
            self.write_audit("playground.chat", {"target": target, "model": model}, False, f"HTTP {he.code}", actor=actor)
            return {"ok": False, "http_status": he.code, "error": f"HTTP {he.code}: {err_body}"}

        t_end = time.perf_counter()
        total_ms = round((t_end - t0) * 1000, 1)
        ttft_ms = round(((first_tok_t or t_end) - t0) * 1000, 1)
        gen_s = max(0.001, t_end - (first_tok_t or t0))
        comp_toks = int(usage.get("completion_tokens") or timings.get("predicted_n") or chunks)
        decode_tps = round(
            float(timings.get("predicted_per_second"))
            if timings.get("predicted_per_second")
            else (comp_toks / gen_s if comp_toks > 0 else 0.0),
            1,
        )
        prefill_tps = round(float(timings.get("prompt_per_second") or 0.0), 1) or None
        ptok = int(usage.get("prompt_tokens") or 0)
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)

        self.write_audit(
            "playground.chat",
            {"target": target, "model": model, "has_image": bool(image_data_url), "thinking": enable_thinking},
            True,
            f"ttft={ttft_ms}ms dec={decode_tps}t/s",
            actor=actor,
        )
        return {
            "ok": True,
            "http_status": http_status,
            "target": target,
            "model": model,
            "has_image": bool(image_data_url),
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "finish_reason": finish_reason or "stop",
            "metrics": {
                "ttft_ms": ttft_ms,
                "total_ms": total_ms,
                "decode_tps": decode_tps,
                "prefill_tps": prefill_tps,
                "prompt_tokens": ptok,
                "cached_tokens": cached,
                "cache_hit_pct": round(cached * 100.0 / ptok, 1) if ptok else 0.0,
                "completion_tokens": comp_toks,
                "chunks": chunks,
            },
            "timings": timings,
            "usage": usage,
        }

