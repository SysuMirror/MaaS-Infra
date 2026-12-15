#!/usr/bin/env python3
"""gpu-ctl.py — Flexible GPU placement, release, and service control for SysuMirror MaaS.

Supports:
  - status [--json]                  : Live GPU telemetry, VRAM breakdown, Pod service ownership
  - llm --gpus 0,1 [--dry-run]       : Reassign strata-llm GPUs safely (watchdog pause -> atomic update -> restart -> health wait)
  - face --gpu 0|1|2|cpu [--dry-run] : Move face-service to another GPU or CPU fallback (2s cutover)
  - release --gpu 2 [--face-fallback cpu] [--llm-fallback 0] [--dry-run]
                                     : Evacuate all this-Pod services from target GPU
  - release-switch --version <ver>   : Switch immutable maas/llm/releases/current symlink safely
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HOME = Path("/home/cloud")
SUP_CONF = HOME / "deploy" / "supervisord.conf"
SUP_CTL = HOME / ".local" / "bin" / "supervisorctl"
ACTIVE_A_ENV = HOME / "deploy" / "engines" / "active-a.env"
DEFAULT_LLM_PROFILE = HOME / "maas" / "llm" / "profiles" / "qwen4-uncensored.json"


def get_active_llm_profile() -> Path:
    """Resolve the active LLM profile JSON from active-a.env (fallback: qwen4-uncensored.json)."""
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
    """Resolve the active LLM engine log path from the active profile JSON."""
    prof = get_active_llm_profile()
    try:
        lp = json.loads(prof.read_text(encoding="utf-8")).get("log")
        if lp:
            return Path(str(lp))
    except Exception:
        pass
    return HOME / "data" / "strata" / "models" / "Qwen4-35B-A3B-unc" / "logs" / "qwen4-uncensored.log"


LLM_PROFILE = get_active_llm_profile()
RELEASES_DIR = HOME / "maas" / "llm" / "releases"
FACE_ENV_FILE = HOME / "deploy" / "face-gpu.env"
SWITCH_LOCK = HOME / "deploy" / "engines" / "switch.lock"
BACKUP_DIR = HOME / "deploy" / "backups"
AUDIT_LOG = HOME / "logs" / "infra-console-audit.jsonl"

LLM_SUP_NAME = "strata-a"
FACE_SUP_NAME = "face-service"
WATCHDOG_SUP_NAME = "health-watchdog"
LLM_HEALTH_URL = "http://127.0.0.1:8093/health"
FACE_HEALTH_URL = "http://127.0.0.1:8095/face/health"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_audit(action: str, params: dict[str, Any], ok: bool, detail: str = "", actor: str = "cli") -> None:
    try:
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": _now_iso(),
            "actor": actor,
            "action": action,
            "params": params,
            "ok": ok,
            "detail": detail[:500],
        }
        with open(AUDIT_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def run_cmd(cmd: list[str], timeout: float = 30.0) -> tuple[int, str, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def sup_ctl(*args: str, timeout: float = 35.0) -> tuple[int, str, str]:
    ctl = str(SUP_CTL) if SUP_CTL.exists() else "supervisorctl"
    return run_cmd([ctl, "-c", str(SUP_CONF), *args], timeout=timeout)


def get_supervisor_status() -> dict[str, dict[str, str]]:
    rc, out, err = sup_ctl("status")
    res: dict[str, dict[str, str]] = {}
    for line in (out or "").splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2:
            res[parts[0]] = {"state": parts[1], "info": parts[2] if len(parts) > 2 else ""}
    if not res and err:
        res["_error"] = {"state": "ERROR", "info": err}
    return res


def query_nvidia_gpus() -> list[dict[str, Any]]:
    rc, out, _ = run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
        "--format=csv,noheader,nounits",
    ], timeout=10.0)
    if rc != 0 or not out:
        return []
    gpus: list[dict[str, Any]] = []
    by_uuid: dict[str, dict[str, Any]] = {}
    for line in out.splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 9:
            continue
        def _f(v: str) -> float | None:
            try:
                return float(v)
            except Exception:
                return None
        g = {
            "index": int(cols[0]),
            "name": cols[1],
            "uuid": cols[2],
            "mem_used_mib": int(float(cols[3])),
            "mem_total_mib": int(float(cols[4])),
            "mem_free_mib": max(0, int(float(cols[4])) - int(float(cols[3]))),
            "util_pct": _f(cols[5]),
            "temp_c": _f(cols[6]),
            "power_w": _f(cols[7]),
            "power_limit_w": _f(cols[8]),
            "processes": [],
            "pod_owners": [],
        }
        gpus.append(g)
        by_uuid[g["uuid"]] = g

    rc2, out2, _ = run_cmd([
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ], timeout=10.0)
    if rc2 == 0 and out2:
        for line in out2.splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) < 4:
                continue
            g = by_uuid.get(cols[0])
            if not g:
                continue
            try:
                mem = int(float(cols[3]))
            except Exception:
                mem = 0
            g["processes"].append({
                "pid": cols[1],
                "name": cols[2],
                "mem_mib": mem,
            })
    return gpus


def read_llm_gpus() -> list[int]:
    try:
        cfg = json.loads(get_active_llm_profile().read_text(encoding="utf-8"))
        g = cfg.get("gpu", [])
        if isinstance(g, int):
            return [g]
        if isinstance(g, str):
            return [int(x.strip()) for x in g.split(",") if x.strip().isdigit()]
        if isinstance(g, list):
            return [int(x) for x in g]
    except Exception:
        pass
    return []


def read_face_gpu() -> str:
    if FACE_ENV_FILE.exists():
        for line in FACE_ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("FACE_GPU="):
                val = line.split("=", 1)[1].strip().strip(chr(34) + chr(39))
                return val.lower() if val else "cpu"
    return "2"


def probe_http_ok(url: str, timeout: float = 2.0) -> tuple[bool, int, str]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read(4096).decode("utf-8", errors="replace")
            return r.status == 200, r.status, body
    except Exception as e:
        return False, 0, str(e)


def wait_health(url: str, timeout_s: float = 90.0, log_fn=None) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        ok, code, body = probe_http_ok(url, timeout=3.0)
        if ok:
            try:
                d = json.loads(body)
                if d.get("loaded") is False:
                    time.sleep(2.0)
                    continue
                if d.get("status") in ("ok", "ready", "healthy") or d.get("ok") is True:
                    if log_fn:
                        log_fn(f"Health ready ({url}): HTTP {code}")
                    return True
            except Exception:
                if log_fn:
                    log_fn(f"Health ready ({url}): HTTP {code}")
                return True
        time.sleep(1.5)
    return False


def get_full_status() -> dict[str, Any]:
    gpus = query_nvidia_gpus()
    sup = get_supervisor_status()
    llm_gpus = read_llm_gpus()
    face_gpu = read_face_gpu()
    llm_running = sup.get(LLM_SUP_NAME, {}).get("state") == "RUNNING"
    face_running = sup.get(FACE_SUP_NAME, {}).get("state") == "RUNNING"

    for g in gpus:
        idx = g["index"]
        if llm_running and idx in llm_gpus:
            role = "strata-llm (Layers 0-19)" if (len(llm_gpus) == 2 and idx == llm_gpus[0]) else (
                   "strata-llm (Layers 20-39+MTP)" if (len(llm_gpus) == 2 and idx == llm_gpus[1]) else "strata-llm")
            g["pod_owners"].append(role)
        if face_running and face_gpu.isdigit() and int(face_gpu) == idx:
            g["pod_owners"].append("face-service (~730 MiB)")
        # Flag external/other-pod usage when GPU has >=2 large procs or non-owned VRAM > 500 MiB
        if not g["pod_owners"] and g["mem_used_mib"] > 500:
            g["pod_owners"].append("external/other-pod")
        elif face_running and face_gpu.isdigit() and int(face_gpu) == idx and g["mem_used_mib"] > 2000:
            g["pod_owners"].append("shared with other pods")

    llm_ok, _, llm_body = probe_http_ok(LLM_HEALTH_URL, timeout=1.5)
    face_ok, _, face_body = probe_http_ok(FACE_HEALTH_URL, timeout=1.5)
    current_rel = ""
    cur_link = RELEASES_DIR / "current"
    if cur_link.is_symlink():
        current_rel = os.path.basename(os.readlink(cur_link))

    return {
        "ts": _now_iso(),
        "gpus": gpus,
        "services": {
            "llm": {
                "supervisor": LLM_SUP_NAME,
                "state": sup.get(LLM_SUP_NAME, {}).get("state", "UNKNOWN"),
                "gpus": llm_gpus,
                "healthy": llm_ok,
                "release": current_rel,
            },
            "face": {
                "supervisor": FACE_SUP_NAME,
                "state": sup.get(FACE_SUP_NAME, {}).get("state", "UNKNOWN"),
                "gpu": face_gpu,
                "healthy": face_ok,
            },
            "watchdog": {
                "supervisor": WATCHDOG_SUP_NAME,
                "state": sup.get(WATCHDOG_SUP_NAME, {}).get("state", "UNKNOWN"),
            },
        },
        "supervisor": sup,
    }


def _with_watchdog_paused(fn, log_fn=None):
    sup = get_supervisor_status()
    was_running = sup.get(WATCHDOG_SUP_NAME, {}).get("state") == "RUNNING"
    if was_running:
        if log_fn:
            log_fn("Pausing health-watchdog during cutover...")
        sup_ctl("stop", WATCHDOG_SUP_NAME)
    try:
        return fn()
    finally:
        if was_running:
            if log_fn:
                log_fn("Resuming health-watchdog...")
            sup_ctl("start", WATCHDOG_SUP_NAME)


def set_face_gpu(target: str, dry_run: bool = False, actor: str = "cli", log_fn=None) -> dict[str, Any]:
    target = str(target).strip().lower()
    gpus = query_nvidia_gpus()
    valid_ids = {str(g["index"]) for g in gpus}
    if target != "cpu" and target not in valid_ids:
        raise ValueError(f"Invalid target GPU {target}. Valid: {sorted(valid_ids)} or cpu")

    prev = read_face_gpu()
    if dry_run:
        return {"ok": True, "dry_run": True, "prev": prev, "target": target}

    if log_fn:
        log_fn(f"Updating face-service GPU: {prev} -> {target}")
    FACE_ENV_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FACE_ENV_FILE.with_suffix(".env.tmp")
    tmp.write_text(f"# Managed by tools/gpu-ctl.py at {_now_iso()}\nFACE_GPU={target}\n", encoding="utf-8")
    os.replace(tmp, FACE_ENV_FILE)

    rc, out, err = sup_ctl("restart", FACE_SUP_NAME, timeout=35.0)
    if log_fn:
        log_fn(f"supervisorctl restart {FACE_SUP_NAME}: rc={rc} {out} {err}")
    healthy = wait_health(FACE_HEALTH_URL, timeout_s=25.0, log_fn=log_fn)
    res = {"ok": rc == 0 and healthy, "prev": prev, "target": target, "healthy": healthy, "out": out, "err": err}
    write_audit("gpu.face", {"prev": prev, "target": target}, res["ok"], f"healthy={healthy}", actor=actor)
    return res


def set_llm_gpus(gpus: list[int], dry_run: bool = False, actor: str = "cli", log_fn=None) -> dict[str, Any]:
    avail = {g["index"] for g in query_nvidia_gpus()}
    clean: list[int] = []
    for x in gpus:
        xi = int(x)
        if xi not in avail:
            raise ValueError(f"Invalid GPU index {xi}. Available: {sorted(avail)}")
        if xi not in clean:
            clean.append(xi)
    if not clean:
        raise ValueError("At least 1 GPU is required for strata-llm (use unload to free all GPUs)")

    def _adapt_profile_for_gpus(cfg: dict[str, Any], gpus_target: list[int]) -> dict[str, Any]:
        """Auto-adapt layer-split / batch-groups / prefill-borrow / env for 1-GPU vs multi-GPU."""
        args = list(cfg.get("args") or [])
        env = dict(cfg.get("env") or {})
        use_df2 = "--draft" in args and "dflash2" in args

        def _strip_flag(a_list: list[str], flag: str, has_val: bool) -> list[str]:
            out_a: list[str] = []
            idx = 0
            while idx < len(a_list):
                if a_list[idx] == flag:
                    idx += 2 if has_val else 1
                else:
                    out_a.append(a_list[idx])
                    idx += 1
            return out_a

        def _set_kv(a_list: list[str], flag: str, val: str) -> list[str]:
            a_list = _strip_flag(a_list, flag, True)
            a_list.extend([flag, val])
            return a_list

        if len(gpus_target) == 1:
            args = _strip_flag(args, "--layer-split", True)
            args = _strip_flag(args, "--batch-groups", True)
            args = _strip_flag(args, "--no-prefill-borrow", False)
            args = _set_kv(args, "--prefill", "2048")
            env["STRATA_PIPED_MTP"] = "0"
            env["STRATA_PIPED_DF2"] = "0"
            env["STRATA_SPLIT_OVERLAP"] = "0"
            env["STRATA_BATCH_SELF_COMMIT"] = "0"
            env["STRATA_PIPED_CONCURRENT"] = "0"
            env["STRATA_HANDOFF_PIPE"] = "0"
        elif len(gpus_target) == 2:
            args = _set_kv(args, "--layer-split", "19" if use_df2 else "22")
            if use_df2:
                args = _set_kv(args, "--batch", "6")
            args = _set_kv(args, "--batch-groups", "3" if use_df2 else "4")
            args = _set_kv(args, "--prefill", "1024")
            if "--no-prefill-borrow" not in args:
                args.append("--no-prefill-borrow")
            env["STRATA_SPLIT_OVERLAP"] = "1"
            env["STRATA_PREFILL_STREAM_MIN"] = "64"
            env["STRATA_PIPED_CONCURRENT"] = "1"
            env["STRATA_PIPED_CONCURRENT_MIN"] = "512"
            env["STRATA_HANDOFF_PIPE"] = "4"
            env["STRATA_SIDE_MIXER"] = "2"
            env["STRATA_ATTN_V3"] = "1"
            env["STRATA_GRAPH_PRIO"] = "1"
            env["STRATA_LFUSE"] = "1"
            env["STRATA_QFUSE"] = "1"
            env["STRATA_DF_PLE"] = "1"
            env["STRATA_VERIFY_QDEDUP"] = "1"
            env["STRATA_KV_FREE_IDLE"] = "0"
            env["STRATA_HYBRID_PREFIX_MIB"] = "0"
            if use_df2:
                args = _set_kv(args, "--short-read", "16")
                args = _set_kv(args, "--conversation-cache-min-tokens", "512")
                env["STRATA_PIPED_MTP"] = "0"
                env["STRATA_PIPED_DF2"] = "1"
                env["STRATA_PIPED_DF2_RPG"] = "8"
                env["STRATA_DF2_STAGE"] = "first"
                env["STRATA_PIPED_DF2_SUFFIX"] = "1"
                env["STRATA_GU_SWIGLU"] = "1"
                env["STRATA_BATCH_ATTN_ROWS"] = "1"
                env["STRATA_ADMIT_MERGE_FIRST"] = "1"
                env["STRATA_SOLO_MERGE_FIRST"] = "1"
                env["STRATA_TURN_CKPT_MIN"] = "256"
                env["STRATA_NATIVE_ROUTER_256"] = "0"
                env["STRATA_BATCH_SELF_COMMIT"] = "0"
                env["CUDA_MODULE_LOADING"] = "LAZY"
        else:
            args = _set_kv(args, "--layer-split", "auto")
            args = _set_kv(args, "--batch-groups", "auto")
            args = _set_kv(args, "--prefill", "1024")
            if "--no-prefill-borrow" not in args:
                args.append("--no-prefill-borrow")
            env["STRATA_SPLIT_OVERLAP"] = "1"
            env["STRATA_PREFILL_STREAM_MIN"] = "64"
            env["STRATA_PIPED_CONCURRENT"] = "0"

        cfg["gpu"] = gpus_target
        cfg["args"] = args
        cfg["env"] = env
        return cfg

    prof = get_active_llm_profile()
    prev = read_llm_gpus()
    if dry_run:
        mode = "single-gpu" if len(clean) == 1 else f"{len(clean)}-gpu-split"
        return {"ok": True, "dry_run": True, "prev": prev, "target": clean, "profile": str(prof), "adapted_mode": mode}

    SWITCH_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(SWITCH_LOCK, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        cfg = json.loads(prof.read_text(encoding="utf-8"))
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        bak = BACKUP_DIR / f"{prof.name}.{int(time.time())}"
        shutil.copy2(prof, bak)
        cfg = _adapt_profile_for_gpus(cfg, clean)
        tmp = prof.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, prof)
        if log_fn:
            log_fn(f"Updated {prof.name}: gpu {prev} -> {clean} (backup: {bak.name})")

        def _do():
            rc, out, err = sup_ctl("restart", LLM_SUP_NAME, timeout=45.0)
            if log_fn:
                log_fn(f"supervisorctl restart {LLM_SUP_NAME}: rc={rc} {out} {err}")
            healthy = wait_health(LLM_HEALTH_URL, timeout_s=300.0, log_fn=log_fn)
            return rc, out, err, healthy

        rc, out, err, healthy = _with_watchdog_paused(_do, log_fn=log_fn)
    res = {"ok": rc == 0 and healthy, "prev": prev, "target": clean, "healthy": healthy, "out": out, "err": err}
    write_audit("gpu.llm", {"prev": prev, "target": clean}, res["ok"], f"healthy={healthy}", actor=actor)
    return res


def release_gpu(
    gpu_idx: int,
    face_fallback: str = "cpu",
    llm_fallback: list[int] | None = None,
    dry_run: bool = False,
    actor: str = "cli",
    log_fn=None,
) -> dict[str, Any]:
    avail = [g["index"] for g in query_nvidia_gpus()]
    if gpu_idx not in avail:
        raise ValueError(f"GPU {gpu_idx} does not exist. Available: {avail}")

    actions: list[dict[str, Any]] = []
    cur_face = read_face_gpu()
    cur_llm = read_llm_gpus()

    if cur_face.isdigit() and int(cur_face) == gpu_idx:
        if face_fallback != "cpu" and int(face_fallback) == gpu_idx:
            face_fallback = "cpu"
        r = set_face_gpu(face_fallback, dry_run=dry_run, actor=actor, log_fn=log_fn)
        actions.append({"service": "face-service", **r})

    if gpu_idx in cur_llm:
        if llm_fallback:
            new_llm = [int(x) for x in llm_fallback if int(x) != gpu_idx]
        else:
            new_llm = [x for x in cur_llm if x != gpu_idx]
        if not new_llm:
            # Pick any other available GPU
            others = [x for x in avail if x != gpu_idx]
            if not others:
                raise ValueError("Cannot evacuate LLM: no other GPU available")
            new_llm = [others[0]]
        r = set_llm_gpus(new_llm, dry_run=dry_run, actor=actor, log_fn=log_fn)
        actions.append({"service": "strata-llm", **r})

    ok = all(a.get("ok", False) for a in actions) if actions else True
    detail = "No Pod services were using this GPU" if not actions else f"{len(actions)} service(s) evacuated"
    if not dry_run:
        write_audit("gpu.release", {"gpu": gpu_idx, "actions": len(actions)}, ok, detail, actor=actor)
    return {"ok": ok, "dry_run": dry_run, "gpu": gpu_idx, "actions": actions, "detail": detail}


def switch_release(version: str, dry_run: bool = False, actor: str = "cli", log_fn=None) -> dict[str, Any]:
    if "/" in version or ".." in version or not version:
        raise ValueError("Invalid release version name")
    rel_dir = RELEASES_DIR / version
    if not rel_dir.is_dir():
        raise ValueError(f"Release not found: {version}")
    for req in ("strata", "strata-vision", "BUILD.json"):
        if not (rel_dir / req).exists():
            raise ValueError(f"Release {version} missing required artifact: {req}")

    cur_link = RELEASES_DIR / "current"
    prev = os.path.basename(os.readlink(cur_link)) if cur_link.is_symlink() else ""
    if dry_run:
        return {"ok": True, "dry_run": True, "prev": prev, "target": version}

    SWITCH_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(SWITCH_LOCK, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        tmp_link = RELEASES_DIR / f".current.tmp.{os.getpid()}"
        tmp_link.unlink(missing_ok=True)
        os.symlink(version, tmp_link)
        os.replace(tmp_link, cur_link)
        if log_fn:
            log_fn(f"Switched symlink releases/current: {prev} -> {version}")

        def _do():
            rc, out, err = sup_ctl("restart", LLM_SUP_NAME, timeout=45.0)
            if log_fn:
                log_fn(f"supervisorctl restart {LLM_SUP_NAME}: rc={rc} {out} {err}")
            healthy = wait_health(LLM_HEALTH_URL, timeout_s=300.0, log_fn=log_fn)
            return rc, out, err, healthy

        rc, out, err, healthy = _with_watchdog_paused(_do, log_fn=log_fn)
    res = {"ok": rc == 0 and healthy, "prev": prev, "target": version, "healthy": healthy, "out": out, "err": err}
    write_audit("release.switch", {"prev": prev, "target": version}, res["ok"], f"healthy={healthy}", actor=actor)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="SysuMirror MaaS GPU & Release Control CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Show GPU & service placement")
    p_st.add_argument("--json", action="store_true")

    p_llm = sub.add_parser("llm", help="Reassign strata-llm GPUs")
    p_llm.add_argument("--gpus", required=True, help="Comma-separated GPU indices, e.g. 0,1 or 0,2 or 0")
    p_llm.add_argument("--dry-run", action="store_true")

    p_face = sub.add_parser("face", help="Reassign face-service GPU or CPU")
    p_face.add_argument("--gpu", required=True, help="GPU index (0/1/2) or cpu")
    p_face.add_argument("--dry-run", action="store_true")

    p_rel = sub.add_parser("release", help="Evacuate all this-Pod services from target GPU")
    p_rel.add_argument("--gpu", type=int, required=True)
    p_rel.add_argument("--face-fallback", default="cpu")
    p_rel.add_argument("--llm-fallback", default="")
    p_rel.add_argument("--dry-run", action="store_true")

    p_sw = sub.add_parser("release-switch", help="Switch immutable LLM release version")
    p_sw.add_argument("--version", required=True)
    p_sw.add_argument("--dry-run", action="store_true")

    args = ap.parse_args()
    if args.cmd == "status":
        st = get_full_status()
        if args.json:
            print(json.dumps(st, ensure_ascii=False, indent=2))
        else:
            print(f"=== SysuMirror GPU Status ({st['ts']}) ===")
            for g in st["gpus"]:
                owners = ", ".join(g["pod_owners"]) or "idle"
                print(
                    f"  GPU {g['index']} ({g['name']}): {g['mem_used_mib']}/{g['mem_total_mib']} MiB "
                    f"(free {g['mem_free_mib']} MiB) | util={g['util_pct']}% temp={g['temp_c']}C "
                    f"| owners=[{owners}]"
                )
            sv = st["services"]
            print(f"  LLM ({sv['llm']['supervisor']}): state={sv['llm']['state']} gpus={sv['llm']['gpus']} release={sv['llm']['release']} healthy={sv['llm']['healthy']}")
            print(f"  Face ({sv['face']['supervisor']}): state={sv['face']['state']} gpu={sv['face']['gpu']} healthy={sv['face']['healthy']}")
            print(f"  Watchdog: {sv['watchdog']['state']}")
        return 0

    if args.cmd == "llm":
        gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
        r = set_llm_gpus(gpus, dry_run=args.dry_run, log_fn=print)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0 if r["ok"] else 1

    if args.cmd == "face":
        r = set_face_gpu(args.gpu, dry_run=args.dry_run, log_fn=print)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0 if r["ok"] else 1

    if args.cmd == "release":
        lf = [int(x.strip()) for x in args.llm_fallback.split(",") if x.strip()] if args.llm_fallback else None
        r = release_gpu(args.gpu, face_fallback=args.face_fallback, llm_fallback=lf, dry_run=args.dry_run, log_fn=print)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0 if r["ok"] else 1

    if args.cmd == "release-switch":
        r = switch_release(args.version, dry_run=args.dry_run, log_fn=print)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0 if r["ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
