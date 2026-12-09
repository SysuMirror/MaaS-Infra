#!/usr/bin/env python3
"""health-watchdog.py — 独立于网关的存活看门狗（2026-11-30 事故 P0-3）

背景：11-30 入口不可用 11.5h。引擎 prefill 停摆 → serve 层控制锁无超时 → 请求堆积
→ 网关 fd 1024 打满（EMFILE）→ accept 忙等；全程没有任何探活/告警，靠人发现。

本脚本只做三件事，不碰业务代码、不依赖第三方库：
  1) 每 15s 检查网关（fd 水位、线程数、/health）与两条 lane 的“引擎日志是否还在动”；
  2) 发现停滞/耗尽时，先把现场抓到 ~/logs/watchdog/<时间>-<对象>/；
  3) 满足阈值时用 supervisorctl 重启对应进程（lane 默认开；网关需 --restart-gateway）。

判据（默认值可用环境变量覆盖）：
  - lane 停滞：server 日志出现 `reading the prompt: … S s so far` 且 S >= 900，
    同时引擎侧日志 mtime 也已 >= 900s 没更新（引擎真的没在写任何东西）。
    引擎冷启动（PLE 加载）会持续写日志，不会误判；server 日志里的
    `still starting (N s)` 也会直接跳过。
    2026-12-02 起再加一条独立判据：直接读 serve 的 /v1/status——控制行 idle >= 900s
    或任一在忙槽 idle >= 1800s 也算停滞（引擎日志仍在动时同样能发现，11-30 的掩盖形态）。
  - 网关耗尽：fd 使用率 >= 90% 或 /health 连续 8 次（约 2 分钟）失败。

用法：
  python3 ~/tools/health-watchdog.py                 # 前台运行（supervisor 托管入口）
  python3 ~/tools/health-watchdog.py --once          # 只检查一轮，打印结果后退出（自测）
  python3 ~/tools/health-watchdog.py --no-restart    # 只告警/抓现场，不重启
  python3 ~/tools/health-watchdog.py --restart-gateway

红线：重启 lane 会中断该 lane 在途请求（约 1–10 分钟冷启动）。这是事故恢复动作；
默认开启 lane 自愈，但每次都会先抓现场并在 ~/logs/health-watchdog.log 留痕。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

HOME = Path("/home/cloud")
LOGDIR = HOME / "logs"
WATCH_LOG = LOGDIR / "health-watchdog.log"
STATE_PATH = LOGDIR / "health-watchdog.state.json"
CAPTURE_ROOT = LOGDIR / "watchdog"
SUP_CONF = HOME / "deploy" / "supervisord.conf"
SUP_CTL_CANDIDATES = [HOME / ".local" / "bin" / "supervisorctl", Path("/usr/bin/supervisorctl")]

INTERVAL = float(os.environ.get("WATCHDOG_INTERVAL", "15"))
STALL_S = float(os.environ.get("WATCHDOG_STALL_S", "900"))
# 逐槽/控制行判据（2026-12-02）：引擎日志还在动、但某个槽或控制行已经不前进——11-30 被全局心跳掩盖的形态。
CONTROL_STALL_S = float(os.environ.get("WATCHDOG_CONTROL_STALL_S", "900"))
SLOT_STALL_S = float(os.environ.get("WATCHDOG_SLOT_STALL_S", "1800"))
# [SSE 2026-12-06] 全局引擎静默判据：上面两条都看 serve 侧的 per-request 计时器（ctl_holder.last_at / slot.idle_s），
# 而网关 first_byte_timeout_s(300s) 每 300s 掐断卡住的请求、serve 立刻把下一条排队请求扶上 ctl_holder → 计时器被重置，
# 900s 阈值永远到不了（12-06 agent 负载下反复卡死却不自愈的放大原因）。引擎自己的日志静默是全局地面真相，不随 admit 重置：
# 有活在排队/在忙、但引擎日志 >= 本阈值没写任何东西 = 真停滞。合法 prefill/decode 每 ~1-2s 就写一行，远小于它。
ENGINE_SILENT_STALL_S = float(os.environ.get("WATCHDOG_ENGINE_SILENT_STALL_S", "300"))
KEY_FILE = HOME / "logs" / "strata-api-key.txt"
GATEWAY_HEALTH_URL = os.environ.get("WATCHDOG_HEALTH_URL", "http://127.0.0.1:8080/health")
FD_WARN = float(os.environ.get("WATCHDOG_FD_WARN", "0.80"))
FD_CRIT = float(os.environ.get("WATCHDOG_FD_CRIT", "0.90"))
HEALTH_FAILS = int(os.environ.get("WATCHDOG_HEALTH_FAILS", "8"))
LANE_COOLDOWN_S = float(os.environ.get("WATCHDOG_LANE_COOLDOWN_S", "1800"))
LANE_MAX_PER_6H = int(os.environ.get("WATCHDOG_LANE_MAX_PER_6H", "3"))
GW_COOLDOWN_S = float(os.environ.get("WATCHDOG_GW_COOLDOWN_S", "900"))

BJ = timezone(timedelta(hours=8))
PROMPT_RE = re.compile(r"reading the prompt: ([\d,]+)(?: of ([\d,]+))? tokens, (\d+) s so far")


def now() -> datetime:
    return datetime.now(BJ)


def stamp() -> str:
    return now().strftime("%Y%m%d-%H%M%S")


def log(msg: str) -> None:
    line = f"[{now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        LOGDIR.mkdir(parents=True, exist_ok=True)
        with open(WATCH_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def load_state() -> dict:
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    try:
        LOGDIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(STATE_PATH)
    except OSError:
        pass


def tail_text(path: Path, max_bytes: int = 400_000) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def run(cmd: list[str], timeout: float = 10.0) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"[watchdog] {cmd!r} failed: {e!r}\n"


def supervisorctl(*args: str, timeout: float = 30.0) -> str:
    ctl = next((p for p in SUP_CTL_CANDIDATES if p.exists()), None)
    if ctl is None:
        return "[watchdog] supervisorctl not found\n"
    return run([str(ctl), "-c", str(SUP_CONF), *args], timeout=timeout)


def find_pid(pattern: str) -> int | None:
    """按 /proc/<pid>/cmdline 找进程（不用 pgrep -f，避免匹配到自身）。"""
    me = os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if pattern in cmd:
            return pid
    return None


def proc_limits(pid: int) -> dict:
    out = {"fds": -1, "fd_limit": -1, "threads": -1}
    try:
        out["fds"] = len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        pass
    try:
        for line in Path(f"/proc/{pid}/limits").read_text(errors="replace").splitlines():
            if line.startswith("Max open files"):
                parts = line.split()
                out["fd_limit"] = int(parts[3])  # soft limit
                break
    except (OSError, ValueError, IndexError):
        pass
    try:
        for line in Path(f"/proc/{pid}/status").read_text(errors="replace").splitlines():
            if line.startswith("Threads:"):
                out["threads"] = int(line.split()[1])
                break
    except (OSError, ValueError, IndexError):
        pass
    return out


def http_status(url: str, timeout: float = 5.0) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return int(r.status), r.read(512).decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001 - 任何失败都算不健康
        return 0, repr(e)


def parse_env_file(path: Path) -> dict:
    env = {}
    try:
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    except OSError:
        pass
    return env


def lanes() -> list[dict]:
    out = []
    for name in ("a", "b"):
        env = parse_env_file(HOME / "deploy" / "engines" / f"active-{name}.env")
        cwd = Path(env.get("CWD", "")) if env.get("CWD") else None
        # [SSE 2026-12-06] the engine's own log is the profile's "log" key (serve redirects engine stderr there).
        # cwd/logs/strata-<name>.log does not exist for the qwen4 lanes -> file_age=inf blinded the silence check.
        engine_log = (cwd / "logs" / f"strata-{name}.log") if cwd else None
        engine_exe = None
        if env.get("CONFIG"):
            try:
                cfg = json.loads(Path(env["CONFIG"]).read_text(encoding="utf-8"))
                if cfg.get("log"):
                    engine_log = Path(cfg["log"])
                if cfg.get("exe"):
                    engine_exe = str(cfg["exe"])
            except (OSError, ValueError):
                pass
        out.append({
            "name": name,
            "program": f"strata-{name}",
            "server_log": HOME / "deploy" / "logs" / f"strata-{name}.out.log",
            "engine_log": engine_log,
            "engine_exe": engine_exe,
            "cwd": cwd,
            "port": int(env.get("PORT") or (8091 if name == "a" else 8092)),
        })
    return out


def last_prompt_progress(server_tail: str) -> tuple[int, int] | None:
    """(prompt_tokens, elapsed_s) of the last progress line, or None."""
    m = None
    for m in PROMPT_RE.finditer(server_tail):
        pass
    if m is None:
        return None
    return int(m.group(1).replace(",", "")), int(m.group(3))


def file_age(path: Path) -> float:
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return float("inf")


def capture(tag: str, lane: dict | None, gw_pid: int | None, extra: str = "") -> Path:
    d = CAPTURE_ROOT / f"{stamp()}-{tag}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.txt").write_text(
        f"time: {now().isoformat()}\ntag: {tag}\n{extra}\n", encoding="utf-8")
    (d / "supervisorctl.txt").write_text(supervisorctl("status"), encoding="utf-8")
    (d / "ps.txt").write_text(
        run(["ps", "-eo", "pid,ppid,nlwp,stat,pcpu,pmem,etime,rss,cmd", "--no-headers"]),
        encoding="utf-8")
    (d / "ss.txt").write_text(run(["ss", "-ltnp"]), encoding="utf-8")
    (d / "nvidia-smi.txt").write_text(run(["nvidia-smi"]), encoding="utf-8")
    (d / "free.txt").write_text(run(["free", "-m"]), encoding="utf-8")
    (d / "df.txt").write_text(run(["df", "-h", "/home/cloud", "/data"]), encoding="utf-8")

    if gw_pid:
        (d / "gateway-status.txt").write_text(
            f"pid={gw_pid}\nlimits={proc_limits(gw_pid)!r}\nhealth={http_status(GATEWAY_HEALTH_URL)!r}\n",
            encoding="utf-8")
        (d / "gateway-err-tail.txt").write_text(
            tail_text(HOME / "deploy" / "logs" / "rag-proxy.err.log", 200_000)[-200_000:],
            encoding="utf-8")
    if lane:
        if lane["server_log"]:
            (d / "server-log-tail.txt").write_text(
                tail_text(lane["server_log"], 200_000), encoding="utf-8")
        engine_pid = None
        if lane["server_log"]:
            engine_pid = (find_pid(lane["engine_exe"]) if lane.get("engine_exe") else None) or (
                find_pid(f"{lane['cwd']}/build/strata") if lane["cwd"] else None
            )
        if lane["engine_log"]:
            (d / "engine-log-tail.txt").write_text(
                tail_text(lane["engine_log"], 200_000), encoding="utf-8")
            (d / "engine-stall-lines.txt").write_text(
                "\n".join(l for l in tail_text(lane["engine_log"], 2_000_000).splitlines()
                          if "no progress for" in l or "stall report" in l)[-200_000:],
                encoding="utf-8")
        if engine_pid:
            (d / "engine-threads.txt").write_text(
                run(["ps", "-L", "-p", str(engine_pid), "-o",
                     "pid,tid,stat,pcpu,wchan:32,comm"]), encoding="utf-8")
            (d / "engine-status.txt").write_text(
                Path(f"/proc/{engine_pid}/status").read_text(errors="replace")
                if Path(f"/proc/{engine_pid}/status").exists() else "",
                encoding="utf-8")
        py_spy = shutil.which("py-spy")
        if py_spy:
            srv_pid = find_pid("Strata/serve/server.py")
            if srv_pid:
                (d / "server-pyspy.txt").write_text(
                    run([py_spy, "dump", "--pid", str(srv_pid)], timeout=20), encoding="utf-8")
    log(f"captured {d}")
    return d


def lane_stall(lane: dict) -> tuple[bool, str]:
    """True when the server keeps printing a prompt wait but the engine writes nothing."""
    st = tail_text(lane["server_log"], 300_000)
    recent = st[-8000:]
    if "still starting" in recent:
        return False, "engine is starting"
    prog = last_prompt_progress(st)
    if prog is None:
        return False, "no prompt progress line"
    tokens, elapsed = prog
    if elapsed < STALL_S:
        return False, f"last prompt wait {elapsed}s (< {STALL_S:.0f}s)"
    if lane["engine_log"] is None:
        return False, "no engine log path"
    age = file_age(lane["engine_log"])
    if age < STALL_S:
        return False, f"engine log active {age:.0f}s ago"
    return True, (f"server waiting {elapsed}s on {tokens} prompt tokens; "
                  f"engine log silent for {age:.0f}s")


def lane_live_stall(lane: dict) -> tuple[bool, str]:
    """[SSE 2026-12-02] 引擎日志还在动时也能发现的停滞：逐槽 idle / 控制行 idle。

    11-30 事故里全局心跳被其它槽的正常窗口掩盖；serve 的逐槽视图恰好能独立回答
    “某个槽/控制行多久没有前进了”。控制行 900 s、槽 1800 s（合法长 prefill 远小于它）。
    """
    try:
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return False, "no api key file"
    req = urllib.request.Request(f"http://127.0.0.1:{lane['port']}/v1/status")
    req.add_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            d = json.loads(r.read())
    except Exception as e:  # noqa: BLE001 - 启动中/不可达都不算停滞
        return False, f"status unavailable ({e!r})"
    c = d.get("concurrency") or {}
    now = time.time()
    holder = c.get("ctl_holder") or {}
    if holder.get("last_at"):
        try:
            idle = now - float(holder["last_at"])
        except (TypeError, ValueError):
            idle = 0.0
        if idle >= CONTROL_STALL_S:
            return True, (f"ctl_holder idle {idle:.0f}s (phase {holder.get('phase')}, "
                          f"request {holder.get('request')})")
    for s in c.get("slots") or []:
        if not s.get("busy"):
            continue
        idle = s.get("idle_s")
        try:
            idle = float(idle) if idle is not None else None
        except (TypeError, ValueError):
            idle = None
        if idle is not None and idle >= SLOT_STALL_S:
            return True, (f"slot {s.get('id')} {s.get('phase')} idle {idle:.0f}s "
                          f"(request {s.get('request')}, generated {s.get('generated')})")
    # [SSE 2026-12-06] global engine-silence: survives the per-request timer resets (see ENGINE_SILENT_STALL_S).
    # Work pending but the engine's own log has written nothing for the threshold. "Pending" includes the top-level
    # status (busy/running/queued), not just concurrency slots/holder: a request can be stuck in the HTTP layer
    # (reading-the-prompt counter frozen) while ctl_holder=null and no slot is busy yet - the 12-06 post-drain shape.
    pending = (bool(d.get("busy")) or bool(d.get("running")) or bool(d.get("queued"))
               or bool(c.get("waiting")) or bool(holder)
               or any(s.get("busy") for s in c.get("slots") or []))
    if pending and lane.get("engine_log") is not None:
        age = file_age(lane["engine_log"])
        # [SSE fix 2026-12-07] the engine's own log is quiet during a long decode, but serve stdout
        # (server_log) prints progress every second. If it is fresh the engine is advancing, not stalled.
        # Without this the 300s silence rule killed a 324s/14696-token Write mid-generation (19:42 flap).
        serve_age = file_age(lane["server_log"]) if lane.get("server_log") else None
        if age >= ENGINE_SILENT_STALL_S and (serve_age is None or serve_age >= ENGINE_SILENT_STALL_S):
            return True, (f"engine log silent {age:.0f}s while work pending "
                          f"(running {d.get('running')}, queued {d.get('queued')}, waiting {c.get('waiting')}, "
                          f"holder {holder.get('request')}, "
                          f"busy {sum(1 for s in c.get('slots') or [] if s.get('busy'))})")
    return False, "slots ok"


def can_restart(state: dict, key: str, cooldown: float, max_n: int) -> tuple[bool, str]:
    hist = [t for t in state.get(key, []) if time.time() - t < 6 * 3600]
    state[key] = hist
    if hist and time.time() - hist[-1] < cooldown:
        return False, f"cooldown ({time.time() - hist[-1]:.0f}s < {cooldown:.0f}s)"
    if len(hist) >= max_n:
        return False, f"already restarted {len(hist)} times in 6h"
    hist.append(time.time())
    return True, "ok"


def any_lane_starting() -> bool:
    """[SSE 2026-12-02] a lane's cold start makes /health's upstream probes slow: not a gateway fault.

    15:09–15:11 的 5 次 health FAIL 全部落在 A 道重启窗口；gateway 本身 RUNNING、pid 未变。
    """
    for lane in lanes():
        if "still starting" in tail_text(lane["server_log"], 8000):
            return True
    return False


def check_once(args, state: dict) -> list[str]:
    events = []
    gw_pid = find_pid("rag-proxy/rag_proxy.py")
    gw = proc_limits(gw_pid) if gw_pid else {"fds": -1, "fd_limit": -1, "threads": -1}
    status, body = http_status(GATEWAY_HEALTH_URL)
    starting = any_lane_starting()

    # 网关健康失败计数（lane 冷启动期间 /health 的探上游会变慢，不算网关故障）
    prev = int(state.get("gateway_health_fails", 0))
    fails = 0 if status != 0 else (0 if starting else prev + 1)
    state["gateway_health_fails"] = fails

    fd_ratio = (gw["fds"] / gw["fd_limit"]) if gw["fd_limit"] and gw["fds"] >= 0 else -1
    gw_bad = status == 0 and fails >= HEALTH_FAILS
    gw_crit = (0 <= FD_CRIT <= fd_ratio) or gw_bad
    if args.once:
        log(f"gateway: pid={gw_pid} fds={gw['fds']}/{gw['fd_limit']} "
            f"({fd_ratio:.0%}) threads={gw['threads']} health={'ok' if status else 'FAIL'} fails={fails}"
            + (" (lane starting; not counted)" if starting and not status else ""))
    if fd_ratio >= FD_WARN or fails >= 2:
        events.append(
            f"gateway: pid={gw_pid} fds={gw['fds']}/{gw['fd_limit']} ({fd_ratio:.0%}) "
            f"threads={gw['threads']} health={'ok' if status else 'FAIL'} fails={fails}")
    if gw_crit:
        capture("gateway", None, gw_pid, extra=f"fd_ratio={fd_ratio:.2f} health_fails={fails}")
        if args.restart_gateway and not args.no_restart:
            ok, why = can_restart(state, "gateway_restarts", GW_COOLDOWN_S, 4)
            log(f"gateway critical; restart={'yes' if ok else 'no'} ({why})")
            if ok:
                log("restarting rag-proxy: " + supervisorctl("restart", "rag-proxy", timeout=120).strip().replace("\n", " | "))
        else:
            log("gateway critical (restart disabled; use --restart-gateway)")

    # lane 停滞
    for lane in lanes():
        try:
            stalled, why = lane_stall(lane)
            if not stalled and "starting" not in why:
                # [SSE 2026-12-02] 引擎日志还在动也要看逐槽/控制行：11-30 的停滞就是这样被掩盖的。
                live, lwhy = lane_live_stall(lane)
                if live:
                    stalled, why = True, "slots: " + lwhy
                elif args.once:
                    why = why + "; " + lwhy
        except Exception as e:  # noqa: BLE001
            log(f"lane {lane['name']}: check failed: {e!r}")
            continue
        if not stalled:
            if args.once:
                log(f"lane {lane['name']}: ok ({why})")
            continue
        events.append(f"lane {lane['name']} STALL: {why}")
        capture(f"lane-{lane['name']}", lane, gw_pid, extra=why)
        if args.no_restart:
            log(f"lane {lane['name']} stall; restart disabled (--no-restart)")
            continue
        ok, cwhy = can_restart(state, f"lane_{lane['name']}_restarts", LANE_COOLDOWN_S, LANE_MAX_PER_6H)
        log(f"lane {lane['name']} stall; restart={'yes' if ok else 'no'} ({cwhy})")
        if ok:
            # [SSE 2026-12-06] timeout 120s: stop waits stopwaitsecs(30) + start needs startsecs(15); the old 30s
            # client timeout raised TimeoutExpired even though supervisord went on to complete the restart.
            log(f"restarting {lane['program']}: " +
                supervisorctl("restart", lane["program"], timeout=120).strip().replace("\n", " | "))
    return events


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="run one check and exit (self-test)")
    ap.add_argument("--no-restart", action="store_true", help="alert + capture only")
    ap.add_argument("--restart-gateway", action="store_true", help="also restart rag-proxy when critical")
    args = ap.parse_args()

    LOGDIR.mkdir(parents=True, exist_ok=True)
    CAPTURE_ROOT.mkdir(parents=True, exist_ok=True)
    log(f"health-watchdog start: interval={INTERVAL}s stall={STALL_S}s "
        f"restart={'off' if args.no_restart else 'on'} gateway_restart={args.restart_gateway}")

    state = load_state()
    while True:
        try:
            events = check_once(args, state)
            save_state(state)
            if events and not args.once:
                for e in events:
                    log("ALERT " + e)
        except Exception:  # noqa: BLE001 - 看门狗自己不能死
            log("watchdog loop error:\n" + traceback.format_exc())
        if args.once:
            return 0
        time.sleep(INTERVAL)


if __name__ == "__main__":
    sys.exit(main())