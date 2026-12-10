#!/usr/bin/env python3
"""User-Facing Gateway (:8080) High-Load Stability & Resilience Stress Benchmark.

Tests the REAL public-facing gateway (rag-proxy :8080 -> strata-a :8093 + face-service :8095)
across 5 failure/overload scenarios:
  1. High-concurrency mixed OpenAI/Anthropic streaming burst (48 simultaneous requests)
     while continuously probing /health & /concurrency latency + gateway PID FDs/threads/RSS.
  2. Client mid-stream disconnect / cancellation storm (16 streams aborted right after token 1)
     verifying zero leaked engine slots, zero leaked INFLIGHT permits, zero hung threads.
  3. Long-context (>8K tok) saturation + dead-waiter test (6x 12K prompts, 2 aborted after 1s)
     + 8 concurrent short requests verifying short-request isolation & dead-waiter cleanup.
  4. Abuse / malformed / oversized payload resilience (malformed JSON, 40MB oversized body,
     unauthed protected routes, mixed /web/ + /face/health burst).
  5. Heavy connection burst (96 simultaneous connections) verifying graceful load shedding
     (clean 200/429/503 with Retry-After, zero 500/502 cascade, control plane stays fast).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

API_KEY = Path("/home/cloud/logs/strata-api-key.txt").read_text().strip()


def find_gw_pid() -> int | None:
    try:
        out = subprocess.check_output(["pgrep", "-f", "rag_proxy.py"], text=True).strip()
        for tok in out.splitlines():
            if tok.strip().isdigit():
                return int(tok.strip())
    except Exception:
        pass
    return None


def sample_proc(pid: int | None) -> dict:
    if not pid:
        return {"fds": -1, "threads": -1, "rss_mb": -1.0}
    fds = threads = -1
    rss_mb = -1.0
    try:
        fds = len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        pass
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("Threads:"):
                threads = int(line.split()[1])
            elif line.startswith("VmRSS:"):
                rss_mb = round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return {"fds": fds, "threads": threads, "rss_mb": rss_mb}


def http_get(host: str, port: int, path: str, timeout: float = 5.0) -> tuple[int, float, int]:
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(f"http://{host}:{port}{path}")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return r.status, round((time.perf_counter() - t0) * 1000, 1), len(body)
    except urllib.error.HTTPError as e:
        return e.code, round((time.perf_counter() - t0) * 1000, 1), 0
    except Exception:
        return -1, round((time.perf_counter() - t0) * 1000, 1), 0


def chat_request(host: str, port: int, prompt: str, max_tokens: int = 32,
                 dialect: str = "openai", stream: bool = True,
                 timeout: float = 90.0, abort_after_first: bool = False,
                 client_timeout: float | None = None) -> dict:
    t0 = time.perf_counter()
    ttft = None
    tokens_ev = 0
    path = "/v1/chat/completions" if dialect == "openai" else "/v1/messages"
    if dialect == "openai":
        payload = {
            "model": "qwen4-35ba3b",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": stream,
        }
    else:
        payload = {
            "model": "qwen4-35ba3b",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": stream,
        }
    body = json.dumps(payload).encode()
    conn = http.client.HTTPConnection(host, port, timeout=client_timeout or timeout)
    try:
        headers = {
            "Content-Type": "application/json",
            "x-api-key": API_KEY,
            "Connection": "close",
        }
        if dialect == "anthropic":
            headers["anthropic-version"] = "2023-06-01"
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        retry_after = resp.getheader("Retry-After")
        if status != 200:
            err_body = resp.read(512).decode("utf-8", "replace")
            return {
                "status": status,
                "wall_s": round(time.perf_counter() - t0, 3),
                "retry_after": retry_after,
                "err": err_body[:160],
            }
        if not stream:
            data = resp.read()
            wall = round(time.perf_counter() - t0, 3)
            return {"status": 200, "ttft_s": wall, "wall_s": wall, "bytes": len(data)}
        while True:
            line = resp.readline()
            if not line:
                break
            if line.startswith(b"data:"):
                tokens_ev += 1
                if ttft is None:
                    ttft = time.perf_counter() - t0
                    if abort_after_first:
                        conn.close()
                        return {"status": 200, "aborted": True, "ttft_s": round(ttft, 3), "wall_s": round(time.perf_counter() - t0, 3)}
        return {
            "status": 200,
            "ttft_s": round(ttft or (time.perf_counter() - t0), 3),
            "wall_s": round(time.perf_counter() - t0, 3),
            "events": tokens_ev,
        }
    except Exception as e:
        return {"status": -1, "wall_s": round(time.perf_counter() - t0, 3), "err": repr(e)[:160]}
    finally:
        try:
            conn.close()
        except Exception:
            pass


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(len(s) * p / 100.0)))
    return round(s[idx], 3)


def summarize_codes(results: list[dict]) -> dict[str, int]:
    c: dict[str, int] = {}
    for r in results:
        k = str(r.get("status"))
        c[k] = c.get(k, 0) + 1
    return c


class ControlPlaneMonitor:
    def __init__(self, host: str, port: int, gw_pid: int | None):
        self.host, self.port, self.gw_pid = host, port, gw_pid
        self.stop_ev = threading.Event()
        self.health_ms: list[float] = []
        self.health_fails = 0
        self.conc_ms: list[float] = []
        self.conc_fails = 0
        self.max_fds = 0
        self.max_threads = 0
        self.max_rss_mb = 0.0
        self._th = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._th.start()

    def stop(self) -> dict:
        self.stop_ev.set()
        self._th.join(timeout=3.0)
        return {
            "health_p50_ms": pct(self.health_ms, 50),
            "health_p95_ms": pct(self.health_ms, 95),
            "health_max_ms": round(max(self.health_ms), 1) if self.health_ms else 0.0,
            "health_fails": self.health_fails,
            "conc_p50_ms": pct(self.conc_ms, 50),
            "conc_max_ms": round(max(self.conc_ms), 1) if self.conc_ms else 0.0,
            "conc_fails": self.conc_fails,
            "max_fds": self.max_fds,
            "max_threads": self.max_threads,
            "max_rss_mb": self.max_rss_mb,
        }

    def _run(self):
        while not self.stop_ev.is_set():
            code, ms, _ = http_get(self.host, self.port, "/health", timeout=3.0)
            if code == 200:
                self.health_ms.append(ms)
            else:
                self.health_fails += 1
            code2, ms2, _ = http_get(self.host, self.port, "/concurrency", timeout=3.0)
            if code2 == 200:
                self.conc_ms.append(ms2)
            else:
                self.conc_fails += 1
            sp = sample_proc(self.gw_pid)
            self.max_fds = max(self.max_fds, sp["fds"])
            self.max_threads = max(self.max_threads, sp["threads"])
            self.max_rss_mb = max(self.max_rss_mb, sp["rss_mb"])
            self.stop_ev.wait(0.4)


def poll_lane_clean(host: str, port: int, wait_s: float = 8.0) -> dict:
    deadline = time.monotonic() + wait_s
    last = {}
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/concurrency", timeout=3.0) as r:
                d = json.loads(r.read().decode())
            lane = (d.get("lanes") or [{}])[0]
            busy_slots = sum(1 for s in (lane.get("slots") or []) if s.get("busy"))
            last = {
                "gw_in_flight": lane.get("in_flight"),
                "eng_in_flight": lane.get("engine_in_flight"),
                "busy_slots": busy_slots,
                "waiting": lane.get("waiting"),
            }
            if last["gw_in_flight"] == 0 and last["busy_slots"] == 0:
                return last
        except Exception:
            pass
        time.sleep(0.5)
    return last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--burst", type=int, default=48)
    ap.add_argument("--heavy-burst", type=int, default=96)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gw_pid = find_gw_pid()
    base_proc = sample_proc(gw_pid)
    print(f"[GW-STRESS] Target http://{args.host}:{args.port} gw_pid={gw_pid} baseline={base_proc}", flush=True)
    report: dict = {"gw_pid": gw_pid, "baseline_proc": base_proc, "scenarios": {}}

    # --- Scenario 1: 48-way mixed OpenAI/Anthropic streaming burst ---
    print(f"\n[GW-STRESS] === S1: {args.burst}-way mixed OpenAI/Anthropic streaming burst ===", flush=True)
    mon = ControlPlaneMonitor(args.host, args.port, gw_pid)
    mon.start()
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.burst) as ex:
        futs = [
            ex.submit(
                chat_request, args.host, args.port,
                f"Compute {13 + i} * {17 + (i % 11)}. Reply with just the number.",
                24, "openai" if i % 2 == 0 else "anthropic", True, 120.0
            )
            for i in range(args.burst)
        ]
        s1_res = [f.result() for f in futs]
    s1_wall = round(time.perf_counter() - t0, 3)
    s1_mon = mon.stop()
    s1_ok = [r for r in s1_res if r.get("status") == 200]
    s1_summary = {
        "n": args.burst,
        "wall_s": s1_wall,
        "codes": summarize_codes(s1_res),
        "ttft_p50_s": pct([r["ttft_s"] for r in s1_ok], 50),
        "ttft_p95_s": pct([r["ttft_s"] for r in s1_ok], 95),
        "wall_p95_s": pct([r["wall_s"] for r in s1_ok], 95),
        "control_plane": s1_mon,
        "sample_errors": [r for r in s1_res if r.get("status") != 200][:5],
    }
    report["scenarios"]["s1_mixed_burst"] = s1_summary
    print(f"[GW-STRESS] S1 RESULT: wall={s1_wall}s codes={s1_summary['codes']} ttft_p50/p95={s1_summary['ttft_p50_s']}/{s1_summary['ttft_p95_s']}s cp={s1_mon}", flush=True)

    # --- Scenario 2: 16-way Mid-Stream Client Disconnect / Abort Storm ---
    print("\n[GW-STRESS] === S2: 16-way mid-stream disconnect/cancel storm ===", flush=True)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [
            ex.submit(
                chat_request, args.host, args.port,
                f"Write a 400-word essay on distributed systems topic #{i}.",
                256, "openai", True, 60.0, True
            )
            for i in range(16)
        ]
        s2_res = [f.result() for f in futs]
    s2_clean = poll_lane_clean(args.host, args.port, wait_s=10.0)
    s2_proc = sample_proc(gw_pid)
    s2_summary = {
        "wall_s": round(time.perf_counter() - t0, 3),
        "codes": summarize_codes(s2_res),
        "aborted_count": sum(1 for r in s2_res if r.get("aborted")),
        "post_lane_state": s2_clean,
        "post_proc": s2_proc,
    }
    report["scenarios"]["s2_disconnect_storm"] = s2_summary
    print(f"[GW-STRESS] S2 RESULT: codes={s2_summary['codes']} aborted={s2_summary['aborted_count']}/16 post_lane={s2_clean} proc={s2_proc}", flush=True)

    # --- Scenario 3: Long-Context (>8K) Saturation + Dead Waiters + Short Isolation ---
    print("\n[GW-STRESS] === S3: 6x ~12K long-context saturation (2 dead waiters) + 8 short isolation ===", flush=True)
    long_doc = "\n".join(f"Log entry {i:05d}: node-{(i%19)+1} metric={(i*37)%997} status=healthy." for i in range(600))
    long_prompt = f"{long_doc}\nSummarize the status in 3 words."
    mon3 = ControlPlaneMonitor(args.host, args.port, gw_pid)
    mon3.start()
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        # 4 normal long prompts + 2 long prompts whose client disconnects after 1.5s while queued in LONG_SEM!
        long_futs = [
            ex.submit(chat_request, args.host, args.port, f"[L{i}]\n" + long_prompt, 32, "openai", True, 120.0)
            for i in range(4)
        ]
        dead_futs = [
            ex.submit(chat_request, args.host, args.port, f"[DEAD{i}]\n" + long_prompt, 64, "openai", True, 120.0, False, 1.5)
            for i in range(2)
        ]
        time.sleep(0.8)
        short_futs = [
            ex.submit(chat_request, args.host, args.port, f"Compute {21+i}*{19+i}. Only number.", 24, "openai", True, 60.0)
            for i in range(8)
        ]
        long_res = [f.result() for f in long_futs]
        dead_res = [f.result() for f in dead_futs]
        short_res = [f.result() for f in short_futs]
    s3_wall = round(time.perf_counter() - t0, 3)
    s3_mon = mon3.stop()
    s3_clean = poll_lane_clean(args.host, args.port, wait_s=10.0)
    short_ok = [r for r in short_res if r.get("status") == 200]
    s3_summary = {
        "wall_s": s3_wall,
        "long_codes": summarize_codes(long_res),
        "long_walls_s": [r.get("wall_s") for r in long_res],
        "dead_waiter_results": dead_res,
        "short_codes": summarize_codes(short_res),
        "short_ttft_p50_s": pct([r["ttft_s"] for r in short_ok], 50),
        "short_ttft_p95_s": pct([r["ttft_s"] for r in short_ok], 95),
        "post_lane_state": s3_clean,
        "control_plane": s3_mon,
    }
    report["scenarios"]["s3_long_saturation_and_dead_waiters"] = s3_summary
    print(f"[GW-STRESS] S3 RESULT: wall={s3_wall}s long={s3_summary['long_codes']} short={s3_summary['short_codes']} short_ttft_p50/p95={s3_summary['short_ttft_p50_s']}/{s3_summary['short_ttft_p95_s']}s post_lane={s3_clean}", flush=True)

    # --- Scenario 4: Abuse / Malformed / Oversized Payload / Unauthed Gate ---
    print("\n[GW-STRESS] === S4: Malformed JSON, 40MB oversized body, bad Content-Length, auth gates ===", flush=True)
    s4: dict = {}
    # 4a. Malformed JSON
    conn = http.client.HTTPConnection(args.host, args.port, timeout=10)
    conn.request("POST", "/v1/chat/completions", body=b"{bad json", headers={"Content-Type": "application/json", "x-api-key": API_KEY, "Connection": "close"})
    r = conn.getresponse(); s4["malformed_json_code"] = r.status; r.read(); conn.close()
    # 4b. Negative / invalid Content-Length
    try:
        sk = socket.create_connection((args.host, args.port), timeout=5)
        sk.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: {args.host}\r\nx-api-key: {API_KEY}\r\nContent-Length: notanumber\r\nConnection: close\r\n\r\n".encode())
        raw = sk.recv(512).decode("utf-8", "replace")
        s4["bad_content_length_resp"] = raw.splitlines()[0] if raw else "EOF/dropped"
        sk.close()
    except Exception as e:
        s4["bad_content_length_resp"] = repr(e)
    # 4c. Oversized 40MB payload (header claims 40MB -> check if gateway rejects with 413 BEFORE reading 40MB!)
    try:
        sk = socket.create_connection((args.host, args.port), timeout=5)
        sk.sendall(
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: {args.host}\r\n"
            f"Content-Type: application/json\r\nx-api-key: {API_KEY}\r\n"
            f"Content-Length: {40 * 1024 * 1024}\r\nConnection: close\r\n\r\n{{".encode()
        )
        sk.settimeout(3.0)
        try:
            raw = sk.recv(512).decode("utf-8", "replace")
            s4["oversized_40mb_resp"] = raw.splitlines()[0] if raw else "EOF"
        except socket.timeout:
            s4["oversized_40mb_resp"] = "VULN: hung waiting to read 40MB into RAM (no 413 guard!)"
        sk.close()
    except Exception as e:
        s4["oversized_40mb_resp"] = repr(e)
    # 4d. Unauthed protected routes
    s4["unauthed_workspace_code"] = http_get(args.host, args.port, "/workspace")[0]
    s4["unauthed_tts_code"] = http_get(args.host, args.port, "/tts/health")[0]
    s4["face_health_code"] = http_get(args.host, args.port, "/face/health")[0]
    report["scenarios"]["s4_abuse_and_guards"] = s4
    print(f"[GW-STRESS] S4 RESULT: {s4}", flush=True)

    # --- Scenario 5: Heavy 96-way Connection Burst + Control Plane Isolation ---
    print(f"\n[GW-STRESS] === S5: {args.heavy_burst}-way heavy burst ===", flush=True)
    mon5 = ControlPlaneMonitor(args.host, args.port, gw_pid)
    mon5.start()
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.heavy_burst) as ex:
        futs = [
            ex.submit(
                chat_request, args.host, args.port,
                f"What is {10 + (i % 30)} + {20 + (i % 40)}? Answer integer only.",
                16, "openai", True, 120.0
            )
            for i in range(args.heavy_burst)
        ]
        s5_res = [f.result() for f in futs]
    s5_wall = round(time.perf_counter() - t0, 3)
    s5_mon = mon5.stop()
    s5_clean = poll_lane_clean(args.host, args.port, wait_s=10.0)
    s5_ok = [r for r in s5_res if r.get("status") == 200]
    s5_summary = {
        "n": args.heavy_burst,
        "wall_s": s5_wall,
        "codes": summarize_codes(s5_res),
        "ttft_p50_s": pct([r["ttft_s"] for r in s5_ok], 50),
        "ttft_p95_s": pct([r["ttft_s"] for r in s5_ok], 95),
        "wall_p95_s": pct([r["wall_s"] for r in s5_ok], 95),
        "control_plane": s5_mon,
        "post_lane_state": s5_clean,
        "sample_errors": [r for r in s5_res if r.get("status") != 200][:5],
    }
    report["scenarios"]["s5_heavy_burst"] = s5_summary
    report["final_proc"] = sample_proc(gw_pid)
    print(f"[GW-STRESS] S5 RESULT: wall={s5_wall}s codes={s5_summary['codes']} ttft_p50/p95={s5_summary['ttft_p50_s']}/{s5_summary['ttft_p95_s']}s cp={s5_mon} post_lane={s5_clean}", flush=True)

    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n[GW-STRESS] Saved report -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
