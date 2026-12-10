#!/usr/bin/env python3
"""Software Capacity & Ceiling Benchmark Suite for the Public Gateway (:8080 -> :8093 Dual-4090D).

Benchmarks:
  C1: Concurrency ladder (4, 8, 16, 32, 64, 80) across 2 distinct client credentials (bypassing 48/client cap
      to hit global max_inflight=64 ceiling cleanly): RPS, aggregate tok/s, TTFT p50/p95/p99, status breakdown.
  C2: Steady-state long-decode ceiling (1, 4, 8, 16 concurrent x 256 output tokens): single-slot vs 8-slot
      continuous-batching aggregate output tok/s ceiling & per-user decode speed.
  C3: Control plane & static QPS ceiling while 8 LLM slots are 100% saturated (200 concurrent requests to
      /health, /concurrency, /v1/models, /web/tokens.css).
  C4: Extreme connection flood (320 simultaneous TCP connections > max_connections=256) proving fast-503
      connection cap without thread explosion or crash.
  C5: Long-context queue ceiling (12 simultaneous ~12K prompts > cap 2 + queue 8 = 10) + 6 short isolation probes.
  C6: Post-ceiling accuracy & zero-leak verification (verify_contract.py 20/20 + /health counters + GPU VRAM).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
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


def gpu_stats() -> list[dict]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    res = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 4:
            res.append({"gpu": int(parts[0]), "used_mib": int(parts[1]), "free_mib": int(parts[2]), "util_pct": int(parts[3])})
    return res


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(len(s) * p / 100.0)))
    return round(s[idx], 3)


def summarize_codes(rows: list[dict]) -> dict[str, int]:
    c: dict[str, int] = {}
    for r in rows:
        k = str(r.get("status"))
        c[k] = c.get(k, 0) + 1
    return c


def stream_chat(host: str, port: int, prompt: str, max_tokens: int, auth_mode: int = 0, timeout: float = 120.0) -> dict:
    body = json.dumps({
        "model": "qwen4-35ba3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }).encode()
    headers = {"Content-Type": "application/json", "Connection": "close"}
    if auth_mode % 2 == 0:
        headers["x-api-key"] = API_KEY
    else:
        headers["Authorization"] = f"Bearer {API_KEY}"
    t0 = time.perf_counter()
    ttft = None
    ctok = 0
    ev_n = 0
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        st = resp.status
        if st != 200:
            _ = resp.read(256)
            return {"status": st, "wall_s": round(time.perf_counter() - t0, 3), "retry_after": resp.getheader("Retry-After")}
        while True:
            raw = resp.readline()
            if not raw:
                break
            if raw.startswith(b"data:"):
                p = raw[5:].strip()
                if p == b"[DONE]":
                    break
                ev_n += 1
                if ttft is None:
                    ttft = time.perf_counter() - t0
                if b'"usage"' in p:
                    try:
                        u = json.loads(p).get("usage") or {}
                        if u.get("completion_tokens"):
                            ctok = int(u["completion_tokens"])
                    except Exception:
                        pass
        wall = time.perf_counter() - t0
        toks = ctok or max(ev_n - 1, 1)
        dec_s = max(wall - (ttft or wall), 0.001)
        return {
            "status": 200,
            "ttft_s": round(ttft or wall, 3),
            "wall_s": round(wall, 3),
            "tokens": toks,
            "tok_s": round(toks / dec_s, 1),
        }
    except Exception as e:
        return {"status": -1, "wall_s": round(time.perf_counter() - t0, 3), "err": repr(e)[:120]}
    finally:
        try:
            conn.close()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gw_pid = find_gw_pid()
    report: dict = {"gw_pid": gw_pid, "before_gpu": gpu_stats(), "before_proc": sample_proc(gw_pid)}
    print(f"[CEILING] Start gw_pid={gw_pid} proc={report['before_proc']} gpu={report['before_gpu'][:2]}", flush=True)

    # --- C1: Multi-Client Concurrency Ladder (4 -> 8 -> 16 -> 32 -> 64 -> 80) ---
    print("\n[CEILING] === C1: Multi-Client Concurrency Ladder (4, 8, 16, 32, 64, 80) ===", flush=True)
    c1_rows = []
    for n in (4, 8, 16, 32, 64, 80):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            futs = [
                ex.submit(
                    stream_chat, args.host, args.port,
                    f"Compute {11 + (i % 29)} * {13 + (i % 23)}. Reply integer only.",
                    32, i, 120.0,
                )
                for i in range(n)
            ]
            res = [f.result() for f in futs]
        wall = round(time.perf_counter() - t0, 3)
        ok = [r for r in res if r.get("status") == 200]
        tot_tok = sum(r.get("tokens", 0) for r in ok)
        row = {
            "concurrency": n,
            "wall_s": wall,
            "codes": summarize_codes(res),
            "rps": round(len(ok) / max(wall, 0.001), 2),
            "agg_tok_s": round(tot_tok / max(wall, 0.001), 1),
            "ttft_p50_s": pct([r["ttft_s"] for r in ok], 50),
            "ttft_p95_s": pct([r["ttft_s"] for r in ok], 95),
            "ttft_p99_s": pct([r["ttft_s"] for r in ok], 99),
            "proc": sample_proc(gw_pid),
        }
        c1_rows.append(row)
        print(
            f"  [C1 n={n:2d}] wall={wall:5.2f}s codes={row['codes']} RPS={row['rps']:5.2f} "
            f"agg_tok_s={row['agg_tok_s']:6.1f} ttft p50/p95/p99={row['ttft_p50_s']}/{row['ttft_p95_s']}/{row['ttft_p99_s']}s",
            flush=True,
        )
        time.sleep(0.5)
    report["c1_ladder"] = c1_rows

    # --- C2: Sustained Long-Decode Throughput Ceiling (1, 4, 8, 16 x 256 tokens) ---
    print("\n[CEILING] === C2: Sustained Long-Decode Throughput Ceiling (1, 4, 8, 16 x 256 tok) ===", flush=True)
    c2_rows = []
    for n in (1, 4, 8, 16):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            futs = [
                ex.submit(
                    stream_chat, args.host, args.port,
                    f"List 120 distinct technical terms in systems engineering, comma-separated, topic seed {i}.",
                    256, i, 180.0,
                )
                for i in range(n)
            ]
            res = [f.result() for f in futs]
        wall = round(time.perf_counter() - t0, 3)
        ok = [r for r in res if r.get("status") == 200]
        tot_tok = sum(r.get("tokens", 0) for r in ok)
        row = {
            "concurrency": n,
            "wall_s": wall,
            "codes": summarize_codes(res),
            "total_output_tokens": tot_tok,
            "agg_decode_tok_s": round(tot_tok / max(wall, 0.001), 1),
            "per_req_tok_s_p50": pct([r["tok_s"] for r in ok], 50),
            "ttft_p50_s": pct([r["ttft_s"] for r in ok], 50),
            "ttft_p95_s": pct([r["ttft_s"] for r in ok], 95),
        }
        c2_rows.append(row)
        print(
            f"  [C2 n={n:2d}x256] wall={wall:5.2f}s out_tok={tot_tok:4d} "
            f"AGG_TOK_S={row['agg_decode_tok_s']:6.1f} per_req_p50={row['per_req_tok_s_p50']:5.1f} tok/s "
            f"ttft_p50/p95={row['ttft_p50_s']}/{row['ttft_p95_s']}s",
            flush=True,
        )
        time.sleep(0.5)
    report["c2_decode_ceiling"] = c2_rows

    # --- C3: Control Plane & Static QPS Ceiling WHILE 8 GPU Slots Are 100% Saturated ---
    print("\n[CEILING] === C3: Control Plane & Static QPS (200 reqs) under 100% 8-Slot GPU Saturation ===", flush=True)
    gpu_done = threading.Event()
    def saturate_gpu():
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            fs = [
                ex.submit(stream_chat, args.host, args.port, f"Explain distributed consensus protocol #{i} in detail.", 256, i, 120.0)
                for i in range(8)
            ]
            for f in fs:
                f.result()
        gpu_done.set()

    sat_th = threading.Thread(target=saturate_gpu, daemon=True)
    sat_th.start()
    time.sleep(0.8)  # Ensure all 8 slots are actively decoding!

    cp_paths = ["/health", "/concurrency", "/v1/models", "/web/tokens.css"]
    def hit_cp(idx: int) -> tuple[int, float]:
        path = cp_paths[idx % len(cp_paths)]
        t0 = time.perf_counter()
        conn = http.client.HTTPConnection(args.host, args.port, timeout=10.0)
        try:
            conn.request("GET", path, headers={"Connection": "close"})
            r = conn.getresponse()
            _ = r.read()
            return r.status, round((time.perf_counter() - t0) * 1000, 1)
        except Exception:
            return -1, round((time.perf_counter() - t0) * 1000, 1)
        finally:
            try: conn.close()
            except Exception: pass

    t_cp0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
        cp_res = list(ex.map(hit_cp, range(200)))
    cp_wall = round(time.perf_counter() - t_cp0, 3)
    cp_ok_ms = [ms for st, ms in cp_res if st == 200]
    sat_th.join(timeout=60.0)
    c3 = {
        "n": 200,
        "wall_s": cp_wall,
        "qps": round(len(cp_ok_ms) / max(cp_wall, 0.001), 1),
        "ok_200": len(cp_ok_ms),
        "lat_p50_ms": pct(cp_ok_ms, 50),
        "lat_p95_ms": pct(cp_ok_ms, 95),
        "lat_max_ms": round(max(cp_ok_ms), 1) if cp_ok_ms else 0.0,
    }
    report["c3_control_plane_qps"] = c3
    print(f"  [C3] 200 reqs under 8-slot saturation: ok={c3['ok_200']}/200 QPS={c3['qps']} p50/p95/max={c3['lat_p50_ms']}/{c3['lat_p95_ms']}/{c3['lat_max_ms']}ms", flush=True)

    # --- C4: Extreme Connection Flood (320 TCP connections > max_connections=256) ---
    print("\n[CEILING] === C4: 320 Simultaneous TCP Connections (testing max_connections=256 cap) ===", flush=True)
    held_socks: list[socket.socket] = []
    fast_503 = 0
    connect_err = 0
    for _ in range(280):
        try:
            sk = socket.create_connection((args.host, args.port), timeout=2.0)
            sk.setblocking(False)
            held_socks.append(sk)
        except Exception:
            connect_err += 1
    time.sleep(0.5)
    # Now send 40 quick HTTP requests while 280 sockets are already held -> must hit 256 cap with fast-503!
    probe_codes: dict[str, int] = {}
    for _ in range(40):
        try:
            sk = socket.create_connection((args.host, args.port), timeout=2.0)
            sk.settimeout(2.0)
            sk.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            first_line = sk.recv(256).decode("utf-8", "replace").splitlines()
            code = first_line[0].split()[1] if first_line and len(first_line[0].split()) > 1 else "EOF"
            probe_codes[code] = probe_codes.get(code, 0) + 1
            if code == "503":
                fast_503 += 1
            sk.close()
        except Exception as e:
            k = type(e).__name__
            probe_codes[k] = probe_codes.get(k, 0) + 1
    peak_proc_c4 = sample_proc(gw_pid)
    # Release all held sockets cleanly
    for sk in held_socks:
        try: sk.close()
        except Exception: pass
    time.sleep(1.5)
    with urllib.request.urlopen(f"http://{args.host}:{args.port}/health", timeout=5.0) as r:
        h_after_c4 = json.loads(r.read().decode())
    c4 = {
        "held_sockets": len(held_socks),
        "connect_err": connect_err,
        "probe_codes": probe_codes,
        "fast_503_count": fast_503,
        "peak_proc": peak_proc_c4,
        "recovered_proc": sample_proc(gw_pid),
        "connections_stat": h_after_c4.get("connections"),
    }
    report["c4_connection_flood"] = c4
    print(f"  [C4] held={len(held_socks)} probes={probe_codes} peak_proc={peak_proc_c4} recovered={c4['recovered_proc']} conn_stat={c4['connections_stat']}", flush=True)

    # --- C5: Long-Context Queue Ceiling (12 simultaneous ~12K prompts > cap 2 + queue 8 = 10) + 6 short ---
    print("\n[CEILING] === C5: 12x ~12K Long-Context Queue Ceiling (cap=2, queue=8 -> fast-503 on >10) + 6 short ===", flush=True)
    long_doc = "\n".join(f"Telemetry line {i:05d}: rack-{(i%23)+1} value={(i*41)%991} ok." for i in range(600))
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        lfuts = [
            ex.submit(stream_chat, args.host, args.port, f"[LC{i}]\n{long_doc}\nReply OK.", 16, i, 150.0)
            for i in range(12)
        ]
        time.sleep(0.8)
        sfuts = [
            ex.submit(stream_chat, args.host, args.port, f"Compute {31+i}*{17+i}. Integer only.", 16, i, 60.0)
            for i in range(6)
        ]
        lres = [f.result() for f in lfuts]
        sres = [f.result() for f in sfuts]
    c5_wall = round(time.perf_counter() - t0, 3)
    sok = [r for r in sres if r.get("status") == 200]
    c5 = {
        "wall_s": c5_wall,
        "long_codes": summarize_codes(lres),
        "short_codes": summarize_codes(sres),
        "short_ttft_p50_s": pct([r["ttft_s"] for r in sok], 50),
        "short_ttft_p95_s": pct([r["ttft_s"] for r in sok], 95),
    }
    report["c5_long_queue_ceiling"] = c5
    print(f"  [C5] wall={c5_wall}s long_codes={c5['long_codes']} short_codes={c5['short_codes']} short_ttft_p50/p95={c5['short_ttft_p50_s']}/{c5['short_ttft_p95_s']}s", flush=True)

    # --- C6: Post-Ceiling Health, Counters, VRAM & 20/20 Contract Gate ---
    time.sleep(1.5)
    with urllib.request.urlopen(f"http://{args.host}:{args.port}/health", timeout=5.0) as r:
        h_final = json.loads(r.read().decode())
    vc = subprocess.run(
        ["/home/cloud/maas/llm/runtime/.venv/bin/python", "/home/cloud/tools/verify_contract.py"],
        capture_output=True, text=True, timeout=60,
    )
    report["c6_post_verify"] = {
        "verify_contract_rc": vc.returncode,
        "verify_contract_summary": [l for l in vc.stdout.splitlines() if "SUMMARY:" in l or "[FAIL]" in l],
        "final_counters": h_final.get("counters"),
        "final_connections": h_final.get("connections"),
        "final_proc": sample_proc(gw_pid),
        "final_gpu": gpu_stats(),
    }
    print(
        f"\n[CEILING] === C6 Post-Ceiling Gate === rc={vc.returncode} "
        f"{report['c6_post_verify']['verify_contract_summary']} "
        f"degraded={h_final['counters'].get('degraded')} upstream_err={h_final['counters'].get('upstream_errors')} "
        f"proc={report['c6_post_verify']['final_proc']}",
        flush=True,
    )
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[CEILING] Saved full report -> {args.out}", flush=True)
    return 0 if vc.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
