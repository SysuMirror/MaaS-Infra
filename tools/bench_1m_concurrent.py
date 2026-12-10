#!/usr/bin/env python3
"""Progressive Long-Context (64K -> 256K -> 512K -> ~1M) + Concurrent + Oversubscribed Queueing Benchmark.

Supports two modes:
  - `--target-port 8093`: benchmark an already-running Strata server directly (e.g. live dual-4090D)
  - `--exe /path/to/strata --gpu 2 --port 8099`: spawn an isolated 1M-context Strata server on GPU 2

Tests:
  1. Progressive tiers (`--tiers 64,256,512,960`):
     - Pre-admitted concurrent decode probe (launched 0.8s BEFORE the long prompt so it decodes in a batch slot
       while the long prompt prefills via STRATA_PIPED_CONCURRENT=1)
     - Long-context Needle-in-a-Haystack (50% depth, exact recall, TTFT, prefill tok/s, decode tok/s)
     - N mid-prefill concurrent short math probes (staggered 2s after long start)
     - Host RAM (`MemAvailable`) before / min / after / settled (lazy pool MADV_DONTNEED reclamation) + GPU VRAM leak check
  2. Oversubscribed KV-budget queueing test (`--queue-test`, `--queue-k 960`):
     - Simultaneously launches 2x ~960K-980K (~1M) prompts + 2x short requests staggered 3s later
     - Polls `/v1/status` every 1s to verify `kv_queued >= 1` triggers cleanly without exhausting host KV pool
     - Verifies BOTH ~1M requests succeed with exact distinct Needle recall, short requests succeed, 0 exhausted errors,
       and host RAM is reclaimed cleanly after completion.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

PYTHON = "/home/cloud/maas/llm/runtime/.venv/bin/python"
SERVER_PY = "/home/cloud/maas/llm/runtime/serve/server.py"
API_KEY = Path("/home/cloud/logs/strata-api-key.txt").read_text().strip()
# Calibrated empirically on Qwen4 BPE: 17,655 lines -> 437,143 tokens = 24.76 tok/line
TOKENS_PER_LINE = 30.8


def mem_avail_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / 1048576.0, 2)
    return 0.0


def gpu_free_mib() -> list[int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
    ).strip()
    return [int(x.strip()) for x in out.splitlines() if x.strip()]


def fetch_status(port: int) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/status", headers={"x-api-key": API_KEY})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode())


def build_haystack(target_tokens: int, needle_code: str, salt: int = 0) -> str:
    """Build a varied ~target_tokens document with needle_code embedded at ~50% depth."""
    n_lines = max(200, int(target_tokens / TOKENS_PER_LINE))
    half = n_lines // 2
    lines = []
    # Include salt so two simultaneous 1M prompts do not collapse into identical prefix sharing
    for i in range(half):
        lines.append(
            f"Record #{i:06d} [run-{salt}]: sector {((i + salt) % 37) + 1} telemetry nominal, "
            f"checksum {((i + 1) * 7919 + salt * 101) % 99991:05d}."
        )
    lines.append(
        f"\nSPECIAL ARCHIVE IDENTIFIER: {needle_code}. Always report this exact identifier when asked.\n"
    )
    for i in range(half, n_lines):
        lines.append(
            f"Record #{i:06d} [run-{salt}]: sector {((i + salt) % 37) + 1} telemetry nominal, "
            f"checksum {((i + 1) * 7919 + salt * 101) % 99991:05d}."
        )
    return "\n".join(lines)


def chat_stream(port: int, messages: list[dict], max_tokens: int = 128, timeout_s: int = 900) -> dict:
    body = json.dumps({
        "model": "qwen4-35b-iq3_xxs",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "stream": True,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "x-api-key": API_KEY},
    )
    t0 = time.perf_counter()
    ttft = None
    c_parts, r_parts = [], []
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            ev = json.loads(p)
            if ev.get("usage"):
                usage = ev["usage"]
            d = ((ev.get("choices") or [{}])[0]).get("delta") or {}
            piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
            if piece and ttft is None:
                ttft = time.perf_counter() - t0
            if d.get("content"):
                c_parts.append(d["content"])
            if d.get("reasoning_content"):
                r_parts.append(d["reasoning_content"])
    wall = time.perf_counter() - t0
    ptok = int(usage.get("prompt_tokens") or 0)
    ctok = int(usage.get("completion_tokens") or 0)
    decode_s = max(wall - (ttft or wall), 0.001)
    return {
        "ttft_s": round(ttft or wall, 3),
        "wall_s": round(wall, 3),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "prefill_tok_s": round(ptok / max(ttft or wall, 0.001), 1) if ptok else 0.0,
        "decode_tok_s": round(ctok / decode_s, 1) if ctok else 0.0,
        "content": "".join(c_parts),
        "combined": "".join(r_parts) + "\n" + "".join(c_parts),
    }


def run_tier(port: int, target_k: int, n_conc: int, decode_probe: bool = True) -> dict:
    needle = f"NEEDLE-{target_k}K-XK942"
    doc = build_haystack(target_k * 1024, needle, salt=target_k)
    long_msgs = [
        {"role": "system", "content": "You are a precise archive reader. Answer concisely with the exact requested identifier."},
        {"role": "user", "content": f"Archive log:\n{doc}\n\nQuestion: What is the exact SPECIAL ARCHIVE IDENTIFIER in the archive above? Reply with ONLY the identifier."},
    ]
    conc_qs = [
        (17 + i, 23 + i, str((17 + i) * (23 + i)))
        for i in range(n_conc)
    ]

    mem_before = mem_avail_gib()
    vram_before = gpu_free_mib()
    min_mem = mem_before
    stop_poll = threading.Event()

    def poll_mem():
        nonlocal min_mem
        while not stop_poll.is_set():
            m = mem_avail_gib()
            if m < min_mem:
                min_mem = m
            stop_poll.wait(1.0)

    poller = threading.Thread(target=poll_mem, daemon=True)
    poller.start()

    print(
        f"\n[1M-BENCH] === Tier {target_k}K (~{target_k*1024:,} tok) + decode_probe={decode_probe} + {n_conc} concurrent ==="
        f" (MemAvail={mem_before} GiB, GPU free={vram_before} MiB)",
        flush=True,
    )

    def run_decode_probe():
        # Started slightly BEFORE long prompt so it sits in a decoding slot while long prompt prefills
        try:
            r = chat_stream(
                port,
                [{"role": "user", "content": "Count sequentially from 1 to 120 separated by commas, no commentary."}],
                max_tokens=220,
                timeout_s=600,
            )
            return {
                "ok": r["completion_tokens"] >= 60,
                "ttft_s": r["ttft_s"],
                "wall_s": r["wall_s"],
                "tokens": r["completion_tokens"],
                "decode_tok_s": r["decode_tok_s"],
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def run_conc_worker(idx: int, a: int, b: int, ans: str):
        time.sleep(2.0 + idx * 0.5)
        try:
            r = chat_stream(
                port,
                [{"role": "user", "content": f"Compute {a} * {b}. Reply with only the integer."}],
                max_tokens=96,
                timeout_s=600,
            )
            ok = ans in r["combined"]
            return {"idx": idx, "ok": ok, "ttft_s": r["ttft_s"], "wall_s": r["wall_s"], "out": r["content"][:40]}
        except Exception as exc:
            return {"idx": idx, "ok": False, "error": str(exc)}

    t_tier0 = time.perf_counter()
    decode_res = None
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_conc + 2) as ex:
            dec_fut = None
            if decode_probe:
                dec_fut = ex.submit(run_decode_probe)
                time.sleep(0.8)  # Let decode probe enter slot 0 and begin decoding!
            long_fut = ex.submit(chat_stream, port, long_msgs, 128, 900)
            conc_futs = [ex.submit(run_conc_worker, i, a, b, ans) for i, (a, b, ans) in enumerate(conc_qs)]
            long_res = long_fut.result()
            conc_results = [f.result() for f in conc_futs]
            if dec_fut is not None:
                decode_res = dec_fut.result()
    finally:
        stop_poll.set()
        poller.join(timeout=2.0)

    tier_wall = round(time.perf_counter() - t_tier0, 3)
    needle_ok = needle in long_res["combined"]
    conc_pass = sum(1 for r in conc_results if r.get("ok"))
    mem_after = mem_avail_gib()
    vram_after = gpu_free_mib()
    time.sleep(2.0)
    mem_settled = mem_avail_gib()

    rec = {
        "tier_k": target_k,
        "needle": needle,
        "needle_pass": needle_ok,
        "prompt_tokens": long_res["prompt_tokens"],
        "completion_tokens": long_res["completion_tokens"],
        "long_ttft_s": long_res["ttft_s"],
        "long_wall_s": long_res["wall_s"],
        "prefill_tok_s": long_res["prefill_tok_s"],
        "long_decode_tok_s": long_res["decode_tok_s"],
        "long_content": long_res["content"][:160],
        "decode_probe": decode_res,
        "conc_pass": f"{conc_pass}/{len(conc_results)}",
        "conc_results": conc_results,
        "tier_wall_s": tier_wall,
        "mem_avail_gib": {"before": mem_before, "min": min_mem, "after": mem_after, "settled": mem_settled},
        "vram_free_mib": {"before": vram_before, "after": vram_after},
    }
    print(
        f"[1M-BENCH] Tier {target_k}K RESULT: actual_tok={long_res['prompt_tokens']:,} "
        f"TTFT={long_res['ttft_s']}s ({long_res['prefill_tok_s']} tok/s) "
        f"long_wall={long_res['wall_s']}s needle={'PASS' if needle_ok else 'FAIL'} "
        f"decode_probe={decode_res} "
        f"conc={conc_pass}/{len(conc_results)} conc_ttfts={[r.get('ttft_s') for r in conc_results]} "
        f"MemAvail={mem_before}->min {min_mem}->{mem_after}->settled {mem_settled} GiB",
        flush=True,
    )
    if not needle_ok:
        print(f"  [WARN] Needle miss! combined tail: {long_res['combined'][-240:]!r}", flush=True)
    return rec


def run_oversubscribed_queue_test(port: int, target_k: int) -> dict:
    """Launch 2x ~target_k (~1M) prompts simultaneously + 2x short requests to verify KV-budget queueing."""
    n1 = f"NEEDLE-Q1-{target_k}K-ALPHA7"
    n2 = f"NEEDLE-Q2-{target_k}K-OMEGA9"
    print(f"\n[1M-BENCH] === Oversubscribed Queue Test: 2x {target_k}K + 2x short simultaneous ===", flush=True)
    doc1 = build_haystack(target_k * 1024, n1, salt=101)
    doc2 = build_haystack(target_k * 1024, n2, salt=202)
    m1 = [
        {"role": "system", "content": "You are a precise archive reader. Answer concisely with the exact requested identifier."},
        {"role": "user", "content": f"Archive A:\n{doc1}\n\nQuestion: What is the exact SPECIAL ARCHIVE IDENTIFIER in Archive A? Reply with ONLY the identifier."},
    ]
    m2 = [
        {"role": "system", "content": "You are a precise archive reader. Answer concisely with the exact requested identifier."},
        {"role": "user", "content": f"Archive B:\n{doc2}\n\nQuestion: What is the exact SPECIAL ARCHIVE IDENTIFIER in Archive B? Reply with ONLY the identifier."},
    ]

    mem_before = mem_avail_gib()
    vram_before = gpu_free_mib()
    telemetry = {
        "kv_budget_tokens": None,
        "max_kv_queued": 0,
        "max_kv_inflight_tokens": 0,
        "min_mem_avail_gib": mem_before,
        "samples": 0,
    }
    stop_poll = threading.Event()

    def poll_status():
        while not stop_poll.is_set():
            try:
                st = fetch_status(port)
                c = st.get("concurrency") or {}
                if c.get("kv_budget_tokens") is not None:
                    telemetry["kv_budget_tokens"] = c["kv_budget_tokens"]
                kq = int(c.get("kv_queued") or 0)
                ki = int(c.get("kv_inflight_tokens") or 0)
                if kq > telemetry["max_kv_queued"]:
                    telemetry["max_kv_queued"] = kq
                if ki > telemetry["max_kv_inflight_tokens"]:
                    telemetry["max_kv_inflight_tokens"] = ki
                telemetry["samples"] += 1
            except Exception:
                pass
            m = mem_avail_gib()
            if m < telemetry["min_mem_avail_gib"]:
                telemetry["min_mem_avail_gib"] = m
            stop_poll.wait(1.0)

    poller = threading.Thread(target=poll_status, daemon=True)
    poller.start()

    def run_short(idx: int, a: int, b: int):
        time.sleep(3.0 + idx * 1.0)
        ans = str(a * b)
        try:
            r = chat_stream(
                port,
                [{"role": "user", "content": f"Compute {a} * {b}. Reply with only the integer."}],
                max_tokens=96,
                timeout_s=900,
            )
            return {"idx": idx, "ok": ans in r["combined"], "ttft_s": r["ttft_s"], "wall_s": r["wall_s"], "out": r["content"][:40]}
        except Exception as exc:
            return {"idx": idx, "ok": False, "error": str(exc)}

    t0 = time.perf_counter()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            f1 = ex.submit(chat_stream, port, m1, 128, 1200)
            time.sleep(0.2)  # Slight stagger so Req 1 lands first cleanly
            f2 = ex.submit(chat_stream, port, m2, 128, 1200)
            fs1 = ex.submit(run_short, 0, 31, 37)
            fs2 = ex.submit(run_short, 1, 41, 43)
            r1 = f1.result()
            r2 = f2.result()
            s_res = [fs1.result(), fs2.result()]
    finally:
        stop_poll.set()
        poller.join(timeout=2.0)

    wall = round(time.perf_counter() - t0, 3)
    mem_after = mem_avail_gib()
    vram_after = gpu_free_mib()
    time.sleep(2.5)
    mem_settled = mem_avail_gib()

    ok1 = n1 in r1["combined"] and n2 not in r1["combined"]
    ok2 = n2 in r2["combined"] and n1 not in r2["combined"]
    spass = sum(1 for r in s_res if r.get("ok"))

    rec = {
        "target_k": target_k,
        "wall_s": wall,
        "req1": {
            "prompt_tokens": r1["prompt_tokens"],
            "ttft_s": r1["ttft_s"],
            "wall_s": r1["wall_s"],
            "prefill_tok_s": r1["prefill_tok_s"],
            "needle_pass": ok1,
            "content": r1["content"][:120],
        },
        "req2": {
            "prompt_tokens": r2["prompt_tokens"],
            "ttft_s": r2["ttft_s"],
            "wall_s": r2["wall_s"],
            "prefill_tok_s": r2["prefill_tok_s"],
            "needle_pass": ok2,
            "content": r2["content"][:120],
        },
        "short_pass": f"{spass}/{len(s_res)}",
        "short_results": s_res,
        "telemetry": telemetry,
        "mem_avail_gib": {"before": mem_before, "min": telemetry["min_mem_avail_gib"], "after": mem_after, "settled": mem_settled},
        "vram_free_mib": {"before": vram_before, "after": vram_after},
    }
    print(
        f"[1M-BENCH] QUEUE TEST RESULT: wall={wall}s "
        f"req1=({r1['prompt_tokens']:,}tok, TTFT={r1['ttft_s']}s, needle={'PASS' if ok1 else 'FAIL'}) "
        f"req2=({r2['prompt_tokens']:,}tok, TTFT={r2['ttft_s']}s, needle={'PASS' if ok2 else 'FAIL'}) "
        f"short={spass}/{len(s_res)} short_ttfts={[r.get('ttft_s') for r in s_res]} "
        f"max_kv_queued={telemetry['max_kv_queued']} max_kv_inflight={telemetry['max_kv_inflight_tokens']:,}/{telemetry['kv_budget_tokens']} "
        f"MemAvail={mem_before}->min {telemetry['min_mem_avail_gib']}->{mem_after}->settled {mem_settled} GiB",
        flush=True,
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-port", type=int, default=0, help="Test an existing server on this port")
    ap.add_argument("--engine-log", default="", help="Optional path to engine log to audit for exhausted/OOM lines")
    ap.add_argument("--exe", default="", help="Spawn isolated Strata engine binary")
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--tiers", default="64,256,512,960", help="Comma-separated context tiers in K tokens")
    ap.add_argument("--conc", type=int, default=3, help="Concurrent short requests per tier")
    ap.add_argument("--no-decode-probe", action="store_true")
    ap.add_argument("--queue-test", action="store_true", help="Run 2x ~1M oversubscribed KV-budget queueing test")
    ap.add_argument("--queue-k", type=int, default=960, help="Context size (K) per request in oversubscribed queue test")
    ap.add_argument("--pool-blocks", type=int, default=8000000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tiers = [int(x) for x in args.tiers.split(",") if x.strip()]
    proc = None
    cfg_path = log_path = None
    srv_log_f = None
    port = args.target_port or args.port
    log_offset = 0

    try:
        if args.target_port:
            if args.engine_log and Path(args.engine_log).exists():
                log_offset = Path(args.engine_log).stat().st_size
            st = fetch_status(port)
            print(
                f"[1M-BENCH] Targeting live server :{port} model={st.get('model')} "
                f"concurrency={ {k: (st.get('concurrency') or {}).get(k) for k in ('serving','kv_budget_tokens','kv_inflight_tokens','kv_queued')} }",
                flush=True,
            )
        else:
            assert args.exe, "Must specify --exe or --target-port"
            log_tf = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
            log_path = log_tf.name
            log_tf.close()
            cfg = {
                "exe": args.exe,
                "cwd": str(Path(args.exe).parent),
                "lib_dirs": ["/usr/local/cuda/lib64"],
                "args": [
                    "--serve",
                    "--pack", "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq4nl-down/pack",
                    "--native", "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq3/trunk40.gguf",
                    "--native-dense-gguf", "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq3/trunk40.gguf",
                    "--ple-gguf", "/shared/weights/qwen4-35b-a3b-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
                    "--ple-io", "ram",
                    "--expert-profile", "/home/cloud/data/strata/models/Qwen4-35B-A3B/profile/profile10240.bin",
                    "--expert-cache", "128",
                    "--pcie-frac", "0",
                    "--mtp", "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq3/mtp-rt-q4",
                    "--spec", "4", "--spec-min-p", "0.5", "--batch-mtp", "--mtp-varlen",
                    "--batch", "4",
                    "--prefill", "4096",
                    "--max-context", "1048576",
                    "--kv", "int8",
                    "--kv-resident", "2048",
                    "--prompt-cache", "4",
                    "--prompt-cache-every", "16384",
                    "--prompt-cache-tail",
                ],
                "env": {
                    "CUDA_VISIBLE_DEVICES": str(args.gpu),
                    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                    "STRATA_KV_PAGED_HOST": "1",
                    "STRATA_KV_POOL_LAZY": "1",
                    "STRATA_KV_POOL_RELEASE": "1",
                    "STRATA_KV_POOL_CHUNK": "4096",
                    "STRATA_KV_POOL_BLOCKS": str(args.pool_blocks),
                    "STRATA_KV_FREE_IDLE": "1",
                    "STRATA_KV_SHARE_PREFIX": "0",
                    "STRATA_HC_UPMIX": "1",
                    "STRATA_PF_FUSED_TILE": "128",
                    "STRATA_PF_FUSED_WS": "1",
                    "STRATA_BATCH_TRACE": "0",
                    "STRATA_SLOT_COPY_DIRECT": "1",
                    "STRATA_HYBRID_PREFIX_MIB": "512",
                    "STRATA_HYBRID_PREFIX_MIN": "256",
                    "STRATA_IPC_BATCH_TOKENS": "1",
                },
                "log": log_path,
                "tokenizer": "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq3/pack/tokenizer",
                "model_name": "qwen4-35b-iq3_xxs",
                "api_key": API_KEY,
                "auto_load": False,
                "load_on_start": True,
            }
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
                json.dump(cfg, tf)
                cfg_path = tf.name
            srv_log_f = open(log_path + ".srv", "w+", encoding="utf-8")
            proc = subprocess.Popen(
                [PYTHON, SERVER_PY, "--engine", "strata", "--config", cfg_path, "--port", str(port), "--open"],
                stdout=srv_log_f, stderr=subprocess.STDOUT, text=True, preexec_fn=os.setsid,
            )
            t0 = time.perf_counter()
            for _ in range(180):
                if proc.poll() is not None:
                    srv_log_f.flush(); srv_log_f.seek(0)
                    raise RuntimeError(f"Server exited early: {srv_log_f.read()[-1500:]}")
                try:
                    if fetch_status(port).get("loaded"):
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError("Load timeout")
            print(f"[1M-BENCH] Isolated 1M server loaded in {time.perf_counter()-t0:.2f}s (GPU free: {gpu_free_mib()} MiB)", flush=True)

        results: dict = {"port": port, "tiers": [], "queue_test": None, "exhausted_errors": []}
        for tk in tiers:
            results["tiers"].append(run_tier(port, tk, args.conc, decode_probe=not args.no_decode_probe))

        if args.queue_test:
            results["queue_test"] = run_oversubscribed_queue_test(port, args.queue_k)

        audit_log = log_path or args.engine_log
        if audit_log and Path(audit_log).exists():
            with open(audit_log, "rb") as f:
                f.seek(log_offset)
                eng_log = f.read().decode("utf-8", errors="replace")
            results["exhausted_errors"] = [
                l for l in eng_log.splitlines() if "exhausted" in l.lower() or "out of memory" in l.lower()
            ]
            results["pool_lines"] = [
                l for l in eng_log.splitlines() if "PagedAttention" in l or "pool_phys" in l or "kv-budget" in l
            ][-15:]
        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"\n[1M-BENCH] Report saved -> {args.out} (exhausted_errors={len(results['exhausted_errors'])})", flush=True)
        return 0
    finally:
        if proc is not None:
            try: os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception: pass
            try: proc.wait(timeout=10)
            except Exception:
                try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception: pass
        if srv_log_f:
            srv_log_f.close()
        for p in (cfg_path, log_path, (log_path + ".srv") if log_path else None):
            if p:
                try: os.unlink(p)
                except OSError: pass
        if proc is not None:
            time.sleep(2)
            print(f"[1M-BENCH] Cleanup done. GPU free: {gpu_free_mib()} MiB, MemAvail: {mem_avail_gib()} GiB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
