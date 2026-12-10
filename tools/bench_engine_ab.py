#!/usr/bin/env python3
"""Reproducible isolated GPU 2 A/B Benchmark & Greedy Quality Parity Harness for Strata.

Starts an isolated Strata server on GPU 2 (:8099) with Paged Host KV enabled
(matching production flags: STRATA_KV_PAGED_HOST=1, --kv int8, --batch 4, --conversation-cache-mib 1024)
and measures:
  1. Engine cold-load time (s)
  2. Sustained greedy decode throughput (256 tokens, SHA256 text parity)
  3. 10 rapid independent short requests (stresses paged_free + paged_ensure reset path)
  4. Multi-turn conversation (prefix reuse + secret recall)
  5. ~4K-token Needle-in-a-Haystack prefill TTFT + recall accuracy
  6. 4-way concurrent shared-prefix batch test (throughput + 0 cross-slot contamination)
  7. Interleaved Long (~3.5K tok) Multi-Turn Park -> Restore -> Incremental-Park -> Restore
     (verifies exact quality parity AND captures park latency & reused_kv_bytes from engine log!)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PYTHON = "/home/cloud/maas/llm/runtime/.venv/bin/python"
SERVER_PY = "/home/cloud/maas/llm/runtime/serve/server.py"
API_KEY = Path("/home/cloud/logs/strata-api-key.txt").read_text().strip()

PARK_RE = re.compile(
    r"conversation cache: parked (\d+) tokens.*? in ([0-9.]+) ms;.*?snapshot_bytes=(\d+)\s+reused_kv_bytes=(\d+)"
)


def free_vram_mib(gpu: int) -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def chat(port: int, messages: list[dict], max_tokens: int = 128, stream: bool = False) -> dict:
    body = json.dumps({
        "model": "qwen4-35b-iq3_xxs",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "stream": stream,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "x-api-key": API_KEY},
    )
    t0 = time.perf_counter()
    ttft = None
    if stream:
        content_parts, reason_parts = [], []
        usage = {}
        with urllib.request.urlopen(req, timeout=180) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ev = json.loads(payload)
                if ev.get("usage"):
                    usage = ev["usage"]
                ch = (ev.get("choices") or [{}])[0]
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece and ttft is None:
                    ttft = time.perf_counter() - t0
                if d.get("content"):
                    content_parts.append(d["content"])
                if d.get("reasoning_content"):
                    reason_parts.append(d["reasoning_content"])
        dt = time.perf_counter() - t0
        text = "".join(content_parts)
        reason = "".join(reason_parts)
        return {"content": text, "reasoning": reason, "combined": text + reason,
                "wall_s": dt, "ttft_s": ttft or dt, "usage": usage}
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    m = d["choices"][0]["message"]
    text = m.get("content") or ""
    reason = m.get("reasoning_content") or ""
    return {"content": text, "reasoning": reason, "combined": text + reason,
            "wall_s": dt, "ttft_s": dt, "usage": d.get("usage") or {}}


def parse_park_events(log_text: str) -> list[dict]:
    out = []
    for m in PARK_RE.finditer(log_text):
        out.append({
            "tokens": int(m.group(1)),
            "ms": float(m.group(2)),
            "snapshot_bytes": int(m.group(3)),
            "reused_kv_bytes": int(m.group(4)),
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env for engine")
    ap.add_argument("--use-mtp", action="store_true", help="Enable MTP + --batch-mtp + --mtp-varlen")
    ap.add_argument("--spec", type=int, default=2, help="--spec value (default 2; 4+ with --use-mtp)")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra CLI arg passed to engine")
    args = ap.parse_args()

    vram0 = free_vram_mib(args.gpu)
    assert vram0 >= 5000, f"GPU {args.gpu} only has {vram0} MiB free"

    eng_env = {
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "STRATA_KV_PAGED_HOST": "1",
        "STRATA_KV_POOL_BLOCKS": "200000",
        "STRATA_KV_SHARE_PREFIX": "0",
        "STRATA_HC_UPMIX": "1",
        "STRATA_PF_FUSED_TILE": "128",
        "STRATA_PF_FUSED_WS": "1",
    }
    for kv in args.env:
        k, v = kv.split("=", 1)
        eng_env[k] = v

    eng_args = [
        "--serve",
        "--pack", "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq4nl-down/pack",
        "--native", "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq3/trunk40.gguf",
        "--native-dense-gguf", "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq3/trunk40.gguf",
        "--ple-gguf", "/shared/weights/qwen4-35b-a3b-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
        "--ple-io", "ram",
        "--expert-profile", "/home/cloud/data/strata/models/Qwen4-35B-A3B/profile/profile10240.bin",
        "--expert-cache", "256",
        "--pcie-frac", "0",
        "--spec", str(args.spec),
        "--batch", "4",
        "--prefill", "2048",
        "--max-context", "32768",
        "--kv", "int8",
        "--kv-resident", "2048",
        "--vram-reserve-mib", "700",
        "--conversation-cache-slots", "8",
        "--conversation-cache-mib", "1024",
        "--prompt-cache", "4",
        "--prompt-cache-every", "1024",
        "--prompt-cache-tail",
    ]
    if args.use_mtp:
        eng_args += [
            "--mtp", "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq3/mtp-rt-q4",
            "--spec-min-p", "0.5",
            "--batch-mtp",
            "--mtp-varlen",
        ]
    eng_args += args.extra_arg

    log_tf = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
    log_path = log_tf.name
    log_tf.close()

    profile = {
        "exe": args.exe,
        "cwd": str(Path(args.exe).parent),
        "lib_dirs": ["/usr/local/cuda/lib64"],
        "args": eng_args,
        "env": eng_env,
        "log": log_path,
        "tokenizer": "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq3/pack/tokenizer",
        "model_name": "qwen4-35b-iq3_xxs",
        "api_key": API_KEY,
        "auto_load": False,
        "load_on_start": True,
    }

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(profile, tf)
        cfg_path = tf.name

    srv_log_f = open(log_path + ".srv", "w+", encoding="utf-8")
    proc = subprocess.Popen(
        [PYTHON, SERVER_PY, "--engine", "strata", "--config", cfg_path, "--port", str(args.port), "--open"],
        stdout=srv_log_f, stderr=subprocess.STDOUT, text=True,
        preexec_fn=os.setsid,
    )
    t_start = time.perf_counter()
    try:
        deadline = time.time() + 120
        while time.time() < deadline:
            if proc.poll() is not None:
                srv_log_f.flush()
                srv_log_f.seek(0)
                raise RuntimeError(f"Server exited early: {srv_log_f.read()[-1500:]}")
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/status", headers={"x-api-key": API_KEY})
                with urllib.request.urlopen(req, timeout=2) as r:
                    st = json.loads(r.read().decode())
                if st.get("loaded"):
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("Timed out waiting for engine load")
        load_s = time.perf_counter() - t_start
        print(f"[BENCH] Loaded in {load_s:.2f}s (GPU {args.gpu} free VRAM: {free_vram_mib(args.gpu)} MiB)")

        # Warmup
        _ = chat(args.port, [{"role": "user", "content": "Say OK."}], max_tokens=8)

        results: dict = {
            "exe": args.exe,
            "env": eng_env,
            "use_mtp": args.use_mtp,
            "spec": args.spec,
            "extra_arg": args.extra_arg,
            "load_s": round(load_s, 3),
        }

        # 1. Sustained decode throughput (256 tokens greedy stream)
        dec = chat(
            args.port,
            [{"role": "user", "content": "Write a concise Python implementation of merge sort with comments explaining time complexity."}],
            max_tokens=256,
            stream=True,
        )
        comp_tok = int((dec["usage"] or {}).get("completion_tokens") or 0)
        dec_tok_s = comp_tok / max(1e-6, dec["wall_s"] - dec["ttft_s"]) if dec["wall_s"] > dec["ttft_s"] else 0.0
        results["decode_256"] = {
            "wall_s": round(dec["wall_s"], 3),
            "ttft_s": round(dec["ttft_s"], 3),
            "completion_tokens": comp_tok,
            "decode_tok_s": round(dec_tok_s, 2),
            "sha256": hashlib.sha256(dec["combined"].encode()).hexdigest()[:16],
            "sample": dec["content"][:160],
        }
        print(f"[BENCH] Decode256: wall={dec['wall_s']:.2f}s ttft={dec['ttft_s']:.2f}s comp={comp_tok} tok/s={dec_tok_s:.2f} sha={results['decode_256']['sha256']}")

        # 2. 10 rapid independent short requests
        short_times = []
        pairs = [(17, 23, 391), (19, 21, 399), (13, 19, 247), (29, 31, 899), (37, 41, 1517),
                 (41, 67, 2747), (23, 29, 667), (31, 37, 1147), (43, 47, 2021), (53, 59, 3127)]
        t_s0 = time.perf_counter()
        for a, b, ans in pairs:
            r = chat(args.port, [{"role": "user", "content": f"Reply with only the integer product of {a} * {b}."}], max_tokens=64)
            assert str(ans) in r["combined"], f"Short fail {a}*{b}: {r['combined']!r}"
            short_times.append(round(r["wall_s"], 3))
        short_total = time.perf_counter() - t_s0
        results["rapid_10_resets"] = {
            "pass": True,
            "total_wall_s": round(short_total, 3),
            "avg_s": round(short_total / len(pairs), 3),
            "per_req_s": short_times,
        }
        print(f"[BENCH] Rapid10Resets: total={short_total:.2f}s avg={short_total/len(pairs):.2f}s (10/10 PASS)")

        # 3. 2-turn conversation with prefix reuse + secret recall
        msgs = [{"role": "system", "content": "Be concise and accurate."}]
        turn_stats = []
        msgs.append({"role": "user", "content": "Remember secret token ZETA-4090 and compute 29 * 31."})
        r1 = chat(args.port, msgs, max_tokens=96)
        assert "899" in r1["combined"], f"T1 fail: {r1['combined']}"
        turn_stats.append({"turn": 1, "wall_s": round(r1["wall_s"], 3), "usage": r1["usage"]})
        msgs.append({"role": "assistant", "content": "Stored ZETA-4090. 29 * 31 = 899."})
        msgs.append({"role": "user", "content": "Now compute 47 * 53 and repeat the secret token."})
        r2 = chat(args.port, msgs, max_tokens=256)
        assert "2491" in r2["combined"] and "ZETA-4090" in r2["combined"], f"T2 fail: {r2['combined']}"
        turn_stats.append({"turn": 2, "wall_s": round(r2["wall_s"], 3), "usage": r2["usage"]})
        results["multi_turn"] = {"pass": True, "turns": turn_stats}
        print(f"[BENCH] MultiTurn: T1={r1['wall_s']:.2f}s T2={r2['wall_s']:.2f}s (PASS)")

        # 4. ~4K-token Needle-in-a-Haystack prefill TTFT + accuracy
        filler = "The quick brown fox jumps over the lazy dog in section alpha beta gamma delta. " * 25
        needle_doc = (filler + "\n") * 5 + "CRITICAL VAULT CODE: AURORA-88412.\n" + (filler + "\n") * 5
        nd = chat(
            args.port,
            [{"role": "user", "content": f"Read the text below and return ONLY the CRITICAL VAULT CODE.\n\n{needle_doc}"}],
            max_tokens=160,
            stream=True,
        )
        assert "AURORA-88412" in nd["combined"], f"Needle fail: {nd['combined']!r}"
        results["needle_2k"] = {
            "pass": True,
            "wall_s": round(nd["wall_s"], 3),
            "ttft_s": round(nd["ttft_s"], 3),
            "usage": nd["usage"],
        }
        print(f"[BENCH] Needle4K: ttft={nd['ttft_s']:.2f}s wall={nd['wall_s']:.2f}s (PASS)")

        # 5. 4-way concurrent shared-prefix batch test
        shared_sys = "You are a precise calculator. " + ("Context rule: always verify arithmetic carefully. " * 40)
        conc_qs = [(17, 23, 391), (29, 31, 899), (37, 41, 1517), (41, 67, 2747)]
        t_c0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(
                    chat, args.port,
                    [{"role": "system", "content": shared_sys},
                     {"role": "user", "content": f"Reply with only the integer product of {a} * {b}."}],
                    128, True,
                )
                for a, b, _ in conc_qs
            ]
            c_res = [f.result() for f in futs]
        c_wall = time.perf_counter() - t_c0
        for (a, b, ans), r in zip(conc_qs, c_res):
            assert str(ans) in r["combined"], f"Conc4 fail {a}*{b}: {r['combined']!r}"
            for _, _, other in conc_qs:
                if other != ans:
                    assert str(other) not in r["content"], f"Cross-slot contam {other} in {a}*{b}: {r['content']!r}"
        results["concurrent_4_shared_prefix"] = {
            "pass": True,
            "total_wall_s": round(c_wall, 3),
            "ttfts_s": [round(r["ttft_s"], 3) for r in c_res],
            "walls_s": [round(r["wall_s"], 3) for r in c_res],
        }
        print(f"[BENCH] Conc4SharedPrefix: total_wall={c_wall:.2f}s ttfts={results['concurrent_4_shared_prefix']['ttfts_s']} (4/4 PASS, 0 contam)")

        # 6. Interleaved Long (~3.5K tok) Multi-Turn Park -> Restore -> Incremental-Park -> Restore
        # Directly exercises conversation_kv_save(unchanged_tokens > 0) in paged mode!
        long_ctx = ("Reference manual section: always keep track of project identifiers accurately. " * 220)
        lt_msgs = [
            {"role": "system", "content": f"{long_ctx}\nPRIMARY PROJECT KEY: ORION-7731."},
            {"role": "user", "content": "Confirm the PRIMARY PROJECT KEY and compute 13 * 17."},
        ]
        lt1 = chat(args.port, lt_msgs, max_tokens=96, stream=True)
        assert "ORION-7731" in lt1["combined"] and "221" in lt1["combined"], f"LongMT T1 fail: {lt1['combined']!r}"
        # Force park #1 of long conversation by sending an unrelated request
        _ = chat(args.port, [{"role": "user", "content": "What is 11 + 12? Reply with just the number."}], max_tokens=32)

        # Turn 2: restores parked long conversation and appends new turn
        lt_msgs.append({"role": "assistant", "content": "PRIMARY PROJECT KEY is ORION-7731. 13 * 17 = 221."})
        lt_msgs.append({"role": "user", "content": "Now compute 19 * 23 and repeat the PRIMARY PROJECT KEY."})
        lt2 = chat(args.port, lt_msgs, max_tokens=160, stream=True)
        assert "ORION-7731" in lt2["combined"] and "437" in lt2["combined"], f"LongMT T2 fail: {lt2['combined']!r}"
        # Force park #2 (INCREMENTAL PARK with unchanged_tokens ~ 3.5K!)
        _ = chat(args.port, [{"role": "user", "content": "What is 14 + 15? Reply with just the number."}], max_tokens=32)

        # Turn 3: restores incrementally-parked long conversation and verifies zero corruption
        lt_msgs.append({"role": "assistant", "content": "19 * 23 = 437. PRIMARY PROJECT KEY: ORION-7731."})
        lt_msgs.append({"role": "user", "content": "Finally compute 29 * 37 and state the PRIMARY PROJECT KEY once more."})
        lt3 = chat(args.port, lt_msgs, max_tokens=160, stream=True)
        assert "ORION-7731" in lt3["combined"] and "1073" in lt3["combined"], f"LongMT T3 fail: {lt3['combined']!r}"

        # Parse park telemetry from engine log
        time.sleep(0.2)
        eng_log = Path(log_path).read_text(encoding="utf-8", errors="replace") if Path(log_path).exists() else ""
        parks = parse_park_events(eng_log)
        long_parks = [p for p in parks if p["tokens"] >= 2000]
        results["long_multiturn_park"] = {
            "pass": True,
            "t1_ttft_s": round(lt1["ttft_s"], 3),
            "t2_ttft_s": round(lt2["ttft_s"], 3),
            "t3_ttft_s": round(lt3["ttft_s"], 3),
            "t1_wall_s": round(lt1["wall_s"], 3),
            "t2_wall_s": round(lt2["wall_s"], 3),
            "t3_wall_s": round(lt3["wall_s"], 3),
            "long_parks": long_parks,
            "all_parks_count": len(parks),
        }
        print(f"[BENCH] LongMT-Park: T1_ttft={lt1['ttft_s']:.2f}s T2_ttft={lt2['ttft_s']:.2f}s T3_ttft={lt3['ttft_s']:.2f}s parks={long_parks}")

        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[BENCH] Saved report -> {args.out}")
        return 0
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        srv_log_f.close()
        for p in (cfg_path, log_path, log_path + ".srv"):
            try:
                os.unlink(p)
            except OSError:
                pass
        time.sleep(2)
        vram1 = free_vram_mib(args.gpu)
        print(f"[BENCH] Cleanup done. GPU {args.gpu} free VRAM: {vram0} -> {vram1} MiB")


if __name__ == "__main__":
    sys.exit(main())
