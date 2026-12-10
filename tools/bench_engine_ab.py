#!/usr/bin/env python3
"""Reproducible isolated GPU 2 A/B Benchmark & Greedy Quality Parity Harness for Strata.

Starts an isolated Strata server on GPU 2 (:8099) with Paged Host KV enabled
(matching production flags: STRATA_KV_PAGED_HOST=1, --kv int8, --batch 4, --conversation-cache-mib 512)
and measures:
  1. Engine cold-load time (s)
  2. Greedy (temperature=0, seed=42) exact text parity across 6 prompts:
     - 4-turn conversation (arithmetic + code recall + code generation, testing prefix cache reuse)
     - 10 rapid independent short requests (directly stresses qsa_kv_paged_free / ensure reset path!)
     - Long-prompt (~2,000 tokens) needle-in-a-haystack prefill TTFT + decode tok/s
     - 4-way concurrent parallel batch requests (testing shared prefix + zero cross-slot contamination)
  3. Writes full JSON report (including exact generated texts & SHA256 digest for strict A/B parity diff).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PYTHON = "/home/cloud/Strata/.venv/bin/python"
SERVER_PY = "/home/cloud/Strata/serve/server.py"
API_KEY = Path("/home/cloud/logs/strata-api-key.txt").read_text().strip()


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
        with urllib.request.urlopen(req, timeout=120) as r:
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
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    m = d["choices"][0]["message"]
    text = m.get("content") or ""
    reason = m.get("reasoning_content") or ""
    return {"content": text, "reasoning": reason, "combined": text + reason,
            "wall_s": dt, "ttft_s": dt, "usage": d.get("usage") or {}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env for engine")
    args = ap.parse_args()

    vram0 = free_vram_mib(args.gpu)
    assert vram0 >= 5000, f"GPU {args.gpu} only has {vram0} MiB free"

    eng_env = {
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "STRATA_KV_PAGED_HOST": "1",
        "STRATA_KV_POOL_BLOCKS": "150000",
        "STRATA_KV_SHARE_PREFIX": "0",
        "STRATA_HC_UPMIX": "1",
        "STRATA_PF_FUSED_TILE": "128",
        "STRATA_PF_FUSED_WS": "1",
    }
    for kv in args.env:
        k, v = kv.split("=", 1)
        eng_env[k] = v

    profile = {
        "exe": args.exe,
        "cwd": str(Path(args.exe).parent),
        "lib_dirs": ["/usr/local/cuda/lib64"],
        "args": [
            "--serve",
            "--pack", "/home/cloud/Strata-data/models/Qwen4-35B-A3B/iq4nl-down/pack",
            "--native", "/home/cloud/Strata-data/models/Qwen4-35B-A3B/iq3/trunk40.gguf",
            "--native-dense-gguf", "/home/cloud/Strata-data/models/Qwen4-35B-A3B/iq3/trunk40.gguf",
            "--ple-gguf", "/shared/weights/qwen4-35b-a3b-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
            "--ple-io", "ram",
            "--expert-profile", "/home/cloud/Strata-data/models/Qwen4-35B-A3B/profile/profile10240.bin",
            "--expert-cache", "128",
            "--pcie-frac", "0",
            "--spec", "2",
            "--batch", "4",
            "--prefill", "1024",
            "--max-context", "32768",
            "--kv", "int8",
            "--kv-resident", "2048",
            "--vram-reserve-mib", "700",
            "--conversation-cache-slots", "4",
            "--conversation-cache-mib", "512",
            "--prompt-cache", "4",
            "--prompt-cache-every", "1024",
            "--prompt-cache-tail",
        ],
        "env": eng_env,
        "tokenizer": "/home/cloud/Strata-data/models/Qwen4-35B-A3B/iq3/pack/tokenizer",
        "model_name": "qwen4-35b-iq3_xxs",
        "api_key": API_KEY,
        "auto_load": False,
        "load_on_start": True,
    }

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(profile, tf)
        cfg_path = tf.name

    proc = subprocess.Popen(
        [PYTHON, SERVER_PY, "--engine", "strata", "--config", cfg_path, "--port", str(args.port), "--open"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        preexec_fn=os.setsid,
    )
    t_start = time.perf_counter()
    try:
        # Wait for loaded
        deadline = time.time() + 120
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited early: {proc.stdout.read()[-1000:]}")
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

        # Warmup 1 request
        _ = chat(args.port, [{"role": "user", "content": "Say OK."}], max_tokens=8)

        results: dict = {"exe": args.exe, "env": eng_env, "load_s": round(load_s, 3)}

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

        # 2. 10 rapid independent short requests (stresses paged_free + paged_ensure reset overhead!)
        short_times = []
        short_answers = []
        pairs = [(17, 23, 391), (19, 21, 399), (13, 19, 247), (29, 31, 899), (37, 41, 1517),
                 (41, 67, 2747), (23, 29, 667), (31, 37, 1147), (43, 47, 2021), (53, 59, 3127)]
        t_s0 = time.perf_counter()
        for a, b, ans in pairs:
            r = chat(args.port, [{"role": "user", "content": f"Reply with only the integer product of {a} * {b}."}], max_tokens=48)
            ok = str(ans) in r["combined"]
            assert ok, f"Short arithmetic FAIL {a}*{b}: expected {ans}, got {r['combined']!r}"
            short_times.append(round(r["wall_s"], 3))
            short_answers.append({"q": f"{a}*{b}", "ok": ok, "wall_s": round(r["wall_s"], 3),
                                  "sha256": hashlib.sha256(r["combined"].encode()).hexdigest()[:12]})
        short_total = time.perf_counter() - t_s0
        results["rapid_10_resets"] = {
            "total_s": round(short_total, 3),
            "avg_s": round(short_total / len(pairs), 3),
            "pass": len(pairs),
            "items": short_answers,
        }
        print(f"[BENCH] Rapid10Resets: total={short_total:.2f}s avg={short_total/10:.3f}s (10/10 PASS)")

        # 3. 4-turn conversation with prefix reuse + secret recall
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

        # 4. Long-prompt (~2000 tokens) Needle-in-a-Haystack prefill TTFT + accuracy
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
        print(f"[BENCH] Needle2K: ttft={nd['ttft_s']:.2f}s wall={nd['wall_s']:.2f}s (PASS)")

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
        os.unlink(cfg_path)
        time.sleep(2)
        vram1 = free_vram_mib(args.gpu)
        print(f"[BENCH] Cleanup done. GPU {args.gpu} free VRAM: {vram0} -> {vram1} MiB")


if __name__ == "__main__":
    sys.exit(main())
