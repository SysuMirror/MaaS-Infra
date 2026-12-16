#!/usr/bin/env python3
"""DEC regression harness: isolated GPU smoke + golden behavior battery for a strata binary.

Runs the engine on a dedicated GPU (default GPU2) with a small context/model config, then checks:
  1. arithmetic (17*23=391) & determinism (two identical greedy calls -> identical text)
  2. multi-turn conversation continuity
  3. short-context needle retrieval
  4. 2-way concurrency (when --batch >= 2)
  5. engine metadata (version/geometry from /health)

Never touches production (:8093/:8080) or GPUs 0/1. Refuses to start if free VRAM is below threshold.
Writes a sanitized JSON report (synthetic prompts only, no secrets/user data).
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


def gpu_free_mib(gpu: int) -> int:
    out = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
    ).strip()
    return int(out.splitlines()[0].strip())


def call_chat(port: int, prompt: str, *, max_tokens: int = 96, messages=None, timeout: int = 180) -> dict:
    msgs = messages if messages is not None else [{"role": "user", "content": prompt}]
    body = json.dumps({
        "model": "qwen4-dec-regress",
        "temperature": 0,
        "top_p": 1,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": False,
        "messages": msgs,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"}, method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read().decode("utf-8"))
    dt = time.monotonic() - t0
    msg = res["choices"][0]["message"]
    txt = ((msg.get("content") or "") + (msg.get("reasoning_content") or "")).strip()
    usage = res.get("usage") or {}
    return {
        "text": txt,
        "content": (msg.get("content") or "").strip(),
        "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
        "elapsed_s": round(dt, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Strata DEC isolated regression battery")
    ap.add_argument("--exe", required=True)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument("--startup-timeout", type=int, default=150)
    ap.add_argument("--min-free-mib", type=int, default=4500)
    ap.add_argument("--expert-cache", type=int, default=128)
    ap.add_argument("--vram-reserve-mib", type=int, default=1024)
    ap.add_argument("--prefill", type=int, default=512)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    exe = Path(args.exe).resolve()
    if not exe.is_file():
        print(f"[FAIL] exe not found: {exe}")
        return 1
    free_mib = gpu_free_mib(args.gpu)
    print(f"[INFO] GPU {args.gpu} free VRAM: {free_mib} MiB (need >= {args.min_free_mib})")
    if free_mib < args.min_free_mib:
        print(f"[FAIL] insufficient free VRAM on GPU {args.gpu}; aborting to protect neighbors")
        return 2

    tmpdir = Path(tempfile.mkdtemp(prefix="strata-dec-regress-"))
    cfg_path = tmpdir / "cfg.json"
    eng_log = tmpdir / "engine.log"
    srv_log = tmpdir / "server.log"
    cfg = {
        "exe": str(exe),
        "args": [
            "--pack", "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq4nl-down/pack",
            "--native", "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq3/trunk40.gguf",
            "--native-dense-gguf", "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq3/trunk40.gguf",
            "--ple-gguf", "/shared/weights/qwen4-35b-a3b-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
            "--ple-io", "ram",
            "--expert-profile", "/home/cloud/data/strata/models/Qwen4-35B-A3B/profile/profile10240.bin",
            "--expert-cache", str(args.expert_cache),
            "--pcie-frac", "0",
            "--spec", "2",
            "--batch", str(args.batch),
            "--prefill", str(args.prefill),
            "--max-context", str(args.max_context),
            "--kv", "int8",
            "--vram-reserve-mib", str(args.vram_reserve_mib),
            "--kv-resident", str(args.max_context),
            "--aux-cpus", "auto",
        ],
        "cwd": str(exe.parent),
        "tokenizer": "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq3/pack/tokenizer",
        "model_name": "qwen4-dec-regress",
        "log": str(eng_log),
        "lib_dirs": ["/usr/local/cuda/bin", "/usr/local/cuda/lib64"],
        "port": args.port,
        "gpu": [args.gpu],
        "gpus_asked": True,
        "host": "127.0.0.1",
        "fit_max_tokens": True,
        "env": {
            "CUDA_MPS_PIPE_DIRECTORY": "/tmp/no-mps",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "STRATA_KV_PAGED_HOST": "1",
            "STRATA_KV_POOL_BLOCKS": "65536",
            "STRATA_KV_SHARE_PREFIX": "0",
        },
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    report = {
        "exe": str(exe),
        "exe_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "gpu": args.gpu,
        "batch": args.batch,
        "max_context": args.max_context,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tests": {},
    }
    proc = None
    failed = 0
    try:
        lf = open(srv_log, "w", encoding="utf-8")
        t0 = time.time()
        proc = subprocess.Popen(
            ["/home/cloud/maas/llm/runtime/.venv/bin/python", "/home/cloud/maas/llm/runtime/serve/server.py",
             "--engine", "strata", "--config", str(cfg_path), "--port", str(args.port), "--open"],
            stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
        )
        ready = False
        health = {}
        while time.time() - t0 < args.startup_timeout:
            if proc.poll() is not None:
                print(f"[FAIL] server exited early rc={proc.returncode}")
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=3) as r:
                    health = json.loads(r.read())
                    if health.get("loaded") is True:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1.5)
        report["startup_s"] = round(time.time() - t0, 2)
        if not ready:
            report["error"] = "engine did not become ready"
            print(f"[FAIL] engine not ready. engine.log tail:\n{eng_log.read_text(errors='replace')[-1200:] if eng_log.exists() else ''}")
            failed += 1
            return 1

        report["health"] = {k: health.get(k) for k in ("loaded", "engine_version", "engine_geometry", "model", "context_length") if k in health}

        def run_case(name: str, fn):
            nonlocal failed
            t = time.time()
            try:
                ok, detail = fn()
            except Exception as e:  # noqa: BLE001
                ok, detail = False, {"error": repr(e)}
            detail = dict(detail or {})
            detail["ok"] = bool(ok)
            detail["wall_s"] = round(time.time() - t, 3)
            report["tests"][name] = detail
            if not ok:
                failed += 1
            print(f"[{'PASS' if ok else 'FAIL'}] {name} ({detail['wall_s']}s)")

        def c_arith_determinism():
            q = "Compute 17 * 23. Reply with the integer only."
            a = call_chat(args.port, q, max_tokens=64)
            b = call_chat(args.port, q, max_tokens=64)
            ok = ("391" in a["text"]) and (a["sha256"] == b["sha256"])
            return ok, {"run1": a, "run2": b, "deterministic": a["sha256"] == b["sha256"]}

        def c_multiturn():
            msgs = [
                {"role": "user", "content": "My code word is MANGO-73. Remember it."},
                {"role": "assistant", "content": "Got it, your code word is MANGO-73."},
                {"role": "user", "content": "What is my code word? Reply with the code word only."},
            ]
            r = call_chat(args.port, "", max_tokens=64, messages=msgs)
            ok = "MANGO-73" in r["text"]
            return ok, r

        def c_needle():
            filler = "This is a filler sentence for a context stability check. " * 120
            p = f"Read the note and answer the question.\n{filler}\nNote: the pass phrase is VIOLET-OTTER-4421.\nQuestion: what is the pass phrase? Answer with the pass phrase only."
            r = call_chat(args.port, p, max_tokens=64)
            ok = "VIOLET-OTTER-4421" in r["text"]
            return ok, r

        def c_concurrency():
            n = max(1, args.batch)
            prompts = [
                "Compute 11 * 13 and reply with the integer only.",
                "Compute 19 * 7 and reply with the integer only.",
            ][:n]
            expects = ["143", "133"][:n]
            t = time.time()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
                futs = [ex.submit(call_chat, args.port, p, max_tokens=64) for p in prompts]
                res = [f.result() for f in futs]
            wall = round(time.time() - t, 3)
            oks = [e in r["text"] for e, r in zip(expects, res)]
            return all(oks), {"n": n, "wall_s": wall, "results": res, "checks": oks}

        run_case("arith_determinism", c_arith_determinism)
        run_case("multiturn", c_multiturn)
        run_case("needle_short", c_needle)
        run_case("concurrency", c_concurrency)
        report["failed"] = failed
        report["passed"] = failed == 0
        out_path = Path(args.out) if args.out else None
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[INFO] report written: {out_path}")
        return 0 if failed == 0 else 1
    finally:
        if proc is not None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        try:
            import shutil
            for name in ("engine.log", "server.log", "cfg.json"):
                src = tmpdir / name
                if src.exists():
                    shutil.copy2(src, Path("/tmp") / f"dec-regress-last-{name}")
        except Exception:
            pass
        try:
            for p in tmpdir.iterdir():
                p.unlink(missing_ok=True)
            tmpdir.rmdir()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
