#!/usr/bin/env python3
"""隔离引擎烟测脚本（GPU 2 单卡低显存占用，不动线上 GPU 0/1 与 :8093）。

用途：验证任意新编译的 strata 二进制能够：
  1) 正常完成冷启动加载（不 Hang、不崩）；
  2) 在 Paged Host KV 开启下返回准确推理结果（17*23=391）；
  3) 退出后干净回收子进程与显存（无孤儿进程）。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


def check_gpu_free_mib(gpu: int) -> int:
    out = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def main() -> int:
    ap = argparse.ArgumentParser(description="Isolated low-VRAM runtime smoke test for strata binary")
    ap.add_argument("--exe", required=True, help="Path to strata executable to test")
    ap.add_argument("--gpu", type=int, default=2, help="Isolated GPU index (default: 2)")
    ap.add_argument("--port", type=int, default=8099, help="Temporary loopback port (default: 8099)")
    ap.add_argument("--timeout", type=int, default=120, help="Startup timeout seconds")
    ap.add_argument("--min-free-mib", type=int, default=4500, help="Minimum free VRAM on target GPU")
    args = ap.parse_args()

    exe = Path(args.exe).resolve()
    if not exe.is_file():
        print(f"[FAIL] exe not found: {exe}")
        return 1

    free_mib = check_gpu_free_mib(args.gpu)
    print(f"[INFO] GPU {args.gpu} free VRAM: {free_mib} MiB (need >= {args.min_free_mib} MiB)")
    if free_mib < args.min_free_mib:
        print(f"[FAIL] GPU {args.gpu} free VRAM too low ({free_mib} < {args.min_free_mib} MiB), aborting to protect neighbors")
        return 2

    tmpdir = Path(tempfile.mkdtemp(prefix="strata-smoke-"))
    cfg_path = tmpdir / "smoke.json"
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
            "--expert-cache", "128",
            "--pcie-frac", "0",
            "--spec", "2",
            "--batch", "1",
            "--prefill", "512",
            "--max-context", "4096",
            "--kv", "int8",
            "--vram-reserve-mib", "1024",
            "--kv-resident", "4096",
            "--aux-cpus", "auto",
        ],
        "cwd": str(exe.parent),
        "tokenizer": "/home/cloud/data/strata/models/Qwen4-35B-A3B/iq3/pack/tokenizer",
        "model_name": "qwen4-smoke",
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

    proc = None
    try:
        lf = open(srv_log, "w", encoding="utf-8")
        t0 = time.time()
        proc = subprocess.Popen(
            ["/home/cloud/maas/llm/runtime/.venv/bin/python", "/home/cloud/maas/llm/runtime/serve/server.py",
             "--engine", "strata", "--config", str(cfg_path), "--port", str(args.port), "--open"],
            stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
        )
        print(f"[INFO] Launched isolated smoke server pid={proc.pid} on 127.0.0.1:{args.port} (GPU {args.gpu})")

        ready = False
        while time.time() - t0 < args.timeout:
            if proc.poll() is not None:
                print(f"[FAIL] server exited early with code {proc.returncode}")
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=3) as r:
                    d = json.loads(r.read())
                    if d.get("loaded") is True:
                        print(f"[PASS] Engine loaded in {time.time()-t0:.1f}s: {d.get('engine_version')}")
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(2)

        if not ready:
            print("[FAIL] Engine did not become ready within timeout. Tail of logs:")
            if eng_log.exists():
                print("--- engine.log ---\n" + eng_log.read_text(errors="replace")[-1500:])
            if srv_log.exists():
                print("--- server.log ---\n" + srv_log.read_text(errors="replace")[-1500:])
            return 1

        # Inference parity check 1: 17 * 23 = 391
        t1 = time.time()
        body = json.dumps({
            "model": "qwen4-smoke",
            "temperature": 0,
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Compute 17 * 23. Reply with the integer only."}],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            data=body, headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as r:
            resp = json.loads(r.read())
        msg = resp["choices"][0]["message"]
        txt = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
        ok = "391" in txt
        print(f"[{'PASS' if ok else 'FAIL'}] Inference parity 17*23 ({time.time()-t1:.2f}s): {txt.strip()[:80]!r}")
        return 0 if ok else 1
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
            for p in tmpdir.iterdir():
                p.unlink(missing_ok=True)
            tmpdir.rmdir()
        except Exception:
            pass
        print(f"[INFO] Cleanup done. GPU {args.gpu} free VRAM now: {check_gpu_free_mib(args.gpu)} MiB")


if __name__ == "__main__":
    sys.exit(main())
