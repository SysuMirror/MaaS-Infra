#!/usr/bin/env python3
"""Standalone native TTS streaming soak (no main LLM engine): long duplex turns + abort/restart.

Drives strata-omni-plugin's TSB/TSU/TSA protocol through MiniCPMWorkers with synthetic condition
tokens/hidden states, exercising the talker KV reset, Token2Wav streaming, and abort/cleanup.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path("/home/cloud/maas/llm")
for p in (str(ROOT), str(ROOT / "runtime"), "/home/cloud"):
    if p not in sys.path:
        sys.path.insert(0, p)

from plugins.minicpmo import hidden as hidden_mod  # noqa: E402
from plugins.minicpmo import workers as wmod  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default="/home/cloud/wt/minicpmo55-adapt-plugin-build/bin/strata-omni-plugin")
    ap.add_argument("--tts-gguf", default="/shared/weights/MiniCPM-o-5_5-gguf/tts/MiniCPM-o-5_5-tts-F16.gguf")
    ap.add_argument("--projector", default="/shared/weights/MiniCPM-o-5_5-gguf/tts/MiniCPM-o-5_5-projector-F16.gguf")
    ap.add_argument("--token2wav-dir", default="/shared/weights/MiniCPM-o-5_5-gguf/token2wav-gguf")
    ap.add_argument("--gpu", default="2", help="physical GPU to put the worker on (CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--chunks", type=int, default=180)
    ap.add_argument("--tokens-per-chunk", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    env["LD_LIBRARY_PATH"] = "/usr/local/cuda/lib64" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["PATH"] = "/usr/local/cuda/bin:" + env.get("PATH", "")
    cfg = {"worker_exe": a.worker, "tts_gguf": a.tts_gguf, "projector_gguf": a.projector,
           "token2wav_dir": a.token2wav_dir, "gpu": True, "threads": 4,
           "log": "/tmp/minicpmo-tts-soak-worker.log"}
    workers = wmod.MiniCPMWorkers(cfg, env=env, log=cfg["log"])
    try:
        rng = random.Random(123)
        n_embd = 2048
        # ordinary token ids that exist in the TTS emb_text table
        tok_pool = [8678, 198, 2486, 0, 1394, 513, 264, 10631, 17313, 13]
        t0 = time.time()
        workers.tts_stream_begin(True, a.seed)
        total_pcm = 0
        pieces = 0

        def on_pcm(data: bytes):
            nonlocal total_pcm, pieces
            total_pcm += len(data)
            pieces += 1

        lat = []
        for i in range(a.chunks):
            t = time.time()
            pairs = [(tok_pool[(i + j) % len(tok_pool)],
                      [((rng.random() - 0.5) * 0.2) for _ in range(n_embd)])
                     for j in range(a.tokens_per_chunk)]
            eot = (i == a.chunks - 1)
            info = workers.tts_stream_chunk(pairs, n_embd, eot, on_pcm=on_pcm)
            lat.append(time.time() - t)
            if (i + 1) % 20 == 0 or eot:
                print(f"[tts] chunk {i+1}/{a.chunks} elapsed={time.time()-t0:.1f}s "
                      f"last={lat[-1]:.2f}s p50={sorted(lat)[len(lat)//2]:.2f}s n_audio={info['n_audio']} "
                      f"pcm={total_pcm}B pieces={pieces}", flush=True)
            assert info["n_samples"] >= 0
        print(f"TTS_LONG_OK chunks={a.chunks} pcm_bytes={total_pcm} pieces={pieces} elapsed={time.time()-t0:.1f}s", flush=True)
        # abort/restart path
        workers.tts_stream_begin(True, a.seed)
        info = workers.tts_stream_chunk([(tok_pool[0], [0.0] * n_embd)], n_embd, False, on_pcm=on_pcm)
        workers.tts_stream_abort()
        workers.tts_stream_begin(True, a.seed)
        info = workers.tts_stream_chunk([(tok_pool[1], [0.0] * n_embd)], n_embd, True, on_pcm=on_pcm)
        print(f"TTS_ABORT_RESTART_OK n_audio={info['n_audio']} total_pcm={total_pcm}", flush=True)
        log = Path(cfg["log"]).read_text(errors="replace") if Path(cfg["log"]).exists() else ""
        resets = log.count("talker KV full")
        print(f"talker_resets_logged={resets}", flush=True)
        return 0
    finally:
        try:
            workers.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
