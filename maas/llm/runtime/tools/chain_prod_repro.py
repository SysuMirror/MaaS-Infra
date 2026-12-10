#!/usr/bin/env python3
"""Batch-chain crash reproduction in PRODUCTION mode (no --pcie-frac 0 / --adapt-every exact flags).

The exact-mode live test passed for S=1..4; the production engine crashed right after its first chain
window over 3-4 slots.  Differences exercised here: adaptive expert streaming, and SAMPLED slots (the
exact test was greedy only), mixed with greedy ones - the production traffic shape.

  python3 tools/chain_prod_repro.py --exe build/strata --config strata-iq3_xxs.json --rounds 8
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata_tokenizer as ST  # noqa: E402

QS = [
    "Explain how a B-tree works in detail.",
    "Write a Python function that merges overlapping intervals, then explain it.",
    "Compare TCP and QUIC: handshake, congestion control, multiplexing.",
    "Describe the life cycle of a star like the Sun.",
    "What are the main causes of the French Revolution?",
    "Explain how a transformer's attention works, step by step.",
    "How does a heat pump move heat against the gradient?",
    "Explain processes vs threads to a beginner.",
]


def tokenizer(path):
    t = Path(path)
    vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for s, i in vocab.items():
        tokens[i] = s
    merges = (t / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((t / "token_type.json").read_text())
    return ST.Tokenizer(tokens, merges, types)


class Engine:
    def __init__(self, exe, cfg, extra, sanitizer=""):
        args = list(cfg["args"]) + ["--batch-mtp"] + extra
        gpu = cfg.get("gpu")
        if isinstance(gpu, (list, tuple)) and len(gpu) > 1 and "--layer-split" not in args:
            args += ["--layer-split", str(cfg.get("layer_split") or "auto")]
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = ":".join(cfg.get("lib_dirs", []) + [env.get("LD_LIBRARY_PATH", "")])
        if gpu:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(x) for x in gpu) if isinstance(gpu, (list, tuple)) else str(gpu)
        env.pop("STRATA_IQ_MT_MIN", None)
        cmd = ([sanitizer] if sanitizer else []) + [exe, "--serve", *args]
        self.log = open("/tmp/chain_prod_repro.log", "w")
        self.p = subprocess.Popen(cmd, cwd=cfg.get("cwd"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.log, text=True, bufsize=1, env=env)
        for line in self.p.stdout:
            if line.startswith("READY"):
                return
        raise SystemExit("the engine ended before READY - see /tmp/chain_prod_repro.log")

    def send(self, *lines):
        try:
            self.p.stdin.write("".join(x + "\n" for x in lines))
            self.p.stdin.flush()
            return True
        except Exception:
            return False

    def alive(self):
        return self.p.poll() is None

    def next_line(self, timeout=600):
        deadline = time.time() + timeout
        while time.time() < deadline and self.alive():
            line = self.p.stdout.readline()
            if line:
                return line.rstrip("\n")
        return None

    def stop(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--sanitizer", default="", help="e.g. 'compute-sanitizer --tool memcheck'")
    ap.add_argument("--extra", default="")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    tok = tokenizer(cfg["tokenizer"])
    san = a.sanitizer.split() if a.sanitizer else ""
    eng = Engine(a.exe, cfg, a.extra.split() if a.extra else [], san)
    print("engine READY (production flags + --batch-mtp)", flush=True)

    prompts = []
    for q in QS:
        text = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        prompts.append(",".join(map(str, tok.encode(text))))

    def burst(sizes, sampled_mask, tag):
        """sizes: list of (slot, prompt idx) pairs laid out as groups; sampled_mask: set of slot ids sampled."""
        slots = sorted({s for s, _ in sizes})
        lines = []
        for s, i in sizes:
            samp = " temperature=1.0 top_k=40" if s in sampled_mask else ""
            lines.append(f"BGEN {s} {a.max_new}{samp} {prompts[i]}")
        if not eng.send(*lines):
            return None
        done = {}
        while len(done) < len(slots):
            line = eng.next_line()
            if line is None:
                return None
            if line.startswith("BDONE "):
                done[int(line.split()[1])] = True
            elif line.startswith("ERR"):
                print(f"  [{tag}] engine ERR: {line}", flush=True)
                return None
        return True

    for r in range(a.rounds):
        # production shape: 4 slots, half sampled, prompts rotate -> new admissions + chains + sampled fallback
        base = (r * 3) % 4
        greedy = [(0, base), (1, (base + 1) % 4)]
        sampled = {(2, (base + 2) % 4), (3, (base + 3) % 4)}
        if not burst(greedy + list(sampled), {2, 3}, f"r{r} mix-4"):
            print(f"round {r}: engine died (mix-4)", flush=True)
            break
        # 3 greedy (S=3 chain) then 1 sampled joining mid-flight
        if not burst([(0, base), (1, (base + 1) % 4), (2, (base + 2) % 4)], set(), f"r{r} g3"):
            print(f"round {r}: engine died (g3)", flush=True)
            break
        if not burst([(0, base), (1, (base + 1) % 4), (2, (base + 2) % 4), (3, (base + 3) % 4)], {3}, f"r{r} g3s1"):
            print(f"round {r}: engine died (g3+s1)", flush=True)
            break
        print(f"round {r}: ok", flush=True)
    print("alive:", eng.alive(), "rc:", eng.p.poll(), flush=True)
    eng.stop()


if __name__ == "__main__":
    sys.exit(main())
