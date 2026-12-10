#!/usr/bin/env python3
"""Batch MTP chain test (stage B, live): the same prompt decoded alone (GEN, the solo path with drafts) and in a
batch slot whose MTP draft chains run through the chain windows (--batch-mtp).  Every slot's emitted tokens must
equal its solo tokens.  Greedy, exact mode (the engine gets --pcie-frac 0 --adapt-every 1000000).

  python3 tools/batch_chain_live_test.py --exe build/strata --config strata-<model>.json --slots 2 --max-new 48
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata_tokenizer as ST  # noqa: E402

QUESTIONS = [
    "Explain how a B-tree works in detail.",
    "Write a Python function that merges overlapping intervals, then explain it.",
    "Compare TCP and QUIC: handshake, congestion control, multiplexing.",
    "Describe the life cycle of a star like the Sun.",
    "What are the main causes of the French Revolution?",
    "Explain how a transformer's attention works, step by step.",
    "How does a refrigerator's heat pump move heat against the gradient?",
    "Explain the difference between processes and threads to a beginner.",
    "Why does the sky turn red at sunset? Keep it physical.",
    "Summarize how a bill becomes law in a two-chamber system.",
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
    def __init__(self, exe, cfg, extra_args):
        args = list(cfg["args"]) + ["--batch-mtp", "--pcie-frac", "0", "--adapt-every", "1000000"] + extra_args
        gpu = cfg.get("gpu")
        if isinstance(gpu, (list, tuple)) and len(gpu) > 1 and "--layer-split" not in args:
            args += ["--layer-split", str(cfg.get("layer_split") or "auto")]
        env = dict(os.environ, STRATA_IQ_MT_MIN="1")
        env["LD_LIBRARY_PATH"] = ":".join(cfg.get("lib_dirs", []) + [env.get("LD_LIBRARY_PATH", "")])
        if gpu:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(x) for x in gpu) if isinstance(gpu, (list, tuple)) else str(gpu)
        self.log = open("/tmp/batch_chain_live_engine.log", "w")
        self.p = subprocess.Popen([exe, "--serve", *args], cwd=cfg.get("cwd"), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1, env=env)
        for line in self.p.stdout:
            if line.startswith("READY"):
                return
        raise SystemExit("the engine ended before READY - see /tmp/batch_chain_live_engine.log")

    def send(self, *lines):
        self.p.stdin.write("".join(x + "\n" for x in lines))
        self.p.stdin.flush()

    def stop(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
            self.p.wait(timeout=30)

    def next_line(self, timeout=900):
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.p.stdout.readline()
            if line:
                return line.rstrip("\n")
        raise SystemExit("the engine was silent - see /tmp/batch_chain_live_engine.log")


def solo(eng, ids, max_new):
    eng.send(" ".join(("GEN", str(max_new), ",".join(map(str, ids)))))
    out = []
    for _ in range(200000):
        line = eng.next_line()
        if line.startswith("T "):
            out.append(int(line.split()[1]))
        elif line.startswith("DONE"):
            return out
        elif line.startswith("ERR"):
            raise SystemExit("solo ERR: " + line)
    raise SystemExit("solo run never ended")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--prompts", type=int, default=2, help="groups of prompts")
    ap.add_argument("--phases", default="",
                    help="comma list of group sizes run back to back in ONE session, e.g. 1,2,3,4 (default: "
                         "--prompts groups of --slots)")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--extra", default="")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    tok = tokenizer(cfg["tokenizer"])
    phases = [int(x) for x in a.phases.split(",")] if a.phases else [a.slots] * a.prompts
    eng = Engine(a.exe, cfg, a.extra.split() if a.extra else [])
    print("engine READY; phases =", phases, "max_new =", a.max_new)

    n = sum(phases)
    if n > len(QUESTIONS):
        raise SystemExit(f"need {n} questions, have {len(QUESTIONS)}")
    ids_all, solo_all = [], []
    for i, q in enumerate(QUESTIONS[:n]):
        text = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = tok.encode(text)
        s = solo(eng, ids, a.max_new)
        ids_all.append(ids)
        solo_all.append(s)
        print(f"solo[{i}] {len(ids)} prompt tok, {len(s)} gen")

    failures = 0
    first = 0
    for ph, size in enumerate(phases):
        base, group = first, list(range(first, first + size))
        first += size
        eng.send(*[f"BGEN {k} {a.max_new} " + ",".join(map(str, ids_all[i])) for k, i in enumerate(group)])
        got, done, adm = {}, {}, []   # adm: the slots whose admission is still being read (their T lines come first)
        while len(done) < len(group):
            line = eng.next_line()
            if line.startswith("BT "):
                _, slot, tk = line.split()[:3]
                got.setdefault(int(slot), []).append(int(tk))
            elif line.startswith("T "):   # the admission's own first token: part of its slot's stream
                got.setdefault(len(adm), []).append(int(line.split()[1]))
            elif line.startswith("BADM "):
                _, slot, ok = line.split()[:3]
                adm.append(int(slot))
                if ok != "1":
                    raise SystemExit(f"slot {slot} was not admitted")
            elif line.startswith("BDONE "):
                _, slot, *_ = line.split()
                done[int(slot)] = True
            elif line.startswith("ERR"):
                raise SystemExit("batch ERR: " + line)
        for k, i in enumerate(group):
            want = solo_all[i][: a.max_new]
            have = got.get(k, [])
            ok = want[: len(have)] == have and len(have) >= 1
            if not ok:
                failures += 1
            print(f"group {base}: slot {k} got {len(have)} tok vs solo {len(want)}  "
                  f"{'OK' if ok else 'MISMATCH'}")
            if not ok:
                for j in range(min(len(have), len(want))):
                    if want[j] != have[j]:
                        print(f"   first difference at {j}: solo {want[j]} vs chain {have[j]}")
                        break
    print("RESULT:", "PASS" if failures == 0 else f"FAIL ({failures})")
    eng.stop()
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
