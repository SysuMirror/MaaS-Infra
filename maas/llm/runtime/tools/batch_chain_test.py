#!/usr/bin/env python3
"""Batch chain test (MTP-in-batch, stage A): the same prompt decoded alone (GEN, the solo path with drafts) and
then, in a batch slot, through ONE chain window (BCHAIN) that carries teacher-forced tokens.  Every row's pick must
equal the solo token after that row's token: BCH[l] == solo[l + 1].  Greedy.

The BGEN lines and the BCHAIN lines are written together (or back to back) so no batch window runs in between: a
slot is at (x = solo[0], p = the first free position) when its chain starts, exactly where its first slot window
would be.

  python3 tools/batch_chain_test.py --exe engine/strata --config strata-<model>.json --chain 5 --slots 1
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
    def __init__(self, exe, cfg, extra_args, exact=True):
        args = list(cfg["args"])
        if exact:   # the official exactness recipe (tools/batch_test.py): no adaptive rounding drift
            args += ["--pcie-frac", "0", "--adapt-every", "1000000"]
        gpu = cfg.get("gpu")
        if isinstance(gpu, (list, tuple)) and len(gpu) > 1 and "--layer-split" not in args:
            args += ["--layer-split", str(cfg.get("layer_split") or "auto")]
        args += extra_args
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = ":".join(cfg.get("lib_dirs", []) + [env.get("LD_LIBRARY_PATH", "")])
        if exact:
            env["STRATA_IQ_MT_MIN"] = "1"          # the exactness recipe's multi-token CPU expert kernels
        # exactly what serve/server.py's child_env() does for the engine - PCI_BUS_ID matters: CUDA's default
        # (fastest first) order numbers the cards differently, so "1,0" would pick the wrong physical GPUs
        if gpu:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(x) for x in gpu) if isinstance(gpu, (list, tuple)) else str(gpu)
        for k, v in (cfg.get("env") or {}).items():
            env[str(k)] = str(v)
        self.log = open("/tmp/batch_chain_engine.log", "w")
        self.p = subprocess.Popen([exe, "--serve", *args], cwd=cfg.get("cwd"), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1, env=env)
        for line in self.p.stdout:
            if line.startswith("READY"):
                return
        raise SystemExit("the engine ended before READY - see /tmp/batch_chain_engine.log")

    def send(self, *lines):
        self.p.stdin.write("".join(x + "\n" for x in lines))
        self.p.stdin.flush()

    def stop(self):
        """Make sure the engine is gone (stdin EOF = its QUIT) before another load needs the VRAM."""
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
            self.p.wait(timeout=30)

    def next_line(self, timeout=600):
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.p.stdout.readline()
            if line:
                return line.rstrip("\n")
        raise SystemExit("the engine was silent for %ds - see /tmp/batch_chain_engine.log" % timeout)


def solo(eng, ids, max_new):
    eng.send(" ".join(("GEN", str(max_new), ",".join(map(str, ids)))))
    out = []
    for _ in range(100000):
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
    ap.add_argument("--chain", type=int, default=5, help="rows per chain window (<= spec + 1)")
    ap.add_argument("--slots", type=int, default=1, help="slots per chain window (S)")
    ap.add_argument("--prompts", type=int, default=2, help="prompt groups")
    ap.add_argument("--extra", default="")
    ap.add_argument("--no-exact", action="store_true", help="drop the exactness recipe (adaptive rounding may drift)")
    a = ap.parse_args()
    # rows are laid out at slot * chain, and a window's rows must fit max_t_ (the engine's --spec window: spec + 2
    # caps it; the engine checks (base + S) * L <= max_t_ and answers ERR itself, this is just the driver's guard)
    if a.slots * a.chain > 8:
        raise SystemExit("slots * chain must be <= 8 (kVerifyMaxT; rows are laid out at slot * chain)")
    cfg = json.loads(Path(a.config).read_text())
    tok = tokenizer(cfg["tokenizer"])
    eng = Engine(a.exe, cfg, a.extra.split() if a.extra else [], exact=not a.no_exact)
    print("engine READY; chain =", a.chain, "slots =", a.slots, "exact =", not a.no_exact)

    n = a.prompts * a.slots
    ids_all, solo_all = [], []
    for i, q in enumerate(QUESTIONS[:n]):
        text = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = tok.encode(text)
        s = solo(eng, ids, a.chain + 2)
        ids_all.append(ids)
        solo_all.append(s)
        print(f"solo[{i}] {len(ids)} prompt tok -> {s}")

    failures = 0
    for base in range(0, n, a.slots):
        group = list(range(base, base + a.slots))
        # BGEN and BCHAIN go in ONE write: the engine reads the next line before it runs any batch window, so every
        # slot is still at (x = solo[0], p) when its chain starts.  The chain feeds solo[1..L-1]; row l's pick must
        # be solo[l + 1] - the exactness property, row by row (attention, GDN, indexer, PLE history included).
        lines = [f"BGEN {k} {a.chain + 2} " + ",".join(map(str, ids_all[i])) for k, i in enumerate(group)]
        lines += [f"BCHAIN {k} {a.chain} " + ",".join(map(str, solo_all[i][1: a.chain]))
                  for k, i in enumerate(group)]
        eng.send(*lines)
        got, carry = {}, {}
        while len(got) < len(group) or any(len(got.get(k, {})) < a.chain for k in range(len(group))):
            line = eng.next_line()
            if line.startswith("BCH "):
                _, slot, l, tk = line.split()[:4]
                got.setdefault(int(slot), {})[int(l)] = int(tk)
            elif line.startswith("BCHX "):                 # the slot's carried token: must be its solo[0]
                _, slot, x, p = line.split()[:4]
                carry[int(slot)] = (int(x), int(p))
            elif line.startswith("ERR"):
                raise SystemExit("chain ERR: " + line)
        for k, i in enumerate(group):
            if k in carry and carry[k][0] != solo_all[i][0]:
                failures += 1
                print(f"group {base}: slot {k} carried token {carry[k][0]} != solo[0] {solo_all[i][0]}  CARRY-MISMATCH")
        for k, i in enumerate(group):
            want = solo_all[i][1: a.chain + 1]
            have = [got[k][l] for l in range(a.chain)]
            mark = "OK " if want == have else "MISMATCH"
            if want != have:
                failures += 1
            print(f"group {base}: slot {k} solo[1..{a.chain}]={want} chain={have}  {mark}")
        eng.send(*[f"BSTOP {k}" for k in range(len(group))])
        stopped = 0
        while stopped < len(group):
            line = eng.next_line()
            if line.startswith("BDONE "):
                stopped += 1
            elif line.startswith("ERR"):
                raise SystemExit("stop ERR: " + line)

    print("RESULT:", "PASS" if failures == 0 else f"FAIL ({failures} mismatches)")
    eng.stop()
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
