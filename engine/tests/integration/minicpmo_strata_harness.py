#!/usr/bin/env python3
"""MiniCPM-o 5.5 Strata engine harness (text + MME1 vision/audio + hidden_out).

Exercises the adapted qwen35 engine path in the engine worktree:
  * Q4_K_M text backbone load + greedy decode (2+2=4)
  * CLI `--emb <MME1>` vision (single + sliced canvas M-RoPE) and audio
  * `--serve` GEN hidden_out (HID1) and GENI (MME1) paths

Requires the worktree build with CUDA and pre-generated MME1 fixtures
(`--test-mme`, `--wide-mme`, `--audio-mme`), produced by the llama-omni
vision/audio embedders (sources in docs/reports/evidence-20261230/).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

TOOLS_DIR = "/home/cloud/maas/llm/runtime/tools"
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)
import strata_tokenizer as ST  # noqa: E402


def read_mme1(path: Path):
    data = path.read_bytes()
    off = 0
    recs = []
    while off < len(data):
        hdr = struct.unpack_from("<16i", data, off)
        off += 64
        magic, ver, kind, n, ne, group, gh, gw, ch, cw, ho, wo, flags = hdr[:13]
        assert magic == 0x31454D4D and ver == 1, f"bad MME1 header in {path}"
        off += n * ne * 4
        recs.append(dict(kind=kind, n=n, ne=ne, group=group, gh=gh, gw=gw, ch=ch, cw=cw,
                         ho=ho, wo=wo, flags=flags))
    return recs


def build_prompt_ids(recs, tk, question, assistant_preamble=True):
    ids = tk.encode("<|im_start|>user\n", parse_special=True)
    images = [r for r in recs if r["kind"] == 1]
    audios = [r for r in recs if r["kind"] == 2]
    if images:
        # assume one image group (all records same group); overview first, slices follow
        thumb = images[0]
        slices = images[1:]
        ids += [248078] + [248077] * thumb["n"] + [248079]
        # infer slice columns from w_off reset
        prev_row = 0
        for i, s in enumerate(slices):
            row = s["ho"] // max(1, s["gh"])
            if i > 0 and row != prev_row:
                ids += tk.encode("\n", parse_special=False)
            prev_row = row
            ids += [248088] + [248077] * s["n"] + [248089]
    for a in audios:
        ids += [248070] + [248077] * a["n"] + [248071]
    tail = question + ("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" if assistant_preamble else "")
    ids += tk.encode(tail, parse_special=True)
    return ids


class StrataHarness:
    def __init__(self, args):
        self.a = args
        self.tk = ST.Tokenizer.from_gguf(args.weights)
        self.results = []

    def log(self, m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    def record(self, name, fn):
        t0 = time.time()
        self.log(f"TEST {name} ...")
        try:
            detail = fn()
            self.results.append({"name": name, "ok": True, "detail": str(detail), "sec": round(time.time() - t0, 2)})
            self.log(f"PASS {name} ({time.time()-t0:.1f}s) {detail}")
        except Exception as e:
            self.results.append({"name": name, "ok": False, "detail": repr(e), "sec": round(time.time() - t0, 2)})
            self.log(f"FAIL {name}: {e!r}")

    def run_cli(self, tokens_ids, emb=None, n=64, timeout=300):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = self.a.gpu
        cmd = [self.a.exe, "--model", self.a.weights, "--max-context", "2048", "--chunk", "512",
               "--tokens", ",".join(map(str, tokens_ids)), "--n", str(n)]
        if emb:
            cmd += ["--vision", "--emb", str(emb)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        if p.returncode != 0:
            raise AssertionError(f"strata-q36 rc={p.returncode}: {p.stderr[-500:]}")
        m = re.search(r"^gen: (.*)$", p.stdout, re.M)
        if not m:
            raise AssertionError(f"no gen line: stdout={p.stdout[-500:]}")
        toks = list(map(int, m.group(1).split()))
        return self.tk.decode(toks), p.stdout + "\n" + p.stderr

    def t_text(self):
        ids = self.tk.encode("Hello, what is 2+2?", parse_special=True)
        txt, log = self.run_cli(ids, n=32)
        assert "4" in txt, f"text answer missing 4: {txt!r}"
        rate = re.search(r"generated in [\d.]+ ms \(([\d.]+) tok/s\)", log)
        return f"answer={txt.strip()[:80]!r} rate={rate.group(1) if rate else '?'} tok/s"

    def t_vision_single(self):
        recs = read_mme1(Path(self.a.test_mme))
        ids = build_prompt_ids(recs, self.tk, "What shapes and colors are in this image? Answer briefly.")
        txt, log = self.run_cli(ids, emb=self.a.test_mme, n=80)
        low = txt.lower()
        assert any(k in low for k in ("red", "blue", "circle", "square", "圆", "红", "蓝", "方")) or "42" in low, f"vision answer unexpected: {txt!r}"
        rate = re.search(r"generated in [\d.]+ ms \(([\d.]+) tok/s\)", log)
        return f"chunks={len(recs)} answer={txt.strip()[:100]!r} rate={rate.group(1) if rate else '?'} tok/s"

    def t_vision_sliced(self):
        recs = read_mme1(Path(self.a.wide_mme))
        ids = build_prompt_ids(recs, self.tk, "Describe what you see in the image, including colors and text.")
        txt, log = self.run_cli(ids, emb=self.a.wide_mme, n=96)
        low = txt.lower()
        assert any(k in low for k in ("red", "blue", "green", "circle", "square", "红", "蓝", "绿", "圆", "方")), f"sliced vision answer unexpected: {txt!r}"
        rate = re.search(r"generated in [\d.]+ ms \(([\d.]+) tok/s\)", log)
        return f"chunks={len(recs)} answer={txt.strip()[:110]!r} rate={rate.group(1) if rate else '?'} tok/s"

    def t_audio(self):
        recs = read_mme1(Path(self.a.audio_mme))
        ids = build_prompt_ids(recs, self.tk, "", assistant_preamble=True)
        txt, log = self.run_cli(ids, emb=self.a.audio_mme, n=48)
        assert len(txt.strip()) > 1, f"empty audio answer: {txt!r}"
        assert "请回答音频" not in txt, f"audio answer echoed prompt: {txt!r}"
        rate = re.search(r"generated in [\d.]+ ms \(([\d.]+) tok/s\)", log)
        return f"audio_tokens={recs[0]['n']} answer={txt.strip()[:100]!r} rate={rate.group(1) if rate else '?'} tok/s"

    def t_serve_hidden_geni(self):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = self.a.gpu
        out_dir = Path(self.a.workdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        hidden1 = out_dir / "text.hid"
        hidden2 = out_dir / "vision.hid"
        for p in (hidden1, hidden2):
            if p.exists():
                p.unlink()
        cmd = [self.a.exe, "--model", self.a.weights, "--max-context", "2048", "--chunk", "512",
               "--serve", "--vision"]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env,
                             stderr=open(out_dir / "serve.err.log", "w"))
        try:
            ready = p.stdout.readline().strip()
            assert ready.startswith("READY"), f"engine not ready: {ready!r}"
            # 1) text GEN with hidden_out
            ids = self.tk.encode("Hello, what is 2+2?", parse_special=True)
            p.stdin.write(f"GEN 8 hidden_out={hidden1} " + ",".join(map(str, ids)) + "\n"); p.stdin.flush()
            toks, done = [], None
            deadline = time.time() + 120
            while time.time() < deadline:
                line = p.stdout.readline().strip()
                if line.startswith("T "):
                    toks.append(int(line.split()[1]))
                if line.startswith("DONE"):
                    done = line
                    break
            assert done is not None and toks, f"GEN failed: toks={toks} done={done}"
            data = hidden1.read_bytes()
            magic, ver, ne = struct.unpack_from("<III", data, 0)
            assert magic == 0x31444948 and ver == 1 and ne == 2048, f"bad HID1 header: {magic:x} {ver} {ne}"
            nrec = (len(data) - 12) // (4 + 4 * ne)
            rec_tokens = []
            off = 12
            for _ in range(nrec):
                rec_tokens.append(struct.unpack_from("<i", data, off)[0])
                off += 4 + 4 * ne
            assert nrec == max(0, len(toks)), f"HID1 records {nrec} != generated {len(toks)} (last unfed token omitted)"
            assert rec_tokens[0] == ids[-1] and rec_tokens[1:] == toks[:-1], f"HID1 token order mismatch: {rec_tokens} vs prompt_last={ids[-1]} gen={toks}"
            # 2) vision GENI with MME1 + hidden_out
            recs = read_mme1(Path(self.a.test_mme))
            vids = build_prompt_ids(recs, self.tk, "What is in this image? Answer briefly.")
            p.stdin.write(f"GENI 16 hidden_out={hidden2} {self.a.test_mme} " + ",".join(map(str, vids)) + "\n"); p.stdin.flush()
            vtoks, vdone = [], None
            deadline = time.time() + 120
            while time.time() < deadline:
                line = p.stdout.readline().strip()
                if line.startswith("T "):
                    vtoks.append(int(line.split()[1]))
                if line.startswith("DONE"):
                    vdone = line
                    break
            assert vdone is not None and vtoks, f"GENI failed: toks={vtoks} done={vdone}"
            vtxt = self.tk.decode(vtoks)
            assert hidden2.exists() and hidden2.stat().st_size > 12
            p.stdin.write("STOP\n"); p.stdin.flush()
            return f"gen_tokens={len(toks)} hid_records={nrec} geni_tokens={len(vtoks)} vision_ans={vtxt.strip()[:60]!r}"
        finally:
            try:
                p.terminate(); p.wait(timeout=5)
            except Exception:
                try: p.kill()
                except Exception: pass

    def run(self):
        self.record("strata_text", self.t_text)
        self.record("strata_vision_single", self.t_vision_single)
        self.record("strata_vision_sliced", self.t_vision_sliced)
        self.record("strata_audio", self.t_audio)
        self.record("strata_serve_hidden_geni", self.t_serve_hidden_geni)
        n_pass = sum(1 for r in self.results if r["ok"])
        n_fail = len(self.results) - n_pass
        report = {"suite": "minicpmo_strata", "passed": n_pass, "failed": n_fail, "results": self.results}
        out = Path(self.a.workdir) / "strata_harness_report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print("\n=== SUMMARY ===")
        for r in self.results:
            print(f"  {'PASS' if r['ok'] else 'FAIL'} {r['name']} ({r['sec']}s) {r['detail'][:150]}")
        print(f"PASSED {n_pass}, FAILED {n_fail}; report={out}")
        return 0 if n_fail == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="/home/cloud/wt/minicpmo55-adapt-build2/strata-q36")
    ap.add_argument("--weights", default="/shared/weights/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--test-mme", default="/home/cloud/logs/omni-test-inputs/test.mme")
    ap.add_argument("--wide-mme", default="/home/cloud/logs/omni-test-inputs/wide.mme")
    ap.add_argument("--audio-mme", default="/home/cloud/logs/omni-test-inputs/audio.mme")
    ap.add_argument("--workdir", default="/home/cloud/logs/strata-harness")
    args = ap.parse_args()
    return StrataHarness(args).run()


if __name__ == "__main__":
    sys.exit(main())
