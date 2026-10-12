#!/usr/bin/env python3
"""Needle-In-A-Haystack (Greg Kamradt's method), through the serving stack.

Haystack: the Paul Graham essays bundled with gkamradt/needle-in-a-haystack (downloaded to ./niah).
Needle: the original one ("The best thing to do in San Francisco is eat a sandwich and sit in Dolores Park on a
sunny day."); question: "What is the best thing to do in San Francisco?"; graded by the reply containing
"eat a sandwich".  Depth = where the needle sits in the haystack (5% .. 95%).  Context lengths are built with the
model's native tokenizer (no tiktoken estimates).

  ./venv/bin/python niah_run.py --url http://127.0.0.1:8080 --lengths 128000,262144,1000000 --depths 5,25,50,75,95
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/cloud/Strata/tools")
import strata_tokenizer as ST  # noqa: E402

KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()
TOKDIR = Path("/home/cloud/Strata-data/packs/iq3_xxs/tokenizer")
NIAH_DIR = Path("/tmp/niah/needlehaystack/PaulGrahamEssays")
NEEDLE = "\nThe best thing to do in San Francisco is eat a sandwich and sit in Dolores Park on a sunny day.\n"
QUESTION = "What is the best thing to do in San Francisco?"
GRADE = "eat a sandwich"


def tokenizer():
    vocab = json.loads((TOKDIR / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for s, i in vocab.items():
        tokens[i] = s
    merges = (TOKDIR / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((TOKDIR / "token_type.json").read_text())
    return ST.Tokenizer(tokens, merges, types)


def haystack_text():
    parts = []
    for f in sorted(NIAH_DIR.rglob("*.txt")):
        parts.append(f.read_text(encoding="utf-8", errors="replace"))
    return "\n\n".join(parts)


def build(tok, hay: str, n_tokens: int, depth_pct: float) -> str:
    """把 needle 按深度插进 haystack；长度用原生 tokenizer 以"块重复"收敛到 ~n_tokens（O(1) 次 encode）。"""
    target = max(256, n_tokens - len(tok.encode(NEEDLE)) - 32)
    block = hay[:20000]
    bt = max(1, len(tok.encode(block)))
    text = block * max(1, target // bt)
    for _ in range(3):
        n = len(tok.encode(text))
        if n <= 0 or abs(n - target) <= max(64, target // 100):
            break
        text = text[: max(1, int(len(text) * target / n))]
    cut = int(len(text) * depth_pct / 100.0)
    return text[:cut] + NEEDLE + text[cut:] + "\n\n" + QUESTION


def ask(url, prompt, max_tokens=32, model="strata"):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none"}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {KEY}")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read().decode())
    dt = time.time() - t0
    return (d["choices"][0]["message"].get("content") or ""), dt, d.get("usage", {}).get("prompt_tokens")


def wait_embeddings(url: str, timeout_s: float = 240.0):
    """等代理把分块嵌入队列排空（1M 一次性灌入时嵌入在后台跑；不预热则首次组装检索块为空）。"""
    base = url.rstrip("/").removesuffix("/v1/chat/completions")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/health", timeout=10) as r:
                if json.loads(r.read().decode()).get("embed_queue", 0) == 0:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--no-warm", dest="warm", action="store_false", help="不预热（首次组装检索块为空，作对照）")
    ap.add_argument("--lengths", default="128000,262144,1000000")
    ap.add_argument("--depths", default="5,25,50,75,95")
    ap.add_argument("--source-ok", action="store_true", help="需要已下载 Kamradt 仓库（默认 /tmp/niah）")
    ap.add_argument("--model", default="strata", help="模型 ID：strata=默认(普道) strata-a=快道 strata-b=普道")
    a = ap.parse_args()
    tok = tokenizer()
    hay = haystack_text()
    print(f"haystack: {len(hay)} chars from {NIAH_DIR} | url {a.url}", flush=True)
    rows = []
    for L in [int(x) for x in a.lengths.split(",")]:
        for d in [float(x) for x in a.depths.split(",")]:
            prompt = build(tok, hay, L, d)
            try:
                if a.warm:
                    ask(a.url, prompt, 1, a.model)          # 预热：触发入库，再等嵌入排空
                    wait_embeddings(a.url)
                out, dt, ptok = ask(a.url, prompt, 32, a.model)
                ok = GRADE in out.lower()
            except Exception as e:
                out, dt, ptok, ok = repr(e), 0, 0, False
            rows.append((L, d, ok, ptok, dt))
            print(f"  len={L:>8} depth={d:>4.0f}%  {'FOUND' if ok else 'MISS '}  "
                  f"({ptok} prompt tok, {dt:5.1f}s)  {out.strip()[:40]!r}", flush=True)
    found = sum(1 for r in rows if r[2])
    print(f"\nNIAH: {found}/{len(rows)} found")
    for L in sorted({r[0] for r in rows}):
        sub = [r for r in rows if r[0] == L]
        print(f"  {L:>8}: {sum(1 for r in sub if r[2])}/{len(sub)} " +
              " ".join(("O" if r[2] else "x") for r in sub))
    return 0 if found == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
