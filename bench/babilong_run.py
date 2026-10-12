#!/usr/bin/env python3
"""BABILong 1M split through the serving stack (official prompt format).

Dataset: RMT-team/babilong (HF), 1M config, tasks qa1..qa5 downloaded to ./data/babilong/qaN-1M.json.
Method (the dataset's own): prompt = f"{input}\n{question}\nAnswer:"; the reply must contain `target`.
Each sample is ~1M tokens, so it goes through the RAG proxy (default http://127.0.0.1:8080), which
assembles the context down to the model's 262144 window.

  ./venv/bin/python babilong_run.py --tasks qa1,qa2,qa3,qa4,qa5 --n 3 --url http://127.0.0.1:8080
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()


def ask(url, prompt, max_tokens, model="strata"):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none"}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {KEY}")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read().decode())
    dt = time.time() - t0
    out = d["choices"][0]["message"].get("content") or ""
    return out, dt, d.get("usage", {}).get("prompt_tokens")


def wait_embeddings(url: str, timeout_s: float = 240.0):
    """等代理把嵌入队列排空（一次性灌入长文时，分块嵌入在后台跑）。"""
    base = url.rstrip("/").removesuffix("/v1/chat/completions")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/health", timeout=10) as r:
                h = json.loads(r.read().decode())
            if h.get("embed_queue", 0) == 0:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/home/cloud/bench/data/babilong")
    ap.add_argument("--tasks", default="qa2,qa3,qa4,qa5")
    ap.add_argument("--n", type=int, default=3, help="samples per task")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--no-warm", dest="warm", action="store_false",
                    help="不做预热（首次组装的检索块会是空的，用于对照）")
    ap.add_argument("--warm-wait", type=float, default=240.0, help="预热后等嵌入排空的最长秒数")
    ap.add_argument("--model", default="strata", help="模型 ID：strata=默认(普道) strata-a=快道 strata-b=普道")
    a = ap.parse_args()
    total = passed = 0
    per_task = {}
    for task in a.tasks.split(","):
        p = Path(a.dir) / f"{task}-1M.json"
        if not p.exists():
            print(f"{task}: missing {p}")
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"{task}: cannot parse ({str(e)[:60]})")
            continue
        ok = 0
        for i, s in enumerate(data[: a.n]):
            prompt = f"{s['input']}\n{s['question']}\nAnswer:"
            if a.warm:
                # 一次性灌入 1M 历史时，分块嵌入是后台异步的：先发一次（丢弃输出）触发入库，
                # 等嵌入队列排空，再发正式评测请求——否则首次组装的检索块为空（README §6 已记录该现象）
                try:
                    ask(a.url, prompt, 1, a.model)
                    wait_embeddings(a.url, a.warm_wait)
                except Exception as e:
                    print(f"  {task}[{i}]: 预热失败 {e!r}")
            try:
                out, dt, ptok = ask(a.url, prompt, a.max_tokens, a.model)
            except Exception as e:
                print(f"  {task}[{i}]: request failed {e!r}")
                continue
            hit = str(s["target"]).lower() in out.lower()
            ok += hit
            total += 1
            passed += hit
            print(f"  {task}[{i}] {'PASS' if hit else 'FAIL'}  {len(s['input'])//4}K chars ~{ptok} prompt tok  "
                  f"{dt:6.1f}s  target={s['target']!r}  got={out.strip()[:40]!r}")
        per_task[task] = f"{ok}/{min(a.n, len(data))}"
    print(f"\nBABILong 1M RESULT: {passed}/{total}  " + "  ".join(f"{k}={v}" for k, v in per_task.items()))
    return 0 if total and passed / total >= 0.8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
