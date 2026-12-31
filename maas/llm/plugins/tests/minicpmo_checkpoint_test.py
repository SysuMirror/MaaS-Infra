#!/usr/bin/env python3
"""Integration test for paged-KV session checkpoints (POST /v1/sessions/save + /load)."""
from __future__ import annotations
import argparse, json, os, sys, time, urllib.request, urllib.error

def post(port, path, body, timeout=240):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--save-slot", type=int, default=-1)
    ap.add_argument("--load-slot", type=int, default=0)
    ap.add_argument("--path", default="/tmp/minicpmo_checkpoint.bin")
    a = ap.parse_args()
    para = ("Artificial intelligence systems combine machine learning models with hardware accelerators and large datasets. " * 80)
    prompt = "Read the text and reply with exactly one word: BANANA.\n" + para
    st, js = post(a.port, "/v1/chat/completions", {"model": "MiniCPM-o-5.5", "max_tokens": 8, "temperature": 0.0,
                                                   "messages": [{"role": "user", "content": prompt}]})
    assert st == 200, (st, js)
    answer = js["choices"][0]["message"]["content"].strip()
    t0 = time.time()
    st, saved = post(a.port, "/v1/sessions/save", {"slot": a.save_slot, "path": a.path})
    save_s = round(time.time() - t0, 3)
    assert st == 200, (st, saved)
    size = os.path.getsize(a.path)
    t0 = time.time()
    st, loaded = post(a.port, "/v1/sessions/load", {"slot": a.load_slot, "path": a.path})
    load_s = round(time.time() - t0, 3)
    assert st == 200, (st, loaded)
    # continuation should reuse the restored KV prefix and answer APPLE
    cont = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer},
            {"role": "user", "content": "Now reply with exactly one word: APPLE."}]
    t0 = time.time()
    st, js2 = post(a.port, "/v1/chat/completions", {"model": "MiniCPM-o-5.5", "max_tokens": 8,
                                                    "temperature": 0.0, "messages": cont})
    assert st == 200, (st, js2)
    out = js2["choices"][0]["message"]["content"].strip()
    tim = js2.get("timings") or {}
    res = {"ok": bool(out == "APPLE" and tim.get("cache_n", 0) > 800),
           "save_slot": a.save_slot, "load_slot": a.load_slot, "file_bytes": size, "save_s": save_s, "load_s": load_s,
           "continuation": out, "cache_n": tim.get("cache_n"), "prompt_n": tim.get("prompt_n"),
           "elapsed_s": round(time.time() - t0, 3), "save": saved, "load": loaded}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1

if __name__ == "__main__":
    sys.exit(main())
