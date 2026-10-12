#!/usr/bin/env python3
"""freeze_ab.py - how long do active chat streams freeze while a long prompt is read?

The symptom this measures: two sessions are streaming from their batch slots when a
new request with a long, fresh (uncached) prompt arrives.  The engine reads that prompt
inline, so every active slot stops getting tokens until the read is done.  This script
reports, per stream, the longest gap between tokens and how much of it fell inside the
long read's window.

Run it against a live engine (default 127.0.0.1:8090, the loopback engine, no proxy).
Baseline vs. STRATA_PREFILL_YIELD_CHUNKS: same command, run again after the swap.

  python3 freeze_ab.py --long-tokens 120000 --slots 2 --slot-tokens 1200
"""
import argparse
import json
import random
import string
import threading
import time
import urllib.request

API_KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()


def words(n):
    rng = random.Random(0xBEEF + n)
    return " ".join("".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9))) for _ in range(n))


def stream(url, payload, out, tag, ready=None):
    """POST /v1/chat/completions with stream=True; append (t, ntok) per SSE delta to out[tag]."""
    out[tag] = {"t0": None, "t_first": None, "t_end": None, "events": [], "text_len": 0, "err": None, "text": ""}
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + API_KEY, "Content-Type": "application/json"},
    )
    t0 = time.time()
    out[tag]["t0"] = t0
    if ready is not None:
        ready.set()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    j = json.loads(body)
                except Exception:
                    continue
                ch = (j.get("choices") or [{}])[0].get("delta") or {}
                piece = ch.get("content") or ch.get("reasoning_content") or ""
                if piece:
                    now = time.time()
                    if out[tag]["t_first"] is None:
                        out[tag]["t_first"] = now
                    out[tag]["text_len"] += len(piece)
                    if len(out[tag]["text"]) < 2000:
                        out[tag]["text"] += piece
                    out[tag]["events"].append(now)
    except Exception as e:  # noqa: BLE001
        out[tag]["err"] = str(e)
    out[tag]["t_end"] = time.time()


def gaps(ev):
    return [(ev[i + 1] - ev[i], ev[i], ev[i + 1]) for i in range(len(ev) - 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_xxs")
    ap.add_argument("--slots", type=int, default=2, help="warm streaming sessions that must keep flowing")
    ap.add_argument("--slot-tokens", type=int, default=1200, help="max_tokens of each warm session")
    ap.add_argument("--slot-prompt-words", type=int, default=200)
    ap.add_argument("--long-tokens", type=int, default=120000, help="fresh prompt tokens of the intruder request")
    ap.add_argument("--long-max", type=int, default=64)
    ap.add_argument("--at", type=float, default=4.0, help="seconds after the warm sessions start: send the intruder")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    out = {}
    threads = {}
    # warm sessions: distinct fresh prompts, long enough outputs to still be streaming when the intruder arrives
    for i in range(args.slots):
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content":
                          f"Session {i}-{random.randrange(1 << 30)}: {words(args.slot_prompt_words)} "
                          "Count slowly from one upward, one number per line."}],
            "max_tokens": args.slot_tokens,
            "stream": True,
            "temperature": 0.7,
        }
        threads[f"slot{i}"] = threading.Thread(target=stream, args=(args.url, body, out, f"slot{i}"))
        threads[f"slot{i}"].start()
        time.sleep(0.4)

    time.sleep(max(0.0, args.at - 0.4 * args.slots))
    # the intruder: a long, unique prompt (no checkpoint, no prefix cache can match it), with a recall marker
    # at ~60% depth - the reply proves the (possibly segmented/interleaved) read stayed coherent
    long_words = int(args.long_tokens / 3.37)  # this filler tokenizes at ~3.4 tokens/word (measured)
    marker = "zxqv" + str(random.randrange(10**6, 10**7))
    half = words(long_words // 2)
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content":
                      f"Unique document {random.randrange(1 << 60)}: {half}\n"
                      f"The secret code is {marker}.\n"
                      f"{words(long_words - long_words // 2)} (end of document)\n"
                      "Reply with the secret code only."}],
        "max_tokens": args.long_max,
        "stream": True,
        "temperature": 0,
    }
    print(f"   (recall marker {marker} at ~60% depth)")
    t_long_send = time.time()
    t_long = threading.Thread(target=stream, args=(args.url, body, out, "long"))
    t_long.start()

    for t in list(threads.values()) + [t_long]:
        t.join()

    # the window in which the long read ran, as observed from outside: send -> its first byte
    L = out["long"]
    win = (t_long_send, L["t_first"] or L["t_end"])
    print(f"== freeze_ab {args.label} == url {args.url}  long prompt ~{args.long_tokens} tok")
    print(f"   intruder: sent t=0, first byte at {0 if not L['t_first'] else round(L['t_first'] - t_long_send, 2)}s, "
          f"end {round(L['t_end'] - t_long_send, 2)}s, {L['text_len']} chars{' ERR ' + L['err'] if L['err'] else ''}")
    print(f"   recall: marker in answer: {'YES' if marker in L['text'] else 'NO'}  | answer: {L['text'].strip()[:80]!r}")
    print(f"   read window (send -> first byte): {round(win[1] - win[0], 2)}s")
    worst = 0.0
    for i in range(args.slots):
        s = out[f"slot{i}"]
        ev = s["events"]
        g = gaps(ev)
        inwin = [x for x in g if x[1] < win[1] and x[2] > win[0]]
        mx = max((x[0] for x in inwin), default=0.0)
        worst = max(worst, mx)
        tot = sum(x[0] for x in inwin)
        print(f"   slot{i}: {len(ev)} deltas, first {round((s['t_first'] or 0) - s['t0'], 2)}s, "
              f"last {round(s['t_end'] - s['t0'], 2)}s | max gap in read window {mx:.2f}s, stalled total {tot:.2f}s"
              + (f" | ERR {s['err']}" if s["err"] else ""))
    print(f"   WORST GAP during the long read: {worst:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
