#!/usr/bin/env python3
"""Concurrency / correctness probe for a Strata lane. Reads api_key/port/model from
the profile JSON at runtime (no secret baked into this file).

Usage:
  python3 probe.py <profile.json> solo            # sequential single requests (control)
  python3 probe.py <profile.json> conc [waves]    # 4-way concurrent unique arithmetic
  python3 probe.py <profile.json> pair [waves]    # 2-way concurrent (minimal repro)
  python3 probe.py <profile.json> needle [tok]    # long-context needle retrieval
"""
import json, sys, threading, urllib.request, random, re

def load_profile(path):
    d = json.load(open(path))
    return d["api_key"], d.get("port", 8096), d.get("model_name", "qwen4-35b-iq3_xxs")

def make_ask(key, port, model):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    def ask(messages, max_tokens=200, temperature=0):
        body = json.dumps({"model": model, "messages": messages,
                           "max_tokens": max_tokens, "temperature": temperature}).encode()
        req = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json", "x-api-key": key})
        r = json.load(urllib.request.urlopen(req, timeout=300))
        ch = r["choices"][0]
        m = ch["message"]
        return (m.get("content") or "", (m.get("reasoning_content") or "")[:160],
                r.get("usage", {}), ch.get("finish_reason"))
    return ask

# unique arithmetic: each request has a distinct A*B so cross-request contamination is visible
def arith_set(seed=0):
    rnd = random.Random(seed)
    pairs = []
    seen = set()
    while len(pairs) < 8:
        a, b = rnd.randint(11, 99), rnd.randint(11, 99)
        if (a, b) in seen or a == b: continue
        seen.add((a, b))
        pairs.append((a, b))
    return [(f"Compute {a}*{b}. Reply with just the number.", a * b, f"{a}*{b}") for a, b in pairs]

def first_number(s):
    m = re.search(r"-?\d+", s.replace(",", ""))
    return int(m.group()) if m else None

def run_conc(ask, prompts, n, wave):
    out = {}
    def one(i, p, exp, label):
        try:
            c, r, u, f = ask([{"role": "user", "content": p}])
            out[i] = (c, r, exp, label, u.get("prompt_tokens_details", {}).get("cached_tokens"), f)
        except Exception as e:
            out[i] = ("ERR", repr(e), exp, label, None, None)
    ths = [threading.Thread(target=one, args=(i, *prompts[i])) for i in range(n)]
    for t in ths: t.start()
    for t in ths: t.join()
    ok = 0
    print(f"===== wave {wave} ({n}-way) =====")
    for i in range(n):
        c, r, exp, label, cached, f = out.get(i, ("?", "?", None, "?", None, None))
        got = first_number(c)
        good = (got == exp)
        ok += good
        print(f"  [{'OK ' if good else 'BAD'}] {label} expect {exp} -> content={c!r} finish={f} cached={cached}")
        if not good:
            print(f"        reasoning={r!r}")
    sys.stdout.flush()
    return ok, n

def main():
    prof, mode = sys.argv[1], sys.argv[2]
    key, port, model = load_profile(prof)
    ask = make_ask(key, port, model)
    if mode == "solo":
        prompts = arith_set(1)
        ok = 0
        for p, exp, label in prompts[:4]:
            c, r, u, f = ask([{"role": "user", "content": p}])
            got = first_number(c)
            good = got == exp
            ok += good
            print(f"  [{'OK ' if good else 'BAD'}] {label} expect {exp} -> {c!r}")
        print(f"solo: {ok}/4")
    elif mode in ("conc", "pair"):
        n = 4 if mode == "conc" else 2
        waves = int(sys.argv[3]) if len(sys.argv) > 3 else 2
        tot_ok = tot = 0
        for w in range(1, waves + 1):
            prompts = arith_set(w)
            o, t = run_conc(ask, prompts, n, w)
            tot_ok += o; tot += t
        print(f"TOTAL {mode}: {tot_ok}/{tot}")
    elif mode == "needle":
        tok = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
        # build a long haystack with a unique needle near the middle
        rnd = random.Random(7)
        code = f"NEEDLE-{rnd.randint(10000,99999)}"
        filler = "The quick brown fox jumps over the lazy dog. "
        hay = (filler * (tok // 10 + 1))
        mid = len(hay) // 2
        doc = hay[:mid] + f" The secret access code is {code}. Remember it. " + hay[mid:]
        q = "What is the secret access code mentioned in the text? Reply with just the code."
        c, r, u, f = ask([{"role": "user", "content": doc + "\n\n" + q}], max_tokens=60)
        good = code in c
        print(f"needle ~{tok}tok: expect {code} -> {c!r} [{'OK' if good else 'BAD'}] usage={u.get('prompt_tokens')}")
    else:
        print("unknown mode", mode)

if __name__ == "__main__":
    main()
