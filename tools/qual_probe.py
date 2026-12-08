#!/usr/bin/env python3
"""Quality probes for the Qwen4 IQ3_XXS pack A/B (old pack FP16 prompt path vs IQ4_NL-down pack fused path).

Reads the lane's API key from its gitignored profile; never prints it.  Temperature 0, fixed prompts,
so the two runs are comparable side by side.  Usage: qual_probe.py <profile.json> <port> <tag>
"""
import json
import pathlib
import sys
import time
import urllib.request

prof = json.loads(pathlib.Path(sys.argv[1]).read_text())
port = int(sys.argv[2])
tag = sys.argv[3]
key = prof["api_key"]
url = f"http://127.0.0.1:{port}/v1/chat/completions"

filler = ("The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
          "How vexingly quick daft zebras jump. ") * 400
needle_ctx = filler[:12000] + "\nThe secret access code is XJ-7391.\n" + filler[12000:24000] + \
             "\n\nQuestion: What is the secret access code? Answer with the code only."

PROMPTS = [
    ("arith", "17*23 = ? 3+5 = ? What year is written here: 2024? Answer each on its own line, numbers only."),
    ("needle", needle_ctx),
    ("zh", "用一句话解释什么是混合专家模型（MoE）。"),
    ("reason", "If a train travels 60 km in 45 minutes, what is its speed in km/h? Show the steps, then give the answer."),
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively. Code only."),
    ("instr", "List exactly three primary colors, comma-separated, no other text."),
    ("math", "A shop sells pens at 3 for 10 yuan. How much do 12 pens cost? Answer with the number only."),
]

out = []
for name, p in PROMPTS:
    body = json.dumps({"model": prof["model_name"], "messages": [{"role": "user", "content": p}],
                       "max_tokens": 512, "temperature": 0}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "x-api-key": key})
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=600))
        dt = time.time() - t0
        msg = r["choices"][0]["message"]
        c = (msg.get("content") or "")
        rz = (msg.get("reasoning_content") or "")
        u = r.get("usage", {})
        rec = {"probe": name, "elapsed_s": round(dt, 2), "prompt_tokens": u.get("prompt_tokens"),
               "completion_tokens": u.get("completion_tokens"), "finish": r["choices"][0].get("finish_reason"),
               "content": c, "reasoning_tail": rz[-300:]}
        print(f"[{name}] {dt:.2f}s pt={u.get('prompt_tokens')} ct={u.get('completion_tokens')} finish={rec['finish']}")
        print("  content:", repr(c)[:400])
    except Exception as e:
        rec = {"probe": name, "error": repr(e)[:300]}
        print(f"[{name}] ERROR {e!r}"[:300])
    out.append(rec)

path = pathlib.Path(f"/home/cloud/logs/paged-debug-1206/qual-{tag}.json")
path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("saved", path)