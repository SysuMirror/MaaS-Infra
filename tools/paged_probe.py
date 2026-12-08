import json, urllib.request, sys, pathlib

# 密钥运行时从 gitignored profile 读取，绝不写进代码（红线）
PROFILE = pathlib.Path("/home/cloud/deploy/engines/profiles/qwen4-gpu2-paged-small/strata.json")
KEY = json.loads(PROFILE.read_text())["api_key"]
URL = "http://127.0.0.1:8096/v1/chat/completions"
PROMPTS = [
    "17*23 = ? Reply with the number only.",
    "3+5 = ? Reply with the number only.",
    "What year is written here: 2024? Reply with the number only.",
    "10+5 = ? Reply with the number only.",
]

def ask(p, max_tokens=300):
    body = json.dumps({"model": "qwen4-35b-iq3_xxs",
                       "messages": [{"role": "user", "content": p}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Content-Type": "application/json", "x-api-key": KEY})
    r = json.load(urllib.request.urlopen(req, timeout=240))
    ch = r["choices"][0]; msg = ch["message"]
    return msg.get("content"), (msg.get("reasoning_content") or "")[:200], ch.get("finish_reason")

if __name__ == "__main__":
    for p in PROMPTS:
        try:
            c, rz, fin = ask(p)
            print("PROMPT:", p)
            print("  content:", repr(c)[:120], "| finish:", fin)
            print("  reasoning:", repr(rz)[:160])
        except Exception as e:
            print("PROMPT:", p, "ERR:", repr(e)[:120])
        sys.stdout.flush()
