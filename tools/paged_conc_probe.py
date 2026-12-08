import json, urllib.request, pathlib, sys
from concurrent.futures import ThreadPoolExecutor

PROFILE = pathlib.Path("/home/cloud/deploy/engines/profiles/qwen4-gpu2-paged-b8/strata.json")
KEY = json.loads(PROFILE.read_text())["api_key"]
URL = "http://127.0.0.1:8097/v1/chat/completions"

# 8 路并发：每路唯一 operands + 唯一回声码，验证正确性 + 无串扰
CASES = [(17,23),(3,5),(12,12),(99,1),(24,7),(8,9),(31,4),(6,7)]

def one(i):
    a,b = CASES[i]
    code = f"XJ-{7000+i*13}"
    p = (f"Secret code {code}. Compute {a}*{b}. "
         f"Reply with exactly: {code}=<product>")
    body = json.dumps({"model":"qwen4-35b-iq3_xxs",
                       "messages":[{"role":"user","content":p}],
                       "max_tokens":300,"temperature":0}).encode()
    req = urllib.request.Request(URL,data=body,headers={"Content-Type":"application/json","x-api-key":KEY})
    try:
        r = json.load(urllib.request.urlopen(req,timeout=240))
        c = r["choices"][0]["message"].get("content") or ""
        prod = a*b
        ok = (str(prod) in c) and (code in c)
        # 串扰检测：不应出现别路的码
        cross = any(f"XJ-{7000+j*13}" in c for j in range(8) if j!=i)
        return (i, ok, cross, c.strip()[:80], prod, code)
    except Exception as e:
        return (i, False, False, f"ERR {repr(e)[:60]}", a*b, code)

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(one, range(8)))
    allok = True
    for i,ok,cross,c,prod,code in sorted(res):
        print(f"[{i}] {code} expect={prod} ok={ok} cross={cross} :: {c}")
        allok = allok and ok and not cross
    print("ALL_CORRECT_NO_CROSSTALK" if allok else "FAIL")
