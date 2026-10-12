#!/usr/bin/env python3
"""窗口守卫的**真引擎**验收：把 2026-10-08 生产翻车的那几组数字原样再发一遍。

要证明的事只有一句：**网关不许把一个"引擎必然 400"的请求放出去**。离线/mock 测试
（~/rag-proxy/test_window_guard.py）能证明判据算得对，但"引擎自己数到多少"只有真引擎说了算——
生产那次就是网关记 219,021、引擎数到 231,775（差 5.8%）。所以这里：

  * 用**模型原生 tokenizer**把提示词精确构造到指定 token 数（不是字符估算）；
  * 同一份 body 先走网关 :8080（期望 200），再**直连引擎** 8092（期望 400）——
    对照组证明"没 400"是网关的功劳，不是引擎变宽松了；
  * 每次请求后读引擎 /metrics 的 `prompt_tokens`（引擎自己的口径），断言
    `引擎 prompt + 送出去的 max_tokens + 8 <= 262144`。

  ./venv/bin/python window_guard_live.py --model strata-b
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/cloud/Strata/tools")
import strata_tokenizer as ST  # noqa: E402

KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()
TOKDIR = Path("/home/cloud/Strata-data/packs/iq3_xxs/tokenizer")
HAY_DIR = Path("/tmp/niah/needlehaystack/PaulGrahamEssays")
WINDOW = 262144
SLACK = 8
QUESTION = "\n\n读完请只回答一句：这段文字里有没有提到 Dolores Park？"


def tokenizer():
    vocab = json.loads((TOKDIR / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for s, i in vocab.items():
        tokens[i] = s
    merges = (TOKDIR / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((TOKDIR / "token_type.json").read_text())
    return ST.Tokenizer(tokens, merges, types)


def build(tok, n_tokens: int) -> str:
    """把填充文本重复+截断到"编码后正好 ~n_tokens"（与 niah_run.py 同一收敛法）。

    2026-10-08 修：原写法在"目标比当前 text 多"时执行 `text[:int(len(text)*target/n)]`——
    那是**向后切片**，Python 切不出比原串更长的字符串，于是 12 次迭代全在空转，四档永远停在
    目标之下 1.6%~3%（实测 228159/231775、195567/200000），连带两档"直连对照"根本没成立。
    现在分两路：不够长就**接一段**（按实测的 字符/token 比例），太长才按比例截断。"""
    hay = "\n\n".join(f.read_text(encoding="utf-8", errors="replace")
                      for f in sorted(HAY_DIR.rglob("*.txt")))
    block = hay[:20000]
    bt = max(1, len(tok.encode(block)))
    cpt = len(block) / bt                       # 实测 字符/token（英文散文 ~4.3）
    text = block * max(1, -(-n_tokens // bt))   # 先按"向上取整"多拼一点
    for _ in range(24):
        n = len(tok.encode(text))
        if n <= 0:
            break
        if n < n_tokens:                        # 不够长：接一段（切法只能截，不能长）
            need = n_tokens - n
            take = max(1, int(need * cpt) + 64)
            text += (block * (-(-take // len(block)) + 1))[:take]
            continue
        if n - n_tokens <= 120:
            break
        text = text[: max(1, int(len(text) * n_tokens / n))]
    return text + QUESTION


def post(url, body, timeout=1800):
    """-> (status, usage, elapsed, error_message, content)。
    usage 是**引擎给这次请求自己的**计数（网关原样转发），比 /metrics 的 requests[0] 可靠——
    后者只是引擎上"最近一条"记录，里面混着别的会话与网关自己的 count_tokens 调用。"""
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(body, ensure_ascii=False).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {KEY}")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode())
        ch = (d.get("choices") or [{}])[0].get("message", {})
        return r.status, d.get("usage") or {}, time.time() - t0, "", (ch.get("content") or "")
    except urllib.error.HTTPError as e:
        msg = (e.read().decode() or "")[:400]
        try:
            msg = json.loads(msg).get("error", {}).get("message", msg)
        except Exception:
            pass
        return e.code, {}, time.time() - t0, msg, ""


def log_len(log_path: str) -> int:
    """网关日志当前的行数：请求前取一次，请求后只在**新增**的行里找"那行账"。

    为什么必须这样：生产日志是所有客户端共用的，`tail` 读到的那行可能属于**别人**的请求
    （2026-10-08 14:36 实测：第 4 档抓到的是一行 `提示词 359` 的陌生请求）。"""
    try:
        return len(Path(log_path).read_text(errors="replace").splitlines())
    except Exception:
        return 0


def proxy_ctx_line(log_path: str, since: int = 0, expect: int = 0) -> str:
    """网关每组装/透传一次都记一行窗口算术（`ctx[...]`）：只看 `since` 之后新增的行，
    并优先挑**属于本次请求**的那一条——`（原始 X tok）` 与本档构造的 token 数对得上（±5%）。
    生产日志是所有客户端共用的，光看"最后一行"会抓到别人的请求（2026-10-08 实测抓到过
    一行 `提示词 359` 的陌生请求）。对不上就退回"最后一行"并标注 uncertain。"""
    try:
        txt = Path(log_path).read_text(errors="replace").splitlines()
        fresh = [l.strip() for l in txt[max(0, since):] if "ctx[" in l]
        if expect > 0:
            for line in reversed(fresh):
                mm = re.search(r"（原始 (\d+) tok）", line)
                if mm and abs(int(mm.group(1)) - expect) <= max(200, int(expect * 0.05)):
                    return line
        if fresh:
            return fresh[-1] + ("" if expect <= 0 else "   ← uncertain：没找到与本次构造对得上的那行")
    except Exception:
        pass
    return "(没读到 ctx 日志)"


def engine_metrics(url: str) -> dict:
    req = urllib.request.Request(url + "/metrics")
    req.add_header("Authorization", f"Bearer {KEY}")
    for _ in range(10):
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                d = json.loads(r.read().decode())
            rs = d.get("requests") or []
            if rs:
                return rs[0]
        except Exception:
            time.sleep(0.5)
    return {}


def counters(url: str) -> dict:
    try:
        with urllib.request.urlopen(url + "/health", timeout=15) as r:
            return json.loads(r.read().decode()).get("counters", {})
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default="http://127.0.0.1:8080")
    ap.add_argument("--engine", default="http://127.0.0.1:8092", help="对照组：直连引擎（应当 400）")
    ap.add_argument("--model", default="strata-b")
    ap.add_argument("--proxy-log", default="/home/cloud/deploy/logs/rag-proxy.out.log",
                    help="网关日志：每次请求后取最后一行 ctx[...] 把它算的账一起报出来")
    a = ap.parse_args()
    tok = tokenizer()

    # 生产原话里的数字（231775 + 32000 > 262144，"at most 30361 here"）与几档边界
    cases = [("生产原样重放", 231775, 32000),
             ("窗口内但加输出就出界", 250000, 32000),
             ("提示词几乎吃满窗口", 261000, 32000),
             ("客户端要的输出比余量还大", 200000, 60000)]
    fails, rows = [], []
    for name, target, maxtok in cases:
        prompt = build(tok, target)
        real = len(tok.encode(prompt))
        body = {"model": a.model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": maxtok, "temperature": 0, "reasoning_effort": "none"}
        before = counters(a.gate)
        log0 = log_len(a.proxy_log)
        st, usage, dt, err, content = post(a.gate, body)
        m = engine_metrics(a.engine)
        # 引擎给这次请求自己的计数（网关原样转发）——这才是"引擎数到了多少"
        eng_prompt = int(usage.get("prompt_tokens") or 0)
        eng_out = int(usage.get("completion_tokens") or 0)
        after = counters(a.gate)
        fits = 0 < eng_prompt <= WINDOW - SLACK
        ctx = proxy_ctx_line(a.proxy_log, log0, expect=real)
        # 构造必须收敛：偏了 0.5% 以上，这一档的"超窗/对照"结论就不成立（2026-10-08 修构造器时补的判据）
        conv = abs(real - target) <= max(120, int(target * 0.005))
        print(f"\n[{name}] 构造 {real} tok（目标 {target}）{'✓收敛' if conv else '✗未收敛'}"
              f" + 客户端要 max_tokens {maxtok}")
        if not conv:
            fails.append(f"{name}: 构造未收敛 {real} vs 目标 {target}")
        print(f"  网关 :8080 -> {st}  {dt:.1f}s  回答 {content[:40]!r} {err[:120]}")
        print(f"  引擎口径（本次请求的 usage）prompt_tokens = {eng_prompt}  completion = {eng_out}"
              f"   [/metrics 最近一条: {m.get('prompt_tokens')} reused={m.get('reused')}]")
        print(f"  网关那行账：{ctx}")
        # §5f 的全部工作就是为了这一条不等式：**引擎自己的计数** + **送出去的 max_tokens** + 8 ≤ 窗口。
        # 从"那行账"里取送出去的 max_tokens（第一个匹配就是实际值；带 ⚠ 的行后面还会再出现一次）。
        msent = re.search(r"max_tokens (\d+)", ctx)
        sent_max = int(msent.group(1)) if msent else 0
        fits_hard = (not eng_prompt) or (not sent_max) or eng_prompt + sent_max + SLACK <= WINDOW
        print(f"  不变量 引擎 prompt {eng_prompt} + 送出 max_tokens {sent_max} + {SLACK} ≤ {WINDOW}："
              f"{'✓' if fits_hard else '✗'}")
        if not fits_hard:
            fails.append(f"{name}: 引擎 prompt {eng_prompt} + max_tokens {sent_max} + 8 > 窗口")
        print(f"  网关计数器: assembled {before.get('assembled')}->{after.get('assembled')}  "
              f"passthrough {before.get('passthrough')}->{after.get('passthrough')}  "
              f"overfit_retries {before.get('overfit_retries')}->{after.get('overfit_retries')}  "
              f"overfit_failures {before.get('overfit_failures')}->{after.get('overfit_failures')}")
        ok = st == 200 and fits
        if not ok:
            fails.append(f"{name}: status {st} / 引擎 prompt {eng_prompt}")
        # 对照组：同一份 body 直连引擎——超窗就必须 400（引擎从不截断）
        dst, dusage, ddt, derr, _ = post(a.engine, body)
        over = real + maxtok + SLACK > WINDOW
        print(f"  对照 直连 {a.engine} -> {dst}  {ddt:.1f}s  usage={dusage}  {derr[:150]}")
        if over and dst != 400:
            fails.append(f"{name}: 直连对照应当 400，实际 {dst}")
        if not over:
            print("  （这一档本来就没超窗，对照组不成立）")
        rows.append((name, real, maxtok, st, eng_prompt, dt, dst, over))

    print("\n" + "=" * 96)
    print(f"{'case':26} {'构造tok':>9} {'max_tokens':>10} {'超窗?':>6} {'网关':>5} {'引擎收到':>9} {'秒':>7} {'直连对照':>8}")
    for name, real, maxtok, st, eng, dt, dst, over in rows:
        print(f"{name:26} {real:>9} {maxtok:>10} {'是' if over else '否':>6} {st:>5} {eng:>9} {dt:>7.1f} {dst:>8}")
    if fails:
        print("FAILED: " + "; ".join(fails))
        return 1
    print("ALL PASS：四档经网关全部 200，且引擎自己数到的 prompt 都在窗口内")
    return 0


if __name__ == "__main__":
    sys.exit(main())
