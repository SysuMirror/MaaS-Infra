#!/usr/bin/env python3
"""实时生成速度测试台（用户可自测版）。

特点
  * 上下文长度用**模型原生 tokenizer** 精确构造（不是字符估算），支持到 1M+；
  * 流式输出**实时速率**（每 0.5s 刷新一行）；
  * 每路同时给出四种口径：
      - 端到端 tok/s（用户体感：整个请求墙钟时间，含 prefill）
      - 解码 tok/s（流内首 token 之后，客户端看到的速度）
      - 引擎解码 tok/s / 引擎 prefill tok/s（服务端自报 timings，排除排队/网络）
      - TTFT（首 token 时延）、命中前缀缓存 token 数、MTP 草稿接受率
  * `--matrix` 一键扫"上下文长度 × 并发"矩阵，直接打印表格；
  * 可指向生产入口（外网 https://ssemarket.cn:23034，经反代 → RAG 网关 8080 → 引擎 8090）、
    本地网关（8080）或引擎直连（8090）。

例子
  # 单点：8K 上下文、2 路并发（经生产入口）
  ./venv/bin/python speedtest.py --url https://ssemarket.cn:23034 --context 8000 --concurrency 2

  # 矩阵：1k/8k/32k/128k/256k/512k/1M × 1/2/4/8 路（每格 1 轮 128 token）
  ./venv/bin/python speedtest.py --url https://ssemarket.cn:23034 --matrix \
          --matrix-contexts 1000,8000,32000,128000,262144,512000,1000000 \
          --matrix-concurrency 1,2,4,8 --max-tokens 128 --rounds 1

  # 强制长回答（默认问题会短答，解码速度不便观察）：--ask long
  ./venv/bin/python speedtest.py --context 8000 --concurrency 4 --ask long --max-tokens 512

  # 引擎直连（排障用）
  ./venv/bin/python speedtest.py --url http://127.0.0.1:8090 --context 32000 --concurrency 2
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, "/home/cloud/Strata/tools")
try:
    import strata_tokenizer as ST          # 模型原生 tokenizer（仓库自带）
    _TOK_OK = True
except Exception:                          # 缺文件时退化为字符估计（会提示）
    _TOK_OK = False

KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()
TOKDIR = Path("/home/cloud/Strata-data/packs/iq3_xxs/tokenizer")
FILLER = ("归档的运维手册描述了子系统分层、命名约定、迁移计划与验收口径。按季度复核容量水位；"
          "变更窗口需要值班确认；回滚预案随变更单归档。日志保留九十天，指标看板每五分钟刷新。")
# short：正常短答（体感口径）；long：要求长回答（解码口径）
QUESTIONS = {
    "short": ["用一句话说明上面的运维要点。", "上面提到了哪些复核周期？", "把上面内容概括成三条。",
              "日志保留多少天？", "变更窗口需要什么？", "指标看板多久刷新一次？", "回滚预案怎么处理？",
              "容量水位多久复核？"],
    "long": ["请把上面的运维手册逐条展开，写成一份详尽的操作细则，至少 600 字，不要省略任何条目。",
             "基于上面的材料写一份完整的运维交接文档，分章节详细说明，尽量写长。",
             "请详细复述并解释上面材料中的每一条规定，并逐条给出执行步骤，越长越好。"],
}


def build_tokenizer():
    if not _TOK_OK:
        return None
    vocab = json.loads((TOKDIR / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for s, i in vocab.items():
        tokens[i] = s
    merges = (TOKDIR / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((TOKDIR / "token_type.json").read_text())
    return ST.Tokenizer(tokens, merges, types)


def filler_text(tok, n_tokens: int) -> str:
    """块重复构造 ~n_tokens 的填充文本（O(1) 次 encode），误差 <1%。"""
    target = max(8, n_tokens)
    if tok is None:
        return FILLER * max(1, int(target * 1.5 / max(len(FILLER), 1)))
    block_tokens = len(tok.encode(FILLER))                     # 每个填充块的 token 数（编码一次）
    reps = max(1, target // max(block_tokens, 1))
    text = FILLER * reps
    n = len(tok.encode(text))
    if n > target:                                             # 按比例微调（1-2 次即可收敛）
        for _ in range(2):
            if n <= target or n <= 0:
                break
            text = text[: max(1, int(len(text) * target / n))]
            n = len(tok.encode(text))
    while n < target:                                          # 不足则补块（最多几块）
        text += FILLER
        n = len(tok.encode(text))
        if len(text) > target * 6:
            break
    return text


def make_messages(tok, n_tokens: int, seed: int, ask: str = "short", turn_tokens: int = 4000) -> list:
    """构造 ~n_tokens 的对话。长上下文用**多轮消息**（贴近真实客户端）：RAG 网关按轮分块/检索，
    单条巨消息无法压缩（最近窗口会整条保留），所以 >8K 一律多轮，末轮才是提问。"""
    qs = QUESTIONS[ask]
    target = max(64, n_tokens - 40)
    if n_tokens <= 8000:
        return [{"role": "user", "content": filler_text(tok, target) + "\n\n" + qs[seed % len(qs)]}]
    msgs, used, i = [], 0, 0
    while used + turn_tokens + 40 <= target:
        body = filler_text(tok, turn_tokens)
        msgs.append({"role": "user", "content": f"第 {seed * 1000 + i + 1} 段归档材料：{body}"})
        msgs.append({"role": "assistant", "content": "已收到并归档。"})
        used += turn_tokens + 12
        i += 1
    tail = filler_text(tok, max(64, target - used)) if target - used > 64 else ""
    msgs.append({"role": "user", "content": (tail + "\n\n" if tail else "") + qs[seed % len(qs)]})
    return msgs


async def one_request(client, url, messages, max_tokens, tag, live):
    body = {"model": "strata", "messages": messages,
            "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none", "stream": True}
    t0 = time.perf_counter()
    ttft, last_tok, usage, timings = None, None, {}, {}
    try:
        async with client.stream("POST", url + "/v1/chat/completions",
                                 headers={"Authorization": f"Bearer {KEY}"}, json=body, timeout=3600) as r:
            if r.status_code != 200:
                raw = (await r.aread())[:200].decode(errors="replace")
                return {"tag": tag, "err": f"HTTP {r.status_code}: {raw}"}
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                p = line[5:].strip()
                if p == "[DONE]":
                    break
                try:
                    j = json.loads(p)
                except Exception:
                    continue
                if j.get("usage"):
                    usage = j["usage"]
                if j.get("timings"):
                    timings = j["timings"]
                d = (j.get("choices") or [{}])[0].get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    last_tok = time.perf_counter()
                    if live:
                        live.update(tag, usage.get("completion_tokens") or 0, time.perf_counter() - t0,
                                    ttft)
    except Exception as e:
        return {"tag": tag, "err": repr(e)}
    wall = time.perf_counter() - t0
    n = usage.get("completion_tokens") or 0               # 服务端权威 token 数（含思考）
    dec = max(wall - (ttft or 0.0), 1e-9)
    return {"tag": tag, "out": n, "ttft": ttft or 0.0, "wall": wall,
            "tok_s": n / max(wall, 1e-9), "decode_tok_s": n / dec,
            "eng_dec": timings.get("predicted_per_second"),
            "eng_pre": timings.get("prompt_per_second"),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "draft_n": timings.get("draft_n"), "draft_acc": timings.get("draft_n_accepted"),
            "prompt_n": usage.get("prompt_tokens")}


class Live:
    """一行内刷新的实时速率显示（无终端时自动安静）。"""
    def __init__(self, slots):
        self.slots = {}
        self.tty = sys.stdout.isatty()

    def update(self, tag, n, dt, ttft):
        r = n / max(dt, 1e-9)
        self.slots[tag] = (n, r)
        if not self.tty:
            return
        txt = "  ".join(f"{k}: {v[0]:4d}tok {v[1]:6.1f}t/s" for k, v in sorted(self.slots.items()))
        sys.stdout.write("\r" + txt[:200].ljust(200))
        sys.stdout.flush()

    def done(self):
        if self.tty:
            sys.stdout.write("\r" + " " * 200 + "\r")
            sys.stdout.flush()


async def run_point(url, tok, context, concurrency, max_tokens, ask="short"):
    convos = [make_messages(tok, context, i, ask) for i in range(concurrency)]
    live = Live(concurrency)
    async with httpx.AsyncClient() as client:
        t0 = time.time()
        res = await asyncio.gather(*[one_request(client, url, convos[i], max_tokens, f"c{i}", live)
                                     for i in range(concurrency)])
        wall = time.time() - t0
    live.done()
    ok = [r for r in res if "err" not in r]
    agg = sum(r["out"] for r in ok)
    per = [r["tok_s"] for r in ok]
    per_dec = [r["decode_tok_s"] for r in ok]
    eng = [r["eng_dec"] for r in ok if r["eng_dec"]]
    ttfts = [r["ttft"] for r in ok]
    d_off = sum(r["draft_n"] or 0 for r in ok)
    d_acc = sum(r["draft_acc"] or 0 for r in ok)
    return {"concurrency": concurrency, "ok": len(ok), "err": len(res) - len(ok),
            "per_slot": per, "per_slot_decode": per_dec, "engine_dec": eng,
            "agg": agg / max(wall, 1e-9), "agg_tokens": agg, "wall": wall,
            "ttft_mean": sum(ttfts) / max(len(ttfts), 1),
            "drafts": (d_off, d_acc), "errors": [r.get("err") for r in res if "err" in r]}


def fmt_point(r):
    per = ", ".join(f"{x:5.1f}" for x in r["per_slot"])
    dec = ", ".join(f"{x:5.1f}" for x in r["per_slot_decode"])
    eng = f"{sum(r['engine_dec'])/len(r['engine_dec']):5.1f}" if r["engine_dec"] else "  —  "
    d_off, d_acc = r["drafts"]
    acc = f" | MTP 接受 {d_acc}/{d_off}={d_acc / d_off:.0%}" if d_off else ""
    return (f"  并发 {r['concurrency']}: 端到端 [{per}] | 解码 [{dec}] | 引擎解码均 {eng} tok/s | "
            f"聚合 {r['agg']:6.1f} tok/s | {r['agg_tokens']} tok / {r['wall']:5.1f}s | "
            f"TTFT {r['ttft_mean']:5.2f}s" + acc + (f" | 失败 {r['err']}: {r['errors'][:1]}" if r["err"] else ""))


def main():
    ap = argparse.ArgumentParser(description="实时生成速度测试台")
    ap.add_argument("--url", default="http://127.0.0.1:8080",
                    help="生产入口 https://ssemarket.cn:23034 / 本地网关 8080 / 引擎直连 8090")
    ap.add_argument("--context", type=int, default=8000, help="请求上下文 token 数（原生 tokenizer 精确构造）")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--ask", choices=("short", "long"), default="short",
                    help="short=正常短答（体感口径）；long=要求长回答（解码口径）")
    ap.add_argument("--matrix", action="store_true", help="扫 上下文 × 并发 矩阵")
    ap.add_argument("--matrix-contexts", default="1000,8000,32000,128000,262144,512000,1000000")
    ap.add_argument("--matrix-concurrency", default="1,2,4,8")
    a = ap.parse_args()
    tok = build_tokenizer()
    print(f"tokenizer: {'原生（精确）' if tok else '未加载→字符估计'} | 目标 {a.url} | 提问档 {a.ask} | "
          f"max_tokens {a.max_tokens}")
    if a.matrix:
        ctxs = [int(x) for x in a.matrix_contexts.split(",") if x.strip()]
        concs = [int(x) for x in a.matrix_concurrency.split(",") if x.strip()]
        table = {}
        for ctx in ctxs:
            for c in concs:
                row = []
                for _ in range(a.rounds):
                    r = asyncio.run(run_point(a.url, tok, ctx, c, a.max_tokens, a.ask))
                    row.append(r)
                    print(f"ctx={ctx:>8} " + fmt_point(r), flush=True)
                table[(ctx, c)] = row[-1]
        print("\n===== 速度矩阵（引擎解码 tok/s；括号=每路端到端）=====")
        print("context\\并发 " + "".join(f"{c:>22}" for c in concs))
        for ctx in ctxs:
            cells = []
            for c in concs:
                r = table.get((ctx, c))
                if not r or not r["per_slot"]:
                    cells.append(f"{'—':>22}")
                else:
                    eng = sum(r["engine_dec"]) / len(r["engine_dec"]) if r["engine_dec"] else 0
                    cells.append(f"{eng:>10.1f}({r['per_slot'][0]:.0f}＊)".rjust(22))
            print(f"{ctx:>13} " + "".join(cells))
        print("＊ 每路端到端 tok/s（含 prefill，短答时偏低是正常的）；主数字是引擎解码 tok/s。\n"
              "  1M 档经 8080/23034 走 RAG 组装；经 8090 会超窗报错（原生窗口 262144）。")
    else:
        for _ in range(a.rounds):
            r = asyncio.run(run_point(a.url, tok, a.context, a.concurrency, a.max_tokens, a.ask))
            print(fmt_point(r))


if __name__ == "__main__":
    main()
