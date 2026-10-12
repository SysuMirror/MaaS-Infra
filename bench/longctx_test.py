#!/usr/bin/env python3
"""长上下文测试（你自己就能跑）：拿**你自己的文档**或**内置语料**，测召回质量 + 速度，
完整回答落到 ~/bench/answers/<时间戳>/ 里（控制台只给摘要，回答再长也不会被截断）。

两种用法：

 ① 用你自己的文件提问（最贴近真实业务）：
    ./venv/bin/python longctx_test.py --file ~/mydoc.txt \
        --question "文中规定的复核周期是多少？日志保留多久？" --lengths 64000,256000

 ② NIAH 式埋针（自动判分；问题只问"键"、不含"值"，所以答对必须真的从长文里捞）：
    ./venv/bin/python longctx_test.py --needle "保险箱密码是 ZEBRA-7734" --expect ZEBRA-7734 \
        --depths 5,50,95 --lengths 32000,128000,262144,1000000

要点 / 口径：
  * 长度用**模型原生 tokenizer**精确构造（不是字符估算）。
  * 超过 262144 的部分由 8080 的 RAG 网关组装（最近窗口 + 检索块），所以 >262k 测的是
    "组装后的上下文"，不是逐字全窗口；直连引擎（8090）时 >262144 会被 400 拒（脚本会提前警告）。
  * >262k 默认先**预热**（发一次 max_tokens=1 触发分块嵌入，等队列排空）再正式问——
    一次性灌入超长历史时嵌入是后台异步的，不预热首次组装的检索块会是空的，会假判"未命中"。
  * 每档默认连发两次：第二次看**前缀缓存复用**（判据是 TTFT 骤降；引擎日志会写 "N reused"）。
    usage 里的 cached_tokens 在并发/批处理下不一定反映引擎内部复用，别只看那一列。
  * 判分只统计**首次**请求（第二次是缓存测试，不重复计入命中率）。
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/cloud/Strata/tools")
try:
    import strata_tokenizer as ST
except Exception:
    ST = None

KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()
TOKDIR = Path("/home/cloud/Strata-data/packs/iq3_xxs/tokenizer")
DEFAULT_HAY = Path("/tmp/niah/needlehaystack/PaulGrahamEssays")
NATIVE_WINDOW = 262144
FILLER = ("归档的运维手册描述了子系统分层、命名约定、迁移计划与验收口径。按季度复核容量水位；"
          "变更窗口需要值班确认；回滚预案随变更单归档。日志保留九十天，指标看板每五分钟刷新。")


def tokenizer():
    vocab = json.loads((TOKDIR / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for s, i in vocab.items():
        tokens[i] = s
    merges = (TOKDIR / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((TOKDIR / "token_type.json").read_text())
    return ST.Tokenizer(tokens, merges, types)


def build_text(tok, base: str, n_tokens: int, depth_pct: float, needle: str) -> tuple[str, str]:
    """把 base 扩/裁到 ~n_tokens，并在 depth_pct 处插入 needle。返回 (文本, 构造说明)。"""
    target = max(256, n_tokens - (len(tok.encode(needle)) if needle else 0) - 48)
    bt = max(1, len(tok.encode(base)))
    if bt >= target:                       # 文档本身就够长：按比例裁到 target（保留头部）
        text = base
        note = f"文档本身 {bt} token ≥ 目标，按头部裁剪"
    else:                                  # 文档不够长：整篇重复（不是只重复开头一小段）
        text = base * max(1, target // bt)
        note = f"文档 {bt} token < 目标，整篇重复 {max(1, target // bt)} 次"
    for _ in range(3):
        n = len(tok.encode(text))
        if n <= 0 or abs(n - target) <= max(64, target // 100):
            break
        text = text[: max(1, int(len(text) * target / n))]
    if needle:
        cut = int(len(text) * depth_pct / 100.0)
        text = text[:cut] + f"\n{needle}\n" + text[cut:]
        note += f"；needle 插在第 {cut} 字符处（≈{depth_pct:.0f}% 深度）"
    return text, note


def needle_question(needle: str, fallback: str) -> str:
    """从 "X 是 Y" 形式的 needle 里只取 **X（键）** 来提问——绝不把 Y（答案）写进问题，
    否则模型不用检索也能答对，测试就失去意义。"""
    for sep in ("是", "为", "：", ":", "="):
        if sep in needle:
            key = needle.split(sep, 1)[0].strip().lstrip("请记住：: ").strip()
            if 1 <= len(key) <= 40:
                return (f"上文里提到的「{key}」是什么？只回答那一条关键信息，"
                        f"若上文从未提供请回答 UNKNOWN。")
    return fallback


def ask(url, model, prompt, question, max_tokens):
    body = {"model": model,
            "messages": [{"role": "user", "content": prompt + "\n\n" + question}],
            "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none", "stream": True}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {KEY}")
    t0 = time.time()
    ttft, usage, first_content, last, parts = None, {}, None, t0, []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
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
            d = (j.get("choices") or [{}])[0].get("delta") or {}
            if d.get("content") or d.get("reasoning_content"):
                if ttft is None:
                    ttft = time.time() - t0
                if d.get("content") and first_content is None:
                    first_content = time.time() - t0
                last = time.time()
                if d.get("content"):
                    parts.append(d["content"])
    out = "".join(parts)
    wall = time.time() - t0
    # 解码速率：只算"正文"那段（思考 token 不计入分母，避免开思考时口径失真）
    dec_win = (last - (t0 + first_content)) if first_content else 0
    n_out = usage.get("completion_tokens", 0)
    return {"out": out, "wall": wall, "ttft": ttft or 0.0, "first_content": first_content,
            "tok_s": (n_out / dec_win) if dec_win > 0.05 else None,
            "prompt": usage.get("prompt_tokens"), "completion": n_out,
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")}


def wait_embeddings(url: str, timeout_s: float = 300.0) -> bool:
    """等 RAG 网关把分块嵌入队列排空（>262k 一次性灌入时嵌入在后台跑）。"""
    base = url.rstrip("/").removesuffix("/v1/chat/completions")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/health", timeout=10) as r:
                h = json.loads(r.read().decode())
            if "embed_queue" in h and h.get("embed_queue", 0) == 0:
                return True
            if "embed_queue" not in h:          # 不是我们的网关（例如走市场平台）
                return False
        except Exception:
            return False
        time.sleep(2)
    return False


def main():
    ap = argparse.ArgumentParser(description="长上下文测试（召回 + 速度，完整回答落盘）")
    ap.add_argument("--url", default="https://ssemarket.cn:23034")
    ap.add_argument("--model", default="strata", help="走市场平台时用 qwen-3.8-flash")
    ap.add_argument("--file", help="你自己的长文档（txt/md）；不给就用内置语料/填充文本")
    ap.add_argument("--needle", default="", help="要埋在长文里的那句话（写成「键 是 值」最好）")
    ap.add_argument("--expect", default="", help="判分关键字（needle 的值）；回答里出现它算命中")
    ap.add_argument("--question", default="", help="自定义问题（不给则：埋针档自动生成、文档档用通用问题）")
    ap.add_argument("--lengths", default="32000,128000,262144,1000000")
    ap.add_argument("--depths", default="5,50,95")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=2, help="每档连发几次（第 2 次测前缀缓存复用）")
    ap.add_argument("--answers-dir", default="/home/cloud/bench/answers")
    ap.add_argument("--no-warm", dest="warm", action="store_false", help="不预热（>262k 可能假判未命中）")
    ap.add_argument("--save-prompt", action="store_true", help="把完整提示词也存下来（可精确复现该次请求）")
    a = ap.parse_args()

    tok = tokenizer() if ST else None
    if tok is None:
        sys.exit("缺少原生 tokenizer（/home/cloud/Strata/tools/strata_tokenizer.py）")

    if a.file:
        base = Path(a.file).expanduser().read_text(encoding="utf-8", errors="replace")
        src = f"文件 {a.file}"
    elif DEFAULT_HAY.exists():
        base = "\n\n".join(sorted(p.read_text(encoding="utf-8", errors="replace")
                                  for p in DEFAULT_HAY.rglob("*.txt")))
        src = "内置语料：Kamradt Paul Graham 文集"
    else:
        base, src = FILLER * 400, "内置填充文本"

    if a.question:
        q = a.question
    elif a.needle:
        q = needle_question(a.needle, "上文里提到的那条关键信息是什么？若从未提供请回答 UNKNOWN。")
    else:
        q = "根据上文回答：文中提到的复核周期、日志保留时长分别是多少？"

    stamp = time.strftime("%Y%m%d-%H%M%S")
    adir = Path(a.answers_dir).expanduser() / stamp
    adir.mkdir(parents=True, exist_ok=True)
    index, rows = [], []

    print(f"素材: {src} | 目标: {a.url} | 问题: {q}")
    print(f"完整回答与索引 → {adir}\n")
    print(f"{'长度':>9} {'深度':>5} {'进引擎tok':>10} {'TTFT':>7} {'首个正文':>8} {'解码tok/s':>9}  判定 / 摘要")

    for L in [int(x) for x in a.lengths.split(",")]:
        if L > NATIVE_WINDOW and ":8090" in a.url:
            print(f"{L:>9}  ⚠ 直连引擎（8090）窗口只有 {NATIVE_WINDOW}，这一档会被 400 拒——请用 8080/23034")
        elif L > NATIVE_WINDOW and not a.warm:
            print(f"{L:>9}  ⚠ >{NATIVE_WINDOW} 且未预热：首次组装的检索块可能为空，会假判「未命中」")
        for d in ([float(x) for x in a.depths.split(",")] if a.needle else [0.0]):
            prompt, note = build_text(tok, base, L, d, a.needle)
            if a.save_prompt:
                (adir / f"L{L}-d{int(d)}-prompt.txt").write_text(prompt + "\n\n" + q, encoding="utf-8")
            if a.warm and L > NATIVE_WINDOW:
                try:
                    ask(a.url, a.model, prompt, "只回一个词：好", 1)
                    wait_embeddings(a.url)
                except Exception as e:
                    print(f"{L:>9} {d:>5.0f}  预热失败：{e!r}")
            for k in range(max(1, a.repeat)):
                try:
                    r = ask(a.url, a.model, prompt, q, a.max_tokens)
                except Exception as e:
                    print(f"{L:>9} {d:>5.0f} {'—':>10} {'—':>7} {'—':>8} {'—':>9}  失败 {e!r}")
                    index.append({"length": L, "depth": d, "try": k + 1, "error": repr(e)})
                    break
                hit = bool(a.expect) and (a.expect.lower() in r["out"].lower())
                ok = ("✅ 命中" if hit else "❌ 未命中") if a.expect else "（未判分）"
                dec = f"{r['tok_s']:.1f}" if r["tok_s"] else "—"
                fc = f"{r['first_content']:.2f}s" if r["first_content"] else "—"
                tag = "首次" if k == 0 else "复用"
                print(f"{L:>9} {d:>5.0f} {r['prompt'] or 0:>10} {r['ttft']:>6.2f}s {fc:>8} {dec:>9}  "
                      f"[{tag}] {ok} {r['out'].strip()[:52]!r}")
                name = f"L{L}-d{int(d)}-try{k + 1}"
                (adir / (name + ".md")).write_text(
                    f"# 长上下文测试 {stamp}\n\n"
                    f"- 目标: {a.url}  model={a.model}\n"
                    f"- 素材: {src}\n"
                    f"- 构造: 目标 {L} token，深度 {d:.0f}%，{note}\n"
                    f"- 进引擎 prompt_tokens: {r['prompt']}（usage cached: {r['cached']}）\n"
                    f"- TTFT(首块) {r['ttft']:.2f}s | 首个正文 {r['first_content'] or 0:.2f}s | "
                    f"总 {r['wall']:.2f}s | 解码 {dec} tok/s | completion {r['completion']}\n"
                    f"- 判定: {ok}（expect={a.expect or '—'}）\n\n"
                    f"## 问题\n\n{q}\n\n## 完整回答\n\n{r['out'] or '(空)'}\n", encoding="utf-8")
                rec = {"length": L, "depth": d, "try": k + 1, "prompt_tokens": r["prompt"],
                       "cached": r["cached"], "ttft": round(r["ttft"], 2),
                       "first_content": round(r["first_content"] or 0, 2), "wall": round(r["wall"], 2),
                       "decode_tok_s": round(r["tok_s"], 1) if r["tok_s"] else None,
                       "completion": r["completion"], "hit": hit, "answer_file": name + ".md",
                       "note": note}
                index.append(rec)
                rows.append(rec)

    with open(adir / "index.jsonl", "w", encoding="utf-8") as f:
        for rec in index:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    first = [r for r in rows if r["try"] == 1]
    hits = sum(1 for r in first if r["hit"])
    lines = [f"# 长上下文测试汇总 {stamp}", "", f"* 目标：{a.url}", f"* 素材：{src}", f"* 问题：{q}", "",
             "| 长度 | 深度 | 进引擎 tok | TTFT | 首个正文 | 解码 tok/s | 判定 |", "|---|---|---|---|---|---|---|"]
    for r in first:
        lines.append(f"| {r['length']} | {r['depth']:.0f}% | {r['prompt_tokens'] or '—'} | {r['ttft']}s | "
                     f"{r['first_content']}s | {r['decode_tok_s'] or '—'} | "
                     f"{'✅' if r['hit'] else ('❌' if a.expect else '—')} |")
    if a.expect:
        lines += ["", f"**命中率（只算首次）：{hits}/{len(first)}**"]
    else:
        lines += ["", "（本次没有 --expect，不做自动判分：请打开 answers 目录里的 .md 对照原文判断。）"]
    lines += ["", "每个格子的完整回答见同目录 `L<长度>-d<深度>-try<n>.md`；机器可读索引 `index.jsonl`。"]
    (adir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
