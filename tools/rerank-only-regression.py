#!/usr/bin/env python3
"""1M rerank-only 回归（2026-12-02）。

背景：嵌入服务下架后网关改为 rerank-only（词面粗召回 + 200 字片段重排）。本脚本验证：
  A. 深埋唯一事实：~35 万字符噪声里埋一个序列号，问它；
  B. 雷同噪声多事实：三条措辞几乎相同的记录，只有一条是目标值；
  C. 同会话追问：同一 session 再问该记录的另一字段（验证组装/复用）。
打公网网关 8080、模型 qwen3.8-flash（普道），不直连引擎。
用法：python3 ~/tools/rerank-only-regression.py [--case A|B|C|all]
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8080/v1/chat/completions"
KEY = Path("/home/cloud/logs/strata-api-key.txt").read_text().strip()


def post(messages, session=None, max_tokens=512, timeout=900):
    body = {"model": "qwen3.8-flash", "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": False}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + KEY)
    if session:
        req.add_header("X-Strata-Session", session)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d, time.monotonic() - t0


def answer(d):
    ch = (d.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    return (m.get("content") or "") + "\n" + (m.get("reasoning_content") or ""), ch.get("finish_reason")


def build_doc(lines=6000, needle_at=700, needle="QX-7391", owner="李工"):
    out = []
    for i in range(1, lines + 1):
        if i == needle_at:
            out.append(f"样本 {i:04d} 的记录：序列号是 {needle}，负责人是{owner}，备注为特殊校准。")
        else:
            out.append(f"样本 {i:04d} 的记录：项目代号是 X{i % 97}-{(i * 13) % 1000}，"
                       f"负责人是张{i % 50}，备注是常规巡检，未发现异常。")
    return "\n".join(out)


def run_case(name, doc, question, expect, session, followup=None, follow_expect=None):
    print(f"=== case {name}: doc {len(doc)} chars ===")
    msgs = [{"role": "user", "content": doc + "\n\n" + question}]
    d, dt = post(msgs, session=session)
    txt, fin = answer(d)
    usage = d.get("usage") or {}
    ok = expect in txt
    print(f"{name}: {dt:.1f}s finish={fin} prompt_tokens={usage.get('prompt_tokens')} "
          f"completion_tokens={usage.get('completion_tokens')} expect={expect!r} hit={ok}")
    print("  head:", txt.strip()[:160].replace("\n", " "))
    if followup:
        msgs2 = msgs + [{"role": "assistant", "content": txt[:200]},
                        {"role": "user", "content": followup}]
        d2, dt2 = post(msgs2, session=session)
        txt2, fin2 = answer(d2)
        ok2 = (follow_expect or "") in txt2
        print(f"{name}-follow: {dt2:.1f}s finish={fin2} prompt_tokens={(d2.get('usage') or {}).get('prompt_tokens')} "
              f"expect={follow_expect!r} hit={ok2}")
        print("  head:", txt2.strip()[:160].replace("\n", " "))
        return ok and ok2
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="all", choices=["A", "B", "C", "D", "all"])
    a = ap.parse_args()
    results = []
    stamp = str(int(time.time()))

    if a.case in ("A", "all"):
        doc = build_doc()
        results.append(run_case("A", doc, "样本 0700 的序列号是多少？只回答序列号。", "QX-7391",
                                f"rerank-A-{stamp}"))
    if a.case in ("B", "all"):
        lines = []
        for i in range(1, 4001):
            if i == 1200:
                lines.append("样本 1200 的记录：校准码是 CAL-8821，备注为特殊校准。")
            elif i in (1201, 1202):
                lines.append(f"样本 {i:04d} 的记录：校准码是 CAL-{i}，备注为特殊校准。")
            else:
                lines.append(f"样本 {i:04d} 的记录：校准码是 CAL-{9000 + i}，备注是常规巡检。")
        results.append(run_case("B", "\n".join(lines),
                                "样本 1200 的校准码是多少？只回答校准码。", "CAL-8821",
                                f"rerank-B-{stamp}"))
    if a.case in ("D", "all"):
        # >262K tokens 才会触发网关的 rerank-only 组装（291K 字符只有 ~207K token，不够）
        doc = build_doc(lines=9000, needle_at=700, needle="QX-7391", owner="李工")
        results.append(run_case("D", doc, "样本 0700 的序列号是多少？只回答序列号。", "QX-7391",
                                f"rerank-D-{stamp}"))
    if a.case in ("C", "all"):
        doc = build_doc(needle_at=1800, needle="QX-5512", owner="王工")
        results.append(run_case("C", doc, "样本 1800 的序列号是多少？只回答序列号。", "QX-5512",
                                f"rerank-C-{stamp}", followup="刚才那个样本的负责人是谁？只回答姓名。",
                                follow_expect="王工"))

    print("\n=== summary ===")
    print("PASS" if all(results) else "FAIL", results)
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())