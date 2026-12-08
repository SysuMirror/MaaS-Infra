#!/usr/bin/env python3
"""Hy4-Flash 两条道上线验收台：1M 上下文 + 并发 + 资源账，一次跑完留一份 JSON。

为什么要有这个脚本：hy4 引擎是闭源二进制、一进程一次只跑一条请求，所以"并发"= 两条道各跑一条 +
网关把新会话送到空闲那条。验收必须同时量三件事，缺一件都不算通过：
  ① 窗口真的是 1M（/health 自报 + 一条 ~1M token 的提示词真答对，不是 400、不是截断）；
  ② 两条道能同时出字（各自 tok/s、TTFT，且答案不串味）；
  ③ 内存/显存没把 pod 挤爆（cgroup 余量、每进程 RSS、每卡显存全程采样，余量不足自动中止）。

红线：**默认只打普道 8092**（快道 8091 留给真实用户）。要跨道并发必须显式 `--lanes a,b --yes`。
密钥从 profile JSON 读，不写进代码/日志/报告。

跑法：
    python3 ~/bench/hy4_verify.py                          # 普道：短答 + 200K 长文 + 资源账
    python3 ~/bench/hy4_verify.py --ctx-tokens 1000000     # 普道真 1M
    python3 ~/bench/hy4_verify.py --lanes a,b --conc 2 --yes   # 停机窗口内：两道并发
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PROFILES = Path(os.environ.get("HY4_VERIFY_PROFILES") or "/home/cloud/deploy/engines/profiles/hy4")
LANE_PORT = {"a": int(os.environ.get("HY4_VERIFY_PORT_A") or 8091),
             "b": int(os.environ.get("HY4_VERIFY_PORT_B") or 8092)}
CG_CURRENT = Path("/sys/fs/cgroup/memory.current")
CG_MAX = Path("/sys/fs/cgroup/memory.max")
HEADROOM_ABORT_GB = 15.0          # cgroup 余量低于这个数就中止：再跑就是把 pod 推向 OOM


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def lane_cfg(lane: str) -> dict:
    p = PROFILES / f"strata-{lane}.json"
    if not p.is_file():
        sys.exit(f"缺 profile：{p}")
    return json.loads(p.read_text())


def http_json(url: str, body=None, key: str | None = None, timeout: float = 30.0):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
        headers["x-api-key"] = key
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def stream_chat(port: int, key: str, model: str, messages: list, max_tokens: int,
                timeout: float = 3600.0) -> dict:
    """一条流式请求：TTFT（首个有内容的块）、总时长、出字速率、答案全文。"""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.perf_counter()
    ttft = None
    n = 0
    text = []
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            if not raw.startswith(b"data: "):
                continue
            payload = raw[6:].strip()
            if payload == b"[DONE]":
                break
            try:
                ev = json.loads(payload)
            except ValueError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    n += 1
                    text.append(piece)
    dt = time.perf_counter() - t0
    return {"ttft_s": round(ttft, 2) if ttft else None, "wall_s": round(dt, 2), "chunks": n,
            "tok_s": round(n / dt, 1) if dt > 0 else None,
            "decode_tok_s": round(n / (dt - ttft), 1) if ttft and dt > ttft else None,
            "usage": usage, "answer": "".join(text)}


class ResourceWatch(threading.Thread):
    """全程采样 pod 内存余量 / 引擎 RSS / 每卡显存；余量不足立刻叫停（OOM = 无警告丢服务）。"""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples = []
        self.stop_flag = threading.Event()
        self.abort = None
        self.max_gb = float(CG_MAX.read_text()) / 1e9

    def run(self):
        while not self.stop_flag.is_set():
            cur = float(CG_CURRENT.read_text()) / 1e9
            head = self.max_gb - cur
            row = {"t": round(time.time(), 1), "cgroup_gb": round(cur, 1), "headroom_gb": round(head, 1)}
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
                row["gpu"] = [{"index": int(x[0]), "mib": int(x[1]), "util": int(x[2])}
                              for x in (l.split(",") for l in out.strip().splitlines())]
            except Exception:
                pass
            try:
                out = subprocess.run(["ps", "-o", "pid,rss,comm", "-C", "strata-hy4"],
                                     capture_output=True, text=True, timeout=10).stdout
                row["rss_gb"] = [round(int(l.split()[1]) / 1048576, 1) for l in out.strip().splitlines()[1:]]
            except Exception:
                pass
            self.samples.append(row)
            if head < HEADROOM_ABORT_GB and self.abort is None:
                self.abort = f"pod 内存余量 {head:.1f} GB < {HEADROOM_ABORT_GB} GB，中止（防 OOM）"
                log("!!", self.abort)
            self.stop_flag.wait(2.0)


def filler(target_tokens: int, port: int, key: str, model: str) -> tuple[str, int]:
    """造一段**不雷同**的中文填充到目标 token 数：先用 count_tokens 标定字符/token 比，再按比生成。
    雷同样本会让长文召回测试失去意义（模型靠重复模式猜，而不是真读到那一行）。"""
    seed = ("第{i}段：仓库的入库单按周归档，蓝色标签代表冷链，黄色标签代表常温，"
            "值班员在交接本上写下当班的温湿度与异常件数，再交给下一班复核。")
    sample = "".join(seed.format(i=i) for i in range(20))
    n = http_json(f"http://127.0.0.1:{port}/v1/chat/completions/count_tokens",
                  {"model": model, "messages": [{"role": "user", "content": sample}]}, key, 120)["input_tokens"]
    ratio = len(sample) / max(1, n)
    need_chars = int(target_tokens * ratio)
    parts = []
    total = 0
    i = 0
    while total < need_chars:
        s = seed.format(i=i)
        parts.append(s)
        total += len(s)
        i += 1
    return "".join(parts), i


def long_context(lane: str, cfg: dict, target: int, gen: int, watch: ResourceWatch) -> dict:
    """一条长文请求：把唯一事实埋在正中，问它，答对才算 1M 真能用（不是"没报 400"就算）。"""
    port, key, model = LANE_PORT[lane], cfg["api_key"], cfg["model_name"]
    text, nseg = filler(target, port, key, model)
    needle = "紫色封条的第七号冷柜里存放着编号 KX-3197 的备件"
    mid = len(text) // 2
    prompt = text[:mid] + f"\n【重要记录】{needle}。\n" + text[mid:]
    q = "重要记录里说的备件编号是什么？只回答编号。"
    log(f"lane {lane}: 长文 {len(prompt)} 字符（~{target} token，{nseg} 段），埋针在 50% 深度")
    res = stream_chat(port, key, model, [{"role": "user", "content": prompt + "\n\n" + q}], gen)
    res.update({"lane": lane, "kind": "long", "target_tokens": target, "prompt_chars": len(prompt),
                "needle_hit": "KX-3197" in res["answer"], "answer": res["answer"][:200]})
    res.pop("usage", None)
    log(f"lane {lane}: TTFT {res['ttft_s']}s / 全程 {res['wall_s']}s / {res['tok_s']} tok/s / 埋针{'命中' if res['needle_hit'] else '未命中'}")
    return res


def short(lane: str, cfg: dict, gen: int) -> dict:
    port, key, model = LANE_PORT[lane], cfg["api_key"], cfg["model_name"]
    res = stream_chat(port, key, model, [{"role": "user", "content": "用一句话介绍你自己"}], gen, 300)
    res.update({"lane": lane, "kind": "short", "answer": res["answer"][:120]})
    log(f"lane {lane}: 短答 TTFT {res['ttft_s']}s / {res['tok_s']} tok/s")
    return res


def concurrency(lanes: list, cfgs: dict, n: int, gen: int) -> list:
    """n 条同时发：每条带一个只有它自己知道的暗号，答案里必须出现自己的、不能出现别人的（串味检查）。"""
    out = [None] * n
    words = [f"暗号{chr(0x4e00 + i)}{i * 7919}" for i in range(n)]

    def one(i):
        lane = lanes[i % len(lanes)]
        cfg = cfgs[lane]
        w = words[i]
        msgs = [{"role": "user", "content": f"请记住这个词：{w}。然后写一段 200 字的仓库交接说明，"
                                            f"结尾原样重复这个词。"}]
        r = stream_chat(LANE_PORT[lane], cfg["api_key"], cfg["model_name"], msgs, gen, 1800)
        r.update({"lane": lane, "kind": "conc", "slot": i, "own_word": w,
                  "own_hit": w in r["answer"],
                  "cross_hit": [words[j] for j in range(n) if j != i and words[j] in r["answer"]],
                  "answer": r["answer"][:120]})
        out[i] = r

    ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log(f"并发 {n} 条 / {len(lanes)} 道：全程 {time.perf_counter() - t0:.1f}s，"
        f"各自 {[r['tok_s'] for r in out]} tok/s，串味 {[r['cross_hit'] for r in out]}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", default="b", help="默认只打普道 b；跨道要 a,b 且必须 --yes")
    ap.add_argument("--ctx-tokens", type=int, default=200000, help="长文目标 token 数（真 1M 用 1000000）")
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--conc", type=int, default=0, help="并发条数（0=不测）；跨道并发需 --yes")
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--yes", action="store_true", help="确认可以打快道/跨道并发")
    ap.add_argument("--report", default="/home/cloud/bench/results/hy4-verify.json")
    a = ap.parse_args()
    lanes = [x.strip() for x in a.lanes.split(",") if x.strip()]
    if "a" in lanes and not a.yes:
        sys.exit("红线：快道 8091 留给真实用户。要打快道请显式 --yes（停机窗口内）")
    if a.conc > len(lanes) and not a.yes:
        sys.exit("并发条数多于道数会排队，跨道压测请显式 --yes")
    cfgs = {l: lane_cfg(l) for l in lanes}

    watch = ResourceWatch()
    watch.start()
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "lanes": lanes,
              "ctx_tokens": a.ctx_tokens, "results": [], "health": {}}
    try:
        for l in lanes:
            h = http_json(f"http://127.0.0.1:{LANE_PORT[l]}/health", timeout=10)
            st = http_json(f"http://127.0.0.1:{LANE_PORT[l]}/v1/status", key=cfgs[l]["api_key"], timeout=10)
            report["health"][l] = {"max_context": h.get("max_context"), "engine_version": h.get("engine_version"),
                                   "model": st.get("model"), "loaded": st.get("loaded"),
                                   "serving": (st.get("concurrency") or {}).get("serving"),
                                   "gpus": (st.get("machine") or {}).get("gpus")}
            log(f"lane {l}: {h.get('engine_version')} / 窗口 {h.get('max_context')} / "
                f"并发容量 {report['health'][l]['serving']} / 卡 {report['health'][l]['gpus']}")
            if int(h.get("max_context") or 0) < a.ctx_tokens:
                log(f"!! lane {l} 窗口 {h.get('max_context')} < 目标 {a.ctx_tokens}，长文会 400")
        for l in lanes:
            report["results"].append(short(l, cfgs[l], 64))
        if not a.skip_long:
            for l in lanes:
                if watch.abort:
                    break
                report["results"].append(long_context(l, cfgs[l], a.ctx_tokens, a.gen, watch))
        if a.conc:
            report["results"] += concurrency(lanes, cfgs, a.conc, a.gen)
    except Exception as e:
        report["error"] = repr(e)
        log("!! 出错:", repr(e))
    finally:
        watch.stop_flag.set()
        watch.join(timeout=5)
        report["resources"] = watch.samples
        report["abort"] = watch.abort
        report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        p = Path(a.report)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, ensure_ascii=False, indent=1))
        log("报告:", p)
    longs = [r for r in report["results"] if r.get("kind") == "long"]
    concs = [r for r in report["results"] if r.get("kind") == "conc"]
    ok = (not report.get("error") and not watch.abort
          and all(r["needle_hit"] for r in longs)
          and all(r["own_hit"] and not r["cross_hit"] for r in concs))
    log("验收:", "PASS" if ok else "FAIL / 未完成")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
