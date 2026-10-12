#!/usr/bin/env python3
"""出图：从 runs/ 的实验数据生成 report/charts/*.png（浅色主题，CJK 字体）。"""
import glob
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

BENCH = Path(__file__).resolve().parent
OUT = BENCH / "report" / "charts"
OUT.mkdir(parents=True, exist_ok=True)
font_manager.fontManager.addfont(str(BENCH / "data/fonts/NotoSansCJK-Regular.ttc"))

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7"

plt.rcParams.update({
    "font.family": "Noto Sans CJK SC", "font.size": 9,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "text.color": INK,
    "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "figure.dpi": 150,
})


def style(ax, ylog=False, xlog=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(labelsize=8.5, length=3)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if ylog:
        ax.set_yscale("log")
    if xlog:
        ax.set_xscale("log")


def newest(pattern):
    ds = sorted(glob.glob(str(BENCH / "runs" / pattern)))
    return Path(ds[-1]) if ds else None


def load(rd):
    """返回 {case_id: {"meta":…, "reqs":[{req,srv}]}}"""
    rd = Path(rd)
    run = json.loads((rd / "run.json").read_text())
    jf = rd / "joined.jsonl"
    rows = [json.loads(l) for l in open(jf)] if jf.exists() else []
    cases = {}
    for cid in (run.get("cases") or []):
        cases[cid] = {"meta": {}, "rows": [r for r in rows if r["case"] == cid]}
        cj = rd / cid / "case.json"
        if cj.exists():
            cases[cid]["meta"] = json.loads(cj.read_text())
    return run, cases


def ok_rows(rows):
    return [r for r in rows if not r["req"].get("error")]


def tok_s_stream(rows):
    v = [r["req"].get("client_tok_s") for r in ok_rows(rows)]
    return st.mean([x for x in v if x]) if any(v) else None


def tps_agg(rows, meta):
    gen = sum((r["req"].get("usage") or {}).get("completion_tokens", 0)
              for r in ok_rows(rows))
    wall = sum(s["burst_wall"] for s in meta.get("summary", []))
    return gen / wall if wall else None


def ttft(rows, q=50):
    v = sorted(r["req"]["ttft"] for r in ok_rows(rows) if r["req"].get("ttft") is not None)
    if not v:
        return None
    i = max(0, min(len(v) - 1, int(round(q / 100 * (len(v) - 1)))))
    return v[i]


def prompt_tok(rows):
    v = [(r["srv"] or {}).get("prompt_tokens") or
         (r["req"].get("usage") or {}).get("prompt_tokens") for r in ok_rows(rows)]
    return st.mean([x for x in v if x]) if any(v) else None


def prefill_speed(rows):
    srv = [r["srv"] for r in ok_rows(rows) if r["srv"] and r["srv"].get("prompt_ms")]
    if not srv:
        return None
    return sum(s["prompt_tokens"] for s in srv) / (sum(s["prompt_ms"] for s in srv) / 1000)


def mem_peak(rows):
    """从 case 的 summary 快照取引擎 RSS / cgroup 峰值。"""
    return None


def _svg(name):
    return OUT / name


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                color=color, fontsize=8.5, va="center", fontweight="bold")


def fig_conc():
    run, cases = load(newest("conc-*"))
    ns, per, agg, tt = [], [], [], []
    for cid, c in sorted(cases.items(), key=lambda kv: kv[1]["meta"]["concurrency"]):
        n = c["meta"]["concurrency"]
        ns.append(n)
        per.append(tok_s_stream(c["rows"]))
        agg.append(tps_agg(c["rows"], c["meta"]))
        tt.append(ttft(c["rows"], 50))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.4))
    style(a1)
    a1.plot(ns, per, "-o", color=S1, lw=2, ms=5.5, label="单路 tok/s")
    a1.plot(ns, agg, "-o", color=S2, lw=2, ms=5.5, label="总吞吐 tok/s")
    label_end(a1, ns[-1], per[-1], f"{per[-1]:.0f}", S1)
    label_end(a1, ns[-1], agg[-1], f"{agg[-1]:.0f}", S2)
    a1.set_xticks(ns)
    a1.set_xlabel("并发路数")
    a1.set_ylabel("tok/s")
    a1.set_title("并发下的解码速度（4 槽为拐点）", fontsize=10, loc="left")
    a1.legend(frameon=False, fontsize=8.5, loc="center right")
    ttm = []
    for cid, c in sorted(cases.items(), key=lambda kv: kv[1]["meta"]["concurrency"]):
        v = [r["req"]["ttft"] for r in ok_rows(c["rows"]) if r["req"].get("ttft")]
        ttm.append(st.mean(v) if v else None)
    style(a2, ylog=True)
    a2.plot(ns, ttm, "-o", color=S1, lw=2, ms=5.5, label="均值")
    a2.plot(ns, tt, "--o", color=S4, lw=1.6, ms=4.5, label="中位数")
    label_end(a2, ns[-1], tt[-1], f"{tt[-1]:.1f}s", S4)
    a2.set_xticks(ns)
    a2.set_xlabel("并发路数")
    a2.set_ylabel("TTFT（s，对数轴）")
    a2.set_title("首字延迟随排队增长", fontsize=10, loc="left")
    a2.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(_svg("conc.png"), bbox_inches="tight")
    plt.close(fig)


def fig_ctx():
    run, cases = load(newest("ctx-*"))
    pts = []
    for cid, c in cases.items():
        if cid == "ctx-64k-reuse":
            continue
        pts.append((prompt_tok(c["rows"]), ttft(c["rows"], 50), prefill_speed(c["rows"]),
                    c["meta"]["summary"][0]["post"]["procs"]["engine"]["rss_mib"]))
    pts.sort()
    xs = [p[0] for p in pts]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.4))
    style(a1, xlog=True, ylog=True)
    a1.plot(xs, [p[1] for p in pts], "-o", color=S1, lw=2, ms=5.5)
    for x, y, _, _ in pts:
        a1.annotate(f"{y:.1f}s", (x, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", color=S1, fontsize=8)
    # 复用点
    rc = cases.get("ctx-64k-reuse")
    if rc:
        r = [x for x in ok_rows(rc["rows"]) if x["tag"] == "reuse-b"][0]
        a1.plot([42256], [r["req"]["ttft"]], "*", color=S2, ms=13)
        a1.annotate("前缀复用命中\n0.8s", (42256, r["req"]["ttft"]), xytext=(8, 6),
                    textcoords="offset points", color=S2, fontsize=8.5, fontweight="bold")
    a1.set_xlabel("提示词 tokens（对数轴）")
    a1.set_ylabel("TTFT 中位数（s，对数轴）")
    a1.set_title("首字延迟随上下文线性增长（冷内容）", fontsize=10, loc="left")
    style(a2, xlog=True)
    a2.plot(xs, [p[2] for p in pts], "-o", color=S3, lw=2, ms=5.5)
    a2.set_ylim(0, max(p[2] for p in pts) * 1.25)
    a2.axhline(st.mean([p[2] for p in pts[2:]]), color=MUTED, lw=1, ls="--")
    a2.annotate(f"≈{st.mean([p[2] for p in pts[2:]]):.0f} tok/s（≥32k 后饱和）",
                (xs[0], st.mean([p[2] for p in pts[2:]])),
                xytext=(0, 6), textcoords="offset points", color=MUTED, fontsize=8.5)
    a2.set_xlabel("提示词 tokens（对数轴）")
    a2.set_ylabel("预填充速度（tok/s）")
    a2.set_title("预填充吞吐：小提示词吃不满 GPU", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(_svg("ctx.png"), bbox_inches="tight")
    plt.close(fig)
    # 内存图
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    style(ax, xlog=True)
    ys = [p[3] for p in pts]
    base = ys[0]
    ax.plot(xs, [(y - base) for y in ys], "-o", color=S1, lw=2, ms=5.5)
    for x, y in zip(xs, ys):
        ax.annotate(f"+{y - base}", (x, y - base), xytext=(0, 7),
                    textcoords="offset points", ha="center", color=INK2, fontsize=8)
    ax.set_xlabel("提示词 tokens（对数轴）")
    ax.set_ylabel("引擎 RSS 增量（MiB）")
    ax.set_title("长上下文的内存代价（宿主 RAM，非显存）", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(_svg("ctx_mem.png"), bbox_inches="tight")
    plt.close(fig)


def fig_img():
    run, cases = load(newest("img-*"))
    ns, tt, pt = [], [], []
    for cid, c in sorted(cases.items(), key=lambda kv: int(kv[0].split("-")[1])):
        n = int(cid.split("-")[1])
        ns.append(n)
        tt.append(ttft(c["rows"], 50))
        pt.append(prompt_tok(c["rows"]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.4))
    style(a1)
    a1.plot(ns, tt, "-o", color=S1, lw=2, ms=5.5)
    for x, y in zip(ns, tt):
        a1.annotate(f"{y:.1f}", (x, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", color=S1, fontsize=8.5)
    a1.set_xlabel("图片张数")
    a1.set_ylabel("TTFT 中位数（s）")
    a1.set_title("图片数量对首字延迟的影响", fontsize=10, loc="left")
    style(a2)
    a2.plot(ns, pt, "-o", color=S2, lw=2, ms=5.5)
    a2.set_xlabel("图片张数")
    a2.set_ylabel("提示词 tokens")
    a2.set_title("图片 token 总量随张数上升（每张 573~962，随截图分辨率浮动）",
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(_svg("img.png"), bbox_inches="tight")
    plt.close(fig)


def fig_imgres():
    run, cases = load(newest("imgres-*"))
    order = ["res-256", "res-512", "res-1024", "res-2048", "res-4096", "res-2048-jpg"]
    labels = ["256²\n0.07MP", "512²\n0.26MP", "1024²\n1.05MP", "2048²\n4.2MP",
              "4096²\n16.8MP", "2048×1152\nJPEG 2.4MP"]
    tt, pt = [], []
    for cid in order:
        c = cases[cid]
        tt.append(ttft(c["rows"], 50))
        pt.append(prompt_tok(c["rows"]))
    xv = list(range(len(order)))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.4))
    style(a1)
    a1.plot(xv, tt, "-o", color=S1, lw=2, ms=5.5)
    for x, y in zip(xv, tt):
        a1.annotate(f"{y:.1f}s", (x, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", color=S1, fontsize=8.5)
    a1.set_xticks(xv)
    a1.set_xticklabels(labels, fontsize=8)
    a1.set_ylim(0, max(tt) * 1.22)
    a1.set_ylabel("TTFT 中位数（s）")
    a1.set_title("图像越大，视觉编码越慢", fontsize=10, loc="left")
    style(a2)
    a2.plot(xv, pt, "-o", color=S2, lw=2, ms=5.5)
    for x, y in zip(xv, pt):
        a2.annotate(f"{y:.0f}", (x, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", color=S2, fontsize=8.5)
    a2.set_xticks(xv)
    a2.set_xticklabels(labels, fontsize=8)
    a2.set_ylim(0, max(pt) * 1.22)
    a2.set_ylabel("提示词 tokens（含文本 32）")
    a2.set_title("≤1MP 随面积缩放，≥1MP 封顶 ~1024", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(_svg("imgres.png"), bbox_inches="tight")
    plt.close(fig)


def fig_reason():
    run, cases = load(newest("reason-*"))
    order = ["reason-none", "reason-low", "reason-medium", "reason-high"]
    effs, speeds, toks = [], [], []
    for cid in order:
        c = cases[cid]
        effs.append(cid.split("-")[1])
        speeds.append(tok_s_stream(c["rows"]))
        toks.append(sum((r["req"].get("usage") or {}).get("completion_tokens", 0)
                        for r in ok_rows(c["rows"])))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    style(ax)
    bars = ax.bar(effs, speeds, color=S1, width=0.55)
    for b, s, t in zip(bars, speeds, toks):
        ax.annotate(f"{s:.0f} tok/s\n{t} tok", (b.get_x() + b.get_width() / 2, s),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    color=INK2, fontsize=8.5)
    ax.set_ylim(0, max(speeds) * 1.3)
    ax.set_xlabel("reasoning_effort")
    ax.set_ylabel("tok/s")
    ax.set_title("思考档：low/medium 最快，high 最慢", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(_svg("reason.png"), bbox_inches="tight")
    plt.close(fig)


def fig_agentic():
    run, cases = load(newest("agentic-*"))
    c = cases["agentic-6"]
    rows = ok_rows(c["rows"])
    turns = list(range(len(rows)))
    pt = [(r["req"].get("usage") or {}).get("prompt_tokens") for r in rows]
    tt = [r["req"].get("ttft") for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.4))
    style(a1)
    a1.plot(turns, pt, "-o", color=S1, lw=2, ms=5.5)
    for x, y in zip(turns, pt):
        a1.annotate(f"{y}", (x, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", color=S1, fontsize=8)
    for x in (0, 3):  # 含图片轮
        a1.axvspan(x - 0.15, x + 0.15, color=S4, alpha=0.14, lw=0)
    a1.annotate("黄底=含图片轮（+1024 tok）", (0.05, 0.03), xycoords="axes fraction",
                color=INK2, fontsize=8.5)
    a1.set_xlabel("会话轮次")
    a1.set_ylabel("提示词 tokens")
    a1.set_title("多轮会话的上下文增长", fontsize=10, loc="left")
    style(a2)
    a2.plot(turns, tt, "-o", color=S2, lw=2, ms=5.5)
    for x, y in zip(turns, tt):
        if y:
            a2.annotate(f"{y:.1f}", (x, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", color=S2, fontsize=8)
    a2.set_xlabel("会话轮次")
    a2.set_ylabel("TTFT（s）")
    a2.set_title("每轮首字延迟（含图片轮）", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(_svg("agentic.png"), bbox_inches="tight")
    plt.close(fig)


def decode_stats(rows, skip=32):
    """从逐 token 时间戳算稳态解码速度（排除首字与爬坡段）。"""
    out = []
    for r in ok_rows(rows):
        tt = r["req"].get("token_times") or []
        u = r["req"].get("usage") or {}
        if len(tt) < skip + 8:
            continue
        steady = (len(tt) - skip - 1) / max(1e-9, tt[-1] - tt[skip])
        full = (len(tt) - 1) / max(1e-9, tt[-1] - tt[0])
        head = min(64, len(tt) - 1) / max(1e-9, tt[min(64, len(tt) - 1)] - tt[0])
        srv = r["srv"] or {}
        out.append({"tag": r["tag"], "prompt": u.get("prompt_tokens"), "gen": u.get("completion_tokens"),
                    "ttft": r["req"].get("ttft"), "steady": steady, "full": full, "head": head,
                    "drafts": srv.get("drafts_offered"), "acc": srv.get("drafts_accepted"),
                    "srv_decode": srv.get("decode_tok_s"), "tt": tt})
    return out


def fig_decode():
    run, cases = load(newest("decode-*"))
    pts = []
    for cid, c in cases.items():
        for s in decode_stats(c["rows"]):
            s["case"] = cid
            pts.append(s)
    pts.sort(key=lambda p: p["prompt"] or 0)
    xs = [p["prompt"] for p in pts]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.8, 3.5))
    style(a1, xlog=True)
    a1.plot(xs, [p["steady"] for p in pts], "-o", color=S1, lw=2, ms=5.5,
            label="稳态（跳过前 32 token）")
    a1.plot(xs, [p["head"] for p in pts], "--o", color=S4, lw=1.6, ms=4.5,
            label="含爬坡（前 64 token 均值）")
    for x, p in zip(xs, pts):
        a1.annotate(f"{p['steady']:.0f}", (x, p["steady"]), xytext=(0, 7),
                    textcoords="offset points", ha="center", color=S1, fontsize=8)
    a1.set_xlabel("上下文 tokens（对数轴）")
    a1.set_ylabel("解码速度（tok/s）")
    a1.set_title("解码速度随上下文长度衰减", fontsize=10, loc="left")
    a1.legend(frameon=False, fontsize=8.5, loc="lower left")
    style(a2)
    picks = [0, 3, 4, len(pts) - 1]
    for k, col in zip(picks, (S1, S2, S3, S4)):
        p = pts[k]
        tt = p["tt"]
        w = 64
        if len(tt) <= w + 2:
            continue
        xs2 = list(range(w, len(tt)))
        rate = [w / max(1e-9, tt[i] - tt[i - w]) for i in xs2]
        a2.plot(xs2, rate, "-", color=col, lw=1.8,
                label=f"ctx≈{p['prompt']} tok")
    a2.set_xlabel("已生成 token 序号")
    a2.set_ylabel("滑窗（64 token）瞬时速度 tok/s")
    a2.set_title("生成过程中速度稳定、无二次衰减", fontsize=10, loc="left")
    a2.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(_svg("decode.png"), bbox_inches="tight")
    plt.close(fig)
    return pts


def _rolling(xs, w, fn):
    out = []
    for i in range(len(xs)):
        lo = max(0, i - w)
        out.append(fn(xs[lo:i + 1]))
    return out


def fig_lenrun():
    run, cases = load(newest("lenrun-*"))
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    style(ax)
    colors = {"len-256": S3, "len-1024": S1, "len-4096": S2}
    for cid, col in colors.items():
        c = cases.get(cid)
        if not c:
            continue
        r = ok_rows(c["rows"])[0]["req"]
        tt = r.get("token_times")
        if not tt or len(tt) < 10:
            continue
        w = 64
        if len(tt) <= w + 2:
            continue
        xs = list(range(w, len(tt)))
        rate = [w / max(1e-9, tt[i] - tt[i - w]) for i in xs]
        ax.plot(xs, rate, "-", color=col, lw=2, label=f"{cid.split('-')[1]} tok 生成长度")
    ax.set_xlabel("已生成 token 序号")
    ax.set_ylabel(f"滑窗（64 token）瞬时速度 tok/s")
    ax.set_title("长生成过程中的速度稳定性（MTP 突发式吐字）", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(_svg("lenrun.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["conc", "ctx", "decode", "img", "imgres", "reason",
                             "agentic", "lenrun"]
    fns = {"conc": fig_conc, "ctx": fig_ctx, "decode": fig_decode, "img": fig_img,
           "imgres": fig_imgres, "reason": fig_reason, "agentic": fig_agentic,
           "lenrun": fig_lenrun}
    for w in which:
        try:
            fns[w]()
            print("ok:", w)
        except Exception as e:
            print("FAIL:", w, repr(e))
