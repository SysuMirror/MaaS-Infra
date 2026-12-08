#!/usr/bin/env python3
"""放置求解器（离线）：在显存预算内选专家驻留集，比较三种策略。

输入（全部本机、只读）：
  --experts  native_experts.txt（v3：每层一行，一层一个 blob 大小；也接受每专家一行）
  --profile  expert-profile.bin（STRP：只有排名，没有概率）
  --trace    可选，--dump-routing 产出的路由轨迹；给了就用真实频率当 p
  --blob-cap-gib 字节预算（引擎 `expert cache auto` 的口径：free - reserve）

概率模型（没有 trace 时）：
  global  p ∝ 1/(rank+1)^α，α 用实测整体命中率标定（默认 0.916，lane A 日志中位数）
  layer   p = 1/48 · 1/(层内 rank+1)^α，即各层热度相同、层内 Zipf；同样用命中率标定 α
  两者都是**模型**，不是真实热度。真实热度必须用 --dump-routing / --expert-profile-save 采。

三种策略：
  current  按 profile 顺序做字节打包（引擎现状 generate.cpp:3290-3306）
  quota    每层等字节配额，层内按 rank
  ratio    按 收益/字节 贪心（收益 = p）

输出：预测命中率、每层期望 miss 字节、S=1/4/8 每步 CPU 字节与估算 ms（25 GB/s）。
"""
import argparse
import struct
from collections import defaultdict
from pathlib import Path

N_LAYER, N_EXPERT = 48, 512


def read_profile(path):
    blob = Path(path).read_bytes()
    if blob[:4] != b"STRP":
        raise SystemExit(f"{path}: not a Strata profile")
    ver, nl, ne, slots, n = struct.unpack_from("<5I", blob, 4)
    if (nl, ne) != (N_LAYER, N_EXPERT):
        raise SystemExit(f"{path}: {nl}x{ne}")
    return [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n)]


def read_experts(path):
    """v3 是每层一行（一层一个 blob 大小）；也接受每专家一行的版本。"""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) < 5:
                continue
            rows.append((int(p[0]), int(p[4])))
    per_layer = defaultdict(list)
    for layer, blob in rows:
        per_layer[layer].append(blob)
    sizes = {}
    for layer, blobs in per_layer.items():
        if len(blobs) == 1:
            blobs = blobs * N_EXPERT
        if len(blobs) != N_EXPERT:
            raise SystemExit(f"{path}: layer {layer} has {len(blobs)} blobs")
        for e, b in enumerate(blobs):
            sizes[(layer, e)] = b
    if len(sizes) != N_LAYER * N_EXPERT:
        raise SystemExit(f"{path}: {len(sizes)} experts, expected {N_LAYER * N_EXPERT}")
    return sizes


def read_trace(path):
    """与 tools/make_profile.py 的 read_trace 相同：每条记录 layer,k,ids[k],weights[k]。"""
    blob = Path(path).read_bytes()
    off, freq = 0, defaultdict(int)
    while off + 8 <= len(blob):
        layer, k = struct.unpack_from("<ii", blob, off)
        off += 8
        ids = struct.unpack_from("<%di" % k, blob, off)
        off += 8 * k
        for e in ids:
            if 0 <= layer < N_LAYER and 0 <= e < N_EXPERT:
                freq[(layer, e)] += 1
    return freq


class Model:
    def __init__(self, ranked, kind, alpha):
        self.kind = kind
        self.alpha = alpha
        self.p = {}
        if kind == "global":
            w = [1.0 / (r + 1) ** alpha for r in range(len(ranked))]
            s = sum(w)
            for r, pair in enumerate(ranked):
                self.p[pair] = w[r] / s
        else:  # layer：每层同权，层内按 profile 顺序的 rank 走 Zipf
            layers = defaultdict(list)
            for pair in ranked:
                layers[pair[0]].append(pair)
            for layer, pairs in layers.items():
                w = [1.0 / (i + 1) ** alpha for i in range(len(pairs))]
                s = sum(w)
                for i, pair in enumerate(pairs):
                    self.p[pair] = w[i] / s / len(layers)

    def hit(self, keep):
        return sum(self.p.get(pair, 0.0) for pair in keep)


def build_model(ranked, kind, alpha):
    return Model(ranked, kind, alpha)


def calibrate(ranked, kind, target, resident):
    lo, hi = 0.01, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if build_model(ranked, kind, mid).hit(resident) > target:
            hi = mid          # 命中太高 → 分布要更平（alpha 更小）
        else:
            lo = mid
    return (lo + hi) / 2


def pack_prefix(order, sizes, cap):
    """按顺序做字节打包（与引擎 sized_slots 一致：blob 向上取整到 256B，装不下就停）。"""
    used, keep = 0, []
    for pair in order:
        b = (sizes[pair] + 255) // 256 * 256
        if used + b > cap:
            break
        used += b
        keep.append(pair)
    return keep, used


def pack_quota(ranked, sizes, cap, layers=N_LAYER):
    """每层等字节配额，层内按 rank。"""
    per_cap = cap / layers
    keep, used = [], 0
    by_layer = defaultdict(list)
    for pair in ranked:
        by_layer[pair[0]].append(pair)
    for layer in range(layers):
        lu = 0
        for pair in by_layer[layer]:
            b = (sizes[pair] + 255) // 256 * 256
            if lu + b > per_cap:
                continue
            lu += b
            keep.append(pair)
        used += lu
    return keep, used


def pack_ratio(sizes, cap, model):
    order = sorted(sizes, key=lambda pair: -model.p.get(pair, 0.0) / max(sizes[pair], 1))
    return pack_prefix(order, sizes, cap)


def summary(name, keep, used, model, sizes):
    h = model.hit(keep)
    ks = set(keep)
    miss_p = sum(v for pair, v in model.p.items() if pair not in ks)
    miss_b = sum(v * sizes[pair] for pair, v in model.p.items() if pair not in ks)
    avg_b = miss_b / miss_p if miss_p else 0.0
    out = {"strategy": name, "experts": len(keep), "used_gib": round(used / 1024 ** 3, 2),
           "pred_hit": round(h, 4), "miss_frac": round(miss_p, 4),
           "avg_miss_blob_mib": round(avg_b / 2 ** 20, 3)}
    for S in (1, 4, 8):
        rows = 10 * S
        bytes_step = rows * miss_p * avg_b * N_LAYER
        out[f"cpu_gib_s{S}"] = round(bytes_step / 1024 ** 3, 3)
        out[f"est_ms_s{S}"] = round(bytes_step / 25e9 * 1000, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", default="/home/cloud/Strata-data/packs/iq3_xxs/native_experts.txt")
    ap.add_argument("--profile", default="/home/cloud/Strata/data/expert-profile.bin")
    ap.add_argument("--trace", default=None)
    ap.add_argument("--model", choices=("global", "layer"), default="global")
    ap.add_argument("--blob-cap-gib", type=float, default=10.55,
                    help="字节预算（free 12.15GiB - reserve 1600MiB，见 lane A 启动日志）")
    ap.add_argument("--hit-target", type=float, default=0.916,
                    help="用来标定 alpha 的实测命中率（lane A 日志中位数）")
    a = ap.parse_args()

    cap = int(a.blob_cap_gib * 1024 ** 3)
    sizes = read_experts(a.experts)
    ranked = read_profile(a.profile)
    cur, cur_used = pack_prefix(ranked, sizes, cap)

    if a.trace:
        freq = read_trace(a.trace)
        total = sum(freq.values())
        model = Model(ranked, "global", 0.0)
        model.p = {pair: freq.get(pair, 0) / total if total else 0.0 for pair in sizes}
        model.kind = "trace"
        alpha = float("nan")
    else:
        alpha = calibrate(ranked, a.model, a.hit_target, set(cur))
        model = build_model(ranked, a.model, alpha)

    quota, quota_used = pack_quota(ranked, sizes, cap)
    ratio, ratio_used = pack_ratio(sizes, cap, model)

    print(f"model={model.kind} alpha={alpha:.3f} cap={cap/1024**3:.2f} GiB "
          f"profile={Path(a.profile).name}")
    for name, keep, used in (("current", cur, cur_used), ("quota", quota, quota_used),
                             ("ratio", ratio, ratio_used)):
        print(summary(name, keep, used, model, sizes))


if __name__ == "__main__":
    main()