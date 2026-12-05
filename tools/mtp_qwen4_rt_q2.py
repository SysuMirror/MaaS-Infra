#!/usr/bin/env python3
"""The published Qwen4-35B MTP sidecar (nextn layout, Q8_0) as OUR engine's rt (fc_* layout, Q2_0 experts).

Upstream terminal/tools/mtp_qwen4_rt.py writes Q8_0 experts + experts.txt for engine 0.1.74; this fork's
core/mtp.cpp reads the Flash-Next interleaved Q2_0 blob, so the routed experts are dequantized Q8_0 -> float
and re-quantized Q2_0 (mtp_pack's MSE scale search).  Dense mappings follow upstream exactly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
Q = gguf.GGMLQuantizationType
from mtp_pack import q2_0  # noqa: E402
import mtp_rt  # noqa: E402


def q8_0(values: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.Q8_0).tobytes()


def bf16(values: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.BF16).tobytes()


def f32(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values, dtype=np.float32).tobytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    T = {t.name: t for t in r.tensors}

    def vals(name):
        t = T[name]
        d = np.asarray(t.data)
        if int(t.tensor_type) == int(Q.F32):
            return d.astype(np.float32).reshape(-1)
        return gguf.quants.dequantize(np.ascontiguousarray(d).reshape(-1), t.tensor_type).astype(np.float32).reshape(-1)

    def mat(name):
        t = T[name]
        d = np.asarray(t.data)
        if int(t.tensor_type) == int(Q.F32):
            return d.astype(np.float32)
        return gguf.quants.dequantize(np.ascontiguousarray(d).reshape(-1), t.tensor_type).astype(np.float32).reshape(int(t.shape[1]), int(t.shape[0]))

    def norm(name):
        return vals(name) + 1.0

    lines = []
    off = 0
    fd = open(out / "dense.bin", "wb")

    def add(name, kind, rows, cols, raw):
        nonlocal off
        pad = (-off) % 256
        fd.write(b"\0" * pad)
        off += pad
        fd.write(raw)
        lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
        off += len(raw)

    n = 2048
    eh = mat("blk.40.nextn.eh_proj.weight")
    add("fc_embedding.weight", "q8_0", n, n, q8_0(eh[:, :n]))
    add("fc_hidden.weight", "q8_0", n, n, q8_0(eh[:, n:]))
    add("pre_fc_norm_embedding.weight", "f32", 1, n, f32(norm("blk.40.nextn.enorm.weight")))
    hn = norm("blk.40.nextn.hnorm.weight")
    add("pre_fc_norm_hidden.weight", "f32", 1, hn.size, f32(hn))
    hm = mat("blk.40.nextn.hc_head_down.weight")
    hu = mat("blk.40.nextn.hc_head_up.weight")
    add("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", hm.shape[0], hm.shape[1], bf16(hm))
    add("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", hu.shape[0], hu.shape[1], bf16(hu))
    g = norm("blk.40.nextn.hc_head_norm.weight")
    add("hyper_connection_mixer.hc_norm.weight", "f32", 1, g.size, f32(g))

    def hc_pair(prefix, down_inject, up, nm):
        x = mat(down_inject)
        lr = x.shape[0] - 4
        add(prefix + ".input_mix_weight_down.weight", "bf16", lr, x.shape[1], bf16(x[:lr]))
        add(prefix + ".block_inject_weight.weight", "bf16", 4, x.shape[1], bf16(x[lr:]))
        u = mat(up)
        add(prefix + ".input_mix_weight_up.weight", "bf16", u.shape[0], u.shape[1], bf16(u))
        gg = norm(nm)
        add(prefix + ".hc_norm.weight", "f32", 1, gg.size, f32(gg))

    hc_pair("attn_hyper_connection", "blk.40.hc_attn_down_inject.weight", "blk.40.hc_attn_up.weight", "blk.40.hc_attn_norm.weight")
    hc_pair("mlp_hyper_connection", "blk.40.hc_ffn_down_inject.weight", "blk.40.hc_ffn_up.weight", "blk.40.hc_ffn_norm.weight")
    for src, dst in (("blk.40.attn_q.weight", "self_attn.q_proj.weight"),
                     ("blk.40.attn_k.weight", "self_attn.k_proj.weight"),
                     ("blk.40.attn_v.weight", "self_attn.v_proj.weight"),
                     ("blk.40.attn_output.weight", "self_attn.o_proj.weight")):
        t = T[src]
        add(dst, "q8_0", int(t.shape[1]), int(t.shape[0]), np.ascontiguousarray(t.data).tobytes())
    for src, dst in (("blk.40.attn_q_norm.weight", "self_attn.q_norm.weight"),
                     ("blk.40.attn_k_norm.weight", "self_attn.k_norm.weight")):
        gg = norm(src)
        add(dst, "f32", 1, gg.size, f32(gg))
    for src, dst in (("blk.40.ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                     ("blk.40.ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
                     ("blk.40.ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight")):
        t = T[src]
        add(dst, "q8_0", int(t.shape[1]), int(t.shape[0]), np.ascontiguousarray(t.data).tobytes())
    rg = mat("blk.40.ffn_gate_inp.weight")
    add("mlp.gate.weight", "bf16", rg.shape[0], rg.shape[1], bf16(rg))
    sg = vals("blk.40.ffn_gate_inp_shexp.weight")
    add("mlp.shared_expert_gate.weight", "bf16", 1, sg.size, bf16(sg))
    for src in ("token_embd.weight", "output.weight"):
        t = T[src]
        add(src, "q8_0", int(t.shape[1]), int(t.shape[0]), np.ascontiguousarray(t.data).tobytes())
    fd.close()
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # routed experts: Q8_0 -> float -> Q2_0, interleaved gate/up then down (this fork's mtp blob)
    gt, ut, dt = T["blk.40.ffn_gate_exps.weight"], T["blk.40.ffn_up_exps.weight"], T["blk.40.ffn_down_exps.weight"]
    ne = int(gt.shape[2]); h = int(gt.shape[0]); ff = int(gt.shape[1])
    mtp_rt.H, mtp_rt.FF, mtp_rt.NE = h, ff, ne
    mtp_rt.BLOB = 3 * (h * ff * 18 // 64)
    gu_row = (h // 64) * 18
    d_row = (ff // 64) * 18
    gq = gguf.quants.dequantize(np.ascontiguousarray(gt.data).reshape(-1), gt.tensor_type).astype(np.float32).reshape(ne, ff, h)
    uq = gguf.quants.dequantize(np.ascontiguousarray(ut.data).reshape(-1), ut.tensor_type).astype(np.float32).reshape(ne, ff, h)
    dq = gguf.quants.dequantize(np.ascontiguousarray(dt.data).reshape(-1), dt.tensor_type).astype(np.float32).reshape(ne, h, ff)
    with open(out / "experts.bin", "wb") as f:
        for e in range(ne):
            gu = np.concatenate([q2_0(gq[e]).reshape(ff, gu_row), q2_0(uq[e]).reshape(ff, gu_row)])
            inter = np.empty_like(gu)
            inter[0::2] = gu[:ff]
            inter[1::2] = gu[ff:]
            dn = q2_0(dq[e]).reshape(h, d_row)
            f.write(mtp_rt.blob_of(inter, dn))
    print(f"wrote {out}: dense {off} B, experts {ne * mtp_rt.BLOB} B (Q2_0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())