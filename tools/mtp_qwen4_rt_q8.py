#!/usr/bin/env python3
"""MTP routed experts as NATIVE Q8_0 GGUF blocks (the main model's native_expert_grouped layout),
instead of the s2 kernel's Q2_0.  Source: the published Q8_0 sidecar — raw blocks copied verbatim,
NO dequant/requant, so the draft keeps the sidecar's full precision (Q2_0 double-quant was the
suspected cause of the ~20-36% draft acceptance).

Native blob per expert = [gate FF rows | up FF rows | down H rows], each row raw Q8_0 blocks
(iq_row_bytes(8, dim) = (dim/32)*34).  Writes experts.bin + experts_native.json into a new rt dir;
dense.bin / dense.txt / draft_vocab.bin are copied from the existing Q2_0 rt (unchanged).
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
Q = gguf.GGMLQuantizationType


def q8_row_bytes(n: int) -> int:
    assert n % 32 == 0
    return (n // 32) * 34  # block_q8_0: fp16 d + 32 int8 qs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar", default="/shared/weights/qwen4-35b-a3b-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
    ap.add_argument("--src-rt", default="/home/cloud/Strata-data/models/Qwen4-35B-A3B/iq3/mtp-rt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    src = Path(a.src_rt)
    for f in ("dense.bin", "dense.txt", "draft_vocab.bin"):
        shutil.copyfile(src / f, out / f)

    r = gguf.GGUFReader(a.sidecar)
    T = {t.name: t for t in r.tensors}
    gt, ut, dt = T["blk.40.ffn_gate_exps.weight"], T["blk.40.ffn_up_exps.weight"], T["blk.40.ffn_down_exps.weight"]
    for t in (gt, ut, dt):
        assert int(t.tensor_type) == int(Q.Q8_0), f"{t.name} is not Q8_0"
    # GGUF shape [n_embd, n_ff, n_expert]; memory is expert-major, then rows, then cols
    H = int(gt.shape[0]); FF = int(gt.shape[1]); NE = int(gt.shape[2])
    assert int(dt.shape[0]) == FF and int(dt.shape[1]) == H and int(dt.shape[2]) == NE
    gu_row = q8_row_bytes(H)   # gate/up row: H elements
    d_row = q8_row_bytes(FF)   # down row: FF elements
    gate_e = FF * gu_row; up_e = FF * gu_row; down_e = H * d_row
    blob = gate_e + up_e + down_e
    gdata = gt.data.tobytes(); udata = ut.data.tobytes(); ddata = dt.data.tobytes()
    assert len(gdata) == NE * gate_e and len(udata) == NE * up_e and len(ddata) == NE * down_e
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            f.write(gdata[e * gate_e:(e + 1) * gate_e])
            f.write(udata[e * up_e:(e + 1) * up_e])
            f.write(ddata[e * down_e:(e + 1) * down_e])
    layout = {"gu_type": 8, "d_type": 8, "n_embd": H, "n_ff": FF, "n_expert": NE,
              "blob_bytes": blob, "gu_row": gu_row, "d_row": d_row, "format": "native_q8_0"}
    (out / "experts_native.json").write_text(json.dumps(layout, indent=1))
    print(f"wrote {out}: native Q8_0 experts {NE} x {blob} B = {NE*blob/2**20:.1f} MiB "
          f"(H={H} FF={FF} gu_row={gu_row} d_row={d_row})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
