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


def row_bytes(qtype, n: int) -> int:
    # raw GGUF block bytes for n elements of this quant (matches the engine's iq_row_bytes)
    import numpy as np
    return int(gguf.quants.quantize(np.zeros(n, dtype=np.float32), qtype).nbytes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar", default="/shared/weights/qwen4-35b-a3b-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
    ap.add_argument("--src-rt", default="/home/cloud/Strata-data/models/Qwen4-35B-A3B/iq3/mtp-rt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default="Q8_0", help="target expert quant: Q8_0 (raw copy), Q4_0, Q4_K, Q5_0, ... (requantized)")
    a = ap.parse_args()
    qtype = getattr(Q, a.quant)
    raw_copy = (int(qtype) == int(Q.Q8_0))   # Q8_0 sidecar blocks copied verbatim (zero loss)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    src = Path(a.src_rt)
    for f in ("dense.bin", "dense.txt", "draft_vocab.bin"):
        shutil.copyfile(src / f, out / f)

    import numpy as np
    r = gguf.GGUFReader(a.sidecar)
    T = {t.name: t for t in r.tensors}
    gt, ut, dt = T["blk.40.ffn_gate_exps.weight"], T["blk.40.ffn_up_exps.weight"], T["blk.40.ffn_down_exps.weight"]
    for t in (gt, ut, dt):
        assert int(t.tensor_type) == int(Q.Q8_0), f"{t.name} is not Q8_0 (source sidecar must be Q8_0)"
    # GGUF shape [n_embd, n_ff, n_expert]; memory is expert-major, then rows, then cols
    H = int(gt.shape[0]); FF = int(gt.shape[1]); NE = int(gt.shape[2])
    assert int(dt.shape[0]) == FF and int(dt.shape[1]) == H and int(dt.shape[2]) == NE
    gu_row = row_bytes(qtype, H)   # gate/up row: H elements
    d_row = row_bytes(qtype, FF)   # down row: FF elements
    gate_e = FF * gu_row; up_e = FF * gu_row; down_e = H * d_row
    blob = gate_e + up_e + down_e

    def deq(t, rows, cols):
        return gguf.quants.dequantize(np.ascontiguousarray(t.data).reshape(-1), t.tensor_type
                                      ).astype(np.float32).reshape(NE, rows, cols)

    with open(out / "experts.bin", "wb") as f:
        if raw_copy:
            gdata = gt.data.tobytes(); udata = ut.data.tobytes(); ddata = dt.data.tobytes()
            assert len(gdata) == NE * gate_e and len(udata) == NE * up_e and len(ddata) == NE * down_e
            for e in range(NE):
                f.write(gdata[e * gate_e:(e + 1) * gate_e])
                f.write(udata[e * up_e:(e + 1) * up_e])
                f.write(ddata[e * down_e:(e + 1) * down_e])
        else:
            gq = deq(gt, FF, H); uq = deq(ut, FF, H); dq = deq(dt, H, FF)
            qb = lambda m: gguf.quants.quantize(np.ascontiguousarray(m, dtype=np.float32).reshape(-1), qtype).tobytes()
            for e in range(NE):
                f.write(qb(gq[e])); f.write(qb(uq[e])); f.write(qb(dq[e]))
    layout = {"gu_type": int(qtype), "d_type": int(qtype), "n_embd": H, "n_ff": FF, "n_expert": NE,
              "blob_bytes": blob, "gu_row": gu_row, "d_row": d_row, "format": f"native_{a.quant}"}
    (out / "experts_native.json").write_text(json.dumps(layout, indent=1))
    print(f"wrote {out}: native {a.quant} experts {NE} x {blob} B = {NE*blob/2**20:.1f} MiB "
          f"(H={H} FF={FF} gu_row={gu_row} d_row={d_row}, {'raw copy' if raw_copy else 'requantized'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
