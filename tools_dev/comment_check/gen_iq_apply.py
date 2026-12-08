# -*- coding: utf-8 -*-
"""把注释映射插入 iq_kernels.cu 快照，生成加注释版本（代码逐字符不变）。"""
import sys
sys.path.insert(0, "/home/cloud/tools_dev/comment_check")
from gen_iq_part1 import E as E1
from gen_iq_part2 import E as E2
from gen_iq_part3 import E as E3
from gen_iq_part4 import E as E4

SRC = "/home/cloud/archive/snapshots/SSEStraBed-precomment-20261017/src/kernels/cuda/iq_kernels.cu"
DST = "/home/cloud/SSEStraBed/src/kernels/cuda/iq_kernels.cu"

HEADER = """// ============================================================================
// 文件职责：IQ 系列量化格式的 GPU kernel 集合（Strata 推理引擎 / GGUF 量化）。
// - 点积：IQ2/IQ3/IQ4/IQ1 与 Q2_0/Q4_K/Q5_K/Q5_0/Q5_1/Q8_0 的 vec_dot_*_q8_1；
// - 性能路径：mmvq（矩阵乘向量）与分组专家（gate/up/down）kernel，含「权重解码一次、复用于多列」的 Split 机制；
// - 激活量化：q8_1 量化及与 SwiGLU 融合的 kernel；
// - 反量化：dq_dispatch 覆盖所有支持的量化块，供权重预展开 / embedding 查表使用。
// 代码改写自 llama.cpp（ggml CUDA 后端，MIT），块结构与码本来自 ggml-common.h。
// ============================================================================
"""

E = {}
E.update(E1)
E.update(E2)
E.update(E3)
E.update(E4)

with open(SRC, encoding="utf-8") as f:
    lines = f.read().split("\n")

out = [HEADER.rstrip("\n")]
for idx, line in enumerate(lines, start=1):
    if idx in E:
        indent = line[: len(line) - len(line.lstrip())]
        out.append(indent + "// " + E[idx])
    out.append(line)

with open(DST, "w", encoding="utf-8") as f:
    f.write("\n".join(out))

print("lines in:", len(lines), "entries:", len(E), "lines out:", len(out))
