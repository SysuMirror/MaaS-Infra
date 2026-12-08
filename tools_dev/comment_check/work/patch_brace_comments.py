#!/usr/bin/env python3
# 给已有注释文件中仍缺注释的代码行（多为独立花括号、多行签名续行）补一行简短注释。
# 只在原文基础上插入注释行，代码字符不变。
import sys, re

OVERRIDE = {
    "if (threadIdx.x == 0) {": "仅线程 0 执行该汇总",
    "if (rg == 0) {": "只有行组 0 负责输出汇总",
    "if (e != cudaSuccess) {": "启动失败则报错并退出",
    "if (blockIdx.x == 0) {": "仅第 0 个 block 负责写回全局",
}

def comment_for(s):
    if s in OVERRIDE:
        return OVERRIDE[s]
    if s == "}":
        return "结束本块"
    if s == "};":
        return "结束本结构"
    if s.startswith("#pragma unroll"):
        return "展开下面的循环"
    if s.startswith("#undef"):
        return "取消该宏定义"
    if s.startswith("#define"):
        return "按类型分派并启动对应模板 kernel 的宏"
    if s.startswith("namespace"):
        return "打开命名空间"
    if s.startswith("switch"):
        return "按类型分支"
    if s.startswith("if (") or s.startswith("for (") or s.startswith("while ("):
        return "进入本分支/循环"
    if s.startswith("std::fprintf"):
        return "打印错误信息"
    if s.startswith("iq_dequant_"):
        return "IQ 格式反量化调用（参数续行）"
    if s.startswith("embedding_gather_kernel") or s.startswith("doorbell_publish_kernel") or \
       s.startswith("copy_rows_from_mapped_kernel") or s.startswith("gdn_ab_kernel") or \
       s.startswith("gdn_step_norm_kernel"):
        return "启动 kernel（参数续行）"
    if s.startswith("std::fprintf") or s.startswith("std::exit"):
        return "错误处理"
    return "语句续行"

def main():
    path = sys.argv[1]
    lines = open(path, encoding="utf-8").read().split("\n")
    inblock = False
    kinds = []
    for l in lines:
        s = l.strip()
        if inblock:
            kinds.append("comment")
            if "*/" in s:
                inblock = False
            continue
        if not s:
            kinds.append("blank"); continue
        if s.startswith("//"):
            kinds.append("comment"); continue
        if s.startswith("/*"):
            kinds.append("comment")
            if "*/" not in s:
                inblock = True
            continue
        kinds.append("code")
    ins = []
    for i, k in enumerate(kinds):
        if k != "code":
            continue
        if "//" in lines[i] or "/*" in lines[i]:
            continue
        j = i - 1
        while j >= 0 and kinds[j] == "blank":
            j -= 1
        if j < 0 or kinds[j] != "comment":
            line = lines[i]
            indent = line[: len(line) - len(line.lstrip())]
            ins.append((i, indent + "// " + comment_for(line.strip())))
    for i, text in reversed(ins):
        lines.insert(i, text)
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    print(path, "inserted", len(ins))

if __name__ == "__main__":
    main()
