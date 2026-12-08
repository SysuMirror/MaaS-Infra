#!/usr/bin/env python3
"""剥离 C/C++/CUDA/Python/CMake 文件的注释，输出纯代码行。
用于验证「只加注释、不改代码」：diff(剥离后, 原始) 应为空。
状态机处理: 行注释 //、块注释 /* */、字符串/字符字面量、C++ raw string R"(...)";
Python/CMake 的 # 注释按行处理（字符串内的 # 不剥离）。"""
import sys, re

def strip_cpp(text: str) -> str:
    out = []
    i, n = 0, len(text)
    state = "code"  # code | line | block | str | char | raw
    raw_delim = ""
    at_line_start = True
    while i < n:
        c = text[i]
        nxt = text[i+1] if i+1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line"; i += 2; continue
            if c == "/" and nxt == "*":
                state = "block"; i += 2; continue
            if c == "R" and nxt == '"':
                m = re.match(r'R"([^(]*)\(', text[i:])
                if m:
                    raw_delim = m.group(1) + ")"
                    out.append(text[i:i+m.end()])
                    i += m.end(); state = "raw"; continue
            if c == '"':
                state = "str"
            elif c == "'":
                state = "char"
            out.append(c); i += 1
        elif state == "line":
            if c == "\n":
                state = "code"; out.append(c)
            i += 1
        elif state == "block":
            if c == "*" and nxt == "/":
                state = "code"; i += 2
                # 块注释替换为一个空格，避免粘连 token
                if out and not out[-1].isspace() and out[-1] != "\n":
                    out.append(" ")
            else:
                if c == "\n": out.append(c)
                i += 1
        elif state == "str":
            out.append(c)
            if c == "\\" and i+1 < n:
                out.append(text[i+1]); i += 2; continue
            if c == '"': state = "code"
            if c == "\n": state = "code"  # 容错：未闭合字符串
            i += 1
        elif state == "char":
            out.append(c)
            if c == "\\" and i+1 < n:
                out.append(text[i+1]); i += 2; continue
            if c == "'": state = "code"
            if c == "\n": state = "code"
            i += 1
        elif state == "raw":
            if text.startswith(raw_delim, i):
                out.append(raw_delim); i += len(raw_delim); state = "code"
            else:
                out.append(c); i += 1
    return "".join(out)

def strip_hash(text: str) -> str:
    out_lines = []
    for line in text.split("\n"):
        res, in_s, quote, esc = [], False, "", False
        i = 0
        while i < len(line):
            c = line[i]
            if in_s:
                res.append(c)
                if esc: esc = False
                elif c == "\\": esc = True
                elif c == quote: in_s = False
            else:
                if c == "#": break
                if c in "\"'":
                    in_s = True; quote = c
                res.append(c)
            i += 1
        out_lines.append("".join(res))
    return "\n".join(out_lines)

def normalize(text: str) -> str:
    # 去掉行尾空白、去掉纯空行，便于比较
    lines = [l.rstrip() for l in text.split("\n")]
    return "\n".join(l for l in lines if l.strip())

def main():
    path = sys.argv[1]
    text = open(path, encoding="utf-8", errors="surrogateescape").read()
    if path.endswith((".py",)) or path.endswith("CMakeLists.txt") or path.endswith(".cmake") or path == "switch-engine" or path.endswith("/switch-engine"):
        stripped = strip_hash(text)
    else:
        stripped = strip_cpp(text)
    sys.stdout.write(normalize(stripped) + "\n")

if __name__ == "__main__":
    main()
