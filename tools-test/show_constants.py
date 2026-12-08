import re
t = open("/home/cloud/Strata/serve/frontend.py", encoding="utf-8").read()
for name in ["IM_START", "IM_END", "THINK_END", "THINK_START", "CALL_START", "SPECIAL_MARKER"]:
    m = re.search(rf'^{name}\s*=\s*.*$', t, re.M)
    if m:
        print(name, "=", repr(m.group(0).split("=", 1)[1].strip()), "(raw)")
# 找初态
m = re.search(r'class OutputParser.*?def __init__.*?(?=\n    def )', t, re.S)
seg = m.group(0) if m else ""
print("---- OutputParser.__init__ 片段（state 行）----")
for line in seg.splitlines():
    if "state" in line:
        print(line.strip())
