import json, importlib.util

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

old = load("/home/cloud/Strata/tools/strata_tokenizer.py", "st_old")
new = load("/home/cloud/archive/incoming/strata-upstream/v026/Strata-0.2.6/tools/strata_tokenizer.py", "st_new")
td = "/home/cloud/Strata-data/packs/iq3_xxs/tokenizer"

vocab = json.loads(open(td + "/vocab.json", encoding="utf-8").read())
tokens = [None] * len(vocab)
for t, i in vocab.items():
    tokens[i] = t
merges = open(td + "/merges.txt", encoding="utf-8").read().split("\n")
types = json.loads(open(td + "/token_type.json").read())
to = old.Tokenizer(tokens, merges, types)
tn = new.Tokenizer(tokens, merges, types)

BOS = "<|" + "im_start|>"
EOS = "<|" + "im_end|>"
cases = [
    "你好，世界！hello world 123\n\té \U0001f600",
    BOS + "user\n今天天气如何？" + EOS,
    "def f(x):\n    return x * 2  # 注释",
    "a" * 300,
    "混合 en 和 zh、标点！！！???。。。",
]
ok = True
for c in cases:
    a = to.encode(c, parse_special=True)
    b = tn.encode(c, parse_special=True)
    same = a == b
    da = to.decode(a) == tn.decode(b)
    if not (same and da):
        ok = False
    print(("SAME" if (same and da) else "DIFF"), len(a), repr(c[:40]))
print("RESULT:", "identical -> 可安全升级" if ok else "MISMATCH 需排查")
