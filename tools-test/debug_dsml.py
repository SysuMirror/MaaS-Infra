import sys
from pathlib import Path
ROOT = Path("/home/cloud/Strata")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import strata_tokenizer as ST
from serve.dsml import DsmlOutputParser

V = chr(0xFF5C)          # fullwidth vertical bar
BOS = "<" + V + "begin" + chr(0x2581) + "of" + chr(0x2581) + "sentence" + V + ">"
END = "<" + V + "end" + chr(0x2581) + "of" + chr(0x2581) + "sentence" + V + ">"
U_ = "<" + V + "User" + V + ">"
A_ = "<" + V + "Assistant" + V + ">"
S_ = "<" + V + "System" + V + ">"
R_ = "<" + V + "latest_reminder" + V + ">"
D = V + "DSML" + V
SPECIALS = [(BOS, 3), (END, 3), (U_, 3), (A_, 3), (S_, 3), (R_, 3),
            ("THINKO", 4), ("THINKC", 4), (D, 4)]
lt, gt = chr(60), chr(62)
think_o = lt + "think" + gt
think_c = lt + "/" + "think" + gt
tokens = [s.replace("THINKO", think_o).replace("THINKC", think_c) for s, _ in SPECIALS]
tokens += [ST.bytes_to_unicode()[b] for b in range(256)]
types = [t for _, t in SPECIALS] + [1] * 256
tok = ST.Tokenizer(tokens, [], types, "deepseek3", {"bos": 0, "eos": 1})

answer = (lt + D + " calls" + gt + chr(10) +
          lt + D + ' invoke name="get_weather"' + gt + chr(10) +
          lt + D + ' parameter name="city" string="true"' + gt + "Zagreb" + lt + "/" + D + " parameter" + gt + chr(10) +
          lt + D + ' parameter name="days" string="false"' + gt + "3" + lt + "/" + D + " parameter" + gt + chr(10) +
          lt + "/" + D + " invoke" + gt + chr(10) +
          lt + "/" + D + " calls" + gt)

p = DsmlOutputParser(thinking=False, tools=[{"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}], stream_tools=True)
ids = tok.encode(answer, parse_special=True)
print("ids:", len(ids))
evs = []
for i in ids:
    evs += p.feed(tok.decode([i]))
evs += p.finish(None)
for e in evs:
    print(e.kind, repr(e.text)[:70], getattr(e, "name", ""))
