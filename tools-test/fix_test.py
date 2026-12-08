f = "/home/cloud/Strata/serve/test_ds41_serve.py"
t = open(f, encoding="utf-8").read()

old = '''BOS = "<｜begin▁of▁sentence｜>"
END = "<｜end▁of▁sentence｜>"
SPECIALS = [(BOS, 3), (END, 3), ("<｜User｜>", 3), ("<｜Assistant｜>", 3), ("<｜System｜>", 3),
            ("<｜latest_reminder｜>", 3), ("<think>", 4), ("</think>", 4), ("DSML", 4)]'''
new = '''# the fullwidth vertical bar and underscore that DeepSeek's special tokens are spelled with, built by code
# point: these literals have been silently mangled once already when written as text (2026-10-26)
V = chr(0xFF5C)          # fullwidth vertical bar
U = chr(0x2581)          # lower one-eighth block, the "word piece" underscore DeepSeek spells with
def _sp(name):
    return "<" + V + name + V + ">"
BOS = _sp("begin" + U + "of" + U + "sentence")
END = _sp("end" + U + "of" + U + "sentence")
DSML = V + "DSML" + V
SPECIALS = [(BOS, 3), (END, 3), (_sp("User"), 3), (_sp("Assistant"), 3), (_sp("System"), 3),
            (_sp("latest_reminder"), 3), ("<think>", 4), ("</think>", 4), (DSML, 4)]'''
assert t.count(old) == 1, "specials"
t = t.replace(old, new, 1)

old2 = '''        answer = ("好。DSML_calls\\nDSML_invoke name=\\"get_weather\\"\\n"
                  "DSML_param name=\\"city\\" string=\\"true\\">Zagreb</DSML_param>\\n"
                  "DSML_param name=\\"days\\" string=\\"false\\">3</DSML_param>\\n"
                  "/DSML_invoke\\n/DSML_calls")
        answer = answer.replace("DSML_calls", "<｜DSML｜ calls>").replace("/DSML_calls", "</｜DSML｜ calls>")
        answer = answer.replace("DSML_invoke", "<｜DSML｜ invoke").replace("/DSML_invoke", "</｜DSML｜ invoke>")
        answer = answer.replace("DSML_param", "<｜DSML｜ parameter").replace("/DSML_param", "</｜DSML｜ parameter>")'''
new2 = '''        L, G = chr(60), chr(62)   # < and >, spelled out for the same reason
        answer = (L + DSML + " calls" + G + chr(10) +
                  L + DSML + ' invoke name="get_weather"' + G + chr(10) +
                  L + DSML + ' parameter name="city" string="true"' + G + "Zagreb" +
                  L + "/" + DSML + " parameter" + G + chr(10) +
                  L + DSML + ' parameter name="days" string="false"' + G + "3" +
                  L + "/" + DSML + " parameter" + G + chr(10) +
                  L + "/" + DSML + " invoke" + G + chr(10) +
                  L + "/" + DSML + " calls" + G)'''
assert t.count(old2) == 1, "answer"
t = t.replace(old2, new2, 1)

open(f, "w", encoding="utf-8").write(t)
import py_compile
py_compile.compile(f, doraise=True)
print("test rewritten with code-point tokens")
