f = "/home/cloud/Strata/serve/test_ds41_serve.py"
t = open(f, encoding="utf-8").read()

old = '''def drain(svc, ids, thinking, tools, max_new=64):'''
new = '''class DsMock(MockEngine):
    """MockEngine replays an end-of-turn marker from Qwen's vocabulary; the DeepSeek turn ends on ONE end token
    (id 1).  Rewriting the script tails to [1] also proves set_family swapped Service.stop_ids."""

    def __init__(self, tokenizer, script, max_context=8192):
        super().__init__(tokenizer, script, max_context=max_context)
        im = len(tokenizer.encode("<" + chr(124) + "im_end" + chr(124) + ">", parse_special=True))
        self.scripts = [s[:len(s) - im] + [1] for s in self.scripts]
        self.script = self.scripts[0]


def drain(svc, ids, thinking, tools, max_new=64):'''
assert t.count(old) == 1
t = t.replace(old, new, 1)

old2 = '''    def service(self, script):
        eng = MockEngine(self.tok, script, max_context=8192)
        eng.eos_ids = {1}
        return Service(eng, self.tok, self.tpl)'''
new2 = '''    def service(self, script):
        eng = DsMock(self.tok, script, max_context=8192)
        eng.eos_ids = {1}
        return Service(eng, self.tok, self.tpl)'''
assert t.count(old2) == 1
t = t.replace(old2, new2, 1)

old3 = '''    def ds_service(self, script):
        eng = MockEngine(self.tok, script, max_context=8192)
        eng.eos_ids = {1}
        svc = Service(eng, self.tok, self.tpl)
        svc.set_family("deepseek41")
        return svc'''
new3 = '''    def ds_service(self, script):
        eng = DsMock(self.tok, script, max_context=8192)
        eng.eos_ids = {1}
        svc = Service(eng, self.tok, self.tpl)
        svc.set_family("deepseek41")
        return svc'''
assert t.count(old3) == 1
t = t.replace(old3, new3, 1)

open(f, "w", encoding="utf-8").write(t)
import py_compile
py_compile.compile(f, doraise=True)
print("DsMock installed")
