f = "/home/cloud/Strata/serve/dsml.py"
t = open(f, encoding="utf-8").read()

a = '''        translated = self.dsml.feed(delta)
        if self.state == "reasoning" and CALL_OPEN in translated:
            self.state, self.lead = "content", True
        return self._watch(super().feed(translated))'''
b = '''        translated = self.dsml.feed(delta)
        if self.state == "reasoning" and (CALL_OPEN in translated or CALL_OPEN in self.tail):
            self.state, self.lead = "content", True
        # the call opener can straddle two feeds (token-by-token streaming): remember what we last showed
        self.tail = (self.tail + translated)[-12:]
        return self._watch(super().feed(translated))'''
assert t.count(a) == 1, "feed guard"
t = t.replace(a, b, 1)

a2 = '''        rest = self.dsml.flush()
        if self.state == "reasoning" and CALL_OPEN in (rest or ""):   # [SSE] same guard on the tail
            self.state, self.lead = "content", True'''
b2 = '''        rest = self.dsml.flush()
        if self.state == "reasoning" and (CALL_OPEN in (rest or "") or CALL_OPEN in self.tail):   # [SSE] same guard on the tail
            self.state, self.lead = "content", True'''
assert t.count(a2) == 1, "finish guard"
t = t.replace(a2, b2, 1)

a3 = "        self._reasoning: list[str] = []\n        self._answered = False"
b3 = "        self._reasoning: list[str] = []\n        self._answered = False\n        self.tail = \"\""
assert t.count(a3) == 1, "init"
t = t.replace(a3, b3, 1)

open(f, "w", encoding="utf-8").write(t)
import py_compile
py_compile.compile(f, doraise=True)
print("ok")
