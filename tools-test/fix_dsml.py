f = "/home/cloud/Strata/serve/dsml.py"
t = open(f, encoding="utf-8").read()
LT, GT = chr(60), chr(62)

old_start = "    def feed(self, delta: str):"
old_end = "        return self._watch(super().feed(self.dsml.feed(delta)))"
i = t.index(old_start)
j = t.index(old_end, i) + len(old_end)
new_feed = (
    "    def feed(self, delta: str):\n"
    "        # [SSE 2026-10-26] a tool call that opens without a leading end-think tag must not be swallowed\n"
    "        # by the base parser's reasoning state (DeepSeek writes calls straight from the assistant open\n"
    "        # when thinking is off): when the translated text opens a Qwen-form call while we still sit in\n"
    "        # \"reasoning\", close the thinking turn first.  Qwen lanes never reach this class: server.py\n"
    "        # installs it only for family deepseek41, and there a real thinking turn keeps its tags.\n"
    "        translated = self.dsml.feed(delta)\n"
    "        if self.state == \"reasoning\" and CALL_OPEN in translated:\n"
    "            self.state, self.lead = \"content\", True\n"
    "        return self._watch(super().feed(translated))"
)
t = t[:i] + new_feed + t[j:]

a = "        self._answered = False\n        self._seen = False"
b = "        self._answered = False"
if t.count(a) == 1:
    t = t.replace(a, b, 1)

oldf = "    def finish(self, reason: str | None = None):\n        rest = self.dsml.flush()"
newf = (
    "    def finish(self, reason: str | None = None):\n"
    "        rest = self.dsml.flush()\n"
    "        if self.state == \"reasoning\" and CALL_OPEN in (rest or \"\"):   # [SSE] same guard on the tail\n"
    "            self.state, self.lead = \"content\", True"
)
assert t.count(oldf) == 1, "finish"
t = t.replace(oldf, newf, 1)

anchor = "_TAG_MAX = 600"
i = t.index(anchor)
t = t[:i] + 'CALL_OPEN = "' + LT + "tool_call" + GT + '"' + chr(10) + t[i:]

open(f, "w", encoding="utf-8").write(t)
import py_compile
py_compile.compile(f, doraise=True)
print("dsml.py patched + compiles")
