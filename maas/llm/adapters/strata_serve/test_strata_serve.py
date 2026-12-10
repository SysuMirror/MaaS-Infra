"""Unit tests for modular maas/llm/adapters/strata_serve/ package + batched TB/TT IPC frames."""
from __future__ import annotations

import io
import queue
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path("/home/cloud")
for p in (str(ROOT), str(ROOT / "Strata"), str(ROOT / "Strata" / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from maas.llm.adapters.strata_serve import (
    ByteTokenizer,
    Detokenizer,
    MockEngine,
    StrataEngine,
    allowed_hosts_of,
    clean_shared_defaults,
    host_allowed,
    parse_slot_info,
    sampling_defaults_from_config,
)


class _DummyProc:
    def __init__(self, stdout_lines: list[str]):
        self.stdout = io.StringIO("".join(stdout_lines))
        self.stdin = io.StringIO()
        self.returncode = 0

    def poll(self):
        return None


class TestStrataServeAdapter(unittest.TestCase):
    def test_detokenizer_utf8_split_and_special_marker(self):
        tok = ByteTokenizer()
        det = Detokenizer(tok)
        raw = "你好世界".encode("utf-8")
        out = "".join(det.push(b) for b in raw)
        self.assertEqual(out, "你好世界")
        self.assertFalse(det.pending())

    def test_parse_slot_info(self):
        res = parse_slot_info("INFO slots b=2 draft=12 kept=9 checked=12\n")
        self.assertIsNotNone(res)
        slot, kv = res
        self.assertEqual(slot, 2)
        self.assertEqual(kv["draft"], 12)
        self.assertEqual(kv["kept"], 9)

    def test_security_host_allowlist_and_sampling(self):
        allowed = allowed_hosts_of(["127.0.0.1", "ai.ssemarket.cn"])
        self.assertTrue(host_allowed("ai.ssemarket.cn:23034", allowed))
        self.assertFalse(host_allowed("evil.example.com", allowed))
        clean = clean_shared_defaults({"temperature": 0.6, "top_p": 0.95, "top_k": 20})
        self.assertEqual(clean["top_k"], 20)
        cfg_s = sampling_defaults_from_config({"sampling": {"temperature": 0.7, "min_p": 0.05}})
        self.assertAlmostEqual(cfg_s["temperature"], 0.7)

    def test_batched_tb_ipc_pump_and_yield(self):
        # Verify _pump routes TB <slot> <t1,t2,...> alongside BT & BDONE to slot_q[slot]
        eng = object.__new__(StrataEngine)
        eng.proc = _DummyProc([
            "TB 0 101,102,103\n",
            "BT 0 104\n",
            "TB 1 201,202\n",
            "BDONE 0 4 stop 12.5\n",
            "BDONE 1 2 stop 8.0\n",
        ])
        eng.lines = queue.Queue()
        eng.slot_q = [queue.Queue(), queue.Queue()]
        eng.slot_mtp = [None, None]
        eng.ended = False
        eng._pump()
        q0 = [eng.slot_q[0].get_nowait() for _ in range(3)]
        q1 = [eng.slot_q[1].get_nowait() for _ in range(2)]
        self.assertEqual(q0[0], "TB 0 101,102,103\n")
        self.assertEqual(q0[1], "BT 0 104\n")
        self.assertTrue(q0[2].startswith("BDONE 0"))
        self.assertEqual(q1[0], "TB 1 201,202\n")

    def test_solo_tt_batched_token_frames(self):
        # Verify solo generate() parses both TT <t1,t2,...> and single T <t> seamlessly
        eng = object.__new__(StrataEngine)
        eng.batch = 0
        eng.proc = _DummyProc([])
        eng.lines = queue.Queue()
        eng.silence_s = 10.0
        eng.can_logit_bias = False
        eng.cvec = False
        eng.prefill_chunk = 2048
        eng.last_reused = 0
        eng.last_timings = None
        eng.sampling_keys = lambda *a, **kw: ""
        eng.can_stop = True
        eng.ended = False
        eng.last = {}
        eng.reused = 0
        eng.progress = None
        eng.prefill_tok_s_mean = None
        for line in ("RESUME 0\n", "TT 65,66,67\n", "T 68\n", "DONE 4 3 1.0 10.0 stop\n"):
            eng.lines.put(line)
        toks = list(eng.generate([1, 2, 3], 16, {}, threading.Event()))
        self.assertEqual(toks, [65, 66, 67, 68])

    def test_mock_engine_roundtrip(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, "hello")
        toks = list(eng.generate([1, 2], 32, {}, threading.Event()))
        self.assertIn(ord("h"), toks)


if __name__ == "__main__":
    unittest.main()
