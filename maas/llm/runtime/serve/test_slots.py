"""serve/test_slots.py - 逐槽可观测性（2026-11-30，goal.md 主线②前置）的离线测试。

守住一句话：GET /slots 与 /v1/status 的 concurrency 必须能回答
“哪个槽在跑、跑了多久、prompt 多大、生成到哪、最后活动多久前、谁占着控制行、几个在排队”。

    cd ~/Strata && .venv/bin/python serve/test_slots.py
"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import StrataEngine, parse_slot_info  # noqa: E402


class Fake:
    """只给 slots_status 用到的属性，不启动引擎。"""

    def __init__(self):
        self.slot_cv = threading.Condition()
        self.batch = 4
        self.slot_order = [0, 1, 2, 3]
        self.slot_busy = [True, False, True, False]
        self.max_context = 262144
        self.epoch = 7
        self.waiting = 2
        now = time.time()
        self.slot_info = [
            {"request": 11, "started": now - 12.5, "prompt_tokens": 1234, "generated": 56,
             "first_token": now - 10, "phase": "decoding", "last_at": now - 0.5},
            None,
            {"request": 12, "started": now - 90.0, "prompt_tokens": 200000, "generated": 0,
             "first_token": None, "phase": "prefill", "last_at": now - 3.0},
            None,
        ]
        self.ctl_holder = {"request": 13, "started": now - 45.0, "prompt_tokens": 4000,
                           "phase": "prefill", "last_at": now - 1.0}
        self.slot_mtp = [{"prod": 330, "draft": 3, "kept": 2474, "checked": 3368}, None, None, None]


class Slots(unittest.TestCase):
    def test_shape_and_numbers(self):
        d = StrataEngine.slots_status(Fake())
        self.assertEqual(d["batch"], 4)
        self.assertEqual(d["waiting"], 2)
        self.assertEqual(len(d["slots"]), 4)
        busy = [s for s in d["slots"] if s["busy"]]
        self.assertEqual([s["id"] for s in busy], [0, 2])
        s0 = d["slots"][0]
        self.assertEqual(s0["request"], 11)
        self.assertEqual(s0["prompt_tokens"], 1234)
        self.assertEqual(s0["generated"], 56)
        self.assertEqual(s0["phase"], "decoding")
        self.assertIsNotNone(s0["elapsed_s"])
        self.assertIsNotNone(s0["idle_s"])
        self.assertEqual(s0["n_ctx"], 262144)
        self.assertTrue(s0["is_processing"])
        s1 = d["slots"][1]
        self.assertFalse(s1["busy"])
        self.assertEqual(s1["n_ctx"], 262144)
        self.assertNotIn("request", s1)

    def test_slow_prefill_is_visible(self):
        """事故时的形态：一个槽 prefill 很久没动，idle_s 会很大——这正是看门狗/排障要的信号。"""
        d = StrataEngine.slots_status(Fake())
        prefill = d["slots"][2]
        self.assertEqual(prefill["phase"], "prefill")
        self.assertGreaterEqual(prefill["idle_s"], 2.5)
        self.assertGreater(prefill["elapsed_s"], 80)

    def test_engine_mtp_is_merged(self):
        """[SSE 2026-12-02] the engine's INFO slots line reaches /slots as mtp_* fields."""
        d = StrataEngine.slots_status(Fake())
        s0 = d["slots"][0]
        self.assertEqual(s0["mtp_draft"], 3)
        self.assertEqual(s0["mtp_kept"], 2474)
        self.assertEqual(s0["mtp_checked"], 3368)
        self.assertEqual(s0["mtp_rate"], round(2474 / 3368, 3))
        self.assertNotIn("mtp_draft", d["slots"][1])      # free slot: no engine MTP line is merged
        self.assertNotIn("mtp_draft", d["slots"][2])      # busy but no line yet

    def test_parse_slot_info(self):
        self.assertEqual(parse_slot_info("INFO slots b=2 prod=330 draft=3 kept=2474 checked=3368\n"),
                         (2, {"prod": 330, "draft": 3, "kept": 2474, "checked": 3368}))
        self.assertIsNone(parse_slot_info("INFO something"))
        self.assertIsNone(parse_slot_info("INFO slots b=x prod=1"))
        self.assertIsNone(parse_slot_info("INFO slots b=-1 prod=1"))

    def test_ctl_holder_is_reported(self):
        d = StrataEngine.slots_status(Fake())
        self.assertEqual(d["ctl_holder"]["request"], 13)
        self.assertGreater(d["ctl_holder"]["elapsed_s"], 40)


if __name__ == "__main__":
    unittest.main(verbosity=2)