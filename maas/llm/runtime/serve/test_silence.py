"""serve/test_silence.py - 2026-11-30 事故 P0-1 的离线测试（mock，无 GPU/引擎）。

守住一句话：**批处理控制路径上，引擎不输出时请求必须被结束，而不是永久占着 ctl。**
11-30 就是 `generate_batched` 的 `_control` 没有静默期限：一个 prefill 卡住，
后面所有请求排在 `ctl.acquire()`，网关 fd 被打满。

    cd ~/Strata && .venv/bin/python serve/test_silence.py
"""
from __future__ import annotations

import queue
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import EngineDied, EngineSilent, StrataEngine  # noqa: E402


class FakeEngine:
    """只给 `_control` 用到的属性/方法，不启动任何进程。"""

    def __init__(self, silence_s: float, prompt_tokens: int = 0):
        self.lines: queue.Queue = queue.Queue()
        self.silence_s = silence_s
        self._ctl_mode = "batch"
        self._ctl_result = None
        self._last_done = None
        self.progress = None
        self.prefill_tok_s_mean = None
        self.prompt_tokens = prompt_tokens
        self.sent: list[str] = []

    def _send(self, text: str, epoch=None):
        self.sent.append(text)

    def _silent(self, what: str) -> EngineSilent:
        return EngineSilent(what)             # 不杀进程：测试里只验证抛出

    def exit_code(self):
        return None


def drive(fake: FakeEngine):
    return list(StrataEngine._control(fake, threading.Event(), lambda _i: None,
                                      prompt_tokens=fake.prompt_tokens))


class Silence(unittest.TestCase):
    def test_silent_engine_is_ended(self):
        """没有任何输出 -> 到了 allowance 就抛 EngineSilent（引擎会被 server 结束）。"""
        fake = FakeEngine(silence_s=0.15)
        t0 = time.monotonic()
        with self.assertRaises(EngineSilent):
            drive(fake)
        self.assertLess(time.monotonic() - t0, 3.0, "must not wait for the old 10 s tick")

    def test_a_line_resets_the_clock(self):
        """INFO/PP 等任何一行都算活着：时钟从最后一行重新算。"""
        fake = FakeEngine(silence_s=0.25)

        def feed():
            time.sleep(0.05)
            fake.lines.put("INFO working\n")
            time.sleep(0.05)
            fake.lines.put("INFO still here\n")

        threading.Thread(target=feed, daemon=True).start()
        t0 = time.monotonic()
        with self.assertRaises(EngineSilent):
            drive(fake)
        self.assertGreaterEqual(time.monotonic() - t0, 0.25, "the last line must reset the clock")

    def test_silence_off_keeps_old_behavior(self):
        """silence_s=0（回滚旋钮）不主动结束；引擎退出才报 EngineDied。"""
        fake = FakeEngine(silence_s=0)

        def die():
            time.sleep(0.1)
            fake.lines.put(None)

        threading.Thread(target=die, daemon=True).start()
        with self.assertRaises(EngineDied):
            drive(fake)


if __name__ == "__main__":
    unittest.main(verbosity=2)