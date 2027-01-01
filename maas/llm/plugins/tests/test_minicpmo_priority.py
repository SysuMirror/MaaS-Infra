#!/usr/bin/env python3
"""Priority lane tests for full-duplex voice vs FC non-spoken (think/tool) time slicing."""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path("/home/cloud/maas/llm")
for p in (str(ROOT), str(ROOT / "runtime"), "/home/cloud"):
    if p not in sys.path:
        sys.path.insert(0, p)

from serve.priority_lock import PriorityRLock, priority_of


class PriorityLockTests(unittest.TestCase):
    def test_priority_of_names(self):
        self.assertEqual(priority_of("voice"), 0)
        self.assertEqual(priority_of("normal"), 1)
        self.assertEqual(priority_of("low"), 2)
        self.assertEqual(priority_of(0), 0)
        self.assertEqual(priority_of("unknown"), 1)

    def test_reentrant_and_context(self):
        lock = PriorityRLock()
        with lock:
            self.assertTrue(lock.locked())
            self.assertEqual(lock.depth(), 1)
            with lock:
                self.assertEqual(lock.depth(), 2)
            self.assertEqual(lock.depth(), 1)
        self.assertFalse(lock.locked())
        # non-blocking acquire still works like RLock
        self.assertTrue(lock.acquire(blocking=False))
        lock.release()

    def test_voice_beats_low_and_normal(self):
        lock = PriorityRLock()
        lock.acquire(priority="low")
        order: list[str] = []

        def waiter(name, pr):
            with lock.at(pr):
                order.append(name)

        t_low = threading.Thread(target=waiter, args=("low2", "low"))
        t_norm = threading.Thread(target=waiter, args=("norm", "normal"))
        t_voice = threading.Thread(target=waiter, args=("voice", "voice"))
        t_low.start()
        time.sleep(0.03)
        t_norm.start()
        time.sleep(0.03)
        t_voice.start()
        time.sleep(0.05)
        lock.release()
        for t in (t_voice, t_norm, t_low):
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(order[0], "voice")
        self.assertEqual(order[1:], ["norm", "low2"])
        st = lock.stats()
        self.assertGreaterEqual(st["acquires"], 4)
        self.assertGreaterEqual(st["voice_waits"], 1)

    def test_nonblocking_returns_false_when_waiters(self):
        lock = PriorityRLock()
        lock.acquire()
        entered = threading.Event()

        def waiter():
            entered.set()
            with lock.at("voice"):
                pass

        t = threading.Thread(target=waiter)
        t.start()
        entered.wait(1)
        time.sleep(0.05)
        # another thread's non-blocking acquire (unload busy check) must fail while the lock is held / waiters pending
        res = {}
        def probe():
            res["ok"] = lock.acquire(blocking=False)
        tp = threading.Thread(target=probe)
        tp.start(); tp.join(timeout=2.0)
        self.assertFalse(res.get("ok", True))
        lock.release()
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())

    def test_yield_turn_lets_voice_run(self):
        lock = PriorityRLock()
        voice_got = threading.Event()
        stop = threading.Event()

        def voice():
            with lock.at("voice"):
                voice_got.set()
                time.sleep(0.05)

        def low():
            slices = 0
            while not stop.is_set():
                with lock.at("low"):
                    slices += 1
                # low worker yields between slices; voice should get the lane
                lock.yield_turn(2, timeout=0.2)
                if slices > 30:
                    break

        t_low = threading.Thread(target=low)
        t_low.start()
        time.sleep(0.02)
        t0 = time.monotonic()
        t_voice = threading.Thread(target=voice)
        t_voice.start()
        self.assertTrue(voice_got.wait(1.0), "voice did not get the lane while low slices ran")
        voice_latency = time.monotonic() - t0
        t_voice.join(timeout=2.0)
        stop.set()
        t_low.join(timeout=2.0)
        self.assertLess(voice_latency, 0.5)
        self.assertFalse(t_low.is_alive())

    def test_cancel_waiting_acquire(self):
        lock = PriorityRLock()
        lock.acquire()
        cancel = threading.Event()
        res = {}

        def waiter():
            res["ok"] = lock.acquire(priority="voice", cancel=cancel)

        t = threading.Thread(target=waiter)
        t.start()
        time.sleep(0.05)
        cancel.set()
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        self.assertFalse(res["ok"])
        lock.release()


if __name__ == "__main__":
    unittest.main()
