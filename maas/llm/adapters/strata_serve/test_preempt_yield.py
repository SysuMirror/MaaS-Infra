"""Unit test for cooperative BYIELD prefill preemption in StrataEngine.generate_batched."""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
for p in (str(ROOT), str(ROOT / "maas" / "llm" / "runtime"), str(ROOT / "maas" / "llm" / "runtime" / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from maas.llm.adapters.strata_serve.engine_ipc import StrataEngine, _CtlPriorityLock, _prefill_chunk_from_args


class _ProtocolEngine:
    """Drives StrataEngine against an in-memory fake of the engine's control protocol."""

    def __init__(self):
        self.eng = object.__new__(StrataEngine)
        e = self.eng
        e.epoch = 1
        e.batch = 4
        e.max_context = 1048576
        e.slot_order = [0, 1, 2, 3]
        e.batch_groups = 1
        e.group_size = 0
        e.slot_q = [queue.Queue() for _ in range(4)]
        e.slot_busy = [False, False, False, True]   # keep request A from taking the solo path
        e.slot_info = [None, None, None, {"request": 99, "prompt_tokens": 1, "generated": 0,
                                          "phase": "decoding", "started": time.time(), "last_at": time.time()}]
        e.slot_mtp = [None, None, None, None]
        e.slot_retry_after = {}
        e.slot_cv = threading.Condition()
        e.ctl = _CtlPriorityLock(aging_tok_s=16384.0)
        e.wlock = threading.Lock()
        e.ctl_holder = None
        e.waiting = 0
        e._req_seq = 0
        e.kv_budget_tokens = 0
        e.kv_queued = 0
        e._kv_reserved = {}
        e._kv_ticket_seq = 0
        e.kv_cow_enabled = True
        e.lines = queue.Queue()
        e.eos_ids = {9999}
        e.silence_s = 0.0
        e.prefill_chunk = 1024
        e.ended = False
        e.last = {}
        e._tls = threading.local()
        e.progress = None
        e.prefill_tok_s_mean = None
        e._ctl_mode = "none"
        e._ctl_result = None
        self.sent: list[str] = []
        self.sent_lock = threading.Lock()
        self.long_bgen = threading.Event()
        self.long_bgens = 0
        self.long_gens = 0
        self.solo = False
        self.auto_finish_solo = 0.0   # seconds: finish a long solo GEN without a BYIELD (for guard tests)
        self.byield_token_wins = False  # BYIELD arrives after the prompt ended: a token and DONE cancel follow
        self.token_sent = threading.Event()
        self.stop_sent = threading.Event()
        self.release_done = threading.Event()
        e._send = self._send
        e._next_req = lambda: (setattr(e, "_req_seq", e._req_seq + 1) or e._req_seq)

    def _send(self, text: str, epoch: int | None = None):
        with self.sent_lock:
            self.sent.append(text)
        e = self.eng
        p = text.split()
        if not p:
            return
        if p[0] in ("GEN", "GENI"):
            ntok = len(p[-1].split(","))
            if ntok >= 4096:
                self.long_gens += 1
                self.long_bgen.set()
                if self.auto_finish_solo:
                    delay = float(self.auto_finish_solo)
                    threading.Timer(delay, self._finish_solo_stop).start()
            else:
                # A short request that reached the solo path because no reservation was made.
                e.lines.put("T 999\n")
                e.lines.put("DONE 1 80 10.0 1.0 stop 0 0 0\n")
            return
        if p[0] in ("BGEN", "BGENI"):
            slot = int(p[1])
            ntok = len(p[-1].split(","))
            if ntok >= 4096:
                self.long_bgens += 1
                if self.long_bgens == 1 and self.long_gens == 0:
                    self.long_bgen.set()
                else:
                    e.lines.put("T 123\n")
                    e.lines.put("DONE 1 5000 100.0 5.0 length 0 0 1024\n")
                    e.lines.put(f"BADM {slot} 1\n")
                    e.slot_q[slot].put(f"BT {slot} 124\n")
                    e.slot_q[slot].put(f"BDONE {slot} 2 length 10.0\n")
            else:
                e.lines.put("T 999\n")
                e.lines.put("DONE 1 80 10.0 1.0 length 0 0 0\n")
                e.lines.put(f"BADM {slot} 0\n")
        elif p[0] == "BYIELD":
            slot = int(p[1])
            if self.byield_token_wins:
                # The model emitted a token before the engine saw BYIELD: BYIELD is dropped and the solo
                # request goes on to finish/promote; the reserved slot must be released.
                e.lines.put("T 123\n")
                self.token_sent.set()
                def finish_after_token():
                    e.lines.put("DONE 1 5000 50.0 5.0 cancel 0 0 1024\n")
                threading.Timer(0.2, finish_after_token).start()
                return
            e.lines.put(f"YIELDED {slot} 1024\n")
            e.lines.put("DONE 0 5000 50.0 0.0 cancel 0 0 0\n")
            if self.solo:
                return
            e.lines.put(f"BADM {slot} 0\n")
        elif p[0] in ("STOP", "BSTOP"):
            self.stop_sent.set()

    def _finish_solo_stop(self):
        e = self.eng
        e.lines.put("T 123\n")
        e.lines.put("DONE 1 5000 50.0 5.0 stop 0 0 1024\n")


class TestPrefillPreempt(unittest.TestCase):
    def test_solo_long_yields_to_short_request_and_resumes(self):
        old = {k: os.environ.get(k) for k in (
            "STRATA_CTL_PREEMPT", "STRATA_CTL_PREEMPT_MIN_PROMPT",
            "STRATA_CTL_PREEMPT_MAX_WAITER", "STRATA_CTL_PREEMPT_MAX_YIELDS")}
        os.environ.update({
            "STRATA_CTL_PREEMPT": "1",
            "STRATA_CTL_PREEMPT_MIN_PROMPT": "4096",
            "STRATA_CTL_PREEMPT_MAX_WAITER": "4096",
            "STRATA_CTL_PREEMPT_MAX_YIELDS": "4",
        })
        try:
            pe = _ProtocolEngine()
            pe.solo = True
            pe.eng.slot_busy = [False, False, False, False]
            pe.eng.slot_info = [None, None, None, None]
            eng = pe.eng
            out_a: list[int] = []
            out_b: list[int] = []
            errs: list[BaseException] = []

            def run(ids, max_new, out):
                try:
                    out.extend(t for t in eng.generate(ids, max_new, {}, threading.Event()) if t is not None)
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            ta = threading.Thread(target=run, args=([1, 2, 3, 4] * 1250, 4, out_a), daemon=True)
            ta.start()
            self.assertTrue(pe.long_bgen.wait(timeout=3.0), "solo request never sent GEN")
            tb = threading.Thread(target=run, args=([7] * 80, 2, out_b), daemon=True)
            tb.start()
            ta.join(timeout=5.0)
            tb.join(timeout=5.0)
            self.assertFalse(ta.is_alive(), "long solo request did not finish")
            self.assertFalse(tb.is_alive(), "short request did not finish")
            self.assertEqual(errs, [])
            self.assertEqual(out_b, [999])
            self.assertEqual(out_a, [123, 124])
            with pe.sent_lock:
                sent = list(pe.sent)
            self.assertTrue(any(s.startswith("GEN 4 ") for s in sent), sent[:3])
            self.assertTrue(any(s.startswith("BYIELD ") for s in sent), sent)
            long_admit = [i for i, s in enumerate(sent) if s.startswith("BGEN 0 ")]
            short_admit = [i for i, s in enumerate(sent) if s.startswith("BGEN 1 ")]
            yield_at = [i for i, s in enumerate(sent) if s.startswith("BYIELD ")]
            self.assertEqual(len(long_admit), 1)
            self.assertEqual(len(short_admit), 1)
            self.assertEqual(len(yield_at), 1)
            self.assertLess(yield_at[0], short_admit[0])
            self.assertLess(short_admit[0], long_admit[0])
            self.assertEqual(eng.waiting, 0)
            self.assertIsNone(eng.ctl_holder)
            self.assertFalse(any(eng.slot_busy))
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_long_admit_yields_to_short_request_and_resumes(self):
        old = {k: os.environ.get(k) for k in (
            "STRATA_CTL_PREEMPT", "STRATA_CTL_PREEMPT_MIN_PROMPT",
            "STRATA_CTL_PREEMPT_MAX_WAITER", "STRATA_CTL_PREEMPT_MAX_YIELDS")}
        os.environ.update({
            "STRATA_CTL_PREEMPT": "1",
            "STRATA_CTL_PREEMPT_MIN_PROMPT": "4096",
            "STRATA_CTL_PREEMPT_MAX_WAITER": "4096",
            "STRATA_CTL_PREEMPT_MAX_YIELDS": "4",
        })
        try:
            pe = _ProtocolEngine()
            eng = pe.eng
            out_a: list[int] = []
            out_b: list[int] = []
            errs: list[BaseException] = []

            def run(ids, max_new, out):
                try:
                    out.extend(t for t in eng.generate(ids, max_new, {}, threading.Event()) if t is not None)
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            ta = threading.Thread(target=run, args=([1, 2, 3, 4] * 1250, 4, out_a), daemon=True)
            ta.start()
            self.assertTrue(pe.long_bgen.wait(timeout=3.0), "long request never sent BGEN")
            tb = threading.Thread(target=run, args=([7] * 80, 2, out_b), daemon=True)
            tb.start()
            ta.join(timeout=5.0)
            tb.join(timeout=5.0)
            self.assertFalse(ta.is_alive(), "long request did not finish")
            self.assertFalse(tb.is_alive(), "short request did not finish")
            self.assertEqual(errs, [])
            self.assertEqual(out_b, [999])
            self.assertEqual(out_a, [123, 124])
            with pe.sent_lock:
                sent = list(pe.sent)
            self.assertTrue(any(s.startswith("BYIELD ") for s in sent), sent)
            long_bgen = [i for i, s in enumerate(sent) if s.startswith("BGEN 0 ")]
            short_bgen = [i for i, s in enumerate(sent) if s.startswith("BGEN 1 ")]
            yield_at = [i for i, s in enumerate(sent) if s == "BYIELD 0"]
            self.assertEqual(len(long_bgen), 2)
            self.assertEqual(len(short_bgen), 1)
            self.assertEqual(len(yield_at), 1)
            # short request ran between the long request's yield and its resume
            self.assertLess(yield_at[0], short_bgen[0])
            self.assertLess(short_bgen[0], long_bgen[1])
            self.assertEqual(eng.waiting, 0)
            self.assertIsNone(eng.ctl_holder)
            self.assertFalse(eng.slot_busy[0])
            self.assertFalse(eng.slot_busy[1])
            self.assertFalse(eng.ctl.locked() if hasattr(eng.ctl, "locked") else False)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class TestPrefillGuardAndReservation(unittest.TestCase):
    def _env(self):
        return {k: os.environ.get(k) for k in (
            "STRATA_CTL_PREEMPT", "STRATA_CTL_PREEMPT_MIN_PROMPT",
            "STRATA_CTL_PREEMPT_MAX_WAITER", "STRATA_CTL_PREEMPT_MAX_YIELDS")}

    def _set_env(self):
        os.environ.update({
            "STRATA_CTL_PREEMPT": "1",
            "STRATA_CTL_PREEMPT_MIN_PROMPT": "4096",
            "STRATA_CTL_PREEMPT_MAX_WAITER": "4096",
            "STRATA_CTL_PREEMPT_MAX_YIELDS": "4",
        })

    @staticmethod
    def _restore_env(old):
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_prefill_chunk_from_args(self):
        self.assertEqual(_prefill_chunk_from_args(["--prefill", "6144"]), 6144)
        self.assertEqual(_prefill_chunk_from_args(["--prefill", "auto"]), 8192)
        self.assertEqual(_prefill_chunk_from_args(["--prefill", "auto:16384"]), 16384)
        self.assertEqual(_prefill_chunk_from_args(["--prefill", "auto"], {"STRATA_PREFILL_AUTO_MAX": "32768"}), 32768)
        self.assertEqual(_prefill_chunk_from_args([]), 0)

    def test_min_remaining_follows_prefill_chunk(self):
        """A prompt that ends within two --prefill chunks cannot yield: no BYIELD, no slot reservation."""
        old = self._env()
        self._set_env()
        try:
            pe = _ProtocolEngine()
            pe.solo = True
            pe.auto_finish_solo = 0.45
            pe.eng.prefill_chunk = 6144
            pe.eng.slot_busy = [False, False, False, False]
            pe.eng.slot_info = [None, None, None, None]
            eng = pe.eng
            out_a, out_b, errs = [], [], []

            def run(ids, max_new, out):
                try:
                    out.extend(t for t in eng.generate(ids, max_new, {}, threading.Event()) if t is not None)
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            # 5000 tokens is >= STRATA_CTL_PREEMPT_MIN_PROMPT (4096) but <= 2*6144: engine would reject.
            ta = threading.Thread(target=run, args=([1, 2, 3, 4] * 1250, 4, out_a), daemon=True)
            ta.start()
            self.assertTrue(pe.long_bgen.wait(timeout=3.0))
            tb = threading.Thread(target=run, args=([7] * 80, 2, out_b), daemon=True)
            tb.start()
            ta.join(timeout=4.0)
            tb.join(timeout=4.0)
            self.assertFalse(ta.is_alive(), "long solo request did not finish")
            self.assertFalse(tb.is_alive(), "short request did not finish")
            self.assertEqual(errs, [])
            self.assertEqual(out_b, [999])
            with pe.sent_lock:
                sent = list(pe.sent)
            self.assertFalse(any(s.startswith("BYIELD ") for s in sent), sent)
            self.assertFalse(any(eng.slot_busy))
        finally:
            self._restore_env(old)

    def test_reserve_solo_slot_checks_kv_budget(self):
        """A reserved solo BYIELD slot must pass _kv_budget_allows_locked (own ticket excluded)."""
        old = self._env()
        self._set_env()
        try:
            pe = _ProtocolEngine()
            pe.solo = True
            pe.auto_finish_solo = 0.55
            pe.eng.kv_budget_tokens = 5100
            pe.eng.kv_cow_enabled = True
            pe.eng.slot_busy = [False, False, False, False]
            pe.eng.slot_info = [None, None, None, None]
            eng = pe.eng
            out_a, out_b, errs = [], [], []

            def run(ids, max_new, out):
                try:
                    out.extend(t for t in eng.generate(ids, max_new, {}, threading.Event()) if t is not None)
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            # A (5000) has a ticket; B (80) fits: 5000 + 1.05*80 = 5084 <= 5100, so B waits for ctl.
            # Reserving A's slot would need 80 + 1.05*5000 = 5330 > 5100, so it must be refused.
            ta = threading.Thread(target=run, args=([1, 2, 3, 4] * 1250, 4, out_a), daemon=True)
            ta.start()
            self.assertTrue(pe.long_bgen.wait(timeout=3.0))
            tb = threading.Thread(target=run, args=([7] * 80, 2, out_b), daemon=True)
            tb.start()
            ta.join(timeout=4.0)
            tb.join(timeout=4.0)
            self.assertFalse(ta.is_alive(), "long solo request did not finish")
            self.assertFalse(tb.is_alive(), "short request did not finish")
            self.assertEqual(errs, [])
            with pe.sent_lock:
                sent = list(pe.sent)
            self.assertFalse(any(s.startswith("BYIELD ") for s in sent), sent)
            self.assertFalse(any(eng.slot_busy))
        finally:
            self._restore_env(old)

    def test_solo_byield_token_wins_releases_reserved_slot(self):
        """If a token arrives after BYIELD, the reserved slot is freed before solo ends/promotes."""
        old = self._env()
        self._set_env()
        try:
            pe = _ProtocolEngine()
            pe.solo = True
            pe.byield_token_wins = True
            pe.eng.slot_busy = [False, False, False, False]
            pe.eng.slot_info = [None, None, None, None]
            pe.eng.kv_budget_tokens = 0
            eng = pe.eng
            out_a, out_b, errs = [], [], []

            def run(ids, max_new, out):
                try:
                    out.extend(t for t in eng.generate(ids, max_new, {}, threading.Event()) if t is not None)
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            ta = threading.Thread(target=run, args=([1, 2, 3, 4] * 1250, 4, out_a), daemon=True)
            ta.start()
            self.assertTrue(pe.long_bgen.wait(timeout=3.0))
            tb = threading.Thread(target=run, args=([7] * 80, 2, out_b), daemon=True)
            tb.start()
            self.assertTrue(pe.token_sent.wait(timeout=3.0), "BYIELD was never sent")
            # Wait past the token line but before the delayed DONE: old code kept slot_busy[0] True.
            deadline = time.monotonic() + 1.0
            while any(eng.slot_busy) and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertFalse(any(eng.slot_busy), f"reserved slot leaked while solo still running: {eng.slot_busy}")
            ta.join(timeout=5.0)
            tb.join(timeout=5.0)
            self.assertFalse(ta.is_alive(), "long request did not finish")
            self.assertFalse(tb.is_alive(), "short request did not finish")
            self.assertEqual(errs, [])
            self.assertIn(123, out_a)
            with pe.sent_lock:
                sent = list(pe.sent)
            self.assertTrue(any(s.startswith("BYIELD ") for s in sent), sent)
            self.assertFalse(any(eng.slot_busy))
        finally:
            self._restore_env(old)


if __name__ == "__main__":
    unittest.main(verbosity=2)
