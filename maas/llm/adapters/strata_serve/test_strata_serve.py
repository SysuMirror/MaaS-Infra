"""Unit tests for modular maas/llm/adapters/strata_serve/ package + batched TB/TT IPC frames."""
from __future__ import annotations

import io
import queue
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
for p in (str(ROOT), str(ROOT / "maas" / "llm" / "runtime"), str(ROOT / "maas" / "llm" / "runtime" / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from maas.llm.adapters.strata_serve import (
    ByteTokenizer,
    Detokenizer,
    MockEngine,
    StrataEngine,
    _CtlPriorityLock,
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



    def test_kv_budget_admission_backpressure(self):
        budget = StrataEngine._compute_kv_budget_tokens({
            "STRATA_KV_PAGED_HOST": "1",
            "STRATA_KV_POOL_BLOCKS": "8000000",
        })
        self.assertEqual(budget, 2880000)

        eng = object.__new__(StrataEngine)
        eng.kv_budget_tokens = budget
        eng.slot_busy = [False] * 8
        eng.slot_info = [None] * 8
        eng.ctl_holder = None
        eng._kv_reserved = {}

        # Idle allows single 1M prompt
        self.assertTrue(eng._kv_budget_allows_locked(1048576))
        # Atomic reservation prevents simultaneous 2x 980K race even before slot_busy is set
        eng._kv_reserved[1] = 980000
        self.assertFalse(eng._kv_budget_allows_locked(980000))
        self.assertTrue(eng._kv_budget_allows_locked(65536))
        # Own ticket exclusion lets reserved request enter a batch slot cleanly
        self.assertTrue(eng._kv_budget_allows_locked(980000, exclude_ticket=1))
        eng._kv_reserved.clear()

        eng.slot_busy[0] = True
        eng.slot_info[0] = {"prompt_tokens": 1000000, "generated": 64}
        self.assertTrue(eng._kv_budget_allows_locked(65536))
        self.assertFalse(eng._kv_budget_allows_locked(1000000))
        eng.slot_busy[1] = True
        eng.slot_info[1] = {"prompt_tokens": 512000, "generated": 0}
        self.assertTrue(eng._kv_budget_allows_locked(512000))
        self.assertFalse(eng._kv_budget_allows_locked(700000))
        eng.slot_busy[0] = False
        eng.slot_info[0] = None
        self.assertTrue(eng._kv_budget_allows_locked(1000000))


    def test_kv_budget_multithreaded_queue_and_short_bypass(self):
        import threading, queue, time

        eng = object.__new__(StrataEngine)
        eng.epoch = 1
        eng.batch = 4
        eng.max_context = 1048576
        eng.slot_order = [0, 1, 2, 3]
        eng.slot_q = [queue.Queue() for _ in range(4)]
        eng.slot_busy = [False] * 4
        eng.slot_info = [None] * 4
        eng.slot_mtp = [None] * 4
        eng.slot_retry_after = {}
        eng.slot_cv = threading.Condition()
        eng.ctl_holder = None
        eng._req_seq = 0
        eng.waiting = 0
        eng.ctl = threading.Lock()
        eng.wlock = threading.Lock()
        eng.lines = queue.Queue()
        eng.eos_ids = {151645}
        eng.can_stop = True
        eng.last = {}
        eng.progress = None
        eng.prefill_tok_s_mean = None
        eng.kv_queued = 0
        eng.kv_budget_tokens = 2880000
        eng._kv_reserved = {}
        eng._kv_ticket_seq = 0
        eng._ctl_mode = "none"
        eng._ctl_result = None

        req_a_in_slot = threading.Event()
        release_req_a = threading.Event()
        short_done = threading.Event()

        def fake_send(line, epoch=None):
            if line.startswith("GEN "):
                # Force promotion path or direct solo? Simulate immediate DONE only for short,
                # or simulate slot admission via BGEN when slot 0 is already busy!
                eng.lines.put("T 42\n")
                eng.lines.put("DONE 1 16 1.0 1.0 stop 0 0 0\n")
            elif line.startswith("BGEN "):
                slot = int(line.split()[1])
                eng.lines.put(f"DONE 0 100 1.0 0.0 stop 0 0 0\n")
                eng.lines.put(f"BADM {slot} 1\n")
                if slot == 0 and not req_a_in_slot.is_set():
                    req_a_in_slot.set()
                    def finish_a():
                        release_req_a.wait(timeout=5.0)
                        eng.slot_q[slot].put(f"BT {slot} 101\n")
                        eng.slot_q[slot].put(f"BDONE {slot} 1 stop 5.0\n")
                    threading.Thread(target=finish_a, daemon=True).start()
                else:
                    eng.slot_q[slot].put(f"BT {slot} 202\n")
                    eng.slot_q[slot].put(f"BDONE {slot} 1 stop 1.0\n")

        eng._send = fake_send

        # Occupy slot 1 with a tiny active request so Req A takes BGEN path into slot 0
        eng.slot_busy[1] = True
        eng.slot_info[1] = {"prompt_tokens": 100, "generated": 0}

        res = {}
        def run_req(name, n_tok):
            out = [t for t in eng.generate_batched([1] * n_tok, 4, {}, threading.Event()) if t is not None]
            res[name] = out

        # Start Req A (980K)
        tA = threading.Thread(target=run_req, args=("A", 980000))
        tA.start()
        self.assertTrue(req_a_in_slot.wait(timeout=3.0))

        # Start Req B (980K) -> MUST queue in kv_queued (980K + 100 + 2*980K = 2.94M > 2.88M)
        tB = threading.Thread(target=run_req, args=("B", 980000))
        tB.start()
        deadline = time.monotonic() + 3.0
        while eng.kv_queued < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(eng.kv_queued, 1)

        # Start Short Req C (32 tok) while B is queued -> MUST bypass B and finish immediately!
        tC = threading.Thread(target=run_req, args=("C", 32))
        tC.start()
        tC.join(timeout=3.0)
        self.assertFalse(tC.is_alive(), "Short request failed to bypass queued 1M request!")
        self.assertEqual(res.get("C"), [202])
        self.assertEqual(eng.kv_queued, 1, "Req B should still be queued while A is active")

        # Release Req A -> Req B wakes immediately and finishes
        release_req_a.set()
        tA.join(timeout=3.0)
        tB.join(timeout=3.0)
        self.assertFalse(tA.is_alive())
        self.assertFalse(tB.is_alive())
        self.assertEqual(res.get("A"), [101])
        self.assertEqual(res.get("B"), [202])
        self.assertEqual(eng.kv_queued, 0)
        self.assertEqual(eng._kv_reserved, {})

    def test_ctl_priority_sjf_and_anti_starvation(self):
        import threading, time

        lock = _CtlPriorityLock(aging_tok_s=100000.0)
        self.assertTrue(lock.acquire(timeout=1.0, prompt_tokens=10))

        order: list[str] = []
        started = threading.Event()
        w1_ready = threading.Event()
        w2_ready = threading.Event()

        def waiter(name: str, ptok: int, ready_ev: threading.Event):
            ready_ev.set()
            ok = lock.acquire(timeout=3.0, prompt_tokens=ptok)
            self.assertTrue(ok)
            order.append(name)
            lock.release()

        t_big = threading.Thread(target=waiter, args=("big_980k", 980000, w1_ready))
        t_big.start()
        w1_ready.wait(timeout=1.0)
        time.sleep(0.05)  # ensure big_980k is queued first

        t_small = threading.Thread(target=waiter, args=("small_48", 48, w2_ready))
        t_small.start()
        w2_ready.wait(timeout=1.0)
        time.sleep(0.05)  # ensure small_48 is also queued

        lock.release()
        t_big.join(timeout=3.0)
        t_small.join(timeout=3.0)
        self.assertEqual(order, ["small_48", "big_980k"], "Short prompt must jump ahead of queued 980K prompt")

        # Anti-starvation: an aged 50K request (waited 0.6s * 100K/s = -60K -> score -10K) beats brand-new 100-tok request
        lock2 = _CtlPriorityLock(aging_tok_s=100000.0)
        self.assertTrue(lock2.acquire(timeout=1.0, prompt_tokens=10))
        order2: list[str] = []
        r1 = threading.Event()
        r2 = threading.Event()

        def waiter2(name: str, ptok: int, ready_ev: threading.Event):
            ready_ev.set()
            ok = lock2.acquire(timeout=3.0, prompt_tokens=ptok)
            self.assertTrue(ok)
            order2.append(name)
            lock2.release()

        t_aged = threading.Thread(target=waiter2, args=("aged_50k", 50000, r1))
        t_aged.start()
        r1.wait(timeout=1.0)
        time.sleep(0.65)  # ages by 65,000 -> score -15,000 < 100

        t_fresh = threading.Thread(target=waiter2, args=("fresh_100", 100, r2))
        t_fresh.start()
        r2.wait(timeout=1.0)
        time.sleep(0.05)

        lock2.release()
        t_aged.join(timeout=3.0)
        t_fresh.join(timeout=3.0)
        self.assertEqual(order2, ["aged_50k", "fresh_100"], "Aged long prompt must not starve")


    def test_kv_budget_cow_allows_two_1m_and_queues_third(self):
        from maas.llm.adapters.strata_serve.engine_ipc import StrataEngine
        fake = StrataEngine.__new__(StrataEngine)
        fake.kv_budget_tokens = 2_880_000
        fake.kv_cow_enabled = True
        fake.slot_busy = [True, False, False, False]
        fake.slot_info = [{"prompt_tokens": 980_000, "generated": 0}, None, None, None]
        fake._kv_reserved = {}
        # With CoW ON (1.05x transient peak): 980K + 1.05*980K = 2.009M <= 2.88M -> ALLOWED!
        self.assertTrue(StrataEngine._kv_budget_allows_locked(fake, 980_000))
        # Add 2nd active 980K slot -> 3rd 980K (1.96M + 1.029M = 2.989M > 2.88M) -> QUEUED!
        fake.slot_busy[1] = True
        fake.slot_info[1] = {"prompt_tokens": 980_000, "generated": 0}
        self.assertFalse(StrataEngine._kv_budget_allows_locked(fake, 980_000))
        # With CoW OFF (2.0x transient peak): 2nd 980K -> QUEUED!
        fake.kv_cow_enabled = False
        fake.slot_busy[1] = False
        fake.slot_info[1] = None
        self.assertFalse(StrataEngine._kv_budget_allows_locked(fake, 980_000))



    def test_thread_local_done_stats_isolation(self):
        import threading
        from maas.llm.adapters.strata_serve.engine_ipc import StrataEngine
        eng = StrataEngine.__new__(StrataEngine)
        eng.last = {}
        eng._tls = threading.local()
        results = {}
        bar = threading.Barrier(2)
        def worker(name, gen, ptok, reused):
            eng.clear_thread_last()
            eng._parse_done(f"DONE {gen} {ptok} 10.0 20.0 stop 1 2 {reused}")
            bar.wait(timeout=2.0)
            results[name] = dict(eng.last_for_current_thread() or {})
        t1 = threading.Thread(target=worker, args=("A", 100, 3494, 3000))
        t2 = threading.Thread(target=worker, args=("B", 815, 5179, 5161))
        t1.start(); t2.start(); t1.join(); t2.join()
        self.assertEqual(results["A"]["generated"], 100)
        self.assertEqual(results["A"]["reused"], 3000)
        self.assertEqual(results["B"]["generated"], 815)
        self.assertEqual(results["B"]["reused"], 5161)



    def test_env_truthy_btrace_zero_is_false(self):
        import os
        from maas.llm.adapters.strata_serve.env_helpers import _env_truthy
        orig = os.environ.get("STRATA_TEST_TRUTHY_FLAG")
        try:
            for false_v in ("", "0", "false", "False", "no", "off"):
                os.environ["STRATA_TEST_TRUTHY_FLAG"] = false_v
                self.assertFalse(_env_truthy("STRATA_TEST_TRUTHY_FLAG"), f"Expected False for {false_v!r}")
            for true_v in ("1", "true", "yes", "2"):
                os.environ["STRATA_TEST_TRUTHY_FLAG"] = true_v
                self.assertTrue(_env_truthy("STRATA_TEST_TRUTHY_FLAG"), f"Expected True for {true_v!r}")
        finally:
            if orig is None:
                os.environ.pop("STRATA_TEST_TRUTHY_FLAG", None)
            else:
                os.environ["STRATA_TEST_TRUTHY_FLAG"] = orig

    def test_pick_slot_balances_groups_and_isolates_long_context(self):
        import time
        eng = StrataEngine.__new__(StrataEngine)
        eng.batch = 8
        eng.batch_groups = 4
        eng.group_size = 2
        eng.slot_order = [g * 2 + t for t in range(2) for g in range(4)]  # [0,2,4,6,1,3,5,7]
        eng.slot_busy = [False] * 8
        eng.slot_info = [None] * 8
        eng.slot_retry_after = {}
        now = time.monotonic()

        # First 4 arrivals spread across all 4 groups (0, 2, 4, 6)
        picked = []
        for i in range(4):
            s = eng._pick_slot_locked(set(), now)
            picked.append(s)
            eng.slot_busy[s] = True
            eng.slot_info[s] = {"prompt_tokens": 100000 if i == 0 else 500, "generated": 0}
        self.assertEqual(picked, [0, 2, 4, 6])

        # 5th arrival avoids Group 0 (which holds 100K tokens!) and picks lighter Group 1 (slot 3)
        s5 = eng._pick_slot_locked(set(), now)
        self.assertEqual(s5, 3)


if __name__ == "__main__":
    unittest.main()
