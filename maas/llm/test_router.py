#!/usr/bin/env python3
"""Unit tests for maas.llm.router."""
import io
import json
import sys
import time
import unittest

if "/home/cloud" not in sys.path:
    sys.path.insert(0, "/home/cloud")

from maas.llm.router import LLMRouter, split_reasoning_content, stream_xiaoqiu_reasoning


class _FakeResp:
    def __init__(self, chunks: list[bytes], status: int = 200):
        self.status = status
        self.headers = {"Content-Type": "text/event-stream"}
        self._chunks = list(chunks)

    def read1(self, n: int) -> bytes:
        return self._chunks.pop(0) if self._chunks else b""


class _FakeHandler:
    def __init__(self):
        self.status = None
        self.headers = {}
        self.wfile = io.BytesIO()

    def send_response(self, code):
        self.status = code

    def send_header(self, k, v):
        self.headers[k] = v

    def end_headers(self):
        pass


class TestLLMRouter(unittest.TestCase):
    FAST = "http://127.0.0.1:8091"
    SLOW = "http://127.0.0.1:8092"
    VLLM = "http://127.0.0.1:8099"

    def _make_router(self, cfg_over=None, alive_set=None):
        cfg = {
            "upstream": self.SLOW,
            "upstreams": [self.FAST, self.SLOW],
            "model_routes": {
                "qwen3.8-flash-fast": self.FAST,
                "qwen3.8-flash": self.SLOW,
                "strata-a": self.FAST,
                "vllm-qwen": self.VLLM,
            },
            "backends": {
                "vllm": {
                    "kind": "vllm",
                    "base_url": self.VLLM,
                    "models": ["vllm-qwen"],
                }
            },
        }
        if cfg_over:
            cfg.update(cfg_over)
        alive = set(alive_set) if alive_set is not None else {self.FAST, self.SLOW, self.VLLM}
        router = LLMRouter(
            get_cfg=lambda: cfg,
            upstream_alive_fn=lambda u, **kw: u in alive,
            now_gmtime_fn=lambda: time.struct_time((2026, 12, 10, 2, 0, 0, 3, 344, 0)),  # 10:00 CST
        )
        return router, cfg, alive

    def _feed(self, router: LLMRouter, url: str, queued=0, state="idle", in_flight=0, cap=4, loaded=True, auto_load=False):
        with router.lane_lock:
            router.lane_cache[url] = {
                "ts": time.time(),
                "status": {
                    "loaded": loaded,
                    "auto_load": auto_load,
                    "live": {"state": state, "queued": queued},
                    "concurrency": {"serving": cap, "requested": cap},
                    "activity": {"in_flight": in_flight},
                },
            }

    def test_sticky_least_load_and_failover(self):
        router, _, alive = self._make_router()
        self._feed(router, self.FAST, queued=0, state="idle")
        self._feed(router, self.SLOW, queued=4, state="generating")
        first = router.pick_upstream("sess-1")
        self.assertEqual(first, self.FAST)

        # Sticky keeps lane even if load reverses
        self._feed(router, self.FAST, queued=8, state="generating")
        self._feed(router, self.SLOW, queued=0, state="idle")
        self.assertEqual(router.pick_upstream("sess-1"), self.FAST)

        # Reloading lane (loaded=False, auto_load=False) triggers re-selection & failover
        self._feed(router, self.FAST, loaded=False, auto_load=False)
        self.assertFalse(router.lane_ready(self.FAST))
        self.assertEqual(router.pick_upstream("sess-1"), self.SLOW)
        self.assertEqual(router.failover_upstream(self.FAST), self.SLOW)

        # auto_load=True with loaded=False is treated as ready
        self._feed(router, self.FAST, loaded=False, auto_load=True)
        self.assertTrue(router.lane_ready(self.FAST))

        # Dead lane failover
        alive.discard(self.FAST)
        self.assertEqual(router.route_upstream("strata-a", "k"), self.SLOW)

    def test_dual_lane_scheduler_and_vllm_bypass(self):
        router, _, _ = self._make_router({
            "lane_scheduler": {
                "enabled": True,
                "fast_models": ["qwen3.8-flash-fast"],
                "pinned_models": ["strata-a"],
                "reserve_by_hour": {"10": 2},
                "spread_when_idle": True,
            }
        })
        # Non-strata backend bypasses lane scheduler
        self.assertEqual(router.route_upstream("vllm-qwen", "k"), self.VLLM)

        # Pinned model stays pinned even when fast is busier
        self._feed(router, self.FAST, in_flight=3, cap=4)
        self._feed(router, self.SLOW, in_flight=0, cap=4)
        self.assertEqual(router.route_upstream("strata-a", "k"), self.FAST)

        # Fast model goes to less loaded lane
        self.assertEqual(router.route_upstream("qwen3.8-flash-fast", "k"), self.SLOW)

        # Normal model spreads when fast=0 and slow>=1 and under (cap-reserve=2)
        self._feed(router, self.FAST, in_flight=0, cap=4)
        self._feed(router, self.SLOW, in_flight=1, cap=4)
        self.assertEqual(router.route_upstream("qwen3.8-flash", "k"), self.FAST)

        # Normal model spills only if fast < cap - reserve (2)
        self._feed(router, self.FAST, in_flight=2, cap=4)
        self._feed(router, self.SLOW, in_flight=4, cap=4)
        self.assertEqual(router.route_upstream("qwen3.8-flash", "k"), self.SLOW)

    def test_poll_once_populates_cache_and_calls_reap(self):
        reaped = []
        cfg = {"upstream": self.FAST, "upstreams": [self.FAST]}

        def fake_http(url, payload, timeout, headers=None):
            if url.endswith("/v1/status"):
                return {"loaded": True, "model": "qwen4"}
            if url.endswith("/metrics"):
                return {"live": {"state": "idle"}}
            if url.endswith("/health"):
                return {"status": "ok", "max_context": 262144}
            raise RuntimeError("unexpected")

        router = LLMRouter(
            get_cfg=lambda: cfg,
            get_api_key=lambda: "k1",
            http_json_fn=fake_http,
            reap_stale_fn=lambda: reaped.append(1),
        )
        router.poll_once()
        self.assertEqual(len(reaped), 1)
        self.assertEqual(router.lane_cache[self.FAST]["health"]["max_context"], 262144)

    def test_reasoning_split_nonstream_and_stream(self):
        obj = {"choices": [{"message": {"content": "<think>step 1</think>final answer"}}]}
        out = split_reasoning_content(obj)
        self.assertEqual(out["choices"][0]["message"]["reasoning_content"], "step 1")
        self.assertEqual(out["choices"][0]["message"]["content"], "final answer")

        c1 = b'data: {"choices":[{"delta":{"content":"think part"}}]}\n\n'
        c2 = b'data: {"choices":[{"delta":{"content":" end</think>ans part"}}]}\n\n'
        c3 = b'data: [DONE]\n\n'
        h = _FakeHandler()
        captured = []
        stream_xiaoqiu_reasoning(h, _FakeResp([c1, c2, c3]), rec={"id": 1}, capture_fn=lambda r, b: captured.append(b))
        self.assertEqual(h.status, 200)
        self.assertEqual(len(captured), 3)
        body = h.wfile.getvalue().decode("utf-8")
        events = [json.loads(line[5:].strip()) for line in body.splitlines() if line.startswith("data:") and "[DONE]" not in line]
        self.assertEqual(events[0]["choices"][0]["delta"], {"reasoning_content": "think part"})
        self.assertEqual(events[1]["choices"][0]["delta"], {"reasoning_content": " end"})
        self.assertEqual(events[2]["choices"][0]["delta"], {"content": "ans part"})


if __name__ == "__main__":
    unittest.main()
