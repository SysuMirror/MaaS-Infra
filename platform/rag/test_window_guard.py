#!/usr/bin/env python3
"""Unit tests for rag (window_guard, chunking, context_engine)."""
import json
import sys
import threading
import unittest

if "/home/cloud" not in sys.path:
    sys.path.insert(0, "/home/cloud")
if "/home/cloud/platform" not in sys.path: sys.path.insert(1, "/home/cloud/platform")

from rag import window_guard as wg
from rag import chunking as ch
from rag import context_engine as ce


BASE_CFG = {
    "upstream": "http://127.0.0.1:8093",
    "max_context": 262144,
    "ctx_slack": 8,
    "gen_reserve_default": 8192,
    "gen_reserve_max": 32768,
    "recent_window_tokens": 65536,
    "memory_min_tokens": 4096,
    "chunk_tokens": 768,
    "chunk_overlap_tokens": 128,
    "structure_chunking": True,
    "context_expand_ratio": 0.25,
    "block_drift_rebuild": True,
    "block_relevance_min": 0.30,
    "block_check_docs": 128,
    "block_check_chars": 600,
    "chars_per_token": 2.5,
    "tok_per_char_cjk": 1.05,
    "tok_per_char_digit": 1.05,
    "tok_per_char_other": 0.70,
    "msg_overhead_tokens": 8,
    "image_tokens": 1024,
    "clamp_margin_tokens": 512,
    "clamp_margin_div": 64,
    "thinking_budget_guard": True,
    "thinking_budget_max": 16384,
    "answer_reserve_tokens": 4096,
    "answer_reserve_div": 3,
    "count_timeout_s": 5,
    "assembly_ttl_s": 10800,
    "rerank_cache_ttl_s": 10800,
    "session_ttl_s": 86400,
    "max_sessions": 8,
    "retrieve_candidates": 200,
    "rerank_candidates": 50,
    "mmr_lambda": 0.7,
    "score_w_rerank": 0.55,
    "score_w_recency": 0.30,
    "score_w_role": 0.15,
    "embed_url": "http://127.0.0.1:9/v1/embeddings",
    "embed_model": "bge-m3",
    "embed_timeout_s": 5,
    "embed_batch": 16,
    "rerank_url": "http://127.0.0.1:9/v1/rerank",
    "rerank_timeout_s": 5,
}


class TestWindowGuard(unittest.TestCase):
    def test_text_tokens_upper_and_images(self):
        self.assertEqual(wg.text_tokens_upper("", BASE_CFG), 0)
        self.assertGreaterEqual(wg.text_tokens_upper("汉" * 1000, BASE_CFG), 1000)
        self.assertGreaterEqual(wg.text_tokens_upper("0123456789" * 100, BASE_CFG), 1000)
        msgs = [
            {"role": "user", "content": [
                {"type": "image", "source": {"data": "abc"}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
                {"type": "text", "text": "describe"},
            ]}
        ]
        self.assertEqual(wg.count_image_blocks(msgs), 2)
        self.assertEqual(wg.image_allowance(msgs, BASE_CFG), 2048)
        est = wg.est_prompt_tokens(msgs, BASE_CFG)
        self.assertGreater(est, 2048)

    def test_lane_window_fallback_and_override(self):
        lock = threading.Lock()
        cache = {
            "http://127.0.0.1:8091": {"health": {"max_context": 1048576}},
            "http://127.0.0.1:8092": {"status": {"context": {"max_positions": 131072}}},
        }
        self.assertEqual(wg.lane_window("http://127.0.0.1:8091", BASE_CFG, cache, lock), 1048576)
        self.assertEqual(wg.lane_window("http://127.0.0.1:8092", BASE_CFG, cache, lock), 131072)
        self.assertEqual(wg.lane_window("http://127.0.0.1:8099", BASE_CFG, cache, lock), 262144)

    def test_clamp_max_tokens(self):
        req = {"max_tokens": 32000}
        out, clamped = wg.clamp_max_tokens(req, 231775, BASE_CFG)
        self.assertTrue(clamped)
        self.assertLess(out["max_tokens"], 32000)
        self.assertLessEqual(231775 + out["max_tokens"] + 8 + wg.count_margin(231775, BASE_CFG), 262144)

        out2, clamped2 = wg.clamp_max_tokens({"max_completion_tokens": 40000}, 240000, BASE_CFG)
        self.assertTrue(clamped2)
        self.assertNotIn("max_completion_tokens", out2)

        out3, clamped3 = wg.clamp_max_tokens({"max_tokens": 1000}, 1000, BASE_CFG)
        self.assertFalse(clamped3)
        self.assertEqual(out3["max_tokens"], 1000)

    def test_thinking_guard_and_sampling_and_refit(self):
        out, inj = wg.thinking_guard({"max_tokens": 2112}, BASE_CFG)
        self.assertTrue(inj)
        self.assertEqual(out["reasoning_budget_tokens"], 1408)

        out_cap, inj_cap = wg.thinking_guard({"max_tokens": 32000}, BASE_CFG)
        self.assertTrue(inj_cap)
        self.assertEqual(out_cap["reasoning_budget_tokens"], 16384)

        out_explicit, inj_exp = wg.thinking_guard({"max_tokens": 2048, "reasoning_budget_tokens": 900}, BASE_CFG)
        self.assertFalse(inj_exp)
        self.assertEqual(out_explicit["reasoning_budget_tokens"], 900)

        off_cfg = dict(BASE_CFG, thinking_budget_guard=False)
        _, inj_off = wg.thinking_guard({"max_tokens": 2112}, off_cfg)
        self.assertFalse(inj_off)

        s = wg.qwen_thinking_sampling({"messages": []})
        self.assertEqual((s["temperature"], s["top_p"], s["top_k"]), (0.6, 0.95, 20))
        s_off = wg.qwen_thinking_sampling({"chat_template_kwargs": {"enable_thinking": False}})
        self.assertNotIn("temperature", s_off)

        refit = wg.refit_thinking_budget({"max_tokens": 300, "reasoning_budget_tokens": 1408}, BASE_CFG)
        self.assertEqual(refit["reasoning_budget_tokens"], 200)
        refit_drop = wg.refit_thinking_budget({"max_tokens": 64, "reasoning_budget_tokens": 1408}, BASE_CFG)
        self.assertNotIn("reasoning_budget_tokens", refit_drop)

    def test_overfit_helpers(self):
        msg = "prompt (231775 tokens) + max tokens (32000) exceeds the context (262144); at most 30361 here"
        payload = json.dumps({"error": {"message": msg}}).encode()
        self.assertEqual(wg.overfit_room(payload), 30361)
        info = wg.overfit_info(payload)
        self.assertEqual(info, {"prompt": 231775, "window": 262144, "room": 30361})
        err = wg.overfit_error(info, BASE_CFG)
        self.assertEqual(err["error"]["max_output_tokens"], 30361)

        patched = wg.patch_max_tokens(json.dumps({"max_tokens": 32000}).encode(), 30361)
        self.assertEqual(json.loads(patched)["max_tokens"], 30361)
        self.assertIsNone(wg.patch_max_tokens(json.dumps({"max_tokens": 100}).encode(), 30361))

    def test_token_counter_caches_calls(self):
        calls = []

        def fake_http(url, payload, timeout, headers=None):
            calls.append((url, headers))
            return {"input_tokens": 1234}

        tc = wg.TokenCounter(lambda: BASE_CFG, lambda: "secret", http_json_fn=fake_http)
        msgs = [{"role": "user", "content": "hi"}]
        self.assertEqual(tc.count_tokens(msgs, dialect="openai"), 1234)
        self.assertEqual(tc.count_tokens(msgs, dialect="openai"), 1234)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][0].endswith("/v1/chat/completions/count_tokens"))
        self.assertEqual(calls[0][1]["x-api-key"], "secret")

    def test_chunking_and_context_engine_rerank_mode(self):
        cfg = dict(BASE_CFG, retrieve_mode="rerank", recent_window_tokens=100, chunk_tokens=128)
        counters = {
            "degraded": 0, "rerank_calls": 0, "rerank_cache_hits": 0,
            "assembly_reused": 0, "assembly_rebuilt": 0, "block_rebuilds": 0,
            "embeds_queued": 0, "embeds_done": 0, "embed_errors": 0,
        }

        def fake_http(url, payload, timeout, headers=None):
            docs = payload["documents"]
            return {"results": [
                {"index": i, "relevance_score": 0.95 if "TITAN-4400" in d else 0.05}
                for i, d in enumerate(docs)
            ]}

        eng = ce.ContextEngine(
            get_cfg=lambda: cfg,
            counters=counters,
            count_tokens_fn=lambda *a, **kw: 1000,
            http_json_fn=fake_http,
        )
        msgs = [
            {"role": "system", "content": "Always answer concisely."},
            {"role": "user", "content": "Store code TITAN-4400 for deployment."},
            {"role": "assistant", "content": "Stored TITAN-4400."},
            {"role": "user", "content": "Filler " * 200},
            {"role": "assistant", "content": "Ack " * 200},
            {"role": "user", "content": "What was the code TITAN-4400?"},
        ]
        sess = eng.get_session("s1")
        sess.ingest(msgs)
        new_body, info = eng.assemble(sess, {"model": "strata", "messages": msgs, "max_tokens": 64}, msgs, 999999)
        self.assertEqual(new_body["messages"][0]["role"], "system")
        self.assertGreater(info["memory_tokens"], 0)
        self.assertIn("TITAN-4400", json.dumps(new_body["messages"]))
        self.assertEqual(counters["rerank_calls"], 1)


if __name__ == "__main__":
    unittest.main()
