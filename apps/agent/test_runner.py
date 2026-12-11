"""Unit tests for apps.agent.runner."""
from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

if "/home/cloud" not in sys.path:
    sys.path.insert(0, "/home/cloud")

from apps.agent.runner import AgentRunner, normalize_image_size


class TestAgentRunner(unittest.TestCase):
    def test_image_size_normalization(self):
        self.assertEqual(normalize_image_size("16:9"), "1280x720")
        self.assertEqual(normalize_image_size("1664x936"), "1664x928")
        self.assertEqual(normalize_image_size(""), "1024x1024")

    def test_tool_round_and_disk_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "ws" / "u1"
            ws.mkdir(parents=True)
            calls_seen = []

            def fake_stream(up, body):
                calls_seen.append(body)
                if len(calls_seen) == 1:
                    yield {
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0, "id": "call_1",
                                    "function": {"name": "write_file", "arguments": '{"path":"a.txt","text":"hello"}'},
                                }]
                            },
                            "finish_reason": "tool_calls",
                        }]
                    }
                else:
                    yield {"choices": [{"delta": {"content": "All done!"}, "finish_reason": "stop"}]}

            runner = AgentRunner(
                get_cfg=lambda: {"agent_runs_dir": str(root / "runs")},
                get_api_key=lambda: "k",
                resolve_upstream_fn=lambda m: "http://127.0.0.1:8093",
                ws_dir_fn=lambda u: ws,
                ws_path_fn=lambda u, rel: ws / rel,
                ws_tree_fn=lambda u: [{"path": "a.txt", "dir": False}],
                ws_search_fn=lambda u, q: [],
                ws_image_url_fn=lambda u, n: f"/img/{n}",
                run_code_fn=lambda *a, **kw: {"ok": True},
                job_start_fn=lambda *a, **kw: {"id": "j1"},
                job_status_fn=lambda *a, **kw: {"status": "done"},
                job_stop_fn=lambda *a, **kw: {"ok": True},
                kb_add_fn=lambda *a, **kw: {"id": "d1"},
                kb_search_fn=lambda *a, **kw: {"results": []},
                tool_search_fn=lambda q, n: {"results": []},
                tool_fetch_fn=lambda u, mc: {"text": ""},
                tool_image_search_fn=lambda q, n: {"results": []},
                concurrency_fn=lambda: {"lanes": [], "services": [], "gpus": []},
                spark_key_fn=lambda: "",
                stream_fn=fake_stream,
            )

            rid = runner.start("u1", "c1", "qwen4-35ba3b", [{"role": "user", "content": "write a.txt"}])
            deadline = time.time() + 5
            while time.time() < deadline:
                r = runner.get(rid)
                if r and r["status"] == "done":
                    break
                time.sleep(0.05)
            self.assertEqual(runner.get(rid)["status"], "done")
            self.assertEqual((ws / "a.txt").read_text(), "hello")

            # Simulate gateway restart (drop in-memory map, verify replay from jsonl+meta)
            runner.runs.clear()
            recovered = runner.get(rid)
            self.assertIsNotNone(recovered)
            self.assertEqual(recovered["status"], "done")
            types = [e["type"] for e in runner.events_after(recovered, 0)]
            self.assertIn("tool_call", types)
            self.assertIn("tool_result", types)
            self.assertIn("done", types)


if __name__ == "__main__":
    unittest.main()
