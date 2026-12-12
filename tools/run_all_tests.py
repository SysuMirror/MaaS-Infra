#!/usr/bin/env python3
"""Unified one-command verification gate for the SSE-Strata AI Infra platform.

Runs:
  1. All Python unit tests across rag-proxy/, maas/, infra/, apps/ (20 suites)
  2. Real multi-backend E2E test (live Strata + mock vLLM + face-service on shadow port)
  3. C++ CTest unit suite + `strata --plugins` check in maas/llm/engines/strata/dev
  4. Live gateway/engine/face API contract suite (verify_contract.py 20/20)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PYTHON = "/home/cloud/maas/llm/runtime/.venv/bin/python"
CTEST = "/home/cloud/maas/llm/runtime/.venv/bin/ctest"
ENGINE_BUILD = Path("/home/cloud/maas/llm/engines/strata/build/cuda-compile-q4lite")

PYTHON_UNIT_TESTS = [
    "/home/cloud/platform/gateway/runtime/test_doc_extract.py",
    "/home/cloud/platform/gateway/runtime/test_infer_store.py",
    "/home/cloud/platform/gateway/runtime/test_chunking.py",
    "/home/cloud/platform/gateway/runtime/test_least_load.py",
    "/home/cloud/platform/gateway/runtime/test_inflight.py",
    "/home/cloud/platform/gateway/runtime/test_concurrency.py",
    "/home/cloud/maas/llm/backends/test_registry.py",
    "/home/cloud/maas/llm/test_router.py",
    "/home/cloud/maas/llm/adapters/strata_serve/test_strata_serve.py",
    "/home/cloud/maas/vision/test_vision.py",
    "/home/cloud/platform/monitor/test_monitor.py",
    "/home/cloud/platform/rag/test_window_guard.py",
    "/home/cloud/platform/gateway/test_routes.py",
    "/home/cloud/platform/gateway/test_static_cache.py",
    "/home/cloud/platform/console/test_console.py",
    "/home/cloud/platform/search/test_search.py",
    "/home/cloud/apps/workspace/test_sandbox.py",
    "/home/cloud/apps/workspace/test_files.py",
    "/home/cloud/apps/tools/test_web_tools.py",
    "/home/cloud/apps/kb/test_kb.py",
    "/home/cloud/apps/agent/test_runner.py",
    "/home/cloud/apps/chat/test_chat_store.py",
]

E2E_TESTS = [
    "/home/cloud/maas/llm/backends/test_e2e_multibackend.py",
]


def run_step(label: str, cmd: list[str], extra_env: dict | None = None) -> bool:
    t0 = time.perf_counter()
    env = {**os.environ, **(extra_env or {})}
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, stdin=subprocess.DEVNULL, env=env)
    dt = time.perf_counter() - t0
    if res.returncode == 0:
        print(f"[PASS] {label} ({dt:.2f}s)")
        return True
    print(f"[FAIL] {label} (rc={res.returncode}, {dt:.2f}s)")
    tail = "\n".join(res.stdout.splitlines()[-25:])
    print(tail)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Run full SSE-Strata verification suite")
    ap.add_argument("--skip-e2e", action="store_true", help="Skip multi-backend shadow E2E test")
    ap.add_argument("--skip-cpp", action="store_true", help="Skip C++ CTest & strata --plugins")
    ap.add_argument("--skip-live", action="store_true", help="Skip live verify_contract.py (20/20)")
    args = ap.parse_args()

    ok = True
    print("=== 1. Python Unit Tests (20 suites) ===")
    for t in PYTHON_UNIT_TESTS:
        if not run_step(Path(t).relative_to("/home/cloud").as_posix(), [PYTHON, t]):
            ok = False

    if not args.skip_e2e:
        print("\n=== 2. Multi-Backend E2E Test ===")
        for t in E2E_TESTS:
            if not run_step(Path(t).relative_to("/home/cloud").as_posix(), [PYTHON, t]):
                ok = False

    print("\n=== 2b. Pi Ops Agent Tests ===")
    if not run_step("node platform/console/agent/test_agent.mjs", ["/home/cloud/.local/node22/bin/node", "/home/cloud/platform/console/agent/test_agent.mjs"]):
        ok = False

    if not args.skip_cpp:
        print("\n=== 3. C++ Engine Tests & CLI Introspection ===")
        if not run_step(
            "ctest (17 C++ engine unit tests)",
            [CTEST, "--test-dir", str(ENGINE_BUILD), "-R", "^(ple_residency_test|auto_cache_test|prefix_share_test|plugin_kernel_registry_test|kv_host_pool_lru_test|kv_paged_incremental_test|hybrid_prefix_tree_test|serve_engine_test|cli_parse_plugin_test|qwen35_sampling_test|message_boundary_test|reply_branch_test|split_ring_test|conv_cache_test|adapt_decay_test|draft_kv_plan_test|batch_groups_test)$", "--output-on-failure"],
            extra_env={"CUDA_VISIBLE_DEVICES": "2"},
        ):
            ok = False
        if not run_step("strata --plugins", [str(ENGINE_BUILD / "strata"), "--plugins"]):
            ok = False

    if not args.skip_live:
        print("\n=== 4. Live API Contract Gate (20/20) ===")
        if not run_step("tools/verify_contract.py", [PYTHON, "/home/cloud/tools/verify_contract.py"]):
            ok = False

    print("\n" + ("ALL CHECKS PASSED!" if ok else "SOME CHECKS FAILED!"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
