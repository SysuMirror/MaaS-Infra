#!/usr/bin/env python3
import json
import sys
from pathlib import Path
sys.path.insert(0, "/home/cloud")

from maas.llm.backends.registry import BackendRegistry, BackendSpec
from maas.tts.client import clean_tts_text, resolve_tts_cfg

# 1. Verify backward-compatible load from live rag-proxy/config.json
cfg = json.load(open("/home/cloud/rag-proxy/config.json", encoding="utf-8"))
reg = BackendRegistry.from_gateway_config(cfg)
b = reg.resolve_model("qwen4-35ba3b")
assert b is not None and b.base_url == "http://127.0.0.1:8093" and b.supports_strata_status
b_alias = reg.resolve_model("qwen3.8-flash")
assert b_alias is not None and b_alias.base_url == "http://127.0.0.1:8093"

# 2. Verify extensible vLLM/SGLang registration coexists cleanly
reg.register(BackendSpec(
    name="vllm-gpu2",
    kind="vllm",
    base_url="http://127.0.0.1:8096",
    models=("new-model-day1",),
    status_path=None,
))
b_new = reg.resolve_model("new-model-day1")
assert b_new is not None and b_new.kind == "vllm" and not b_new.supports_strata_status

# 3. Verify TTS module
tcfg = resolve_tts_cfg(cfg)
assert tcfg["local_url"] == "http://127.0.0.1:9882"
assert clean_tts_text("## 标题\n```python\nx=1\n```\n你好[世界](https://a.b)") == "标题 你好世界"

print("ALL MAAS REGISTRY & TTS UNIT TESTS PASSED")
