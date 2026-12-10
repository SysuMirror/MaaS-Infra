#!/bin/bash
export PYTHONPATH="/home/cloud:/home/cloud/platform${PYTHONPATH:+:$PYTHONPATH}"
# 提高 fd 软上限后启动网关。
# 2026-11-29：软限 1024 被 508 个在途请求（每请求 2 个 socket）打满，
# accept() 随即 EMFILE → 入口不可用 11.5h。硬限 1048576，这里取 65536。
ulimit -n 65536 || echo "WARN: ulimit -n 65536 failed, current=$(ulimit -n)" >&2
exec /home/cloud/maas/llm/runtime/.venv/bin/python /home/cloud/platform/gateway/runtime/rag_proxy.py \
  --config /home/cloud/platform/gateway/runtime/config.json
