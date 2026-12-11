#!/bin/bash
# Restore the Qwen4-35B IQ3_XXS inference lane on :8093 after a pod/host reboot.
# The lane is NOT a supervisord program (platform-maintained conf), so run this manually post-reboot.
# Public gateway (rag-proxy) stays STOPPED until benchmarks are signed off — this starts ONLY the engine.
# Driver 580.196.07 + CUDA 12.4: compatible, no rebuild needed (minor 580-branch update).
set -e
PROFILE="${1:-/home/cloud/deploy/engines/profiles/qwen4-iq3-2gpu/strata.json}"
cd /home/cloud/maas/llm/runtime
export CUDA_MPS_PIPE_DIRECTORY=/tmp/no-mps
export CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "starting Qwen4 lane on :8093 with $PROFILE"
exec /home/cloud/maas/llm/runtime/.venv/bin/python3 serve/server.py --engine strata --config "$PROFILE" --port 8093