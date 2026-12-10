#!/usr/bin/env bash
# Install an isolated CUDA build of ONNX Runtime into .ort-gpu/.
#
# The host has the CUDA 12.4 toolkit but no cuDNN, so the CUDA user-space wheels
# are installed next to ORT.  run.sh prepends .ort-gpu to PYTHONPATH and its
# nvidia/*/lib directories to LD_LIBRARY_PATH; if anything is missing, ORT falls
# back to CPUExecutionProvider automatically.
set -euo pipefail
cd "$(dirname "$0")/.."

PIP="${PIP:-$PWD/.venv/bin/pip}"
"$PIP" install --target "$PWD/.ort-gpu" --no-cache-dir \
  -i "${PIP_INDEX:-https://mirrors.aliyun.com/pypi/simple}" \
  onnxruntime-gpu==1.23.2 \
  nvidia-cudnn-cu12 \
  nvidia-cublas-cu12 \
  nvidia-cuda-runtime-cu12 \
  nvidia-cuda-nvrtc-cu12

echo "installed into $PWD/.ort-gpu"