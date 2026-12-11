#!/usr/bin/env bash
# Supervisor entry point for the face service.
# Binds 127.0.0.1 only: the public path is the pod gateway :8080 -> /face/* -> :8095.
set -euo pipefail
cd "$(dirname "$0")"

umask 077
export PYTHONUNBUFFERED=1
export FACE_CONFIG="${FACE_CONFIG:-$PWD/config.json}"

# Bound CPU-side thread pools: several inference workers share one host with the LLM lanes.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
# Do not let a transient mirror lookup happen at runtime; weights are already on disk.
export INSIGHTFACE_HOME="${INSIGHTFACE_HOME:-$PWD/models-root}"

# GPU: borrow card 2 (cards 0/1 are saturated by the LLM inference lanes).
# ORT GPU 1.23.2 + CUDA 12 wheels live in .ort-gpu; the CPU provider stays as fallback.
[ -f /home/cloud/deploy/face-gpu.env ] && . /home/cloud/deploy/face-gpu.env
if [ "${FACE_GPU:-2}" = "cpu" ] || [ "${FACE_GPU:-2}" = "CPU" ]; then
  export CUDA_VISIBLE_DEVICES=""
  export FACE_FORCE_CPU=1
else
  export CUDA_VISIBLE_DEVICES="${FACE_GPU:-2}"
fi
ORT_GPU_DIR="$PWD/.ort-gpu"
if [ -d "$ORT_GPU_DIR" ]; then
  export PYTHONPATH="$ORT_GPU_DIR${PYTHONPATH:+:$PYTHONPATH}"
  export LD_LIBRARY_PATH="$ORT_GPU_DIR/nvidia/cudnn/lib:$ORT_GPU_DIR/nvidia/cublas/lib:$ORT_GPU_DIR/nvidia/cuda_runtime/lib:$ORT_GPU_DIR/nvidia/cuda_nvrtc/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec "$PWD/.venv/bin/python" "$PWD/app.py"