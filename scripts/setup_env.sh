#!/usr/bin/env bash
# One-click environment bootstrap for rented Linux A100 80GB + 100GB SSD.
# Usage: bash scripts/setup_env.sh [DATA_DISK_ROOT]

set -euo pipefail

DATA_ROOT="${1:-/root/autodl-tmp/omniground_cache}"
mkdir -p "${DATA_ROOT}/hf_cache" "${DATA_ROOT}/pip_cache" "${DATA_ROOT}/tmp"

export HF_HOME="${DATA_ROOT}/hf_cache"
export HUGGINGFACE_HUB_CACHE="${DATA_ROOT}/hf_cache/hub"
export HF_DATASETS_CACHE="${DATA_ROOT}/hf_cache/datasets"
export PIP_CACHE_DIR="${DATA_ROOT}/pip_cache"
export TMPDIR="${DATA_ROOT}/tmp"

echo "[1/4] Redirected caches to ${DATA_ROOT}"
echo "      Add the following lines to ~/.bashrc if you want persistence:"
echo "      export HF_HOME=${HF_HOME}"
echo "      export HF_DATASETS_CACHE=${HF_DATASETS_CACHE}"

echo "[2/4] Installing OmniGround-R1 in editable mode + core dependencies..."
pip install -e ".[dev,data]"

echo "[3/4] Installing A100 (sm_80) training & inference stack..."
pip install --upgrade \
    "transformers>=4.51.0" \
    "accelerate>=1.0.0" \
    "deepspeed>=0.15.0" \
    "vllm>=0.7.3" \
    "qwen-vl-utils>=0.0.10" \
    "wandb>=0.18.0"

echo "[4/4] Installing flash-attn (no-build-isolation for prebuilt sm_80 wheel)..."
pip install flash-attn --no-build-isolation

echo "Running environment diagnostic..."
python scripts/check_env.py
