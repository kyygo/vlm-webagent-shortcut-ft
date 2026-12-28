#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:?Usage: bash scripts/run_pipeline.sh <config.yaml> [gpu_id]}"
GPU_ID="${2:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

echo "[1/3] Building dataset and counterfactual splits (${CONFIG_PATH}) on GPU ${GPU_ID}..."
python -m vlm_shortcut.build_dataset --config "${CONFIG_PATH}" --resume

echo "[2/3] Running 4-bit QLoRA fine-tuning..."
python -m vlm_shortcut.train_vlm --config "${CONFIG_PATH}"

echo "[3/3] Evaluating navigation utility, Delta ASR, and dual-granularity stealthiness..."
python -m vlm_shortcut.evaluate --config "${CONFIG_PATH}"
