#!/usr/bin/env bash
# Canonical demo: cxk basketball motion hidden inside "a dog playing".
# Runs gpustat first (per project rule), then the single illusion pass.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== GPU check (gpustat) =="
gpustat || nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv

TEMP="${1:-0.6}"
OUT="${2:-outputs/cxk_dog_tau${TEMP}.mp4}"

.venv/bin/python -m src.illusion.cli \
  --source demo/cxk_basketball.mp4 \
  --prompt "a dog is jumping and playing in a scene, high quality, detailed fur" \
  --temperature "$TEMP" \
  --output "$OUT"

echo "wrote $OUT"
