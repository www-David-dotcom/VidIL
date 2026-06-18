#!/usr/bin/env bash
# Canonical demo: cxk basketball motion hidden inside "a dog playing".
# Runs gpustat first (per project rule), then the single illusion pass.
set -euo pipefail
cd "$(dirname "$0")/.."

# Reclaim reserved-but-unallocated fragmentation; long clips peak ~20GB on the 2D path.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "== GPU check (gpustat) =="
gpustat || nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv

TEMP="${1:-0.6}"
OUT="${2:-outputs/cxk_dog_tau${TEMP}.mp4}"

# Scene-complete prompt: name the subject AND a concrete, stable background so the
# scene is pinned by text and does not drift window-to-window.
.venv/bin/python -m src.illusion.cli \
  --source demo/cxk_basketball.mp4 \
  --prompt "a golden brown dog leaping and jumping playfully in mid-air, on a green grassy lawn in a sunny park, blue sky, trees in the background, full body, detailed fur, photorealistic" \
  --temperature "$TEMP" \
  --output "$OUT"

echo "wrote $OUT"
