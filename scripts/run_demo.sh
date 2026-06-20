#!/usr/bin/env bash
# VidIl canonical demo: hide the cxk basketball motion inside "a dog".
# Reproduces outputs/cxk_dog_holistic_ip_18s.mp4 — the committed reference demo.
#
# The prompt is intentionally BARE ("a dog"): the windowed VLM reinforcer (.venv-vlm) watches
# the source and fills in the illusion-aligned details (high-contrast coloring, a bright open
# background, source-matched motion); the deterministic assembler adds the full-body / photoreal
# scaffold + matched negative. Knobs:
#   * whole-frame (holistic) illusion : configs/illusion.yaml -> silhouette.global_strength 0.5
#   * IP-Adapter identity/scene anchor : --ip-scale 0.4 with an illusion-bearing anchor
#     (--anchor-factor 1.0) -> "always a dog", no identity/background drift.
#
# Usage: bash scripts/run_demo.sh [TEMPERATURE] [OUTPUT] [GPU]
#   bash scripts/run_demo.sh                       # tau 0.6, auto-pick freest GPU
#   bash scripts/run_demo.sh 0.6 outputs/demo.mp4 6
#
# Requires .venv (generator) AND .venv-vlm (prompt reinforcer). Use --no-enhance to skip the VLM
# and pass a fully-specified prompt yourself.
set -euo pipefail
cd "$(dirname "$0")/.."

# Reclaim reserved-but-unallocated fragmentation; the full 18 s clip peaks ~20 GB.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "== GPU check (gpustat) =="
gpustat || nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv

TEMP="${1:-0.6}"
OUT="${2:-outputs/cxk_dog_holistic_ip_18s.mp4}"
GPU_ARG=()
[ "${3:-}" != "" ] && GPU_ARG=(--gpu "$3")

.venv/bin/python -m src.illusion.cli \
  --source demo/cxk_basketball.mp4 \
  --prompt "a dog" \
  --temperature "$TEMP" \
  --ip-scale 0.4 \
  --anchor-factor 1.0 \
  --output "$OUT" \
  "${GPU_ARG[@]}"

echo "wrote $OUT"
