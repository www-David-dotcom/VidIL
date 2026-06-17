#!/usr/bin/env bash
# Check the four weight folders the training-free pipeline needs.
set -euo pipefail
cd "$(dirname "$0")/.."

need=(
  "weights/sd15/model_index.json"
  "weights/animatediff-v3"
  "weights/controlnet-qrm-sd15/config.json"
  "weights/sam2/sam2_hiera_base_plus.pt"
)

ok=1
for p in "${need[@]}"; do
  if [ -e "$p" ]; then
    echo "  ok    $p"
  else
    echo "  MISS  $p"
    ok=0
  fi
done

if [ "$ok" -eq 1 ]; then
  echo "All required weights present."
else
  echo "Missing weights — see scripts/download_weights.sh" >&2
  exit 1
fi
